"""Read-only API tracing of one owned Nastran process; never alters return values."""

import argparse
import json
import threading
import time
from pathlib import Path


AGENT = r"""
const tracked = new Map();
const target = SCRATCH.toLowerCase().replace(/\\/g, '/');
const kb = Process.getModuleByName('kernelbase.dll');
const nt = Process.getModuleByName('ntdll.dll');
const getPath = new NativeFunction(kb.getExportByName('GetFinalPathNameByHandleW'), 'uint', ['pointer', 'pointer', 'uint', 'uint']);
function relevant(value) { return value && value.toLowerCase().replace(/\\/g, '/').includes(target); }
function handlePath(h) {
  const key = h.toString();
  if (tracked.has(key)) return tracked.get(key);
  try { const b=Memory.alloc(4096); const n=getPath(h,b,2048,0); if(n>0 && n<2048) {const p=b.readUtf16String(n);if(relevant(p)){tracked.set(key,p);return p;}} } catch(e) {}
  return null;
}
function stack(ctx) { try { return Thread.backtrace(ctx, Backtracer.ACCURATE).map(p=>{const m=Process.findModuleByAddress(p);return m?m.name+'+'+p.sub(m.base):p.toString();}); } catch(e) {return [];} }
function emit(item) {send(Object.assign({utc:new Date().toISOString(),pid:Process.id},item));}
function unicode(p) {if(p.isNull())return '';const n=p.readU16();return p.add(8).readPointer().readUtf16String(n/2);}
Interceptor.attach(nt.getExportByName('NtCreateFile'), {
  onEnter(args) {this.out=args[0];this.access=args[1].toUInt32().toString(16);this.options=args[8].toUInt32().toString(16);this.disposition=args[7].toUInt32();
    try {this.path=unicode(args[2].add(16).readPointer());}catch(e){this.path='';} this.keep=relevant(this.path);if(this.keep)this.bt=stack(this.context);},
  onLeave(ret) {if(!this.keep)return;const status=ret.toUInt32();let h=null;if(status<0x80000000){h=this.out.readPointer();tracked.set(h.toString(),this.path);}
    emit({api:'NtCreateFile',path:this.path,handle:h&&h.toString(),status:status.toString(16),access:this.access,options:this.options,disposition:this.disposition,stack:status>=0x80000000?this.bt:[]});}
});
Interceptor.attach(nt.getExportByName('NtOpenFile'), {
  onEnter(args) {this.out=args[0];this.access=args[1].toUInt32().toString(16);this.options=args[5].toUInt32().toString(16);
    try {this.path=unicode(args[2].add(16).readPointer());}catch(e){this.path='';}this.keep=relevant(this.path);if(this.keep)this.bt=stack(this.context);},
  onLeave(ret) {if(!this.keep)return;const status=ret.toUInt32();let h=null;if(status<0x80000000){h=this.out.readPointer();tracked.set(h.toString(),this.path);}
    emit({api:'NtOpenFile',path:this.path,handle:h&&h.toString(),status:status.toString(16),access:this.access,options:this.options,stack:status>=0x80000000?this.bt:[]});}
});
for (const api of ['NtSetInformationFile','NtReadFile','NtWriteFile','NtFlushBuffersFile','NtClose','NtCreateSection','NtLockFile','NtUnlockFile']) {
  const address=nt.findExportByName(api); if(address===null)continue;
  Interceptor.attach(address, {
    onEnter(args) {this.h=api==='NtCreateSection'?args[6]:args[0];this.path=handlePath(this.h);this.keep=!!this.path;
      if(!this.keep)return;this.kind=api==='NtSetInformationFile'?args[4].toInt32():null;
      if(api==='NtSetInformationFile'){try{this.value=args[2].readS64().toString();}catch(e){}}
      if((api==='NtSetInformationFile'&&this.kind!==14)||api==='NtCreateSection'||api==='NtClose')this.bt=stack(this.context);},
    onLeave(ret) {if(!this.keep)return;const status=ret.toUInt32();const failed=status>=0x80000000;
      if(failed||(api==='NtSetInformationFile'&&this.kind!==14)||api==='NtCreateSection'||api==='NtClose')emit({api,path:this.path,handle:this.h.toString(),status:status.toString(16),information_class:this.kind,value:this.value,stack:this.bt||stack(this.context)});
      if(api==='NtClose'&&!failed)tracked.delete(this.h.toString());}
  });
}
emit({event:'TRACE_ATTACHED',scratch:SCRATCH});
emit({event:'THREAD_SNAPSHOT',threads:Process.enumerateThreads().map(t=>({id:t.id,state:t.state,stack:stack(t.context)}))});
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    process = parser.add_mutually_exclusive_group(required=True)
    process.add_argument('--pid', type=int)
    process.add_argument('--manager', type=int)
    parser.add_argument('--scratch', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import frida
    if args.manager:
        import psutil
        manager = psutil.Process(args.manager)
        deadline = time.monotonic()+300
        while time.monotonic() < deadline:
            children = []
            for child in manager.children(recursive=True):
                try:
                    if child.name().lower() == 'analysis.exe':
                        children.append(child)
                except psutil.NoSuchProcess:
                    continue
            if children:
                args.pid = children[0].pid
                break
            time.sleep(.1)
        if not args.pid:
            raise RuntimeError('No owned analysis.exe appeared under the manager.')
    done = threading.Event()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('a', encoding='utf-8', buffering=1) as output:
        def message(value, data):
            output.write(json.dumps(value.get('payload', value), ensure_ascii=False)+'\n')
        session = frida.attach(args.pid)
        session.on('detached', lambda *unused: done.set())
        script = session.create_script('const SCRATCH='+json.dumps(args.scratch)+';\n'+AGENT)
        script.on('message', message)
        script.load()
        done.wait()


if __name__ == '__main__':
    main()
