"""本机 CBAERO 6.0.5 的搜索指针表初始化兼容层（仅 Windows x64）。

只支持逐字节确认的可执行文件。在 MakeTriTree 的 new[] 返回后、使用前，
将本次 Nx×Ny×Nz 个指针槽清零；空单元保持 nullptr，供原生析构函数安全释放。
使用硬件执行断点，不改安装文件或进程代码；所有异常和原生退出码仍正常传递。
"""
import ctypes
from ctypes import wintypes as w
import hashlib
import os
from pathlib import Path
import struct
import time

SUPPORTED_SHA256 = "92a1a0fc05458f8b803f73d94a6ed55e23199bc9dc160ec046e5425f34512290"
ALLOCATION_RVA = 0x111490
ALLOCATION_INSTRUCTION = bytes.fromhex("4989842480000000")


def supported(executable):
    return (os.name == "nt" and ctypes.sizeof(ctypes.c_void_p) == 8
            and hashlib.sha256(Path(executable).read_bytes()).hexdigest() == SUPPORTED_SHA256)


class SearchPointerGuard:
    """仅调试调用方刚创建的一个进程；不附加或写入其它进程。"""

    def __init__(self, process):
        self.process = process
        self.handle = None
        self.target = None
        self.exit_code = None
        self.initial_breakpoint = False
        self.initializations = 0
        self.armed_threads = 0
        self.stopping = False
        self.zeros = ctypes.create_string_buffer(1024 * 1024)
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        size_p = ctypes.POINTER(ctypes.c_size_t)
        for name, args, result in (
            ("WaitForDebugEvent", [w.LPVOID, w.DWORD], w.BOOL),
            ("ContinueDebugEvent", [w.DWORD, w.DWORD, w.DWORD], w.BOOL),
            ("GetThreadContext", [w.HANDLE, w.LPVOID], w.BOOL),
            ("SetThreadContext", [w.HANDLE, w.LPVOID], w.BOOL),
            ("OpenThread", [w.DWORD, w.BOOL, w.DWORD], w.HANDLE),
            ("CloseHandle", [w.HANDLE], w.BOOL),
            ("ReadProcessMemory", [w.HANDLE, w.LPCVOID, w.LPVOID, ctypes.c_size_t, size_p], w.BOOL),
            ("WriteProcessMemory", [w.HANDLE, w.LPVOID, w.LPCVOID, ctypes.c_size_t, size_p], w.BOOL),
            ("TerminateProcess", [w.HANDLE, w.UINT], w.BOOL),
        ):
            function = getattr(self.k, name)
            function.argtypes, function.restype = args, result

    @staticmethod
    def check(ok):
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())

    def context(self, handle):
        # AMD64 CONTEXT 需16字节对齐；只读取/写回控制、整数与调试寄存器。
        owner = ctypes.create_string_buffer(1232 + 15)
        address = (ctypes.addressof(owner) + 15) & ~15
        data = (ctypes.c_ubyte * 1232).from_address(address)
        struct.pack_into("<I", data, 0x30, 0x100013)
        self.check(self.k.GetThreadContext(handle, address))
        return owner, address, data

    def arm(self, handle):
        owner, address, data = self.context(handle)
        dr7 = struct.unpack_from("<Q", data, 0x70)[0]
        if dr7 & 3 and (dr7 & 3 != 1 or struct.unpack_from("<Q", data, 0x48)[0] != self.target):
            raise RuntimeError("CBAERO新线程的DR0已被使用，未覆盖其它断点")
        struct.pack_into("<Q", data, 0x48, self.target)
        struct.pack_into("<Q", data, 0x70, (dr7 & ~0xF0003) | 1)
        self.check(self.k.SetThreadContext(handle, address))
        owner, address, data = self.context(handle)
        if (struct.unpack_from("<Q", data, 0x48)[0] != self.target
                or struct.unpack_from("<Q", data, 0x70)[0] & 0xF0003 != 1):
            raise RuntimeError("CBAERO搜索表断点设置未生效，停止兼容启动")
        self.armed_threads += 1

    def read(self, address, size):
        data = ctypes.create_string_buffer(size)
        count = ctypes.c_size_t()
        self.check(self.k.ReadProcessMemory(self.handle, address, data, size, ctypes.byref(count)))
        if count.value != size:
            raise RuntimeError("CBAERO兼容检查未读到完整内存")
        return data.raw

    def initialize(self, tid):
        handle = self.k.OpenThread(0x58, False, tid)
        self.check(handle)
        try:
            owner, address, data = self.context(handle)
            rax = struct.unpack_from("<Q", data, 0x78)[0]
            r12 = struct.unpack_from("<Q", data, 0xD8)[0]
            rip = struct.unpack_from("<Q", data, 0xF8)[0]
            if rip != self.target or not rax or rax % 8:
                raise RuntimeError("CBAERO搜索表分配位置/返回指针不符，未写入内存")
            dimensions = struct.unpack("<iii", self.read(r12 + 0x48, 12))
            if any(n <= 0 or n > 200 for n in dimensions):
                raise RuntimeError(f"CBAERO搜索表维度异常，未写入内存：{dimensions}")
            pointer_bytes = dimensions[0] * dimensions[1] * dimensions[2] * 8
            sample = self.read(rax, min(pointer_bytes, 4096))
            previously_nonzero = sum(value != 0 for value, in struct.iter_unpack("<Q", sample))
            for offset in range(0, pointer_bytes, len(self.zeros)):
                size = min(len(self.zeros), pointer_bytes - offset)
                count = ctypes.c_size_t()
                if not self.k.WriteProcessMemory(self.handle, rax + offset, self.zeros, size, ctypes.byref(count)):
                    raise RuntimeError(f"搜索表初始化失败：ptr={rax:#x}，offset={offset}，dims={dimensions}，WinError={ctypes.get_last_error()}")
                if count.value != size:
                    raise RuntimeError("CBAERO搜索表未完整初始化，停止求解")
            # RF仅让当前指令执行一次；断点保留，覆盖本进程后续搜索表分配。
            flags = struct.unpack_from("<I", data, 0x44)[0]
            struct.pack_into("<I", data, 0x44, flags | 0x10000)
            dr6 = struct.unpack_from("<Q", data, 0x68)[0]
            struct.pack_into("<Q", data, 0x68, dr6 & ~1)
            self.check(self.k.SetThreadContext(handle, address))
            self.initializations += 1
            print(f"[native_compat] TRI_LOCATE pointer table initialized ({pointer_bytes} bytes; #{self.initializations}; nonzero sample={previously_nonzero})", flush=True)
        finally:
            self.k.CloseHandle(handle)

    def pump(self, milliseconds=100):
        if self.exit_code is not None:
            return
        # Windows x64 DEBUG_EVENT：12字节标头、4字节对齐、160字节联合体。
        event = ctypes.create_string_buffer(176)
        if not self.k.WaitForDebugEvent(event, milliseconds):
            if ctypes.get_last_error() == 121:  # ERROR_SEM_TIMEOUT
                return
            self.check(False)
        code, pid, tid = struct.unpack_from("<III", event.raw)
        status = 0x10002  # DBG_CONTINUE
        try:
            if pid != self.process.pid:
                raise RuntimeError("兼容层收到了非本次CBAERO进程事件，未处理其它进程")
            if code == 3:  # CREATE_PROCESS_DEBUG_EVENT
                image, self.handle, thread, base = struct.unpack_from("<QQQQ", event.raw, 16)
                if image:
                    self.k.CloseHandle(image)
                self.target = base + ALLOCATION_RVA
                if self.read(self.target, len(ALLOCATION_INSTRUCTION)) != ALLOCATION_INSTRUCTION:
                    raise RuntimeError("CBAERO运行时指令与已核实版本不符，未初始化内存")
                if not self.stopping:
                    self.arm(thread)
            elif code == 2:  # CREATE_THREAD_DEBUG_EVENT
                if not self.stopping:
                    self.arm(struct.unpack_from("<Q", event.raw, 16)[0])
            elif code == 6:  # LOAD_DLL_DEBUG_EVENT
                handle = struct.unpack_from("<Q", event.raw, 16)[0]
                if handle:
                    self.k.CloseHandle(handle)
            elif code == 1:  # EXCEPTION_DEBUG_EVENT
                exception = struct.unpack_from("<I", event.raw, 16)[0]
                exception_flags = struct.unpack_from("<I", event.raw, 20)[0]
                address = struct.unpack_from("<Q", event.raw, 32)[0]
                first_chance = struct.unpack_from("<I", event.raw, 168)[0]
                if exception == 0x80000004 and address == self.target:
                    if not self.stopping:
                        self.initialize(tid)
                elif exception == 0x80000003 and not self.initial_breakpoint:
                    self.initial_breakpoint = True  # Windows加载器的初始断点。
                elif exception == 0xC0000008 and first_chance and not exception_flags:
                    # CloseHandle在调试模式下专门通知无效句柄；正常非调试模式返回FALSE。
                    # 仅继续可恢复的首次通知，保留原生API错误返回；第二次/其它异常仍交还OS。
                    print("[native_compat] debugger CloseHandle first-chance notification continued", flush=True)
                else:
                    status = 0x80010001  # DBG_EXCEPTION_NOT_HANDLED，交还程序/OS处理。
            elif code == 5:  # EXIT_PROCESS_DEBUG_EVENT
                self.exit_code = struct.unpack_from("<I", event.raw, 16)[0]
        finally:
            self.check(self.k.ContinueDebugEvent(pid, tid, status))

    def wait(self, seconds):
        deadline = time.monotonic() + seconds
        while self.exit_code is None:
            if time.monotonic() >= deadline:
                raise TimeoutError("CBAERO兼容启动超过时间上限")
            self.pump()
        if self.exit_code == 0 and not self.armed_threads:
            raise RuntimeError("已知CBAERO版本的搜索表监测未生效，未声明兼容启动成功")
        if self.exit_code == 0 and not self.initializations:
            print("[native_compat] guard armed; no search pointer table allocation reached", flush=True)
        code = self.process.wait(timeout=5)
        print(f"[native_compat] exit event={self.exit_code}; process wait={code}", flush=True)
        return code

    def terminate(self):
        if self.exit_code is not None:
            return
        self.stopping = True
        self.k.TerminateProcess(self.process._handle, 1)
        until = time.monotonic() + 5
        while self.exit_code is None and time.monotonic() < until:
            self.pump()
