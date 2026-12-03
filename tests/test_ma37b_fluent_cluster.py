import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

SOURCE=Path(__file__).resolve().parents[1]/'DOE_Calcu_process'
spec=importlib.util.spec_from_file_location('ma37b_cluster_test',SOURCE/'ma37b_fluent_cluster.py')
cluster=importlib.util.module_from_spec(spec);spec.loader.exec_module(cluster)
from tests import test_ma37b_new_fluent as fixtures
fluent=fixtures.fluent


class ClusterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        shapes,controls,trims=fixtures.NewFluentTests().plan()
        cls.cases,_=fluent.build_plan(shapes,trims,controls)

    def args(self,*argv):
        return cluster.build_parser().parse_args(argv)

    @contextlib.contextmanager
    def package(self):
        with tempfile.TemporaryDirectory(prefix='ma37b_cluster_') as d:
            root=Path(d)
            (root/'cases_manifest.json').write_text(json.dumps(dict(mesh_unit='mm',coefficient_frame='FRD',cases=self.cases)),encoding='utf-8')
            (root/'fluent_case.jou.in').write_bytes((SOURCE/'ma37b_fluent_multimach.jou.in').read_bytes())
            (root/'run_fluent_batch.py').write_bytes((SOURCE/'ma37b_fluent_multimach.py').read_bytes())
            for mesh in {c['mesh'] for c in self.cases}:
                target=root/mesh;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b'fixture')
            with patch.object(cluster,'ROOT',root),patch.object(cluster,'RUNNER',root/'run_fluent_batch.py'),patch.object(cluster.batch,'ROOT',root):
                yield root

    def test_balanced_nonoverlapping_partitions_and_empty_node(self):
        for count,node_count in ((400,8),(160,3),(2,8)):
            selected=self.cases[:count]
            nodes=['node'+str(i+1) for i in range(node_count)]
            result=cluster.allocation(selected,nodes)
            ids=[c['case_id'] for v in result.values() for c in v]
            self.assertEqual(set(ids),{c['case_id'] for c in selected})
            self.assertEqual(len(ids),len(set(ids)))
            sizes=[len(v) for v in result.values()]
            self.assertLessEqual(max(sizes)-min(sizes),1)
        self.assertEqual(cluster.node_names(['node01,node02','node8']),['node01','node02','node8'])
        for values in (['node1','node1'],['-x'],['node1;touch'],['']):
            with self.assertRaises(ValueError):cluster.node_names(values)

    def test_mach_case_and_global_range_selection(self):
        with self.package():
            selected,machs=cluster.selected_cases(self.args('--mach','.6','4'))
            self.assertEqual(len(selected),160);self.assertEqual(machs,[.6,4.])
            selected,_=cluster.selected_cases(self.args('--mach','.6','4','--start','1','--end','25'))
            self.assertEqual(len(selected),10)
            for argv in (('--mach','2'),('--start','0'),('--end','401'),('--mach','.6','--case',self.cases[10]['case_id'])):
                with self.assertRaises(ValueError):cluster.selected_cases(self.args(*argv))

    def test_preview_and_check_never_connect_or_run_or_write_results(self):
        with self.package() as root,patch.object(cluster,'launch') as launch,patch.object(cluster.subprocess,'call') as call,patch.object(cluster.subprocess,'Popen') as popen:
            for mode in (['--dry-run'],['--launch','manual'],['--check']):
                output=io.StringIO()
                with contextlib.redirect_stdout(output):
                    code=cluster.main(['--mach','.6','4','--nodes','node01','node02','node03','node04',*mode])
                self.assertEqual(code,0)
                self.assertIn('node01: 40工况',output.getvalue())
            launch.assert_not_called();call.assert_not_called();popen.assert_not_called()
            self.assertFalse((root/'results_analysis').exists())

    def test_worker_passes_only_its_share_and_preserves_solver_options(self):
        with self.package(),patch.object(cluster.subprocess,'call',return_value=0) as call,contextlib.redirect_stdout(io.StringIO()):
            code=cluster.main(['--mach','.6','4','--nodes','node01','node02','node03','node04','--worker-node','node02',
                '-n','32','--monitor-coefficients','all','--monitor-every','1','--iterations','3000','--fluent-bin','/opt/ansys/fluent'])
            self.assertEqual(code,0)
            command=call.call_args.args[0]
            options=cluster.batch.build_parser().parse_args(command[5:])
            selected,_=cluster.selected_cases(self.args('--mach','.6','4'))
            self.assertEqual(options.case,[c['case_id'] for c in selected[1::4]])
            self.assertTrue(options.cluster_worker)
            self.assertEqual((options.nproc,options.gui,options.monitor_coefficients,options.monitor_every,options.iterations),(32,'off','all',1,3000))
            self.assertFalse(options.extract_only)
            self.assertEqual(call.call_args.kwargs['env']['FLUENT_BIN'],'/opt/ansys/fluent')

    def test_ssh_and_manual_worker_command_are_quoted_and_do_not_reassign_node_aliases(self):
        args=self.args('--nodes','node2','node08','--remote-dir',"/shared/a b/c'd",'--fluent-bin','/opt/a b/fluent')
        command=cluster.ssh_command(args,'node2',['node2','node08'])
        self.assertEqual(command[:2],['ssh','-x'])
        self.assertIn('BatchMode=yes',command)
        self.assertEqual(command[-2],'node2')
        remote=shlex.split(command[-1]);self.assertEqual(remote[:2],['bash','-lc'])
        payload=shlex.split(remote[2])
        self.assertEqual(payload[2],"/shared/a b/c'd")
        self.assertIn('/opt/a b/fluent',payload)
        args.gui='on';self.assertEqual(cluster.ssh_command(args,'node2',['node2','node08'])[1],'-X')

    def test_remote_python_uses_controller_absolute_executable_and_explicit_override(self):
        # SSH登录shell可能没有conda的PATH，默认不能退回裸python3。
        with patch.object(sys,'executable','/home/dell/anaconda3/bin/python'):
            args=self.args('--nodes','node03')
        self.assertEqual(args.remote_python,'/home/dell/anaconda3/bin/python')
        remote=shlex.split(cluster.remote_command(args,'node03',['node03']))
        payload=shlex.split(remote[2])
        self.assertEqual(payload[payload.index('exec')+1],'/home/dell/anaconda3/bin/python')
        args=self.args('--nodes','node03','--remote-python','/shared/conda env/bin/python')
        remote=shlex.split(cluster.remote_command(args,'node03',['node03']))
        payload=shlex.split(remote[2])
        self.assertEqual(payload[payload.index('exec')+1],'/shared/conda env/bin/python')

    def test_workers_use_shared_manifest_lock_no_public_exports_and_skip_busy_case(self):
        fake=SimpleNamespace(LOCK_SH=1,LOCK_EX=2,LOCK_NB=4,flock=Mock())
        case=self.cases[0]
        with self.package(),patch.dict(sys.modules,{'fcntl':fake}),patch.object(sys,'platform','linux'), \
             patch.object(cluster.batch,'signal',SimpleNamespace(SIGHUP=1,SIGTERM=15,SIG_IGN=0,signal=Mock())), \
             patch.object(cluster.batch.shutil,'which',return_value=sys.executable), \
             patch.object(cluster.batch,'run_case',return_value=True) as run,patch.object(cluster.batch,'export_results') as export, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cluster.batch.main(['--gui','off','--cluster-worker','--case',case['case_id']]),0)
            self.assertEqual([c.args[1] for c in fake.flock.call_args_list],[fake.LOCK_SH|fake.LOCK_NB,fake.LOCK_EX|fake.LOCK_NB])
            run.assert_called_once();export.assert_not_called()
            run.reset_mock();fake.flock.reset_mock()
            fake.flock.side_effect=[None,BlockingIOError('busy')]
            self.assertEqual(cluster.batch.main(['--gui','off','--cluster-worker','--case',case['case_id']]),1)
            run.assert_not_called();export.assert_not_called()

    def test_ordinary_extraction_still_requires_exclusive_manifest_lock(self):
        fake=SimpleNamespace(LOCK_SH=1,LOCK_EX=2,LOCK_NB=4,flock=Mock())
        with self.package(),patch.dict(sys.modules,{'fcntl':fake}),patch.object(sys,'platform','linux'), \
             patch.object(cluster.batch,'export_results') as export:
            self.assertEqual(cluster.batch.main(['--mach','.6','--extract-only']),0)
            self.assertEqual(fake.flock.call_args.args[1],fake.LOCK_EX|fake.LOCK_NB)
            export.assert_called_once()

    def test_controller_starts_all_ssh_processes_before_wait_and_extracts_once(self):
        fake=SimpleNamespace(LOCK_SH=1,LOCK_EX=2,LOCK_NB=4,flock=Mock())
        for failed in (False,True):
            processes=[]
            def spawn(*args,**kwargs):
                p=Mock();p.stdout=io.StringIO('worker output\n')
                p.wait.side_effect=lambda: self.assertEqual(len(processes),2) or (3 if failed else 0)
                processes.append(p);return p
            with self.package(),patch.dict(sys.modules,{'fcntl':fake}),patch.object(sys,'platform','linux'), \
                 patch.object(cluster.subprocess,'Popen',side_effect=spawn) as popen,patch.object(cluster,'extract',return_value=0) as extract, \
                 contextlib.redirect_stdout(io.StringIO()):
                args=self.args('--mach','.6','--nodes','node01','node02')
                selected,machs=cluster.selected_cases(args);nodes=args.nodes;plan=cluster.allocation(selected,nodes)
                self.assertEqual(cluster.launch(args,nodes,plan,machs),int(failed))
                self.assertEqual(popen.call_count,2);extract.assert_called_once()

    def test_summary_output_separates_node_logs_and_preserves_previous_attempts(self):
        fake=SimpleNamespace(LOCK_SH=1,LOCK_EX=2,LOCK_NB=4,flock=Mock())
        with self.package() as root,patch.dict(sys.modules,{'fcntl':fake}),patch.object(sys,'platform','linux'), \
             patch.object(cluster,'extract',return_value=0):
            args=self.args('--mach','.6','--nodes','node01','node02')
            selected,machs=cluster.selected_cases(args);plan=cluster.allocation(selected,args.nodes)
            def spawn(command,**kwargs):
                node=command[-2]
                p=Mock();p.stdout=io.StringIO(
                    f'RAW_ITERATION_{node} 100/2000 步\n'
                    f'[1/40][工况 1/400] CASE_{node} FAILED | 用时 00:00:01 | setup issue；日志 /long/path/fluent.trn\n')
                p.wait.return_value=0;return p
            for mode in ('summary','stream'):
                args.output=mode;out=io.StringIO()
                with patch.object(cluster.subprocess,'Popen',side_effect=spawn),contextlib.redirect_stdout(out):
                    self.assertEqual(cluster.launch(args,args.nodes,plan,machs),0)
                value=out.getvalue()
                self.assertIn('CASE_node01 FAILED',value)
                self.assertEqual('RAW_ITERATION_node01' in value,mode=='stream')
                self.assertEqual('/long/path/fluent.trn' in value,mode=='stream')
            summary=json.loads(next((root/'results_analysis').glob('cluster_*_summary.json')).read_text(encoding='utf-8'))
            self.assertEqual(summary['output_mode'],'stream')
            for node,relative in summary['node_logs'].items():
                text=(root/relative).read_text(encoding='utf-8')
                self.assertEqual(text.count('RAW_ITERATION_'+node),2)
                other='node02' if node=='node01' else 'node01'
                self.assertNotIn('RAW_ITERATION_'+other,text)
                self.assertIn('/long/path/fluent.trn',text)

    def test_legacy_fmg_controls_are_guarded_and_required_checks_remain(self):
        template=(SOURCE/'ma37b_fluent_multimach.jou.in').read_text(encoding='utf-8')
        required=template.split('(define ma37b-steering-settings',1)[1].split('(define (ma37b-set-control',1)[0]
        self.assertNotIn('fmg-init/viscous?',required)
        self.assertNotIn('fmg-init/final-fas-cycles',required)
        self.assertIn('(rp-var-object (car setting))',template)
        self.assertIn('MA37B_FMG_OPTION_UNAVAILABLE',template)
        self.assertIn('(for-each ma37b-set-control ma37b-steering-settings)',template)
        self.assertIn('(rpgetvar (car setting))',template)
        for tui in ('21.1','24.1'):
            for ma,flow in ((.6,'subsonic'),(1.4,'supersonic'),(4.,'hypersonic'),(8.,'hypersonic'),(12.,'hypersonic')):
                case=next(c for c in self.cases if c['mach']==ma)
                text=cluster.batch.make_journal(case,dict(iterations=3000,check_every=50,tui_version=tui),template)
                self.assertIn('/file/set-tui-version "'+tui+'"',text)
                self.assertIn('MA37B_STEERING_READY '+flow,text)
                self.assertIn('(cpld/sol-steering/cfl-max . 200.0)',text)
                self.assertIn('MA37B_CFL',text)

    def test_new_options_are_present_in_delivered_parameter_guide(self):
        text=(SOURCE/'ma37b_fluent_cluster_README.md').read_text(encoding='utf-8')
        for action in cluster.build_parser()._actions:
            for option in action.option_strings:
                self.assertIn(chr(96)+option+chr(96),text,option)


if __name__=='__main__':unittest.main()
