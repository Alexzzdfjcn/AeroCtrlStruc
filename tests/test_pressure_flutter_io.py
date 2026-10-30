import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from Nastran import pressure_flutter_io as io


class ScratchRecoveryTests(unittest.TestCase):
    def test_probe_preserves_existing_files_and_removes_only_its_probe(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)/'scratch'
            directory.mkdir()
            (directory/'keep').write_bytes(b'unchanged')
            with patch.object(io.shutil, 'disk_usage', return_value=SimpleNamespace(free=100*1024**3)):
                state = io.preflight(directory)
            self.assertEqual(state['status'], 'PASS')
            self.assertEqual([p.name for p in directory.iterdir()], ['keep'])
            self.assertEqual((directory/'keep').read_bytes(), b'unchanged')

    def test_insufficient_space_stops_before_probe(self):
        with tempfile.TemporaryDirectory() as root, \
                patch.object(io.shutil, 'disk_usage', return_value=SimpleNamespace(free=49*1024**3)), \
                patch.object(io.tempfile, 'NamedTemporaryFile') as probe:
            with self.assertRaisesRegex(ValueError, '50 GiB'):
                io.preflight(Path(root))
            probe.assert_not_called()

    def test_absolute_sdir_and_alias_are_parsed_without_inserting_arguments(self):
        args = ['memory=16gb', 'smp=8', 'sdir=D:/SCRATCH/MA37_Ma4_qscan',
            'sysfield=mapio=no,report=yes,timing=yes']
        config = SimpleNamespace(nastran_command_args=args[:])
        self.assertEqual(io.scratch_directory(config), Path('D:/SCRATCH/MA37_Ma4_qscan'))
        self.assertEqual(config.nastran_command_args, args)
        config.nastran_command_args = ['sdirectory=D:/SCRATCH/MA37_Ma4_qscan']
        self.assertEqual(io.scratch_directory(config), Path('D:/SCRATCH/MA37_Ma4_qscan'))
        config.nastran_command_args = ['sdir=.']
        self.assertIsNone(io.scratch_directory(config))
        config.nastran_command_args = ['sdir=D:/SCRATCH', 'sdir=.']
        with self.assertRaisesRegex(ValueError, 'Only one'):
            io.scratch_directory(config)

    def test_actual_sdir_dbs_and_all_physical_databases_must_match(self):
        with tempfile.TemporaryDirectory() as root:
            directory, scratch = Path(root), Path(root)/'scratch'
            actual = scratch/'main_sol145.T123_1'
            log = "sysfield=mapio=no,report=yes,timing=yes $([6])\nSDIR='"+str(actual)+"'\nDBS='"+str(actual)+"'\n"
            (directory/'main_sol145.log').write_text(log)
            f04 = '\n'.join(str(actual)+'.'+key+' R/W N/A' for key in ('MASTER', 'DBALL', 'SCRATCH', 'SCR300'))
            (directory/'main_sol145.f04').write_text(f04)
            state = io.check_allocations(directory, scratch)
            self.assertEqual(state['status'], 'PASS')
            self.assertEqual(len(state['physical_files']), 4)
            (directory/'main_sol145.log').write_text(log.replace(str(actual), './main_sol145.T123_1'))
            with self.assertRaisesRegex(ValueError, 'outside dedicated'):
                io.check_allocations(directory, scratch)
            (directory/'main_sol145.log').write_text(log)
            (directory/'main_sol145.f04').write_text(f04.replace(str(actual)+'.SCRATCH', './wrong.SCRATCH'))
            with self.assertRaisesRegex(ValueError, 'SCRATCH allocation'):
                io.check_allocations(directory, scratch)

    def test_end_of_job_and_zero_exit_do_not_hide_trailing_native_fatal(self):
        from Nastran import current_flutter as native
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            for suffix, text in {'.f06': 'END OF JOB\n *** USER FATAL MESSAGE 1250 (BIOERS)\n',
                    '.f04': 'execution summary\n', '.log': 'Analysis complete 0\nAcquired ZONA51\n'}.items():
                (directory/('main_sol145'+suffix)).write_text(text)
            (directory/'main_sol145.op2').write_bytes(b'op2')
            result = SimpleNamespace(returncode=0, has_fatal=False, timed_out=False)
            with self.assertRaisesRegex(ValueError, 'Unresolved native solver messages'):
                native.completed(directory, 'main_sol145', result, zona=True)

    def test_failed_probe_rename_does_not_delete_an_existing_destination(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            destination = directory/'occupied.renamed'
            destination.write_bytes(b'keep')
            with patch.object(io.shutil, 'disk_usage', return_value=SimpleNamespace(free=100*1024**3)), \
                    patch.object(Path, 'with_suffix', return_value=destination), \
                    patch.object(Path, 'rename', side_effect=PermissionError('locked')):
                with self.assertRaisesRegex(PermissionError, 'locked'):
                    io.preflight(directory)
            self.assertEqual(destination.read_bytes(), b'keep')
            self.assertEqual(list(directory.iterdir()), [destination])

    def test_failure_details_preserve_fatal_after_end_of_job(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root)
            (directory/'main_sol145.f06').write_text('END OF JOB\n *** USER FATAL MESSAGE 1250 (BIOERS)\n'
                ' STATUS = 5, FILX = 1, LOGNAME = SCRATCH , NSBUF3 = 65536\n'
                ' FILE = d:/scratch/test.SCRATCH\n ERROR MESSAGE IS --\n拒绝访问。\n', encoding='gb18030')
            found = io.failure_details(directory)
            self.assertEqual(found['status'], 5)
            self.assertEqual(found['logical_file'], 'SCRATCH')
            self.assertTrue(found['after_end_of_job'])
            self.assertEqual(found['file'], 'd:/scratch/test.SCRATCH')
            file = directory/'main_sol145.f06'
            file.write_text(file.read_text(encoding='gb18030').replace('END OF JOB', 'ABORT'), encoding='gb18030')
            self.assertFalse(io.failure_details(directory)['after_end_of_job'])

    def test_buffered_raw_requires_both_flags_and_no_mapping(self):
        with tempfile.TemporaryDirectory() as root:
            directory, scratch = Path(root), Path(root)/'scratch'
            actual = scratch/'main_sol145.T123_1'
            (directory/'main_sol145.log').write_text("sysfield=mapio=no,report=yes,timing=yes\nSDIR='"+str(actual)+"'\nDBS='"+str(actual)+"'\n")
            rows = [str(actual)+'.'+key+' 524288 R/W  B  R  2MB (4)' for key in ('MASTER', 'DBALL', 'SCRATCH', 'SCR300')]
            (directory/'main_sol145.f04').write_text('\n'.join(rows))
            self.assertEqual(io.check_allocations(directory, scratch, buffered_raw=True)['physical_flags'],
                {'SCRATCH': 'BR', 'SCR300': 'BR'})
            (directory/'main_sol145.f04').write_text('\n'.join(rows).replace('R/W  B  R', 'R/W  M'))
            with self.assertRaisesRegex(ValueError, 'buffered RAW'):
                io.check_allocations(directory, scratch, buffered_raw=True)


if __name__ == '__main__':
    unittest.main()
