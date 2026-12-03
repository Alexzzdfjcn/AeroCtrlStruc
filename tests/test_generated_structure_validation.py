import tempfile
import unittest
import csv
from pathlib import Path
from types import SimpleNamespace

from pyNastran.bdf.bdf import BDF

from Nastran.generated_structure_validation import check_model, validate_generated_structure
from Nastran.modal_diagnostics import write_internal_structure_containment_csv
from config import ProjectConfig
from mesh.mesh_data import BeamNode, InternalShellElement


class GeneratedStructureValidationTests(unittest.TestCase):
    def model(self):
        model = BDF(debug=False)
        for nid, xyz in enumerate(((0., 0., 0.), (1., 0., 0.), (0., 1., 0.),
                                   (0., 0., 1.), (1., 0., 1.), (0., 1., 1.)), 1):
            model.add_grid(nid, xyz)
        model.add_mat1(1, 7.e10, None, .3, rho=2700.)
        model.add_pshell(1, 1, .01, mid2=1, mid3=1)
        model.add_ctria3(1, 1, [1, 2, 3])
        model.add_ctria3(2, 1, [4, 5, 6])
        model.add_rbe3(3, 4, '123456', [1.], ['123'], [[1, 2, 3]])
        return model

    def test_full_rank_component_joint_passes(self):
        result = check_model(self.model())
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['component_motion']['admissible_rigid_motions'], 6)
        self.assertGreater(result['mass_kg'], 0.)


    def test_swapped_tail_pids_use_written_material_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            analysis = root/'results_analysis'
            analysis.mkdir()
            model = self.model()
            model.add_pshell(13000022, 1, .004, mid2=1, mid3=1)
            for e in model.elements.values():
                e.pid = 13000022
            for pid in (13000029, 13000030):
                model.add_pbeam(pid, 1, [0., 1.], ['YES', 'YES'], [.002, .002],
                                i1=[1e-5, 1e-5], i2=[1e-5, 1e-5], i12=[0., 0.], j=[1e-5, 1e-5])
            model.add_cbeam(11, 13000029, [1, 2], [0., 1., 0.], None)
            model.add_cbeam(12, 13000030, [1, 6], [0., 1., 0.], None)
            model.write_bdf(str(root/'input.bdf'))
            (analysis/'structural_property_roles.csv').write_text(
                'card,pid,role\nPBEAM,13000029,internal_horizontal_tail_root_carrythrough_stringer\n'
                'PBEAM,13000030,internal_horizontal_tail_root_carrythrough_frame_tie\n', encoding='utf-8')
            validate_generated_structure(root/'input.bdf', analysis/'check.json')
            import json
            state = json.loads((analysis/'check.json').read_text())
            self.assertEqual(state['tail_trace_topology']['tail_stiffener_segments'], 1)
            self.assertEqual(state['status'], 'PASS')

    def test_disconnected_material_components_are_rejected(self):
        model = self.model()
        model.rigid_elements.clear()
        with self.assertRaisesRegex(ValueError, 'component-motion check failed'):
            check_model(model)

    def test_dependency_cycle_is_rejected(self):
        model = self.model()
        model.add_rbe3(4, 1, '123', [1.], ['123'], [[4, 5, 6]])
        with self.assertRaisesRegex(ValueError, 'dependency cycle'):
            check_model(model)

    def test_failed_readback_publishes_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = self.model()
            model.add_grid(7, [2., 2., 2.])
            model.write_bdf(str(root/'input.bdf'))
            with self.assertRaisesRegex(ValueError, 'unreferenced GRID'):
                validate_generated_structure(root/'input.bdf', root/'results_analysis/check.json')
            self.assertIn('"status": "FAIL"', (root/'results_analysis/check.json').read_text())

    def test_containment_stream_retains_all_samples_and_rejects_a_failure(self):
        for length in (.5, 1.):
            with self.subTest(length=length), tempfile.TemporaryDirectory() as directory:
                role = 'internal_fuselage_longitudinal_box'
                model = SimpleNamespace(beam_nodes=[BeamNode(i, p, role, 0) for i, p in
                    ((1, (0., 0., 0.)), (2, (length, 0., 0.)), (3, (0., 1., 0.)))],
                    beam_elements=[], internal_shell_elements=[InternalShellElement(12, 1, [1, 2, 3], role)],
                    internal_element_owner_components={12: ['fuselage']},
                    longitudinal_box_surface=SimpleNamespace(margin=lambda p: .9-p[0]))
                path = Path(directory)/'results_analysis/containment.csv'
                args = (SimpleNamespace(nodes=[], components=[]), model,
                        ProjectConfig(fuselage_longitudinal_box_enabled=True), path)
                if length == 1.:
                    with self.assertRaisesRegex(ValueError, 'containment failed'):
                        write_internal_structure_containment_csv(*args)
                else:
                    self.assertEqual(write_internal_structure_containment_csv(*args), path)
                with path.open(encoding='utf-8', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 7)
                self.assertEqual(rows[-1]['sample_index'], '6')
                self.assertEqual(rows[1]['status'], 'FAIL' if length == 1. else 'PASS')


if __name__ == '__main__':
    unittest.main()
