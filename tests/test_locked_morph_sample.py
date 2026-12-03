import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from Nastran.locked_morph_sample import load_settings,surface_check
from Nastran.sculptor_material_map import CORNERS,SculptorMaterialMap


class LockedMorphSampleTests(unittest.TestCase):
    def settings(self,path,output):
        p=path/'config.json';d={key:'source/'+key for key in ('reference_case','reference_mass_file','reference_configuration','reference_mesh','target_mesh','sculptor_volume','target_definition')}
        d.update(case_name='test',output_dir=output);p.write_text(json.dumps(d));return p

    def test_independent_output_resolves_all_source_paths_without_rebuilding(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);p=self.settings(root,'output')
            with patch('Nastran.locked_morph_sample.ProjectConfig.from_json',return_value='config') as loader:
                options,config=load_settings(p)
            self.assertEqual(options['output_dir'],root/'output');self.assertEqual(config,'config')
            self.assertEqual(options['config_path'],p.resolve())
            self.assertEqual(options['reference_case'],root/'source/reference_case')
            loader.assert_called_once_with(root/'source/reference_configuration')

    def test_output_cannot_overwrite_or_contain_frozen_reference(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for output in ('source/reference_case','source/reference_case/child','source'):
                with self.subTest(output=output):
                    p=self.settings(root,output)
                    with self.assertRaisesRegex(ValueError,'protected reference'):load_settings(p)

    def surfaces(self,*,error=0.,region=1):
        points=CORNERS.astype(float);a=SimpleNamespace(xyz=points,connectivity=np.array([[0,1,2]]),region_ids=np.array([1]))
        target=points.copy();target[:,0]+=target[:,1]*.2;target[0,2]+=error
        b=SimpleNamespace(xyz=target,connectivity=a.connectivity.copy(),region_ids=np.array([region]))
        field=SculptorMaterialMap([('cell',points,points+np.column_stack([points[:,1]*.2,np.zeros((8,2))]))])
        return a,b,field

    def check(self,a,b,field):
        options={k:k for k in ('reference_mesh','target_mesh','sculptor_volume','target_definition')}
        with patch('Nastran.locked_morph_sample.read_native_msh',side_effect=[a,b]),patch('Nastran.locked_morph_sample.SculptorMaterialMap.from_files',return_value=field):
            return surface_check(options)

    def test_matching_actual_surface_is_accepted(self):
        _,result=self.check(*self.surfaces());self.assertEqual(result['status'],'PASS')
        self.assertLess(result['maximum_error_m'],1e-12)

    def test_same_mesh_identity_with_wrong_coordinates_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'actual target surface'):self.check(*self.surfaces(error=2e-6))

    def test_changed_physical_region_is_rejected_before_mapping(self):
        with self.assertRaisesRegex(ValueError,'region identity'):self.check(*self.surfaces(region=2))


if __name__=='__main__':unittest.main()
