import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF,read_bdf

from config import ProjectConfig
from Nastran.current_structure_flight import flight_state,settings,body_reference_view,relocate_reference,run_flight
from Nastran.pynastran_adapter import format_bdf_card
from Nastran.trim_mean_reference import area_reference,write_mean_constraints


class FlightTests(unittest.TestCase):
    def test_failed_recheck_invalidates_public_model_without_deleting_candidate(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);source=base/'source/local_bending_refined';source.mkdir(parents=True)
            for name in ('main_sol103.bdf','main_sol103.f06','main_sol103.op2','structure.bdf'):
                (source/name).write_bytes(b'protected fixture')
            output=base/'output';analysis=output/'results_analysis';analysis.mkdir(parents=True)
            for name in ('ase_state_space.npz','ase_state_space.mat','ase_state_space_candidate.npz'):
                (analysis/name).write_bytes(b'old result fixture')
            c=SimpleNamespace(base_dir=base,current_structure_15km_ase=dict(source_result_dir='source',analysis_stage='all',native_root_time_unit_seconds=10.))
            with patch('Nastran.current_structure_flight.settings',return_value=(output,flight_state())),\
                 patch('Nastran.current_structure_flight.prepare',side_effect=ValueError('changed source fixture')),\
                 patch('Nastran.current_structure_flight.run_nastran') as solver:
                result=run_flight(c,run_requested=True)
            solver.assert_not_called();self.assertEqual(result['status'],'FAIL')
            self.assertFalse((analysis/'ase_state_space.npz').exists());self.assertFalse((analysis/'ase_state_space.mat').exists())
            self.assertTrue((analysis/'ase_state_space_candidate.npz').is_file())

    def test_prepare_only_never_submits_solver_and_preserves_source(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);source=base/'source/local_bending_refined';source.mkdir(parents=True)
            for name in ('main_sol103.bdf','main_sol103.f06','main_sol103.op2','structure.bdf'):
                (source/name).write_bytes(b'protected fixture')
            c=SimpleNamespace(base_dir=base,current_structure_15km_ase=dict(source_result_dir='source',analysis_stage='all',native_root_time_unit_seconds=10.))
            with patch('Nastran.current_structure_flight.settings',return_value=(base/'output',flight_state())),\
                 patch('Nastran.current_structure_flight.prepare',return_value={}),\
                 patch('Nastran.current_structure_ase.prepare_native') as native,\
                 patch('Nastran.current_structure_pk_replay.prepare'),\
                 patch('Nastran.current_structure_pk_replay.prepare_independent'),\
                 patch('Nastran.current_structure_flight.run_nastran') as solver:
                result=run_flight(c)
            native.assert_called_once();solver.assert_not_called()
            self.assertEqual(result['status'],'PREPARED_NOT_RUN');self.assertEqual(result['solver_calls'],0)
            self.assertEqual(result['source_preservation_status'],'PASS')

    def test_geometric_15km_atmosphere_and_mach_pressure_close(self):
        flight=flight_state()
        self.assertAlmostEqual(flight['altitude_m'],15000.)
        self.assertAlmostEqual(flight['geopotential_altitude_m'],14964.6879687672)
        self.assertAlmostEqual(flight['temperature_k'],216.65)
        self.assertAlmostEqual(flight['density_kg_m3'],.19475489234355559)
        self.assertAlmostEqual(flight['dynamic_pressure_pa'],135652.24500203948)
        self.assertAlmostEqual(flight['dynamic_pressure_pa'],.5*flight['density_kg_m3']*flight['velocity_m_s']**2)

    def test_old_altitude_density_is_rejected(self):
        c=ProjectConfig.from_json(Path(__file__).resolve().parents[1]/'project_config_current_structure_15km_ase.json')
        self.assertEqual(settings(c)[0].name,'MA37_current_structure_Ma4_15km_1g_ase')
        c.rho_inf=.01801
        with self.assertRaises(ValueError):settings(c)

    def test_role_reference_covers_split_skin_properties_without_changing_model(self):
        m=BDF(debug=False)
        for n,p in enumerate(((0.,0.,0.),(1.,0.,0.),(0.,1.,0.),(1.,1.,0.)),1):m.add_grid(n,p)
        m.add_ctria3(1,2,[1,2,3]);m.add_ctria3(2,900,[2,4,3])
        roles={eid:('skin_shell',('fuselage',)) for eid in m.elements}
        view=body_reference_view(m,roles)
        ids,_,_,_,area=area_reference(view,[.5,.5,0.])
        self.assertEqual(ids,[1,2,3,4]);self.assertAlmostEqual(area,1.)
        self.assertEqual(m.elements[2].pid,900)
        with tempfile.TemporaryDirectory() as folder:
            info=write_mean_constraints(view,[.5,.5,0.],SimpleNamespace(spc_id=1),Path(folder)/'constraints.bdf',[(1,3),(2,3)])
            self.assertEqual(info['status'],'PASS');self.assertLess(info['released_motion_error'],1e-10)

    def test_reference_translation_preserves_orientation_and_caero_geometry(self):
        m=BDF(debug=False);m.add_aeros(8.,15.,81.,acsid=0,rcsid=10)
        m.add_cord2r(10,[1.,0.,1.],[1.,0.,0.],[0.,0.,1.])
        m.caeros={1:SimpleNamespace(cp=0)}
        original=m.coords[10];axes=(original.e2-original.e1,original.e3-original.e1)
        relocate_reference(m,[2.,1.,3.]);c=m.coords[10]
        np.testing.assert_allclose(c.e1,[2.,1.,3.]);np.testing.assert_allclose(c.e2-c.e1,axes[0]);np.testing.assert_allclose(c.e3-c.e1,axes[1])

    def test_trim_large_field_preserves_actual_dynamic_pressure_and_one_g(self):
        q=flight_state()['dynamic_pressure_pa']
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'trim.bdf'
            p.write_text(''.join(format_bdf_card(['TRIM',1,4.,q,'PITCH',0.,'URDD3',-1.,1.,'URDD5',0.],size=16)),encoding='ascii')
            trim=read_bdf(p,punch=True,xref=False,debug=False).trims[1]
            self.assertLess(abs(trim.q/q-1.),1e-12)
            self.assertEqual(dict(zip(trim.labels,trim.uxs)),{'PITCH':0.,'URDD3':-1.,'URDD5':0.})


if __name__=='__main__':unittest.main()
