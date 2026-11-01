import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from pyNastran.bdf.bdf import BDF,read_bdf

from Nastran.current_structure_ase import SCALE,frequency_grid,write_native_case,prepare_native
from Nastran.current_structure_flight import flight_state
from Nastran.current_structure_ase_analysis import native_roots,state_indices
from Nastran.wide_mach_native import control_gaf


class NativeInputsTests(unittest.TestCase):
    def test_massless_control_coordinate_cannot_change_structural_stiffness(self):
        mass=np.diag([*np.ones(50),0.]);stiff=np.diag([*np.full(50,2.),0.])
        data=dict(MHH=mass,KHH=stiff,PHDH=np.eye(51),EPHI=np.eye(1,51,50),
            GDKI=np.ones((3,50)),GPIK=np.ones((50,3)),D1JE=np.ones((3,1)),D2JE=np.ones((3,1)))
        q=np.zeros((51,51));q[:50,:50]=np.eye(50);q[:50,-1]=1.
        def matrices(path):return data if Path(path).name=='native_basis.op4' else dict(QHH=q)
        with patch('Nastran.wide_mach_native.read_matrices',side_effect=matrices),\
             patch('Nastran.wide_mach_native.matrix_index',return_value=[dict(native_file='gaf')]):
            args=(Path('fixture'),4.,[.1],np.eye(50),np.eye(50)[None],
                  dict(d1=np.ones((3,1)),d2=np.ones((3,1)),box_ids=[1,2,3]))
            column,_,_,info=control_gaf(*args,reference_stiffness=2*np.eye(50))
            self.assertEqual(column.shape,(1,50));self.assertEqual(info['stiffness_relative_error'],0.)
            with self.assertRaisesRegex(ValueError,'modal stiffness'):
                control_gaf(*args,reference_stiffness=np.eye(50))

    def test_native_roots_use_current_density_and_convert_dimensional_units_only(self):
        f=flight_state();point=dict(mach=4.,density_kg_m3=f['density_kg_m3'],
            velocity_m_s=f['velocity_m_s']*SCALE,dynamic_pressure_pa=f['dynamic_pressure_pa']*SCALE**2)
        rows=[dict(branch=i+1,eigenvalue_real=float(i),eigenvalue_imag=100.*(i+1),
            frequency_hz=100.*(i+1)/(2*np.pi),root_type='oscillatory',velocity_m_s=point['velocity_m_s'],
            dynamic_pressure_pa=point['dynamic_pressure_pa'],reduced_frequency=.01) for i in range(50)]
        vectors=[dict(subcase=1,eigenvalue=complex(i,100*(i+1)),coordinates=np.eye(50,dtype=complex)[:,i],
                      eigenvalue_tokens=['0.000000E+00','1.000000E+02']) for i in range(50)]
        bx=[dict(point=i+1,real=float(i),imag=100.*(i+1)) for i in range(50)]
        with patch('Nastran.current_structure_ase_analysis.read_f06_roots',return_value=rows) as reader,\
             patch('Nastran.current_structure_ase_analysis.read_pk_modal_vectors_f06',return_value=vectors),\
             patch('Nastran.current_structure_ase_analysis.native.remaining_real_roots',return_value=[]),\
             patch('Nastran.current_structure_ase_analysis.export.read_matrices',return_value=dict(KXHH=np.eye(50,dtype=complex))),\
             patch('Nastran.current_structure_ase_analysis.repair.read_bxhh',return_value=bx):
            roots=native_roots(Path('fixture'),point,np.eye(50))
        self.assertEqual(reader.call_args.args[1],f['density_kg_m3'])
        self.assertEqual(len(roots),50);self.assertAlmostEqual(roots[-1]['eigenvalue_real'],.49)
        self.assertAlmostEqual(roots[-1]['velocity_m_s'],f['velocity_m_s'])
        self.assertAlmostEqual(roots[-1]['dynamic_pressure_pa'],f['dynamic_pressure_pa'])
        self.assertEqual(roots[-1]['reduced_frequency'],.01)
        self.assertEqual(roots[0]['P_RB'],1.);self.assertEqual(roots[-1]['P_EL'],1.)

    def test_state_indices_close_for_each_requested_lag_count(self):
        for count in (6,8,10,12):
            rows=state_indices(count)
            self.assertEqual([r['index'] for r in rows],list(range(1,103+50*count)))
            self.assertEqual(rows[-2]['state'],'elevator_angle_increment')

    def test_actual_density_aero_card_is_unique_precise_and_source_is_unchanged(self):
        aero=BDF(debug=False);aero.add_aeros(8.338239,15.,81.60034)
        aero.add_cord2r(10,[28.,0.,0.],[28.,0.,1.],[29.,0.,0.])
        aero.add_aelist(20,[1,2])
        controls=BDF(debug=False);controls.add_aesurf(30,'ELEV',10,20)
        inputs=dict(aero=aero,controls=controls,model=BDF(debug=False),modes=[dict(frequency_hz=100.)])
        wash=dict(d1=np.ones((2,1)),d2=np.ones((2,1)),box_ids=[1,2])
        with tempfile.TemporaryDirectory() as folder,patch('Nastran.current_structure_ase.scaled_material',return_value=b'$ fixture\n'),\
             patch('Nastran.current_structure_ase.export.downwash',return_value=wash):
            d=Path(folder);prepared=prepare_native(d,inputs)
            model=read_bdf(d/'ase_native/aero_flutter.bdf',punch=True,xref=False,debug=False)
            self.assertAlmostEqual(model.aero.rho_ref,flight_state()['density_kg_m3'],places=13)
            self.assertAlmostEqual(model.aero.velocity/SCALE,flight_state()['velocity_m_s'],places=9)
            self.assertIsNone(aero.aero)
            self.assertEqual(prepared['downwash']['box_ids'],[1,2])

    def test_grid_has_low_frequency_anchors_and_frequency_margin(self):
        k=np.sort(frequency_grid(100.,8.338239,1180.277974))
        self.assertEqual(len(k),91);self.assertEqual(len(set(k)),91)
        np.testing.assert_allclose(k[:3],[1e-7,3e-7,1e-6])
        self.assertGreaterEqual(k[-1],1.2*np.pi*100.*8.338239/1180.277974)

    def test_native_single_point_units_coupled_mass_and_pk_vector_export(self):
        f=flight_state();point=dict(mach=4.,density_kg_m3=f['density_kg_m3'],
            velocity_m_s=f['velocity_m_s']*SCALE,dynamic_pressure_pa=f['dynamic_pressure_pa']*SCALE**2)
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder);ks=write_native_case(d,point,np.array([1e-7,3e-7,1e-6,.1,1.,2.]))
            p=read_bdf(d/'flutter_parameters.bdf',punch=True,xref=False,debug=False)
            self.assertEqual(p.methods[1].nd,50);self.assertEqual(p.methods[1].shfscl,800.)
            self.assertIsNone(p.methods[1].v1);self.assertIsNone(p.methods[1].v2)
            self.assertEqual(p.flfacts[23003].factors[0],1.)
            self.assertAlmostEqual(p.flfacts[23005].factors[0]/SCALE,-f['velocity_m_s'],places=9)
            self.assertEqual(p.params['COUPMASS'].values,[1])
            self.assertIn('TCUB',(d/'flutter_parameters.bdf').read_text())
            deck=(d/'main_sol145.bdf').read_text()
            self.assertIn("INCLUDE '../structure.bdf'",deck);self.assertNotIn("../../structure",deck)
            self.assertIn('OUTPUT4 KXHH',deck)
            before={p:p.stat().st_mtime_ns for p in d.iterdir()}
            write_native_case(d,point,ks)
            # Short-field k values are reused exactly; unchanged inputs preserve native freshness.
            self.assertEqual(before,{p:p.stat().st_mtime_ns for p in d.iterdir()})


if __name__=='__main__':unittest.main()
