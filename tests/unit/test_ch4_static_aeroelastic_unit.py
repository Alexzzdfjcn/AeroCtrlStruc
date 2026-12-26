"""Offline unit tests for Chapter 4 structural sizing, mass mount, Piston Theory, modal static solver, and remote manifest."""

from __future__ import annotations

import copy
import csv
import json
import os
import struct
import subprocess
import sys
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from Nastran.ch4_aero_static import (
    build_aero_model_for_case, compact_native_basis_op4, read_op4_numpy,
    compute_piston_theory_static_q, solve_static_aeroelastic_point,
    elastic_tip_twist_deg, prepare_sol144_verification_deck, prepare_static_gaf_deck,
    LIFTING_SURFACES, _control_hinge,
)
from Nastran.ch4_config import (
    BASE_KNEE_BDF, BASE_KNEE_MSH, GROUP_BASE_MASS_KG, SIZING_BOUNDS,
    SCULPTOR_SOURCE_DIR, MORPH_DOE_61_CBAERO_CSV, MORPH_KEYS,
    get_ssh_password, load_ch3_x_ns_ref, load_ch3_strategies_with_trim, REMOTE_SERVER,
    BARE_MASS_BASE_KG,
    FLIGHT_CONDITIONS,
    MASS_NS_KG,
    MORPH_DOE_61_ROOT,
    SIZING_GROUPS,
)
from Nastran.ch4_remote import build_batch_manifest, validate_thread_budget, REMOTE_POOL_SCRIPT, submit_and_fetch_remote_batch
from Nastran.ch4_structure import (
    apply_sizing_to_model, FromFrozenMap, resolve_morph_pool_paths, write_clean_structure_include,
    combine_mass_properties_from_groups,
    compute_5group_mass_properties,
    find_wing_monitor_points,
    mount_nonstructural_mass,
    prepare_sized_mounted_structure,
)
from Nastran.pynastran_adapter import read_bdf_no_xref


class TestCh4StaticAeroelasticUnit(unittest.TestCase):

    def test_thread_budget_and_manifest(self):
        validate_thread_budget(22, 3)
        validate_thread_budget(32, 2)
        with self.assertRaises(ValueError):
            validate_thread_budget(33, 1)
        with self.assertRaises(ValueError):
            validate_thread_budget(23, 3)  # 69 > 68
        with self.assertRaises(ValueError):
            validate_thread_budget(24, 3)  # 72 > 68
        manifest = build_batch_manifest("demo", [{"id": "j1", "rel_dir": "a/b", "bdf": "main.bdf"}])
        self.assertEqual(manifest["jobs"][0]["id"], "j1")
        with self.assertRaises(ValueError):
            build_batch_manifest("dup", [{"id": "j1", "rel_dir": "a", "bdf": "m.bdf"}, {"id": "j1", "rel_dir": "b", "bdf": "m.bdf"}])

    def test_piston_theory_zero_alpha_exact_limit_and_stiffening(self):
        # Simple flat rectangular lifting panel in z=0 plane: x in [0, 2], y in [-1, 1], normal = +z
        centers = np.array([[0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [1.5, -0.5, 0.0], [1.5, 0.5, 0.0]])
        normals = np.tile(np.array([[0.0, 0.0, 1.0]]), (4, 1))
        areas = np.ones(4)  # total S = 4 m^2
        skin_xyz = np.array(
            [[x, y, 0.0] for x in np.linspace(0.0, 2.0, 9) for y in np.linspace(-1.0, 1.0, 5)],
            dtype=float,
        )
        # Single elastic mode: pure upward wing bending z = y^2
        phi_skin = np.zeros((len(skin_xyz), 3, 1), dtype=float)
        phi_skin[:, 2, 0] = skin_xyz[:, 1] ** 2
        d1_ctrl = np.zeros((4, 3), dtype=float)
        d1_ctrl[2:, :] = 1.0  # aft boxes act as elevator

        # At alpha_0 = 0, exact Van Dyke limit is dCp_net/dalpha = 4 / M
        res0 = compute_piston_theory_static_q(
            centers, normals, areas, ["l_wing"] * 4, phi_skin, skin_xyz,
            np.array([1.0, 0.0, 0.0]), d1_ctrl, mach=8.0, alpha_ref_rad=0.0,
        )
        self.assertEqual(res0["Q_phys"].shape, (7,10))
        self.assertNotEqual(res0["Q_phys"][2,-1], 0.)
        self.assertAlmostEqual(res0["dcp_net_da"], 4.0 / 8.0, places=12)
        # Check rigid FRD lift derivative: +1 rad theta (col 4) gives upward lift => Fz_FRD = -CL*q*S => Q[2, 4] = -4*(4/8) = -2.0
        self.assertAlmostEqual(res0["Q_phys"][2, 4], -2.0, places=10)

        # At alpha_0 = 20 deg, hypersonic windward compression must strictly increase pressure slope vs alpha=0
        res20 = compute_piston_theory_static_q(
            centers, normals, areas, ["l_wing"] * 4, phi_skin, skin_xyz,
            np.array([1.0, 0.0, 0.0]), d1_ctrl, mach=8.0, alpha_ref_rad=math.radians(20.0),
        )
        self.assertGreater(res20["dcp_net_da"], res0["dcp_net_da"])

    def test_modal_static_solver_rigid_degradation(self):
        # Synthetic 6 rigid + 2 elastic + 3 control Q_phys
        q_phys = np.zeros((8, 11), dtype=float)
        q_phys[2, 4] = -200.0   # rigid CZ_alpha * S
        q_phys[4, 4] = -50.0    # rigid Cm_alpha * S * c
        q_phys[4, 8] = -80.0    # rigid Cm_de * S * c
        q_phys[3, 9] = 60.0     # rigid Cl_da * S * b
        q_phys[5, 10] = 50.
        q_phys[7, 9] = 5.
        q_phys[3, 7] = -3.
        q_phys[7, 10] = 6.
        q_phys[5, 7] = -2.
        # Elastic mode coupling
        q_phys[6, 4] = 15.0
        q_phys[6, 8] = 10.0
        q_phys[4, 6] = 12.0     # positive aeroelastic wash-out reducing elevator effectiveness
        q_phys[2, 6] = -5.0
        q_phys[6, 6] = 2.0
        k_ee = np.diag([1.0e5, 2.0e5])

        # Rigid degradation: e_ratio -> 1e9 => dC_el -> 0, eta -> 1
        rig = solve_static_aeroelastic_point(
            q_phys, k_ee, q_pa=20000.0, e_ratio=1e9, sref=80.0, cref=8.0, bref=15.0,
            alpha_trim_rad=0.1, de_trim_rad=-0.1,
        )
        for key in ("eta_de", "eta_da", "eta_dr"):
            self.assertAlmostEqual(rig[key], 1.0, places=7)
        self.assertAlmostEqual(rig["delta_SM_el"], 0.0, places=7)

        # Finite stiffness: positive wash-out reduces effectiveness (< 1)
        flex = solve_static_aeroelastic_point(
            q_phys, k_ee, q_pa=20000.0, e_ratio=1.0, sref=80.0, cref=8.0, bref=15.0,
            alpha_trim_rad=0.1, de_trim_rad=-0.1,
        )
        for key in ("eta_de", "eta_da", "eta_dr"):
            self.assertLess(flex[key], 1.0)
        self.assertEqual(len(flex["dC_el_dr"]),6)
        self.assertGreater(flex["q_div_ratio"], 1.0)

    @staticmethod
    def _synthetic_basis(n=8):
        total=n+3
        p=np.zeros((21,total)); p[:18,:n]=np.random.default_rng(2).normal(size=(18,n))
        p[18:,n:]=np.eye(3)
        return {"MHH": np.eye(total),"KHH": np.diag(np.arange(total,dtype=float)),
                "PHDH": p,"EPHI":p[18:]}

    @staticmethod
    def _write_binary(path, matrices, endian="<", sparse=False):
        def rec(stream,b):
            marker=struct.pack(endian+"i",len(b));stream.write(marker+b+marker)
        with path.open("wb") as f:
            for name,a in matrices.items():
                nr,nc=a.shape
                rec(f,struct.pack(endian+"4i8s",nc,-nr if sparse else nr,2,2,name.encode().ljust(8)))
                for j in range(nc):
                    vals=np.asarray(a[:,j],dtype=endian+"f8").tobytes()
                    data=struct.pack(endian+"2i",nr*2+1,1)+vals if sparse else vals
                    rec(f,struct.pack(endian+"3i",j+1,0 if sparse else 1,len(data)//4)+data)
                rec(f,struct.pack(endian+"3id",nc+1,1,1,1.))

    def test_numpy_op4_compact_roundtrip(self):
        from pyNastran.op4.op4 import write_op4,read_op4
        from scipy.sparse import coo_matrix
        basis=self._synthetic_basis()
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for sparse in (False,True):
                file=root/f"ascii_{sparse}.op4"
                write_op4(str(file),{k:(2,coo_matrix(a) if sparse else a) for k,a in basis.items()},is_binary=False)
                actual=read_op4_numpy(file)
                trusted=read_op4(str(file),precision="double")
                for k,a in basis.items():
                    ref=trusted[k].data
                    if hasattr(ref,"toarray"): ref=ref.toarray()
                    np.testing.assert_allclose(actual[k],ref,atol=1e-13)
                    np.testing.assert_allclose(actual[k],a,atol=1e-13)
                out=root/"native_basis_compact.npz"
                compact_native_basis_op4(file,out,num_modes=8)
                self.assertTrue(file.is_file())
                with np.load(out) as c:
                    np.testing.assert_allclose(c["phdh_sample"],basis["PHDH"][:18,:8])
                    np.testing.assert_array_equal(c["erows"],[18,19,20])
                    self.assertEqual(c["EPHI"].shape,(3,11))
            for endian in ("<",">"):
                file=root/"binary.op4"
                self._write_binary(file,basis,endian)
                trusted=read_op4(str(file),precision="double")
                for k,a in read_op4_numpy(file).items(): np.testing.assert_allclose(a,trusted[k].data)
                self._write_binary(file,basis,endian,True)
                for k,a in read_op4_numpy(file).items(): np.testing.assert_allclose(a,basis[k])
            bad=dict(basis,EPHI=np.zeros((3,11)))
            self._write_binary(file,bad)
            with self.assertRaises(ValueError): compact_native_basis_op4(file,root/"bad.npz",num_modes=8)
            self.assertTrue(file.is_file())
            file.write_bytes(file.read_bytes()[:-7])
            with self.assertRaises(ValueError): read_op4_numpy(file)

    def test_remote_compact_reuse_cleanup_and_failure(self):
        ns={"__name__":"offline_remote_pool"}
        from pyNastran.op4.op4 import write_op4
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);script=root/"remote_pool.py";script.write_text(REMOTE_POOL_SCRIPT)
            ns["__file__"]=str(script);exec(REMOTE_POOL_SCRIPT,ns)
            (root/"main_sol145.f06").write_text("END OF JOB")
            (root/"main_sol145.log").write_text("Analysis complete 0")
            job={"id":"test","rel_dir":".","bdf":"main_sol145.bdf","required_outputs":["native_basis.op4"],"num_modes":8}
            file=root/"native_basis.op4"
            write_op4(str(file),{k:(2,a) for k,a in self._synthetic_basis().items()},is_binary=False)
            real_run=subprocess.run
            def compact_only(command, **kwargs):
                self.assertEqual(command[:3],[sys.executable,str(script),"--compact-op4"])
                return real_run(command,**kwargs)
            with patch("subprocess.run",side_effect=compact_only):
                result=ns["run_one"](job,root,"forbidden",root/"scratch",1,"10gb",10)
                self.assertEqual(result["status"],"REUSED_PASS")
                self.assertFalse(file.exists());self.assertTrue((root/"native_basis_compact.npz").exists())
                self.assertEqual(ns["run_one"](job,root,"forbidden",root/"scratch",1,"10gb",10)["status"],"REUSED_PASS")
                file.write_text("broken")
                self.assertEqual(ns["run_one"](job,root,"forbidden",root/"scratch",1,"10gb",10)["status"],"FAIL")
                self.assertTrue(file.exists())

    def test_download_patterns_without_network(self):
        requests=[]
        def helper(payload,password,**kwargs):
            requests.append(payload);return {"rc":0}
        with tempfile.TemporaryDirectory() as td, patch("Nastran.ch4_remote._run_paramiko_helper",side_effect=helper):
            submit_and_fetch_remote_batch(td,"offline",[],password="test",download_op2=False)
            patterns=requests[-1]["patterns"]
            self.assertIn("native_basis_compact.npz",patterns);self.assertNotIn("*.op4",patterns)
            requests.clear()
            submit_and_fetch_remote_batch(td,"offline",[],password="test",download_patterns=["*.f06"])
            self.assertEqual(requests[-1]["patterns"],["*.f06"])

    def test_credentials_and_manifest_paths(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(RuntimeError): get_ssh_password()
        with patch.dict(os.environ,{"MA37B_SSH_PASSWORD":"preferred","CH4_SSH_PASSWORD":"fallback"}):
            self.assertEqual(get_ssh_password(),"preferred")
        for key,value in (("rel_dir","../escape"),("bdf","/absolute.bdf"),("id","../escape")):
            job={"id":"x","rel_dir":"case","bdf":"main.bdf"};job[key]=value
            with self.assertRaises(ValueError):build_batch_manifest("test",[job])
        for workers,smp in ((True,1),(0,1),(1,0),(24,4),(33,1)):
            with self.assertRaises(ValueError):validate_thread_budget(workers,smp)

    def test_sol144_five_derivative_parser(self):
        from Nastran.ch4_step3_baseline_verify import parse_nastran_sol144_derivatives
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"test.f06"
            path.write_text("RIGID STABILITY DERIVATIVES\n"+"\n".join(k+" "+" ".join(f"{i:.6E}" for i in range(6)) for k in ("ANGLEA","SIDES","ELEV","AIL","RUDDER")))
            self.assertEqual(set(parse_nastran_sol144_derivatives(path)["RIGID"]),{"ANGLEA","SIDES","ELEV","AIL","RUDDER"})

    def test_compact_default_36_modes_has_bounded_transfer_payload(self):
        n=36; p=np.zeros((3003,39));p[:3000,:36]=np.random.default_rng(7).normal(size=(3000,36));p[3000:,36:]=np.eye(3)
        basis={"MHH":np.eye(39),"KHH":np.eye(39),"PHDH":p,"EPHI":p[3000:]}
        with tempfile.TemporaryDirectory() as td, patch("Nastran.ch4_aero_static.read_op4_numpy",return_value=basis):
            output=Path(td)/"native_basis_compact.npz"
            compact_native_basis_op4("unused.op4",output)
            with np.load(output) as d:
                self.assertEqual(d["phdh_sample"].shape,(2048,36))
                self.assertEqual(int(d["sample_idx"][-1]),2999)
            self.assertLess(output.stat().st_size,600000)

    def test_rigid_rudder_moment_reference_transfer(self):
        from Nastran.ch4_aero_static import rigid_control_derivatives_at_cg
        row={"cg_x_m":10.,"cg_y_m":0.,"cg_z_m":1.,"bref":2.,"cref":1.}
        for suffix in ("delta_e","delta_a","dr"):
            row.update({f"C{axis}_{suffix}":0. for axis in ("X","Y","Z","l","m","n")})
        row["CY_dr"]=-.1;row["Cn_dr"]=.2;row["Cm_delta_e"]=-.3;row["Cl_delta_a"]=.4
        unchanged=rigid_control_derivatives_at_cg(row,[10.,0.,1.])
        self.assertEqual(unchanged["rigid_cn_dr"],.2)
        shifted=rigid_control_derivatives_at_cg(row,[9.,0.,1.])
        self.assertAlmostEqual(shifted["rigid_cn_dr"],.25)
        self.assertEqual(shifted["rigid_cm_de"],-.3);self.assertEqual(shifted["rigid_cl_da"],.4)

    def test_vectorized_ascii_fields_and_fail_closed_runs(self):
        def content(body, sparse=False, big=False):
            header=f"{1:8d}{-2 if big else 2:8d}{2:8d}{2:8d}TEST    1P,2E15.8\n"
            marker="       1       0       5\n" if sparse else "       1       1       2\n"
            if sparse:marker += "       5       1\n" if big else str(5*65536+1)+"\n"
            return header+marker+body+"       2       1       1\n 1.00000000E+00\n"
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"test.op4"
            for sparse,big in ((False,False),(True,False),(True,True)):
                for exponent in ("E","D","d"):
                    body=" 1.23456789E+00-2.34567890E-01\n".replace("E",exponent)
                    path.write_text(content(body,sparse,big))
                    actual=read_op4_numpy(path)["TEST"][:,0]
                    np.testing.assert_array_equal(actual,[1.23456789,-.234567890])
            path.write_text(content(" 1.23456789E+00\n-2.34567890E-01\n"))
            np.testing.assert_array_equal(read_op4_numpy(path)["TEST"][:,0],[1.23456789,-.234567890])
            from pyNastran.op4.op4 import write_op4,read_op4
            value=np.array([[1.5-2.25j,3.+4.j],[-5.+.25j,6.-7.j]])
            write_op4(str(path),{"COMPLEX":(2,value)},is_binary=False)
            np.testing.assert_array_equal(read_op4_numpy(path)["COMPLEX"],read_op4(str(path),precision="double")["COMPLEX"].data)
            invalid=[" 1.23456789E+00\n", "1.23456789E+00X-2.34567890E-01\n",
                     " 1.23456789E+00-2.34567890E-0X\n", " 1.23456789E+00 1.0000000E+999\n",
                     "       1.0 2.0 -2.34567890E-01\n"]
            for body in invalid:
                with self.subTest(body=body):
                    path.write_text(content(body))
                    with self.assertRaisesRegex(ValueError,"Invalid OP4 .*: ASCII numeric field"):
                        read_op4_numpy(path)
            path.write_text(content(" 1.23456789E+00\n",sparse=True))
            with self.assertRaisesRegex(ValueError,"ASCII numeric field"):read_op4_numpy(path)
            path.write_text(content(" 1.23456789E+00-2.34567890E-01\n").rsplit("\n",2)[0]+"\n")
            with self.assertRaisesRegex(ValueError,"ASCII trailer"):read_op4_numpy(path)

    def test_standalone_remote_compact_cli(self):
        from pyNastran.op4.op4 import write_op4
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);script=root/"remote_pool.py";script.write_text(REMOTE_POOL_SCRIPT)
            source=root/"native_basis.op4";output=root/"native_basis_compact.npz"
            write_op4(str(source),{k:(2,v) for k,v in self._synthetic_basis().items()},is_binary=False)
            result=subprocess.run([sys.executable,"-B",str(script),"--compact-op4",str(source),str(output),"8","3"],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            self.assertTrue(source.exists());self.assertFalse((root/"batch_status.json").exists())
            ns={"__name__":"test","__file__":str(script)};exec(REMOTE_POOL_SCRIPT,ns)
            self.assertTrue(ns["compact_valid"](output,8,3))
            with np.load(output) as d:np.testing.assert_array_equal(d["EPHI"][:,8:],np.eye(3))

    def test_step3_summary_exports_unrestrained_effectiveness_and_readonly_mode(self):
        import Nastran.ch4_step3_baseline_verify as module
        tip={"max_abs_w_tip_m":.01,"max_abs_twist_deg":.1}
        per={fc.name:{"eta_de_caero":.9,"eta_da_caero":.8,"eta_dr_caero":.7,"eta_dr_roll":.7,"alpha5_tip":tip} for fc in FLIGHT_CONDITIONS}
        evaluation={"x_ns_m":8.55,"freq_hz_E0_first10":[1.]*10,"per_mach":per}
        meta={"ref_tag":"ref","ref_xns_m":8.55,"x_ns_cases":{"ref":{"monitors":{}}}}
        rigid={"ELEV":{"Cm":-2.},"AIL":{"Cl":4.},"RUDDER":{"Cn":5.,"Cl":-6.}}
        elastic={"ELEV":{"Cm":-1.8},"AIL":{"Cl":3.2},"RUDDER":{"Cn":3.5,"Cl":-4.2}}
        derivatives={"RIGID":rigid,"RESTRAINED ELASTIC":rigid,"UNRESTRAINED ELASTIC":elastic}
        with tempfile.TemporaryDirectory() as td, patch.object(module,"VERIFY_DIR",Path(td)), patch.object(module,"load_m00_reference_geom_and_rigid",return_value=({},{})), patch.object(module,"_evaluate_one_xns",return_value=evaluation), patch.object(module,"parse_nastran_sol144_derivatives",return_value=derivatives), patch.object(module,"extract_sol144_tip_and_stress",return_value=tip):
            result=module.postprocess_all(meta,write_outputs=False)
            self.assertEqual(list(Path(td).iterdir()),[])
            module.postprocess_all(meta)
            short=json.loads((Path(td)/"step3_sol144_321_comparison.json").read_text())
            for name,row in short.items():
                self.assertEqual(row["native_sol144_eta_de"],.9);self.assertEqual(row["native_sol144_eta_da"],.8)
                self.assertEqual(row["native_sol144_eta_dr"],.7);self.assertAlmostEqual(row["native_sol144_eta_dr_roll"],.7)
                self.assertEqual(row["eta_dr_abs_diff"],0.);self.assertEqual(row["modal_eta_dr_caero"],.7)

    def test_step8_modes_reject_conflicts_without_executing(self):
        import Nastran.ch4_step8_backsub_and_report as module
        for flags in (("--run", "--plots-only"), ("--run", "--postprocess-only"), ("--stage1-only", "--plots-only"), ("--stage1-only", "--run")):
            with self.subTest(flags=flags), patch("sys.argv", ["step8"] + list(flags)), patch.object(module, "prepare_and_run_stage0_backsub") as remote:
                with self.assertRaises(SystemExit) as error:
                    module.main()
                self.assertEqual(error.exception.code, 2)
                remote.assert_not_called()


if __name__ == "__main__":
    unittest.main()
