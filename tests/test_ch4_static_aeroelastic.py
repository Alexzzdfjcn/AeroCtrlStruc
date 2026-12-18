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


class TestCh4StaticAeroelasticOffline(unittest.TestCase):
    def test_thread_budget_and_manifest(self):
        validate_thread_budget(24, 3)
        validate_thread_budget(32, 2)
        with self.assertRaises(ValueError):
            validate_thread_budget(33, 1)
        with self.assertRaises(ValueError):
            validate_thread_budget(25, 3)  # 75 > 72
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

    def test_baseline_and_nsm_morph_sizing_and_mount(self):
        self.assertTrue(BASE_KNEE_BDF.is_file())
        # Test 1: Scheme A [7, 7, 7, 5] mm baseline identity and spanwise redistribution on M00_ref
        with tempfile.TemporaryDirectory() as tmp:
            out_base = Path(tmp) / "struct_m00_7775.bdf"
            info_base = prepare_sized_mounted_structure(BASE_KNEE_BDF, [1.0, 1.0, 1.0, 1.0], 8.55, out_base)
            self.assertFalse(info_base["uses_nsm_19103"])
            self.assertAlmostEqual(info_base["mass_properties"]["bare_mass_kg"], BARE_MASS_BASE_KG, places=3)
            self.assertAlmostEqual(info_base["mass_properties"]["delta_bare_mass_kg"], 0.0, places=3)
            self.assertAlmostEqual(info_base["sizing"]["applied_thickness_m"][6], 0.007, places=9)
            self.assertAlmostEqual(info_base["sizing"]["applied_thickness_m"][4], 0.007, places=9)
            self.assertAlmostEqual(info_base["sizing"]["applied_thickness_m"][5], 0.007, places=9)
            self.assertAlmostEqual(info_base["sizing"]["applied_thickness_m"][13000009], 0.005, places=9)

            # Spanwise redistribution: reinforce wi/wr while thinning wo/tail -> net lightweighting (-223.47 kg)
            x_s = {"wi": 1.1, "wo": 0.6, "tail": 0.8, "wr": 1.15}
            out_bdf = Path(tmp) / "struct_m00.bdf"
            info = prepare_sized_mounted_structure(BASE_KNEE_BDF, x_s, 8.20, out_bdf)
            self.assertAlmostEqual(info["mass_properties"]["delta_bare_mass_kg"], sum(GROUP_BASE_MASS_KG[k]*(v-1) for k,v in x_s.items()), places=5)
            self.assertLess(info["mass_properties"]["bare_mass_kg"], BARE_MASS_BASE_KG)
            self.assertAlmostEqual(
                info["mass_properties"]["total_mass_kg"],
                info["mass_properties"]["bare_mass_kg"] + MASS_NS_KG,
                places=6,
            )
            self.assertGreater(info["monitors"]["left_wingtip_chord_m"], 0.2)
            self.assertGreater(info["monitors"]["right_wingtip_chord_m"], 0.2)
            self.assertLess(info["mount"]["rigid_reproduction_residual"], 1e-10)

        # Test 2: NSM19103-frozen morphed config M01 must conserve EXACT same bare mass under Scheme A x_s!
        m01_bdf = resolve_morph_pool_paths(1)[2]
        self.assertTrue(m01_bdf.is_file())
        if m01_bdf.is_file():
            with tempfile.TemporaryDirectory() as tmp:
                out_m01 = Path(tmp) / "struct_m01.bdf"
                info_m01 = prepare_sized_mounted_structure(m01_bdf, x_s, 8.20, out_m01)
                self.assertTrue(info_m01["uses_nsm_19103"])
                self.assertAlmostEqual(
                    info_m01["mass_properties"]["bare_mass_kg"],
                    info["mass_properties"]["bare_mass_kg"],
                    places=5,
                )


    def test_symmetric_bounds_and_exact_group_masses(self):
        self.assertEqual(SIZING_BOUNDS, ((.5,1.5),)*4)
        from Nastran.ch4_structure import normalize_sizing_dict
        for invalid in ([.49,1,1,1],[1,1.51,1,1]):
            with self.assertRaises(ValueError):normalize_sizing_dict(invalid)
        model = read_bdf_no_xref(BASE_KNEE_BDF)
        groups = compute_5group_mass_properties(model)
        for key, expected in GROUP_BASE_MASS_KG.items():
            self.assertAlmostEqual(groups[key]["mass_kg"], expected, places=8)
        for scale in (.5,1.5):
            sized = copy.deepcopy(model)
            apply_sizing_to_model(sized,[scale]*4)
            actual = sum(g["mass_kg"] for g in compute_5group_mass_properties(sized).values())
            expected = BARE_MASS_BASE_KG + (scale-1)*sum(GROUP_BASE_MASS_KG.values())
            self.assertAlmostEqual(actual,expected,places=6)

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

    def test_real_rt_11_surface_downwash_and_sol144_three_controls(self):
        from project_io.cbaero_fem_reader import read_native_msh
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            model=read_bdf_no_xref(BASE_KNEE_BDF)
            write_clean_structure_include(model,root/"structure.bdf")
            refs={"sref":78.97067723335894,"cref":8.173838460042136,"bref":14.4012797961}
            cg=np.array([16.459348255841824,0.,.2862966198163569])
            info=build_aero_model_for_case(BASE_KNEE_MSH,root/"structure.bdf",root/"aero",**refs,cg_m=cg,subdivision=3)
            self.assertEqual({p.component_name for p in info["caero"].patches},set(LIFTING_SURFACES))
            self.assertTrue(1500<=info["box_count"]<=3000)
            self.assertGreaterEqual(info["cleaning"]["retained_area_m2"],.99*info["cleaning"]["original_area_m2"])
            with np.load(root/"aero/aero_geometry_cache.npz") as cache:
                self.assertGreaterEqual(float(np.min(cache["areas"])),1e-4)
                for tag in ("dlm","z51"):
                    d1=cache[f"D1JE_{tag}"];self.assertEqual(d1.shape[1],3)
                    f=np.einsum("bi,bj,b->ij",cache["normals"],d1,cache["areas"])
                    moment=np.einsum("bi,bj,b->ij",np.cross(cache["centers"]-cg,cache["normals"]),d1,cache["areas"])
                    self.assertLess(moment[1,0],0.) # Cm_de
                    self.assertGreater(-moment[0,1],0.) # Cl_da FRD
                    self.assertLess(f[1,2],0.);self.assertLess(-moment[0,2],0.);self.assertGreater(-moment[2,2],0.)
                prepare_static_gaf_deck(root/"gaf","../structure.bdf","../aero/aero.bdf",machs=[.6],cref=refs["cref"],rho=1.,speed=200.,d1=cache["D1JE_dlm"],d2=cache["D2JE_dlm"],uses_nsm_19103=False)
            control=read_bdf_no_xref(root/"gaf/control_downwash.bdf",punch=True)
            self.assertEqual(len(control.epoints),3)
            prepare_sol144_verification_deck(root/"verify","../structure.bdf","../aero/aero.bdf",info["caero"],mach=.6,q_pa=13000.,cg_m=cg.tolist(),uses_nsm_19103=False)
            trim=read_bdf_no_xref(root/"verify/sol144_trim.bdf",punch=True)
            self.assertEqual({a.label for a in trim.aesurf.values()},{"ELEV","AIL","RUDDER"})
            for t in trim.trims.values():self.assertEqual(dict(zip(t.labels,t.uxs))["RUDDER"],0.)
            # Native mesh independently determines rudder hinge and positive 15-deg rotation.
            zero=read_native_msh(BASE_KNEE_MSH)
            delta=read_native_msh(BASE_KNEE_MSH.parents[1]/"Delta/Dr_p15/MA37B_RT_Base_Knee_Dr_p15.msh")
            from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
            from Nastran.sculptor_material_map import SculptorMaterialMap
            vol=SCULPTOR_SOURCE_DIR/"MA37B_Base_New_RudderTwist.vol"
            body_def=root/"body.def";morph_def=root/"morph.def"
            delta_path=BASE_KNEE_MSH.parents[1]/"Delta/Dr_p15/MA37B_RT_Base_Knee_Dr_p15.def"
            lines=delta_path.read_text(encoding="utf-8").splitlines()
            body_def.write_text("\n".join(l for l in lines if l.startswith("deform_by_group") and l.split()[1] in ("Lhead","Hbody","Wbody")))
            morph_def.write_text("\n".join(l for l in lines if l.startswith("deform_by_group") and l.split()[1] not in ("Lhead","Hbody","Wbody")))
            field=FromFrozenMap(SculptorBodyMap.from_files(vol,body_def),SculptorMaterialMap.from_files(vol,morph_def))
            np.testing.assert_allclose(field.apply(zero.xyz),delta.xyz,atol=1e-6)
            for comp in ("l_rudder","r_rudder"):
                origin,axis=_control_hinge([],comp);axis=axis*(-1 if comp=="l_rudder" else 1)
                moved=np.linalg.norm(delta.xyz-zero.xyz,axis=1)>1e-5
                moved &= zero.xyz[:,1]<0 if comp=="l_rudder" else zero.xyz[:,1]>0
                x,y=zero.xyz[moved],delta.xyz[moved]
                u,_,vt=np.linalg.svd((x-x.mean(0)).T@(y-y.mean(0)))
                from scipy.spatial.transform import Rotation
                measured=Rotation.from_matrix(vt.T@u.T).as_rotvec()
                self.assertGreater(float(measured@axis),0.)
                self.assertGreater(float(measured@axis/np.linalg.norm(measured)),.999)
            with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig") as stream:
                rows=list(csv.DictReader(stream))
            for r in rows:
                if r["shape_id"]=="0":
                    self.assertLess(float(r["Cm_delta_e"]),0.);self.assertGreater(float(r["Cl_delta_a"]),0.)
                    self.assertLess(float(r["CY_dr"]),0.);self.assertLess(float(r["Cl_dr"]),0.);self.assertGreater(float(r["Cn_dr"]),0.)

    def test_pure_elastic_twist_invariance_on_real_m01(self):
        model=read_bdf_no_xref(resolve_morph_pool_paths(1)[2]);mon=find_wing_monitor_points(model)
        self.assertGreater(abs(mon["left_unloaded_twist_deg"]),1.)
        for side in ("left","right"):
            chord=np.asarray(mon[f"{side}_tip_chord_xz_m"])
            for angle in (-15.,-7.,0.,7.,15.):
                phi=math.radians(angle)
                c=np.array([[math.cos(phi),-math.sin(phi)],[math.sin(phi),math.cos(phi)]])@chord
                length=np.linalg.norm(c)
                du=np.array([-c[1],0.,c[0]])*math.tan(math.radians(1.25))
                self.assertAlmostEqual(elastic_tip_twist_deg(du,c),1.25,places=12)
                self.assertEqual(elastic_tip_twist_deg(np.zeros(3),c),0.)
                # Exercise the full equilibrium solver with axial and vertical displacement.
                q=np.zeros((7,10));q[6,4]=1.
                monitors={f"{s}_{k}":np.zeros((3,1)) for s in ("left","right") for k in ("wingtip","wingroot","wingtip_le","wingtip_te","wingroot_le","wingroot_te")}
                monitors[f"{side}_wingtip_le"][:,0]=du
                result=solve_static_aeroelastic_point(q,np.eye(1),q_pa=1.,e_ratio=1.,sref=1.,cref=1.,bref=1.,alpha_trim_rad=1.,de_trim_rad=0.,phi_monitors=monitors,tip_chord_vectors=(c,c))
                self.assertAlmostEqual(result["tip"][f"{side}_twist_tip_deg"],1.25,places=12)
        self.assertAlmostEqual(elastic_tip_twist_deg([0,0,.1],[2,0]),math.degrees(math.atan2(.1,2)),places=14)

    def test_rt_mapping_without_legacy_screening_import(self):
        from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
        from Nastran.sculptor_material_map import SculptorMaterialMap
        from project_io.cbaero_fem_reader import read_native_msh
        _,msh,_=resolve_morph_pool_paths(1)
        lines=msh.with_suffix(".def").read_text(encoding="utf-8-sig").splitlines()
        body_keys=("Lhead","Hbody","Wbody")
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"field.def"
            path.write_text("\n".join(l for l in lines if l.startswith("deform_by_group") and l.split()[1] in body_keys))
            body=SculptorBodyMap.from_files(SCULPTOR_SOURCE_DIR/"MA37B_Base_New_RudderTwist.vol",path)
            path.write_text("\n".join(l for l in lines if l.startswith("deform_by_group") and l.split()[1] not in body_keys))
            morph=SculptorMaterialMap.from_files(SCULPTOR_SOURCE_DIR/"MA37B_Base_New_RudderTwist.vol",path)
            field=FromFrozenMap(body,morph)
            mapped=field.apply(read_native_msh(BASE_KNEE_MSH).xyz)
            np.testing.assert_allclose(mapped,read_native_msh(msh).xyz,atol=1e-6)

    def test_doe100_and_exact_ch3_trim_handoff(self):
        from Nastran.ch4_step5_doe_surrogate import build_doe100_plan,HOLDOUT_MORPH_IDS,FIT_FLUENT_MORPH_IDS,_norm_xs_phys
        from Nastran.ch4_step4_ch3_inheritance import build_unique_inherited_configs
        from Nastran.ch4_step3_baseline_verify import load_m00_reference_geom_and_rigid
        plan=build_doe100_plan()
        self.assertEqual((plan["train_count"],plan["holdout_count"],plan["total_count"]),(80,20,100))
        self.assertFalse(set(plan["train_morph_ids"]) & set(HOLDOUT_MORPH_IDS))
        self.assertEqual(plan["train_morph_ids"][:12],list(FIT_FLUENT_MORPH_IDS))
        self.assertEqual(plan["samples"][0]["sample_id"],"D00")
        self.assertEqual(list(plan["samples"][0]["x_s"].values()),[1.]*4)
        self.assertEqual([s["sample_id"] for s in plan["samples"][80:]],[f"H{i:02d}" for i in range(20)])
        self.assertTrue(all(.5<=v<=1.5 for s in plan["samples"] for v in s["x_s"].values()))
        np.testing.assert_allclose(_norm_xs_phys([3.5,3.5,3.5,2.5]),np.ones(4))
        np.testing.assert_allclose(_norm_xs_phys([10.5,10.5,10.5,7.5]),-np.ones(4))
        self.assertEqual(plan,build_doe100_plan())
        with tempfile.TemporaryDirectory() as td:
            out=Path(td)/"plan.json";self.assertEqual(build_doe100_plan(out),json.loads(out.read_text()))
        ch3=load_ch3_strategies_with_trim();configs=build_unique_inherited_configs(ch3)
        self.assertEqual(len(configs),7);self.assertEqual(load_ch3_x_ns_ref(),8.55)
        for c in configs:
            for state in c["per_mach_ch3"].values():
                self.assertIn("trim_alpha_deg",state);self.assertIn("trim_rudder_deg",state)
                np.testing.assert_allclose(c["x_m"],[state["x_m"][k] for k in MORPH_KEYS])
        _,states=load_m00_reference_geom_and_rigid()
        self.assertNotEqual(states[.6]["trim_alpha_deg"],FLIGHT_CONDITIONS[0].alpha_ref_deg)

    def test_sol144_five_derivative_parser(self):
        from Nastran.ch4_step3_baseline_verify import parse_nastran_sol144_derivatives
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"test.f06"
            path.write_text("RIGID STABILITY DERIVATIVES\n"+"\n".join(k+" "+" ".join(f"{i:.6E}" for i in range(6)) for k in ("ANGLEA","SIDES","ELEV","AIL","RUDDER")))
            self.assertEqual(set(parse_nastran_sol144_derivatives(path)["RIGID"]),{"ANGLEA","SIDES","ELEV","AIL","RUDDER"})


    def test_mat_export_preserves_rbf_shift_scale_and_rudder_targets(self):
        from scipy.io import loadmat
        from scipy.interpolate import RBFInterpolator
        from scipy.spatial.distance import cdist
        from Nastran.ch4_step5_doe_surrogate import export_surrogate_and_mass61_to_mat,_load_morph61_coords_and_refs
        rng=np.random.default_rng(3);x=rng.uniform(-1,1,(80,7));queries=rng.uniform(-1,1,(6,7))
        y=np.column_stack([x[:,0]+.2*x[:,4]**2,np.exp(.3*x[:,1])])
        coords=_load_morph61_coords_and_refs()
        group_mass={"fixed":BARE_MASS_BASE_KG-sum(GROUP_BASE_MASS_KG.values()),**GROUP_BASE_MASS_KG}
        groups={k:{"mass_kg":v,"cg_basic_m":[10.,0.,0.],"I_origin_basic_kg_m2":np.diag([v,v*101,v*101]).tolist()} for k,v in group_mass.items()}
        records={str(i):dict(coords[i],groups=groups) for i in range(61)}
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);mass=root/"mass.json";mass.write_text(json.dumps({"records":records}))
            npz=root/"fit.npz"
            np.savez(npz,X_tr=x,Y_tr=y,chosen_kernels=np.array(["cubic","thin_plate_spline"]),chosen_degrees=[2,1],chosen_smoothings=[1e-4,1e-3],chosen_use_log=[0,1],target_labels=["Ma0p6_dCn_dr","Ma0p6_eta_dr"])
            out=export_surrogate_and_mass61_to_mat(npz,mass,root/"ch4_static_surrogate.mat")
            mat=loadmat(out);self.assertTrue((root/"morph61_5group_mass.mat").is_file())
            powers=mat["P2"]
            polynomial=np.prod(((queries-mat["X_shift"])/mat["X_scale"])[:,None,:]**powers[None,:,:],axis=2)
            dist=cdist(queries,x)
            for j,(kernel,degree,smooth,log) in enumerate((("cubic",2,1e-4,False),("thin_plate_spline",1,1e-3,True))):
                rbf=RBFInterpolator(x,np.log(y[:,j]) if log else y[:,j],kernel=kernel,degree=degree,smoothing=smooth)
                np.testing.assert_array_equal(mat["X_shift"].ravel(),rbf._shift)
                np.testing.assert_array_equal(mat["X_scale"].ravel(),rbf._scale)
                radial=dist**3 if kernel=="cubic" else dist**2*np.log(np.maximum(dist,1e-300))
                pred=radial@mat["W_rbf"][:,j]+polynomial@mat["W_poly"][:,j]
                if log:pred=np.exp(pred)
                expected=np.exp(rbf(queries)) if log else rbf(queries)
                np.testing.assert_allclose(pred,expected,rtol=1e-10,atol=1e-10)

    def test_all_three_channel_targets_and_holdout_never_selects_model(self):
        import Nastran.ch4_step5_doe_surrogate as module
        plan=module.build_doe100_plan();extracted={}
        for sample in plan["samples"]:
            pm={}
            for fc in FLIGHT_CONDITIONS:
                pm[fc.name]={**{f"dC_el_{v}":[0.]*6 for v in ("alpha","beta","de","da","dr")},
                    **{k:0. for k in ("w_tip_per_alpha_m_rad","w_tip_per_de_m_rad","twist_per_alpha_deg_rad","twist_per_de_deg_rad","q_over_qdiv","delta_SM_el","w_tip_m","twist_tip_deg","sigma_max_mpa","sigma_ratio")},
                    "eta_de":1.,"eta_da":1.,"eta_dr":1.,"q_div_ratio":float("inf"),"b_half_ref_m":7.2,
                    "sigma_2p5g_p995_mpa":dict.fromkeys(("wi","wo","tail","wr"),0.)}
            pm["Ma0p6"]["dC_el_dr"][5]=.01*sample["x_s"]["wi"]
            extracted[sample["sample_id"]]={**sample,"per_mach":pm}
        target=module._extract_target_vector(extracted["D00"])
        self.assertEqual(len(target),226);self.assertTrue(np.isfinite(target).all())
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            with patch.object(module,"SURROGATE_NPZ",root/"surrogate.npz"), patch.object(module,"SURROGATE_REPORT_JSON",root/"validation.json"), patch.object(module,"export_surrogate_and_mass61_to_mat"):
                report=module.fit_and_validate_7d_surrogate(extracted)
                with np.load(root/"surrogate.npz") as d:
                    choices=[d[k].copy() for k in ("chosen_kernels","chosen_degrees","chosen_smoothings","chosen_use_log")]
                    self.assertIn("Ma0p6_dCn_dr",d["target_labels"])
                for ed in extracted.values():
                    if ed["split"]=="holdout":ed["per_mach"]["Ma0p6"]["dC_el_dr"][5]+=10.
                report2=module.fit_and_validate_7d_surrogate(extracted)
                with np.load(root/"surrogate.npz") as d:
                    for key,expected in zip(("chosen_kernels","chosen_degrees","chosen_smoothings","chosen_use_log"),choices):np.testing.assert_array_equal(d[key],expected)
                self.assertEqual(report["train_count"],80);self.assertEqual(report2["holdout_count"],20)
                self.assertGreater(report2["key_metrics"]["dCn_dr"]["mean_holdout_NRMSE_pct"],report["key_metrics"]["dCn_dr"]["mean_holdout_NRMSE_pct"])

    def test_flight_constants_against_rt_manifest_and_baseline_csv(self):
        from Nastran.ch4_config import MODEL_DESIGN_ROOT
        cases=json.loads((MODEL_DESIGN_ROOT/"MA37B_RT_Morph_DOE_Fluent_5Mach_6states/cases_manifest.json").read_text(encoding="utf-8"))["cases"]
        with MORPH_DOE_61_CBAERO_CSV.open(encoding="utf-8-sig") as stream:
            rows=list(csv.DictReader(stream))
        for fc in FLIGHT_CONDITIONS:
            for c in cases:
                if c["mach"]==fc.mach:
                    self.assertAlmostEqual(fc.rho_kg_m3,c["density_kg_m3"],places=13)
                    self.assertAlmostEqual(fc.sound_speed_m_s,c["sound_speed_m_s"],places=12)
                    row=next(r for r in rows if int(r["shape_id"])==c["geometry_id"] and float(r["mach"])==fc.mach)
                    self.assertAlmostEqual(c["alpha_ref_deg"],float(row["alpha_ref_deg"]),places=12)
                    break
            row=next(r for r in rows if r["shape_id"]=="0" and float(r["mach"])==fc.mach)
            self.assertAlmostEqual(fc.alpha_ref_deg,float(row["alpha_ref_deg"]),places=12)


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


    def test_real_rt_clean_patches_and_target_length_refinement(self):
        from types import SimpleNamespace
        from config import ProjectConfig
        from mesh.mesh_preprocess import prepare_surface_mesh
        from project_io.surface_reader import read_surface_mesh
        from Nastran.caero_model import build_caero_model
        from Nastran.ch4_config import BASE_STRUCTURE_CONFIG
        from Nastran.ch4_aero_static import _prepare_clean_caero_patches, compute_control_downwash
        from Nastran.pynastran_adapter import new_bulk_model
        cases=[("M00_ref",BASE_KNEE_MSH)]
        name,msh,_=resolve_morph_pool_paths(1)
        if msh.is_file():cases.append((name,msh))
        for name,msh in cases:
            with self.subTest(case=name):
                cfg=ProjectConfig.from_json(BASE_STRUCTURE_CONFIG)
                cfg.input_mesh=str(msh);cfg.fuselage_aerodynamics_enabled=False;cfg.caero2_enabled=False
                cfg.caero_mesh_convergence_enabled=False;cfg.aesurf_variables=[];cfg.spline_enabled=True
                mesh=prepare_surface_mesh(read_surface_mesh(cfg.input_mesh,cfg.input_format),cfg,mesh_role="structural")
                raw=build_caero_model(mesh,cfg,SimpleNamespace(center_of_gravity_xyz=(16.4593482558,0.,.2862966198)))
                counts=[]
                for subdivision in (3,4):
                    caero=copy.deepcopy(raw)
                    if subdivision==4:
                        caero.spline_structural_nodes={p.spline_id:raw.spline_structural_nodes[p.set_id] for p in raw.patches}
                    metrics=_prepare_clean_caero_patches(caero,cfg,subdivision)
                    self.assertEqual({p.component_name for p in caero.patches},set(LIFTING_SURFACES))
                    self.assertGreater(metrics["dropped_patch_count"],0)
                    self.assertGreaterEqual(metrics["retained_area_m2"],.99*metrics["original_area_m2"])
                    self.assertGreater(metrics["cleaned_area_m2"],0.)
                    self.assertLessEqual(metrics["cleaned_area_m2"],metrics["retained_area_m2"])
                    self.assertEqual(set(caero.spline_structural_nodes),{p.set_id if subdivision==3 else p.spline_id for p in caero.patches})
                    ids=[i for p in caero.patches for i in p.box_ids]
                    self.assertEqual(ids,list(range(cfg.caero_id_offset,cfg.caero_id_offset+len(ids))))
                    counts.append(len(ids))
                    if subdivision==3:self.assertTrue(1500<=len(ids)<=3000,(name,len(ids)))
                    aero=new_bulk_model()
                    aero.add_aeros(8.1738384600,14.4012797961,78.9706772334)
                    for pid in {p.pid for p in caero.patches}:aero.add_paero1(pid)
                    for p in caero.patches:
                        original=next(q for q in raw.patches if q.spline_id==p.spline_id)
                        if p.component_name.endswith("rudder"):
                            for point,chord in (("p1","x12"),("p4","x43")):
                                self.assertAlmostEqual(getattr(p,point)[0]+getattr(p,chord),getattr(original,point)[0]+getattr(original,chord),places=12)
                        if p.component_name.endswith("tail"):
                            self.assertEqual(p.p1,original.p1);self.assertEqual(p.p4,original.p4)
                        self.assertGreaterEqual(math.hypot(p.p4[1]-p.p1[1],p.p4[2]-p.p1[2]),.05)
                        self.assertGreaterEqual(min(p.x12,p.x43),.01)
                        self.assertTrue(np.all(np.diff(p.span_fractions)>0))
                        self.assertTrue(np.all(np.diff(p.chord_fractions)>0))
                        aero.add_aefact(p.eid,p.span_fractions);aero.add_aefact(p.eid+1000000,p.chord_fractions)
                        aero.add_caero1(p.eid,p.pid,1,p.p1,p.x12,p.p4,p.x43,lspan=p.eid,lchord=p.eid+1000000)
                    from Nastran.ase_elevator import box_geometry
                    geometry=box_geometry(aero)
                    min_area=min(g["area"] for g in geometry.values())
                    self.assertGreaterEqual(min_area,1e-4,(name,subdivision,min_area))
                    for side in ("l","r"):
                        for y_abs in np.linspace(2.6,3.8,121):
                            y=-y_abs if side=="l" else y_abs
                            edges={"tail":[],"rudder":[]}
                            for p in caero.patches:
                                if p.component_name not in (side+"_tail",side+"_rudder"):continue
                                if min(p.p1[1],p.p4[1])-1e-12<=y<=max(p.p1[1],p.p4[1])+1e-12:
                                    t=(y-p.p1[1])/(p.p4[1]-p.p1[1])
                                    le=p.p1[0]+t*(p.p4[0]-p.p1[0])
                                    chord=p.x12+t*(p.x43-p.x12)
                                    edges["tail" if p.component_name.endswith("tail") else "rudder"].append(le+chord if p.component_name.endswith("tail") else le)
                            self.assertTrue(edges["tail"] and edges["rudder"],(name,side,y))
                            self.assertLessEqual(max(edges["tail"]),min(edges["rudder"]),(name,side,y))
                            self.assertGreaterEqual(min(edges["rudder"])-max(edges["tail"]),.004-1e-12)
                    for fraction in (.75,.95):
                        d1,_,box_ids,_=compute_control_downwash(caero,aero,8.1738384600,fraction)
                        force=np.array([geometry[b]["area"]*(-geometry[b]["normal"]) for b in box_ids])
                        arms=np.array([geometry[b]["corners"].mean(0)-[16.4593482558,0.,.2862966198] for b in box_ids])
                        f=force.T@d1;moment=np.cross(arms,force).T@d1
                        self.assertLess(moment[1,0],0.);self.assertGreater(-moment[0,1],0.)
                        self.assertLess(f[1,2],0.);self.assertLess(-moment[0,2],0.);self.assertGreater(-moment[2,2],0.)
                    print(f"{name} sub{subdivision}: boxes={len(ids)}, min_area={min_area:.8g} m2, retained={metrics['retained_area_m2']/metrics['original_area_m2']:.8%}, cleaned_area={metrics['cleaned_area_m2']:.8f} m2, dropped={metrics['dropped_patch_count']}",flush=True)
                self.assertGreater(counts[1],counts[0])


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

    def test_msc2024_vertical_multipage_derivatives_select_elastic_subcase(self):
        from Nastran.ch4_step3_baseline_verify import parse_nastran_sol144_derivatives
        title="N O N - D I M E N S I O N A L   S T A B I L I T Y   A N D   C O N T R O L   D E R I V A T I V E   C O E F F I C I E N T S"
        hinge="N O N - D I M E N S I O N A L   H I N G E   M O M E N T"
        lines=[]
        variables=("ANGLEA","SIDES","ELEV","AIL","RUDDER")
        for case in (1,2,3):
            label="ELASTIC_TRIM_AEQR1" if case==2 else "RIGID_TRIM_AEQR0" if case==1 else "ELASTIC_ALPHA5_AEQR1"
            lines.extend([f"0 {label} SUBCASE {case}",title])
            for vi,var in enumerate(variables):
                for ci,coefficient in enumerate(("CX","CY","CZ","CMX","CMY","CMZ")):
                    if ci==3:
                        lines.extend(["1 MSC Nastran PAGE 10",f"0 {label} SUBCASE {case}","TRIM VARIABLE COEFFICIENT RIGID ELASTIC INERTIAL","UNSPLINED SPLINED RESTRAINED UNRESTRAINED RESTRAINED UNRESTRAINED"])
                    base=10.*vi+ci+1
                    values=[-base,base,base if case==1 else base+.2*case,base if case==1 else base+.3*case,0.,0.]
                    lines.append(f"{var if ci==0 else '':12s} {coefficient:4s} "+" ".join(f"{x:.6E}" for x in values))
            lines.extend([hinge,"ELEV CX 9.0E+10 9.0E+10 9.0E+10 9.0E+10 9.0E+10 9.0E+10"])
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/"main_sol144.f06";path.write_text("\n".join(lines))
            parsed=parse_nastran_sol144_derivatives(path)
            for vi,var in enumerate(variables):
                for ci,c in enumerate(("CX","CY","CZ","Cl","Cm","Cn")):
                    base=10.*vi+ci+1
                    self.assertEqual(parsed["RIGID"][var][c],base)
                    self.assertEqual(parsed["RESTRAINED ELASTIC"][var][c],base+.4)
                    self.assertEqual(parsed["UNRESTRAINED ELASTIC"][var][c],base+.6)
            # Without subcase 2, prefer a differing table; with one table use it.
            path.write_text("\n".join(lines).split("0 ELASTIC_TRIM_AEQR1")[0])
            self.assertEqual(parse_nastran_sol144_derivatives(path)["UNRESTRAINED ELASTIC"]["ELEV"]["Cm"],25.)
        native=Path("output/MA37B_RT_Ch4_Static_Aeroelastic/step3_baseline_verify/xns_8p550/sol144_Ma0p6_321/main_sol144.f06")
        if native.is_file():
            parsed=parse_nastran_sol144_derivatives(native)
            self.assertEqual(parsed["RIGID"]["ELEV"]["Cm"],-.2498078)
            self.assertEqual(parsed["RESTRAINED ELASTIC"]["ELEV"]["Cm"],-.2495576)
            self.assertEqual(parsed["UNRESTRAINED ELASTIC"]["ELEV"]["Cm"],-.2497513)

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



class TestCh4RTStep8Offline(unittest.TestCase):
    @staticmethod
    def _artifacts():
        import Nastran.ch4_step8_backsub_and_report as step8
        from Nastran.ch4_config import CH4_OUTPUT_ROOT, CH3_HANDOFF_JSON
        root = CH4_OUTPUT_ROOT
        def read(relative):
            return json.loads((root / relative).read_text(encoding="utf-8-sig"))
        data = {
            "ch3": json.loads(CH3_HANDOFF_JSON.read_text(encoding="utf-8-sig")),
            "step3_summary": read("step3_baseline_verify/step3_verification_summary.json"),
            "step3_sol144": read("step3_baseline_verify/step3_sol144_321_comparison.json"),
            "step3_meta": read("step3_baseline_verify/step3_meta.json"),
            "step4": read("step4_ch3_inheritance/step4_inheritance_summary.json"),
            "step5_val": read("step5_doe_7d/ch4_surrogate_validation.json"),
            "coopt": read("step6_7_coopt/ch4_coopt_summary.json"),
        }
        with np.load(root / "step5_doe_7d/ch4_static_surrogate.npz") as archive:
            data["step5_npz"] = {key: archive[key].copy() for key in archive.files}
        xs, xns, configs = step8.build_adopted_backsub_configs(data["coopt"])
        native, closed = {}, {}
        mass = data["step3_meta"]["x_ns_cases"][data["step3_meta"]["ref_tag"]]["mass_properties"]
        for cfg in configs:
            source = "M00_ref" if cfg["is_m00"] else cfg["name"].replace("_S_", "_R_")
            if cfg["name"] == "PF_S_star":
                source = "PF_R_star"
            record = copy.deepcopy(data["step4"]["configs"][source])
            # Step 4 stores {by_group: {group: {p995_mpa, max_mpa}}};
            # Step 8 emits {by_group_p995_mpa: {group: scalar MPa}}.
            for row in record["per_mach"].values():
                stress = row["maneuver_2p5g_stress"]
                stress["by_group_p995_mpa"] = {key: value["p995_mpa"] for key, value in stress.pop("by_group").items()}
            record["x_m"] = cfg["x_m"]
            record["mass_properties"] = copy.deepcopy(mass)
            native[cfg["name"]] = record
        for key, sr in (("M00_ref_on_S", data["coopt"]["m00_on_S_hardware"]),
                        ("P_F_S_star_knee", data["coopt"]["coopt_joint"]["PF_knee"]),
                        ("P_M_S_star_knee", data["coopt"]["coopt_joint"]["PM_knee"])):
            rows = copy.deepcopy(sr["per_mach"])
            for row in rows:
                row["static_feasible"] = row["ch3_static_feasible"]
                row["surrogate_weights"] = row["weights"][:]
                row["surrogate_weights_R1_feasible"] = row["R1_feasible"]
                row["surrogate_weights_PM_min_deg"] = row["PM_min_deg"]
                row["surrogate_weights_GM_min_db"] = row["GM_min_db"]
                row["surrogate_weights_J_Ck"] = row["J_Ck"]
                row["native_controller_retuned"] = False
            if key == "P_M_S_star_knee":
                # Synthetic retune record tests provenance, not production acceptance.
                rows[0]["surrogate_weights_R1_feasible"] = False
                rows[0]["surrogate_weights_PM_min_deg"] = 44.99
                rows[0]["native_controller_retuned"] = True
                rows[0]["weights"][0] *= 1.1
            closed[key] = {"K_A": sr["K_A"], "J_C": sr["J_C"], "min_GM_db": sr["min_GM_db"],
                           "min_PM_deg": sr["min_PM_deg"], "ch3_static_all_ok": True, "R1_all_ok": True, "per_mach": rows}
        # These are schema fixtures; copied Step 4 values never assert production Step 8 acceptance.
        data["step8"] = {"x_s_star": xs, "x_ns_star_m": xns, "native_configs": native, "native_closedloop": closed}
        return data

    @staticmethod
    def _trajectories(path):
        import csv
        columns = ["time_s", "alpha_rad", "beta_rad", "p_rad_s", "q_rad_s", "r_rad_s", "phi_rad", "elevator_rad",
                   "elevator_rate_rad_s", "aileron_rad", "aileron_rate_rad_s", "rudder_rad", "rudder_rate_rad_s",
                   "integral_alpha_rad_s", "integral_phi_rad_s", "command_fraction", "trim_alpha_rad", "trim_phi_rad", "strategy", "Mach", "trial"]
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for strategy in ("M00_ref_on_S", "P_F_S_star_knee", "P_M_S_star_knee"):
                for fc in FLIGHT_CONDITIONS:
                    duration = 15 if fc.mach <= 4 else 20
                    for trial in ("pitch", "roll"):
                        for t in np.linspace(0, duration, 41):
                            # Deliberately different command schedule from the removed 15-s formula.
                            command = 0.5 * (1 - math.cos(math.pi * min(t / 4, 1))) if t < duration - 3 else 0
                            row = dict.fromkeys(columns, 0)
                            row.update(time_s=t, strategy=strategy, Mach=fc.mach, trial=trial, command_fraction=command,
                                       trim_alpha_rad=.1, alpha_rad=.1 + (math.radians(2) * command if trial == "pitch" else 0),
                                       phi_rad=math.radians(5) * command if trial == "roll" else 0,
                                       elevator_rad=.05, aileron_rad=.01 * command, rudder_rad=-.02 * command, beta_rad=.001 * command)
                            writer.writerow(row)

    def test_real_rt_seven_adopted_backsub_configs(self):
        from Nastran.ch4_step8_backsub_and_report import build_adopted_backsub_configs, _m00_refs
        from Nastran.ch4_config import CH4_OUTPUT_ROOT, MORPH_BOUNDS
        coopt = json.loads((CH4_OUTPUT_ROOT / "step6_7_coopt/ch4_coopt_summary.json").read_text())
        xs, xns, configs = build_adopted_backsub_configs(coopt)
        self.assertEqual([c["name"] for c in configs], ["M00_ref_S", "PF_S_star"] + [f"PM_S_star_{fc.name}" for fc in FLIGHT_CONDITIONS])
        self.assertEqual(len(xs), 4)
        self.assertEqual(xns, coopt["hardware_joint"]["knee"]["x_ns"])
        for cfg in configs:
            self.assertTrue(all(lo <= v <= hi for v, (lo, hi) in zip(cfg["x_m"], MORPH_BOUNDS)))
            for row in cfg["per_mach_surr"].values():
                self.assertEqual(len(row["weights"]), 8)
        self.assertEqual(set(_m00_refs()), {"sref", "cref", "bref"})
        self.assertTrue(all(v > 0 for v in _m00_refs().values()))

    def test_rt_step8_figures_handoff_report_and_feasibility_gates(self):
        import Nastran.ch4_step8_backsub_and_report as module
        from PIL import Image
        data = self._artifacts()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            results = root / "results_analysis"
            results.mkdir()
            self._trajectories(results / "selected_trajectories_native.csv")
            captured = []
            original_save = module.plt.Figure.savefig
            def save(fig, path, *args, **kwargs):
                if Path(path).name == "fig_ch4_verify_and_surrogate.png":
                    self.assertTrue(all("Ma0p" not in t.get_text() and "PF^" not in t.get_text() for t in fig.axes[0].get_xticklabels()))
                    self.assertLessEqual(max(fig.axes[3].get_yticks()), 1.0)
                if Path(path).name == "fig_ch4_closedloop_time_responses.png":
                    captured.append([(ax.get_xlim(), [np.asarray(line.get_ydata()).copy() for line in ax.lines]) for ax in fig.axes])
                    self.assertEqual(len(fig.axes), 25)
                    for col, fc in enumerate(FLIGHT_CONDITIONS):
                        self.assertNotIn("0?", fig.axes[col].get_title(loc="left"))
                        self.assertIn("0-15 s" if fc.mach <= 4 else "0-20 s", fig.axes[col].get_title(loc="left"))
                        self.assertEqual(fig.axes[10+col].get_ylim(), (-.35, 5.55))
                        self.assertEqual(fig.axes[15+col].get_ylim(), (-1.65, 1.65))
                        self.assertEqual(fig.axes[20+col].lines[1].get_linestyle(), "--")
                        np.testing.assert_array_equal(fig.axes[20+col].get_xticks(), [0,5,10,15] if fc.mach <= 4 else [0,5,10,15,20])
                    legend = " ".join(t.get_text() for t in fig.legends[0].get_texts())
                    for raw in ("M00_ref_on_S", "P_F_S_star_knee", "CSV command"):
                        self.assertNotIn(raw, legend)
                    np.testing.assert_allclose(fig.get_size_inches(), [17.2, 12.8])
                return original_save(fig, path, *args, **kwargs)
            with patch.object(module, "RESULTS_DIR", results), patch.object(module, "CH4_OUTPUT_ROOT", root), patch.object(module.plt.Figure, "savefig", save):
                figures = module.generate_all_figures(data)
                module.write_deliverables_and_report(data, figures)
                self.assertEqual(len(figures), 6)
                for name in figures:
                    with Image.open(results / name) as im:
                        self.assertAlmostEqual(im.info["dpi"][0], 300, delta=.1)
                for name in ("ch4_to_ch5_rt_handoff.json", "chapter4_adopted_static_strategies.json", "analysis_summary.json", "MA37B_RT_Ch4_Static_Aeroelastic_report.md", "文件说明.txt"):
                    self.assertTrue((results / name).is_file(), name)
                self.assertTrue((root / "任务说明.txt").is_file())
                report = (results / "MA37B_RT_Ch4_Static_Aeroelastic_report.md").read_text(encoding="utf-8")
                for stale in (r"\(", r"\[", "tail_deg", "68 样本", "14,562", "??"):
                    self.assertNotIn(stale, report)
                self.assertEqual(report.count("!["), 8)
                for phrase in ("继承失效诊断", "硬件协同设计与仅结构消融", "同构型同控制的六路机理分解", "冻结几何边界控制器整定", "44.990000", "原权重", "腹板／肋板应力比"):
                    self.assertIn(phrase, report)
                summary = json.loads((results / "analysis_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(len(summary["figures"]), 8)
                self.assertEqual(summary["surrogate_7d_double_blind"]["train_count"], 80)
                self.assertEqual(summary["surrogate_7d_double_blind"]["holdout_count"], 20)
                self.assertEqual(summary["mesh"]["node_count"], 7407)
                self.assertEqual(summary["mesh"]["triangle_count"], 14810)
                handoff = json.loads((results / "ch4_to_ch5_rt_handoff.json").read_text(encoding="utf-8"))
                self.assertEqual(handoff, json.loads((results / "chapter4_adopted_static_strategies.json").read_text(encoding="utf-8")))
                for strategy in handoff["strategies"].values():
                    for row in strategy["per_mach"]:
                        self.assertEqual(len(row["weights"]), 8)
                        self.assertEqual(np.shape(row["K_3_by_8"]), (3, 8))
                        self.assertIn("native_eta_dr", row)
                        self.assertEqual(set(row["native_2p5g_stress_by_group_mpa"]), {"wi", "wo", "tail", "wr"})
                        self.assertTrue(all(isinstance(v, float) for v in row["native_2p5g_stress_by_group_mpa"].values()))
                        self.assertEqual(set(row["x_m"]), {"m_wing_SF_deg", "m_wing_TW_deg", "m_wing_HL"})
                adopted = handoff["strategies"]["P_M_S_star_knee"]["per_mach"][0]
                expected = data["step8"]["native_closedloop"]["P_M_S_star_knee"]["per_mach"][0]
                self.assertEqual(adopted["weights"], expected["weights"])
                self.assertNotEqual(adopted["weights"], adopted["surrogate_weights"])
                self.assertTrue(adopted["native_controller_retuned"])
                self.assertFalse(adopted["surrogate_weights_R1_feasible"])
                self.assertEqual(adopted["surrogate_weights_PM_min_deg"], 44.99)
                self.assertEqual(adopted["surrogate_weights_J_Ck"], expected["surrogate_weights_J_Ck"])
                for col, fc in enumerate(FLIGHT_CONDITIONS):
                    self.assertEqual(captured[0][col][0], (0, 15 if fc.mach <= 4 else 20))
                    # First strategy alpha trace exactly follows the CSV command; fourth line is reference.
                    np.testing.assert_allclose(captured[0][col][1][0], captured[0][col][1][1], atol=1e-12)
                # Every extra native gate independently rejects a nominally accepted replay.
                for configs in data["step8"]["native_configs"].values():
                    for row in configs["per_mach"].values():
                        row["tip"]["J_S_k"] = .01
                        row["tip"]["max_abs_twist_deg"] = .1
                        row["maneuver_2p5g_stress"]["stress_ratio_p995"] = .5
                def gate():
                    module.write_deliverables_and_report(data, figures)
                    return json.loads((results / "ch4_to_ch5_rt_handoff.json").read_text(encoding="utf-8"))["strategies"]["P_M_S_star_knee"]["native_all_feasible"]
                self.assertTrue(gate())
                native = data["step8"]["native_configs"]["PM_S_star_Ma0p6"]["per_mach"]["Ma0p6"]
                for target, key, value in ((native["tip"], "J_S_k", .051), (native["tip"], "max_abs_twist_deg", -2.51), (native["maneuver_2p5g_stress"], "stress_ratio_p995", 1.01)):
                    previous = target[key]; target[key] = value
                    self.assertFalse(gate()); target[key] = previous
                cl = data["step8"]["native_closedloop"]["P_M_S_star_knee"]
                for key in ("eta_de", "eta_da", "eta_dr"):
                    previous = cl["per_mach"][0][key]; cl["per_mach"][0][key] = .59
                    self.assertFalse(gate()); cl["per_mach"][0][key] = previous
                for key in ("ch3_static_all_ok", "R1_all_ok"):
                    cl[key] = False; self.assertFalse(gate()); cl[key] = True

    def test_rt_native_geometry_figures_strict_layout(self):
        import shutil
        import Nastran.ch4_step8_backsub_and_report as step8
        import Nastran.ch4_plot_geometry as geometry
        from Nastran.ch4_config import CH4_OUTPUT_ROOT
        from project_io.cbaero_fem_reader import read_native_msh
        base = read_native_msh(BASE_KNEE_MSH)
        self.assertEqual((len(base.xyz), len(base.connectivity)), (7407, 14810))
        self.assertEqual(set(base.region_ids), set(range(4, 16)))
        data = self._artifacts()
        meta = json.loads((CH4_OUTPUT_ROOT / "step4_ch3_inheritance/step4_meta.json").read_text())
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); results = root / "results_analysis"; results.mkdir()
            self._trajectories(results / "selected_trajectories_native.csv")
            with patch.object(step8, "RESULTS_DIR", results), patch.object(step8, "CH4_OUTPUT_ROOT", root):
                step8.write_deliverables_and_report(data, [])
            hp = results / "ch4_to_ch5_rt_handoff.json"
            handoff = json.loads(hp.read_text(encoding="utf-8"))
            backsub = root / "backsub"
            for name in ["PF_S_star"] + [f"PM_S_star_{fc.name}" for fc in FLIGHT_CONDITIONS]:
                source = "PF_R_star" if name == "PF_S_star" else name.replace("_S_", "_R_")
                path = backsub / name / "sculptor_geom" / f"{name}.msh"
                path.parent.mkdir(parents=True)
                shutil.copyfile(CH4_OUTPUT_ROOT / "step4_ch3_inheritance" / source / "sculptor_geom" / f"{source}.msh", path)
                rows = handoff["strategies"]["P_F_S_star_knee" if name == "PF_S_star" else "P_M_S_star_knee"]["per_mach"]
                for row in rows:
                    if name == "PF_S_star" or name.endswith(next(fc.name for fc in FLIGHT_CONDITIONS if fc.mach == row["Mach"])):
                        row["x_m"] = dict(zip(("m_wing_SF_deg", "m_wing_TW_deg", "m_wing_HL"), meta["configs"][source]["x_m"]))
            hp.write_text(json.dumps(handoff), encoding="utf-8")
            original_qa = geometry.layout_qa_figure
            def qa(fig, **kwargs):
                for ax in fig.axes:
                    if hasattr(ax, "get_zlim3d"):
                        self.assertEqual(ax.get_zlim3d(), (-2.8, 3.6))
                        np.testing.assert_array_equal(ax.get_zticks(), [-2, 0, 2])
                return original_qa(fig, **kwargs)
            with patch.object(geometry, "layout_qa_figure", qa):
                summary = geometry.generate_ch4_geometry_figures(hp, backsub, BASE_KNEE_MSH, results)
            for name in (geometry.FIGURE_3D, geometry.FIGURE_2D):
                self.assertTrue((results / name).is_file())
                qa = summary["layout_qa"][name]
                self.assertEqual((qa["status"], qa["outside"], qa["overlaps"], qa["legend_data"]), ("PASSED", 0, 0, 0))
            for shape in summary["shapes"].values():
                self.assertIn("params_sf_tw_hl", shape)
                np.testing.assert_allclose(shape["right_tailtip_delta_mm"], 0, atol=1e-5)

    def test_matlab_native_edge_retune_opt_in_and_adopted_history(self):
        import subprocess
        import csv
        matlab = Path(r"D:\Program Files\MATLAB\R2026b\bin\matlab.exe")
        source = Path("matlab/ch4_static/ch4_verify_native_backsub.m").resolve()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Current MATLAB folder has precedence over addpath: every plant/control
            # dependency below is a local deterministic test double, not a native solve.
            stubs = {
                "ch4_static_query": """function [P,tr,b,info]=ch4_static_query(varargin)
pre=varargin{8}; P=struct('mach',.6,'unrepairable',pre.nativeD(1,1)<0);
tr=struct('status',"CONVERGED",'x',zeros(6,1),'u',zeros(3,1));
b=struct('LD_ratio',1,'static_feasible',true); info=struct('eta_de',1,'eta_da',1,'eta_dr',1,'eta_dr_roll',1);
end
""",
                "rtm_profile": "function cfg=rtm_profile(varargin)\ncfg=struct('dt',1,'profile',[2 0 0 1 1 0]);\nend\n",
                "rtm_linearize": "function model=rtm_linearize(P,~)\nmodel=P;\nend\n",
                "rtm_lqi": """function design=rtm_lqi(model,w,~)
global RT_EDGE_WEIGHTS; RT_EDGE_WEIGHTS=[RT_EDGE_WEIGHTS;w];
if w(8)>1.3, error('Test:Candidate','Rejected candidate'); end
pm=44+w(1); if model.unrepairable, pm=40; end
design=struct('weights',w,'K',repmat(w(1),3,8),'PM_deg',pm*ones(1,3),'GM_dB',7*ones(1,3),'margin_pass',pm>=45);
end
""",
                "rtm_simulate": """function [stats,history]=rtm_simulate(P,~,K,~,backend)
assert(backend=="matlab"); stats=struct('weight',K(1,1),'unrepairable',P.unrepairable);
history=ones(3,14,2).*K(1,1);
end
""",
                "rtm_metrics": """function r=rtm_metrics(s,d,varargin)
r=struct('r1_pass',d.margin_pass,'J_Ck',s.weight);
end
""",
                "rtm_command": "function y=rtm_command(t,~)\ny=ones(size(t));\nend\n",
            }
            for name, code in stubs.items():
                (root / f"{name}.m").write_text(code, encoding="utf-8")
            weights = [.9,1,1,1,1,1,1,1]
            entry = {"Mach":.6,"x_m":[0,0,0],"weights":weights,"total_mass_kg":35000,
                     "cg_total_basic_m":[16,0,0],"I_total_frd":np.eye(3).tolist()}
            entry.update({f"dC_el_{key}":[0]*6 for key in ("alpha","beta","de","da","dr")})
            common = {"surr_file":str(root/"surr.mat"),"ch3_mat":str(root/"ch3.mat")}
            strict = {**common,"strategies":{"strict":{"per_mach":[entry]}}}
            enabled = {**common,"allow_native_edge_retune":True,"strategies":{
                "edge":{"per_mach":[entry]},
                "override":{"per_mach":[{**entry,"allow_native_edge_retune":False}]},
                "passed":{"per_mach":[{**entry,"weights":[2,1,1,1,1,1,1,1]}]},
                "unrepairable":{"per_mach":[{**entry,"dC_el_alpha":[-1,0,0,0,0,0]}]},
            }}
            for name, payload in (("strict",strict),("enabled",enabled)):
                (root/f"{name}.json").write_text(json.dumps(payload),encoding="utf-8")
            script = r"""addpath('__SOURCE__');
model.data=struct('machs',[.6 1.4 4 8 12],'x_ns_m',8.55,'options',struct);
names=compose('w%d',1:8); model.data.baseline.control.weight_order=cellstr(names);
w=cell2struct(num2cell([2 1 1 1 1 1 1 1]),cellstr(names),2);
model.data.baseline.control.controllers=repmat(struct('weights',w),5,1);
save('ch3.mat','model'); unused=0; save('surr.mat','unused');
global RT_EDGE_WEIGHTS; RT_EDGE_WEIGHTS=[];
ch4_verify_native_backsub('replay_native','strict.json','strict_out.json','strict.csv');
assert(size(RT_EDGE_WEIGHTS,1)==1);
ch4_verify_native_backsub('replay_native','enabled.json','enabled_out.json','enabled.csv');
""".replace("__SOURCE__",source.parent.as_posix())
            (root/"verify.m").write_text(script,encoding="utf-8")
            result=subprocess.run([str(matlab),"-batch","run('verify.m')"],cwd=root,capture_output=True,text=True,errors="replace",timeout=180)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            strict_row=json.loads((root/"strict_out.json").read_text())["strategies"]["strict"]["per_mach"][0]
            self.assertFalse(strict_row["native_controller_retuned"])
            self.assertFalse(strict_row["R1_feasible"])
            rows=json.loads((root/"enabled_out.json").read_text())["strategies"]
            adopted=rows["edge"]["per_mach"][0]
            self.assertTrue(adopted["native_controller_retuned"])
            self.assertFalse(adopted["surrogate_weights_R1_feasible"])
            self.assertGreaterEqual(adopted["PM_min_deg"],45.5)
            self.assertGreaterEqual(adopted["GM_min_db"],6.5)
            self.assertLess(adopted["weights"][0],2)
            self.assertGreater(adopted["native_retune_failed_candidates"],0)
            self.assertGreater(adopted["native_retune_evaluations"],0)
            self.assertEqual(adopted["surrogate_weights"],weights)
            self.assertAlmostEqual(adopted["surrogate_weights_PM_min_deg"],44.9)
            for key in ("override","passed","unrepairable"):
                row=rows[key]["per_mach"][0]
                self.assertFalse(row["native_controller_retuned"])
            self.assertTrue(rows["passed"]["per_mach"][0]["R1_feasible"])
            self.assertFalse(rows["unrepairable"]["per_mach"][0]["R1_feasible"])
            with (root/"enabled.csv").open(newline="",encoding="utf-8-sig") as stream:
                history=[r for r in csv.DictReader(stream) if r["strategy"]=="edge"]
            self.assertTrue(history)
            self.assertTrue(all(abs(float(r["alpha_rad"])-adopted["weights"][0])<1e-10 for r in history))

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
