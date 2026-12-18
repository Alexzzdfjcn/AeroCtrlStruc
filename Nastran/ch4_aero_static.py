"""Chapter 4 cross-Mach static aeroelastic operators (DLM, ZONA51, Piston Theory), SOL144/SOL101 decks, and solver."""

from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
from pyNastran.op2.op2 import read_op2

from config import ProjectConfig
from mesh.mesh_preprocess import prepare_surface_mesh
from project_io.surface_reader import read_surface_mesh
from Nastran.ase_elevator import box_geometry
from Nastran.caero_model import build_caero_model, write_caero_aerodynamic_model
from Nastran.ch4_config import (
    BASE_STRUCTURE_CONFIG, BASE_KNEE_MSH, SCULPTOR_SOURCE_DIR,
    CAERO_SUBDIVISION_DEFAULT,
    ELASTIC_MODES_KEEP,
    EPOINT_IDS,
    FLIGHT_CONDITIONS,
    MANEUVER_LOAD_FACTOR,
    SOL103_NUM_MODES,
)
from Nastran.ch4_structure import T_FRD
from Nastran.flutter_speed import cache_key_scale
from Nastran.pynastran_adapter import new_bulk_model, read_bdf_no_xref, write_bulk_include
from Nastran.structure_native import native_mass_properties_f06
from Nastran.wide_mach_native import read_matrices

GAMMA_AIR = 1.4
LIFTING_SURFACES = ("l_wing", "r_wing", "l_m_wing", "r_m_wing", "l_aileron", "r_aileron", "l_tail", "r_tail", "elev", "l_rudder", "r_rudder")
# Positive RT rudder: both native cages rotate about the outward/upward hinge.
CONTROL_COMPONENTS = (("ELEV", [("elev", 1.)]), ("AIL", [("l_aileron", 1.), ("r_aileron", -1.)]), ("RUDDER", [("l_rudder", -1.), ("r_rudder", 1.)]))


def elastic_tip_twist_deg(du, chord_xz) -> float:
    """Pure elastic rotation normal to the unloaded morphed chord (BASIC, m)."""
    cx, cz = np.asarray(chord_xz, dtype=float)
    chord = float(np.hypot(cx, cz))
    _require(chord > 0., "Zero unloaded tip chord")
    return math.degrees(math.atan2((du[2]*cx-du[0]*cz)/chord, chord))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _write_text(path: str | Path, text: str) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.is_file() or p.read_text(encoding="utf-8", errors="ignore") != text:
        p.write_text(text, encoding="utf-8", newline="\n")
    return p


def _subdivide_caero(caero, cfg: ProjectConfig, subdivision: int) -> None:
    _require(isinstance(subdivision, int) and subdivision >= 1, "subdivision must be a positive integer")
    next_box = cfg.caero_id_offset
    for patch in caero.patches:
        for axis, length, target in (
            ("span", float(np.linalg.norm(np.asarray(patch.p4)-patch.p1)), cfg.caero1_target_span_length/subdivision),
            ("chord", .5*(patch.x12+patch.x43), cfg.caero1_target_chord_length/subdivision),
        ):
            n_cur = getattr(patch, "n" + axis)
            k = min(subdivision, max(1, math.ceil((length/max(n_cur, 1))/target)))
            vals = getattr(patch, axis + "_fractions") or np.linspace(0., 1., n_cur+1).tolist()
            vals = [a+(b-a)*j/k for a, b in zip(vals[:-1], vals[1:]) for j in range(k)] + [1.]
            setattr(patch, axis + "_fractions", vals)
            setattr(patch, "n" + axis, len(vals)-1)
        patch.eid = next_box
        patch.box_ids = list(range(next_box, next_box + patch.nspan*patch.nchord))
        next_box += len(patch.box_ids)


def _prepare_clean_caero_patches(caero, cfg: ProjectConfig, subdivision: int) -> dict[str, float | int]:
    """Remove sub-5 cm span/sub-1 cm chord slivers, trim the RT hinge, then refine.

    Dimensions and the 2 mm clearance on each side of the hinge are in metres.
    Sliver removal keeps all eleven surfaces and at least 99% of spatial area.
    Hinge trimming separately removes the previously double-counted overlap.
    subdivision uses the configured target lengths; no extra CLI settings.
    """
    def area(p):
        return .5*(p.x12+p.x43)*math.hypot(p.p4[1]-p.p1[1], p.p4[2]-p.p1[2])

    original_area = sum(area(p) for p in caero.patches)
    original_count = len(caero.patches)
    kept = [p for p in caero.patches
            if math.hypot(p.p4[1]-p.p1[1], p.p4[2]-p.p1[2]) >= .05 and min(p.x12, p.x43) >= .01]
    _require({p.component_name for p in kept} == set(LIFTING_SURFACES), "Sliver filtering lost a lifting surface")
    retained_area = sum(area(p) for p in kept)
    _require(original_area > 0. and retained_area >= .99*original_area, "Sliver filtering removed over 1% of CAERO area")
    for patch in kept:
        component = patch.component_name
        if component not in ("l_tail", "r_tail", "l_rudder", "r_rudder"):
            continue
        old_area = area(patch)
        origin, axis = _frozen_rudder_hinge("l_rudder" if component.startswith("l_") else "r_rudder")
        for point_key, chord_key in (("p1", "x12"), ("p4", "x43")):
            point = list(getattr(patch, point_key))
            chord = getattr(patch, chord_key)
            hinge_x = origin[0]+(point[1]-origin[1])*axis[0]/axis[1]
            if component.endswith("tail"):
                # Clip both ends of a crossing strip; otherwise interpolation retains overlap.
                if max(abs(patch.p1[1]), abs(patch.p4[1])) >= 2.20 and point[0]+chord > hinge_x-.002:
                    chord = max(.05, hinge_x-.002-point[0])
            elif point[0] < hinge_x+.002:
                te = point[0]+chord
                point[0] = hinge_x+.002
                chord = max(.05, te-point[0])
            setattr(patch, point_key, tuple(point))
            setattr(patch, chord_key, chord)
        patch.area *= area(patch)/old_area
    cleaned_area = sum(area(p) for p in kept)
    caero.patches = kept
    if isinstance(caero.spline_structural_nodes, dict):
        # Current core uses SET IDs; also accept models keyed by SPLINE IDs.
        kept_ids = {i for p in kept for i in (p.set_id, p.spline_id)}
        caero.spline_structural_nodes = {k: v for k, v in caero.spline_structural_nodes.items() if k in kept_ids}
    _subdivide_caero(caero, cfg, subdivision)
    return {"original_patch_count": original_count, "dropped_patch_count": original_count-len(kept),
            "original_area_m2": original_area, "retained_area_m2": retained_area, "cleaned_area_m2": cleaned_area}


@lru_cache(maxsize=2)
def _frozen_rudder_hinge(component):
    from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
    left = component == "l_rudder"
    origin = np.array([27.533144190, -2.358557933 if left else 2.357742473, 1.767238567 if left else 1.768210395])
    axis = np.array([.662529, -.573795 if left else .573795, .481471])
    body = SculptorBodyMap.from_files(SCULPTOR_SOURCE_DIR / "MA37B_Base_New_RudderTwist.vol", BASE_KNEE_MSH.with_suffix(".def"))
    mapped = body.apply(np.array([origin, origin+axis]))
    direction = mapped[1]-mapped[0]
    return mapped[0], direction/np.linalg.norm(direction)


def _control_hinge(patches, component):
    # AESURF uses the unloaded physical hinge after the frozen body map.
    if component in ("l_rudder", "r_rudder"):
        origin, axis = _frozen_rudder_hinge(component)
        return origin, -axis if component == "l_rudder" else axis
    endpoints = np.array([x for p in patches for x in (p.p1, p.p4)], dtype=float)
    first, last = endpoints[np.argmin(endpoints[:, 1])], endpoints[np.argmax(endpoints[:, 1])]
    return first, (last-first)/np.linalg.norm(last-first)


def compute_control_downwash(caero, aero_bdf, cref: float, collocation_chord_frac: float):
    """Build exact unit-rad D1JE/D2JE control downwash matrices for ELEV, AIL and RUDDER.

    collocation_chord_frac: 0.75 for subsonic DLM, 0.95 for supersonic ZONA51.
    """
    geometry = box_geometry(aero_bdf)
    ids = sorted(geometry)
    index = {b: i for i, b in enumerate(ids)}
    d1 = np.zeros((len(ids), 3), dtype=float)
    d2 = np.zeros_like(d1)
    definitions = []
    for col, (label, components) in enumerate(CONTROL_COMPONENTS):
        for component, sign in components:
            patches = [p for p in caero.patches if p.component_name == component]
            first, axis = _control_hinge(patches, component)
            selected = [bid for p in patches for bid in p.box_ids]
            for bid in selected:
                g = geometry[bid]
                normal = -g["normal"]
                corners = g["corners"]
                le = 0.5 * (corners[0] + corners[1])
                te = 0.5 * (corners[2] + corners[3])
                cp = le + collocation_chord_frac * (te - le)
                disp = np.cross(axis, cp - first)
                j = index[bid]
                d1[j, col] = -sign * float(normal @ np.cross(axis, [1.0, 0.0, 0.0]))
                d2[j, col] = -sign * float(normal @ disp) / (0.5 * cref)
            definitions.append(
                {
                    "label": label,
                    "component": component,
                    "sign": sign,
                    "axis_basic": axis.tolist(),
                    "origin_basic_m": first.tolist(),
                    "box_count": len(selected),
                    "collocation_chord_frac": collocation_chord_frac,
                }
            )
    _require(all(np.linalg.norm(d1[:, j]) > 0.0 for j in range(3)), "Zero control downwash column.")
    return d1, d2, ids, definitions


def build_aero_model_for_case(
    surface_msh: str | Path,
    structure_bdf: str | Path,
    out_dir: str | Path,
    *,
    sref: float,
    cref: float,
    bref: float,
    cg_m: list[float] | tuple[float, float, float],
    subdivision: int = CAERO_SUBDIVISION_DEFAULT,
    geometry_config: str | Path = BASE_STRUCTURE_CONFIG,
) -> dict[str, Any]:
    """Generate 11-lifting-surface aero.bdf plus DLM (75%) and ZONA51 (95%) control downwash."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = ProjectConfig.from_json(geometry_config)
    cfg.input_mesh = str(Path(surface_msh).resolve())
    cfg.fuselage_aerodynamics_enabled = False
    cfg.caero2_enabled = False
    cfg.caero_mesh_convergence_enabled = False
    cfg.aesurf_variables = []
    cfg.spline_enabled = True
    cfg.aeros_sref, cfg.aeros_cref, cfg.aeros_bref = float(sref), float(cref), float(bref)

    mesh = prepare_surface_mesh(read_surface_mesh(cfg.input_mesh, cfg.input_format), cfg, mesh_role="structural")
    struct = read_bdf_no_xref(structure_bdf, punch=True)
    gap = max(float(np.linalg.norm(np.asarray(n.xyz) - struct.nodes[n.structural_nid].xyz)) for n in mesh.nodes)
    _require(gap < 1e-5, f"Surface mesh vs structural GRID mismatch: {gap:.3e} m")

    caero = build_caero_model(mesh, cfg, SimpleNamespace(center_of_gravity_xyz=tuple(float(v) for v in cg_m)))
    _require(len({p.component_name for p in caero.patches}) == 11, "Expected 11 lifting surfaces.")
    cleaning = _prepare_clean_caero_patches(caero, cfg, subdivision)

    aero_path = out / "aero.bdf"
    write_caero_aerodynamic_model(caero, mesh, cfg, aero_path, include_component_monitors=False)
    aero_bdf = read_bdf_no_xref(aero_path, punch=True)

    d1_dlm, d2_dlm, ids, defs_dlm = compute_control_downwash(caero, aero_bdf, cref, 0.75)
    d1_z51, d2_z51, ids_z, defs_z51 = compute_control_downwash(caero, aero_bdf, cref, 0.95)
    _require(ids == ids_z, "Box ID mismatch between DLM and ZONA51 downwash.")

    geom = box_geometry(aero_bdf)
    centers = np.array([geom[b]["corners"].mean(axis=0) for b in ids], dtype=float)
    normals = np.array([-geom[b]["normal"] for b in ids], dtype=float)  # +Z upward normal in BASIC
    areas = np.array([geom[b]["area"] for b in ids], dtype=float)
    box_comp = {}
    for p in caero.patches:
        for b in p.box_ids:
            box_comp[b] = p.component_name
    comps = [box_comp[b] for b in ids]

    np.savez_compressed(
        out / "aero_geometry_cache.npz",
        box_ids=np.asarray(ids, dtype=int),
        centers=centers,
        normals=normals,
        areas=areas,
        components=np.asarray(comps),
        D1JE_dlm=d1_dlm,
        D2JE_dlm=d2_dlm,
        D1JE_z51=d1_z51,
        D2JE_z51=d2_z51,
    )
    return {
        "aero_bdf": str(aero_path),
        "box_count": len(ids),
        "patches": len(caero.patches),
        "subdivision": subdivision,
        "max_surface_gap_m": gap,
        "cleaning": cleaning,
        "definitions_dlm": defs_dlm,
        "definitions_z51": defs_z51,
        "caero": caero,
    }


def prepare_sol103_deck(
    case_dir: str | Path,
    structure_include_rel: str,
    *,
    uses_nsm_19103: bool,
    num_modes: int = SOL103_NUM_MODES,
) -> Path:
    """Write free-free SOL 103 deck."""
    cdir = Path(case_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    nsm_line = "NSM = 19103\n" if uses_nsm_19103 else ""
    deck = (
        "SOL 103\n"
        "CEND\n"
        "TITLE = CH4 FREE FREE MODAL BASIS\n"
        "ECHO = NONE\n"
        "RESVEC = NO\n"
        f"{nsm_line}"
        "SUBCASE 1\n"
        "  METHOD = 1\n"
        "  DISPLACEMENT(PLOT) = ALL\n"
        "BEGIN BULK\n"
        "PARAM,COUPMASS,1\n"
        "PARAM,GRDPNT,0\n"
        "PARAM,POST,-1\n"
        f"EIGRL,1,,,{int(num_modes)},,,MASS\n"
        "EIGRL,1,,,,,,,8.0\n"
    )
    # Build clean EIGRL via pyNastran bulk include so formatting is strictly valid
    bulk = new_bulk_model()
    bulk.add_eigrl(1, nd=int(num_modes), norm="MASS", shfscl=8.0)
    for key, val in (("COUPMASS", 1), ("GRDPNT", 0), ("POST", -1)):
        bulk.add_param(key, [val])
    write_bulk_include(bulk, cdir / "sol103_params.bdf", size=16, is_double=True)
    deck = (
        "SOL 103\n"
        "CEND\n"
        "TITLE = CH4 FREE FREE MODAL BASIS\n"
        "ECHO = NONE\n"
        "RESVEC = NO\n"
        f"{nsm_line}"
        "SUBCASE 1\n"
        "  METHOD = 1\n"
        "  DISPLACEMENT(PLOT) = ALL\n"
        "BEGIN BULK\n"
        f"INCLUDE '{structure_include_rel}'\n"
        "INCLUDE 'sol103_params.bdf'\n"
        "ENDDATA\n"
    )
    return _write_text(cdir / "main_sol103.bdf", deck)


def _write_control_downwash_bdf(d1: np.ndarray, d2: np.ndarray, out_path: Path) -> None:
    ctrl = new_bulk_model()
    ctrl.add_epoint(list(EPOINT_IDS))
    for name, mat in (("D1JE", d1), ("D2JE", d2)):
        nr, nc = mat.shape
        ctrl.add_dmi(
            name,
            2,
            2,
            2,
            nr,
            nc,
            [j + 1 for j in range(nc) for _ in range(nr)],
            list(range(1, nr + 1)) * nc,
            mat.T.ravel().tolist(),
        )
    write_bulk_include(ctrl, out_path, size=16, is_double=True)


def prepare_static_gaf_deck(
    case_dir: str | Path,
    structure_include_rel: str,
    aero_include_rel: str,
    *,
    machs: list[float],
    cref: float,
    rho: float,
    speed: float,
    d1: np.ndarray,
    d2: np.ndarray,
    uses_nsm_19103: bool,
    num_modes: int = SOL103_NUM_MODES,
    ks: tuple[float, ...] = (1.0e-5, 1.0e-4),
) -> Path:
    """Write SOL 145 DMAP deck exporting static (k -> 0) QHH + MHH, KHH, PHDH, EPHI for given Mach list."""
    cdir = Path(case_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    _require(d1.shape == d2.shape and d1.shape[1] == 3, "Expected D1JE/D2JE with three controls")
    ks_list = [float(k) for k in ks]
    bulk = new_bulk_model()
    bulk.add_eigrl(1, nd=int(num_modes), norm="MASS", shfscl=8.0)
    for key, val in (("POST", -1), ("GRDPNT", 0), ("LMODES", int(num_modes)), ("VREF", 1.0), ("COUPMASS", 1)):
        bulk.add_param(key, [val])
    bulk.add_aero(float(speed), float(cref), float(rho), acsid=0, sym_xz=0, sym_xy=0)
    bulk.add_mkaero1([float(m) for m in machs], ks_list)
    bulk.add_flfact(1, [1.0])
    bulk.add_flfact(2, [float(machs[0])])
    bulk.add_flfact(3, [-float(speed)])
    fl = bulk.add_flutter(12, "PK", 1, 2, 3, nvalue=int(num_modes), epsilon=1e-5)
    fl.imethod = "TCUB"
    write_bulk_include(bulk, cdir / "flutter_parameters.bdf", size=16, is_double=True)
    _write_control_downwash_bdf(d1, d2, cdir / "control_downwash.bdf")

    n_exports = len(machs) * len(ks_list)
    assignments = ["ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM=FORMATTED"]
    assignments += [f"ASSIGN OUTPUT4='gaf_{i:03d}.op4',UNIT={100 + i},FORM=FORMATTED" for i in range(1, n_exports + 1)]
    scale = 1.0e7  # maps k=1e-5 -> 100, k=1e-4 -> 1000 (unique positive integers)
    dmap = [
        "COMPILE FLUTTER SOUIN=MSCSOU NOLIST",
        "ALTER 'IKBAR=NINT'",
        f"IKBAR=NINT({scale:.1E}*KBAR) $",
        "ALTER 'SDR1.*QHH'",
        "TYPE PARM,,I,N,ASEUNIT $",
        "ASEUNIT=100+CNTR $",
        "OUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $",
        "MESSAGE //'CH4 STATIC GAF'/CNTR/MACHNO/KBAR $",
        "SDR1 ,,QHH,,,,,,,,,,,/,QHHA,/CNTR/'STATICS' $",
        "ALTER 'sys108 = getsys'",
        "OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $",
        "UPARTN USETD,PHDH/EPHI,,,/'D'/'E'//1 $",
        "OUTPUT4 EPHI,,,,//0/90/0//17 $",
        "MESSAGE //'CH4 STATIC GAF EXPORT COMPLETE' $",
        "EXIT $",
        "ENDALTER",
        "COMPILE PFAERO SOUIN=MSCSOU NOLIST",
        "ALTER 'IKBAR=NINT'",
        f"IKBAR=NINT({scale:.1E}*KBAR) $",
        "ENDALTER",
        "DIAG 50",
    ]
    nsm_line = ["NSM = 19103"] if uses_nsm_19103 else []
    deck = "\n".join(
        assignments
        + ["SOL 145"]
        + dmap
        + [
            "CEND",
            f"TITLE = CH4 STATIC GAF Ma={machs}",
            "ECHO = NONE",
            "RESVEC = NO",
            *nsm_line,
            "SUBCASE 1",
            "  METHOD = 1",
            "  FMETHOD = 12",
            "  DISPLACEMENT(PLOT) = ALL",
            "BEGIN BULK",
            f"INCLUDE '{structure_include_rel}'",
            f"INCLUDE '{aero_include_rel}'",
            "INCLUDE 'flutter_parameters.bdf'",
            "INCLUDE 'control_downwash.bdf'",
            "ENDDATA",
            "",
        ]
    )
    return _write_text(cdir / "main_sol145.bdf", deck)


def prepare_sol144_verification_deck(
    case_dir: str | Path,
    structure_include_rel: str,
    aero_include_rel: str,
    caero,
    *,
    mach: float,
    q_pa: float,
    cg_m: list[float],
    uses_nsm_19103: bool,
    e_ratio: float = 1.0,
    n_z: float = 1.0,
) -> Path:
    """Write native SOL 144 verification deck (rigid AEQR=0 vs elastic AEQR=1 trim + unit derivatives + STRESS=ALL)."""
    cdir = Path(case_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    struct = read_bdf_no_xref((cdir / structure_include_rel).resolve(), punch=True)

    # Statically determinate 3-2-1 translational SUPORT1 on wide-spaced primary fuselage frames (PID 13000005):
    # Eliminates local shell rotational compliance while leaving all 6 rigid-body modes free for exact aeroelastic trim.
    refs = {int(r.refgrid) for r in struct.rigid_elements.values()}
    frame_nodes = sorted(
        {
            int(n)
            for e in struct.elements.values()
            if e.type == "CBEAM" and e.pid == 13000005
            for n in e.node_ids
        }
        - refs
    )
    _require(len(frame_nodes) >= 10, "Insufficient independent primary fuselage frame nodes for 3-2-1 SUPORT1.")
    # Node A (fwd keel centerline): DOFs 123; Node B (aft keel centerline): DOFs 23; Node C (mid starboard): DOF 3
    center_nodes = [n for n in frame_nodes if abs(struct.nodes[n].xyz[1]) < 0.25]
    nid_a = min(center_nodes, key=lambda n: abs(struct.nodes[n].xyz[0] - 8.5) + abs(struct.nodes[n].xyz[1]))
    nid_b = min(center_nodes, key=lambda n: abs(struct.nodes[n].xyz[0] - 24.3) + abs(struct.nodes[n].xyz[1]))
    nid_c = min(
        [n for n in frame_nodes if struct.nodes[n].xyz[1] > 1.0 and n not in (nid_a, nid_b)],
        key=lambda n: abs(struct.nodes[n].xyz[0] - float(cg_m[0])) - 0.2 * struct.nodes[n].xyz[1],
    )

    bulk = new_bulk_model()
    for key, val in (("POST", -1), ("GRDPNT", 0), ("COUPMASS", 1), ("AESTOL", 1e-8), ("AESMAXIT", 100)):
        bulk.add_param(key, [val])
    bulk.add_suport1(1, [nid_a, nid_b, nid_c], ["123", "23", "3"])

    # AESTAT variables
    for aid, label in ((5001, "ANGLEA"), (5002, "SIDES"), (5003, "PITCH"), (5004, "ROLL"), (5005, "YAW"),
                       (5006, "URDD1"), (5007, "URDD2"), (5008, "URDD3"), (5009, "URDD4"), (5010, "URDD5"), (5011, "URDD6")):
        bulk.add_aestat(aid, label)

    # AESURF cards for ELEV, AIL and RUDDER using exact CAERO hinge axes
    cid_next = 7001
    aelist_next = 7101
    for aesid, label, comps in (
        (6001, "ELEV", [("elev", 1.0)]),
        (6002, "AIL", [("l_aileron", 1.0), ("r_aileron", -1.0)]),
        (6003, "RUDDER", [("l_rudder", -1.0), ("r_rudder", 1.0)]),
    ):
        cids_used, aelists_used = [], []
        for comp, sign in comps:
            patches = [p for p in caero.patches if p.component_name == comp]
            first, axis = _control_hinge(patches, comp)
            y_axis = axis * sign
            x_tmp = np.array([1.0, 0.0, 0.0])
            z_axis = np.cross(x_tmp, y_axis)
            z_axis = z_axis / np.linalg.norm(z_axis)
            x_axis = np.cross(y_axis, z_axis)
            bulk.add_cord2r(cid_next, origin=first.tolist(), zaxis=(first + z_axis).tolist(), xzplane=(first + x_axis).tolist())
            bids = sorted(b for p in patches for b in p.box_ids)
            bulk.add_aelist(aelist_next, bids)
            cids_used.append(cid_next)
            aelists_used.append(aelist_next)
            cid_next += 1
            aelist_next += 1
        bulk.add_aesurf(
            aesid,
            label,
            cid1=cids_used[0],
            aelist_id1=aelists_used[0],
            cid2=cids_used[1] if len(cids_used) > 1 else None,
            aelist_id2=aelists_used[1] if len(aelists_used) > 1 else None,
            eff=1.0,
        )

    # TRIM 1 (AEQR=0) & TRIM 2 (AEQR=1): 13 vars (11 AESTAT + 2 AESURF) - 6 SUPORT DOFs = 7 FIXED, 6 FREE
    # Fix 7: SIDES, PITCH, ROLL, YAW, URDD3=-n_z*g, URDD5=0, AIL=0 -> Free 6: ANGLEA, ELEV, URDD1, URDD2, URDD4, URDD6
    common_fixed = [
        ("SIDES", 0.0), ("PITCH", 0.0), ("ROLL", 0.0), ("YAW", 0.0),
        ("URDD3", float(-n_z * 9.80665)), ("URDD5", 0.0), ("AIL", 0.0), ("RUDDER", 0.0),
    ]
    bulk.add_trim(1, float(mach), float(q_pa), [k for k, _ in common_fixed], [v for _, v in common_fixed], aeqr=0.0)
    bulk.add_trim(2, float(mach), float(q_pa), [k for k, _ in common_fixed], [v for _, v in common_fixed], aeqr=1.0)
    # TRIM 3: Fixed alpha=+5 deg, ELEV=0, AIL=0, SIDES/PITCH/ROLL/YAW=0 (7 fixed) -> Free 6: URDD1..6 (exact inertia relief!)
    fixed_a5 = [
        ("ANGLEA", math.radians(5.0)), ("ELEV", 0.0), ("AIL", 0.0), ("RUDDER", 0.0),
        ("SIDES", 0.0), ("PITCH", 0.0), ("ROLL", 0.0), ("YAW", 0.0),
    ]
    bulk.add_trim(3, float(mach), float(q_pa), [k for k, _ in fixed_a5], [v for _, v in fixed_a5], aeqr=1.0)
    write_bulk_include(bulk, cdir / "sol144_trim.bdf", size=16, is_double=True)

    # Apply thermal modulus scale cleanly via MAT1 override copy if e_ratio != 1.0
    struct_rel = structure_include_rel
    if abs(e_ratio - 1.0) > 1e-9:
        # Rewrite E on MAT1 via pyNastran to guarantee exact format
        s_copy = read_bdf_no_xref((cdir / structure_include_rel).resolve(), punch=True)
        for mat in s_copy.materials.values():
            if mat.type == "MAT1":
                mat.e = float(mat.e) * float(e_ratio)
                mat.g = mat.e / (2.0 * (1.0 + float(mat.nu)))
        from Nastran.ch4_structure import write_clean_structure_include
        write_clean_structure_include(s_copy, cdir / "structure_thermal.bdf", header_comment=f"e_ratio={e_ratio}")
        struct_rel = "structure_thermal.bdf"

    nsm_line = "NSM = 19103\n" if uses_nsm_19103 else ""
    deck = (
        "SOL 144\n"
        "CEND\n"
        f"TITLE = CH4 NATIVE SOL144 VERIFY Ma={mach:.2f} e_ratio={e_ratio:.2f}\n"
        "ECHO = NONE\n"
        f"{nsm_line}"
        "SUPORT1 = 1\n"
        "AEROF = ALL\n"
        "APRES = ALL\n"
        "SUBCASE 1\n"
        "  LABEL = RIGID_TRIM_AEQR0\n"
        "  TRIM = 1\n"
        "  DISPLACEMENT(PLOT) = ALL\n"
        "SUBCASE 2\n"
        "  LABEL = ELASTIC_TRIM_AEQR1\n"
        "  TRIM = 2\n"
        "  DISPLACEMENT(PLOT) = ALL\n"
        "  STRESS(PLOT) = ALL\n"
        "SUBCASE 3\n"
        "  LABEL = ELASTIC_ALPHA5_AEQR1\n"
        "  TRIM = 3\n"
        "  DISPLACEMENT(PLOT) = ALL\n"
        "BEGIN BULK\n"
        f"INCLUDE '{struct_rel}'\n"
        f"INCLUDE '{aero_include_rel}'\n"
        "INCLUDE 'sol144_trim.bdf'\n"
        "ENDDATA\n"
    )
    return _write_text(cdir / "main_sol144.bdf", deck)


def compute_piston_theory_static_q(
    centers: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    components: list[str] | np.ndarray,
    phi_skin_basic: np.ndarray,
    skin_xyz_basic: np.ndarray,
    cg_basic_m: np.ndarray,
    d1_ctrl: np.ndarray,
    *,
    mach: float,
    alpha_ref_rad: float,
    gamma: float = GAMMA_AIR,
) -> dict[str, np.ndarray]:
    """Build hypersonic static generalized aerodynamic matrix Q_phys via 3rd-order Van Dyke Local Piston Theory.

    Uses the exact 11-lifting-surface box geometry & Nastran SOL 103 modal basis (phi_skin_basic: n_skin x 3 x n_modes).
    Returns Q_phys in physical FRD-CG coordinates (6 + n_e) x (6 + n_e + 3) normalized by q_bar, matching Nastran QHH!
    """
    from scipy.spatial import cKDTree

    m_inf = float(mach)
    _require(m_inf > 1.5, f"Piston theory requires supersonic/hypersonic Mach, got {m_inf}")

    # Linearized 3rd-order Van Dyke piston theory around baseline flow inclination alpha_0:
    # Lower (windward) surface sees +alpha_0, upper (leeward) sees -alpha_0.
    # For small elastic local slope perturbation d_alpha_el (nose-up positive):
    #   dCp_low / d_alpha = (2/M) * [1 + (gamma+1)/2 * M * alpha_0 + (gamma+1)/4 * M^2 * alpha_0^2]
    #   dCp_up  / d_alpha = -(2/M) * [1 - (gamma+1)/2 * M * alpha_0 + (gamma+1)/4 * M^2 * alpha_0^2]  (capped >= 0 in expansion)
    # Net lifting pressure sensitivity d(Cp_low - Cp_up)/d_alpha:
    a0 = max(0.0, float(alpha_ref_rad))
    c1 = 0.5 * (gamma + 1.0) * m_inf * a0
    c2 = 0.25 * (gamma + 1.0) * (m_inf * a0) ** 2
    dcp_low_da = (2.0 / m_inf) * (1.0 + c1 + c2)
    # Leeward vacuum limit: expansion pressure cannot drop below vacuum Cp_vac = -2/(gamma*M^2)
    cp_up_raw = (2.0 / m_inf) * (-a0 + 0.25 * (gamma + 1.0) * m_inf * a0 ** 2 - ((gamma + 1.0) / 12.0) * m_inf ** 2 * a0 ** 3)
    cp_vac = -2.0 / (gamma * m_inf ** 2)
    if cp_up_raw <= cp_vac:
        dcp_up_da = 0.0  # Leeward saturated at near-vacuum; windward carries all incremental load
    else:
        dcp_up_da = -(2.0 / m_inf) * max(0.0, 1.0 - c1 + c2)
    dcp_net_da = dcp_low_da - dcp_up_da  # reduces to exact 4/M when alpha_0 == 0!

    _require(np.asarray(d1_ctrl).shape == (len(centers), 3), "Expected three control downwash columns")
    n_boxes = len(centers)
    n_modes = phi_skin_basic.shape[2]
    # Map each aerodynamic box center & chordwise finite-difference points to nearest skin patch via kNN IDW
    tree = cKDTree(skin_xyz_basic)
    k_nn = min(8, len(skin_xyz_basic))

    def interp_disp(query_pts: np.ndarray) -> np.ndarray:
        dists, idxs = tree.query(query_pts, k=k_nn)
        w = 1.0 / np.maximum(dists, 1e-4) ** 2
        w /= w.sum(axis=1, keepdims=True)
        # (n_q, k_nn, 3, n_modes) weighted sum -> (n_q, 3, n_modes)
        return np.einsum("qk,qkdm->qdm", w, phi_skin_basic[idxs])

    dx = 0.05  # 5 cm chordwise finite-difference stencil for local slope dw_n / dx
    u_c = interp_disp(centers)
    u_fwd = interp_disp(centers + np.array([dx, 0.0, 0.0]))
    u_bwd = interp_disp(centers - np.array([dx, 0.0, 0.0]))
    du_dx = (u_fwd - u_bwd) / (2.0 * dx)

    # Normal displacement h_j = u_j . n_j, local nose-up slope alpha_el_j = -d(h_j)/dx (since +x is aft, +z is up)
    # Check sign: rigid pitch nose-up by +theta in FRD => dz/dx = -theta (aft moves down, nose moves up) => -dh/dx = +theta!
    h_box = np.einsum("bdm,bd->bm", u_c, normals)  # (n_boxes, n_modes)
    alpha_box = -np.einsum("bdm,bd->bm", du_dx, normals)  # (n_boxes, n_modes)

    # Build 6 physical FRD rigid motions at each box center (in BASIC coords!)
    cg = np.asarray(cg_basic_m, dtype=float)
    r_arm = centers - cg[None, :]  # BASIC vector from CG to box
    rigid_u_basic = np.zeros((n_boxes, 3, 6), dtype=float)
    rigid_slope_basic = np.zeros((n_boxes, 6), dtype=float)
    for j in range(3):
        # FRD unit translation j -> BASIC direction T_FRD[:, j]
        rigid_u_basic[:, :, j] = T_FRD[:, j][None, :]
    for j in range(3):
        # FRD unit rotation omega_frd = e_j -> BASIC omega = T_FRD[:, j]
        omega_basic = T_FRD[:, j]
        rigid_u_basic[:, :, 3 + j] = np.cross(omega_basic[None, :], r_arm)
        # Slope = -(d/dx [omega x r] . n) = -( (omega x e_x) . n )
        rigid_slope_basic[:, 3 + j] = -np.einsum("d,bd->b", np.cross(omega_basic, np.array([1.0, 0.0, 0.0])), normals)

    h_rigid = np.einsum("bdm,bd->bm", rigid_u_basic, normals)  # (n_boxes, 6)

    # Combine [6 FRD rigid, n_e elastic] displacement & slope matrices on boxes
    h_all = np.hstack([h_rigid, h_box])  # (n_boxes, 6 + n_e)
    # Control surface downwash: d1_ctrl (n_boxes, 3) already gives local aerodynamic angle increment per rad
    alpha_all = np.hstack([rigid_slope_basic, alpha_box, d1_ctrl])  # (n_boxes, 6 + n_e + 3)

    # Incremental normal force per unit q_bar on box j: dF_j / q_bar = (dCp_net_da * alpha_j) * A_j * n_j
    # Generalized work: Q_ij = sum_b h_all[b, i] * (dCp_net_da * A_b) * alpha_all[b, j]
    weights = dcp_net_da * areas  # (n_boxes,)
    q_phys = (h_all.T * weights[None, :]) @ alpha_all  # (6 + n_e, 6 + n_e + 3)

    return {
        "Q_phys": q_phys,
        "dcp_net_da": float(dcp_net_da),
        "dcp_low_da": float(dcp_low_da),
        "dcp_up_da": float(dcp_up_da),
        "h_all": h_all,
        "alpha_all": alpha_all,
        "box_force_per_q_basis": (weights[:, None] * alpha_all),  # normal force / q per unit coordinate
    }


def find_gaf_op4_for_mach_k(gaf_dir: str | Path, target_mach: float, target_k: float = 1.0e-5) -> Path:
    """Locate exact gaf_XXX.op4 matching (target_mach, target_k) from Nastran F06 DMAP trace."""
    gdir = Path(gaf_dir)
    text = (gdir / "main_sol145.f06").read_text(encoding="utf-8", errors="replace")
    traces = re.findall(r"CH4 STATIC GAF\s+(\d+)\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)", text)
    for cntr_s, m_s, k_s in traces:
        if abs(float(m_s) - target_mach) < 1e-4 and abs(float(k_s) - target_k) / max(target_k, 1e-12) < 1e-2:
            p = gdir / f"gaf_{int(cntr_s):03d}.op4"
            _require(p.is_file(), f"Missing traced OP4: {p}")
            return p
    raise ValueError(f"Could not find (Ma={target_mach}, k={target_k}) in {gdir / 'main_sol145.f06'}; traces={traces}")


def project_nastran_gaf_to_physical(
    sol103_bdf_path: str | Path,
    sol103_op2_path: str | Path,
    gaf_basis_op4_path: str | Path,
    gaf_qhh_op4_path: str | Path,
    cg_basic_m: list[float] | np.ndarray,
    *,
    num_modes: int = SOL103_NUM_MODES,
    elastic_keep: int = ELASTIC_MODES_KEEP,
    preloaded_model: Any | None = None,
    preloaded_table: Any | None = None,
) -> dict[str, Any]:
    """Project Nastran SOL 145 QHH (with 3 EPOINT controls) into exact FRD-CG physical [6 rigid + n_e elastic | 3 ctrl]."""
    model = preloaded_model if preloaded_model is not None else read_bdf_no_xref(sol103_bdf_path)
    if preloaded_table is not None:
        table = preloaded_table
    else:
        op2 = read_op2(str(sol103_op2_path), include_results=["eigenvectors"], build_dataframe=False, debug=False)
        table = next(iter(op2.eigenvectors.values()))
    n_tot = int(num_modes)
    q_raw = np.real(read_matrices(gaf_qhh_op4_path)["QHH"])
    basis_p = Path(gaf_basis_op4_path)
    compact_p = basis_p if basis_p.suffix == ".npz" else basis_p.with_name("native_basis_compact.npz")
    if compact_p.is_file():
        cb = np.load(compact_p)
        mhh = np.asarray(cb["MHH"], dtype=float)
        khh = np.asarray(cb["KHH"], dtype=float)
        ephi = np.asarray(cb["EPHI"], dtype=float)
        erows = np.asarray(cb["erows"], dtype=int)
        n_struct_rows = int(cb["n_struct_rows"])
        sample_idx = np.asarray(cb["sample_idx"], dtype=int)
        phdh_sample = np.asarray(cb["phdh_sample"], dtype=float)
        cb.close()
    else:
        basis = read_matrices(basis_p)
        mhh = basis["MHH"]
        khh = basis["KHH"]
        ephi = basis["EPHI"]
        erows = np.flatnonzero(np.any(np.abs(basis["PHDH"][:, n_tot:]) > 1e-10, axis=1))
        phdh_struct = np.delete(basis["PHDH"][:, :n_tot], erows, axis=0)
        n_struct_rows = len(phdh_struct)
        sample_idx = np.linspace(0, n_struct_rows - 1, min(8000, n_struct_rows), dtype=int)
        phdh_sample = phdh_struct[sample_idx]

    _require(khh.shape == mhh.shape and q_raw.shape == mhh.shape, "QHH/KHH shape mismatch")
    _require(all(np.isfinite(x).all() for x in (mhh, khh, ephi, phdh_sample, q_raw)), "Nonfinite native basis/GAF")
    _require(mhh.shape == (n_tot + 3, n_tot + 3), f"Unexpected MHH shape {mhh.shape}")
    _require(ephi.shape == (3, n_tot + 3) and np.linalg.matrix_rank(ephi[:, n_tot:]) == 3, "Invalid EPHI.")
    _require(len(erows) == 3, f"Expected 3 EPOINT rows in PHDH, got {len(erows)}")

    # Build explicit source d-set eigenvector matrix from SOL103 OP2
    dependent = {(int(r.refgrid), int(j)) for r in model.rigid_elements.values() for j in str(r.refc)}
    lookup = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    dofs = [(n, j) for n in sorted(model.nodes) for j in range(1, 7) if (n, j) not in dependent]
    data = np.asarray(table.data[:n_tot], dtype=float)
    raw = np.array([data[:, lookup[n], j - 1] for n, j in dofs], dtype=float)
    active = np.flatnonzero(~np.all(raw == 0.0, axis=1))
    source_phi = raw[active]
    active_dofs = [dofs[i] for i in active]

    _require(source_phi.shape == (n_struct_rows, n_tot), f"d-set mismatch: {source_phi.shape} vs {(n_struct_rows, n_tot)}")
    t_align = np.linalg.lstsq(source_phi[sample_idx], phdh_sample, rcond=1e-12)[0]
    align_err = float(
        np.linalg.norm(source_phi[sample_idx] @ t_align - phdh_sample)
        / max(np.linalg.norm(phdh_sample), 1e-12)
    )
    _require(align_err < 1e-3, f"SOL103 vs SOL145 PHDH alignment failed: {align_err:.3e}")

    # Physical 6 FRD-CG rigid motions on active DOFs
    cg = np.asarray(cg_basic_m, dtype=float)
    rigid = np.zeros((len(active_dofs), 6), dtype=float)
    for i, (nid, j) in enumerate(active_dofs):
        arm = np.asarray(model.nodes[nid].xyz, dtype=float) - cg
        skew = np.array([[0.0, -arm[2], arm[1]], [arm[2], 0.0, -arm[0]], [-arm[1], arm[0], 0.0]])
        if j <= 3:
            rigid[i, :3] = T_FRD[j - 1]
            rigid[i, 3:] = (-skew @ T_FRD)[j - 1]
        else:
            rigid[i, 3:] = T_FRD[j - 4]

    rr = np.linalg.lstsq(source_phi[sample_idx, :6], rigid[sample_idx], rcond=1e-12)[0]
    rigid_err = float(
        np.linalg.norm(source_phi[sample_idx, :6] @ rr - rigid[sample_idx])
        / max(np.linalg.norm(rigid[sample_idx]), 1e-12)
    )
    _require(rigid_err < 1e-4, f"FRD rigid motion fit residual too large: {rigid_err:.3e}")

    n_e = min(int(elastic_keep), n_tot - 6)
    selector = np.zeros((n_tot, 6 + n_e), dtype=float)
    selector[:6, :6] = rr
    selector[6 : 6 + n_e, 6 : 6 + n_e] = np.eye(n_e)
    proj = np.linalg.solve(t_align, selector)  # maps physical [6 rigid, n_e elastic] -> SOL145 modes

    ctrl_map = np.linalg.inv(ephi[:, n_tot:])
    q_ss = proj.T @ q_raw[:n_tot, :n_tot] @ proj
    q_sc = proj.T @ q_raw[:n_tot, n_tot:] @ ctrl_map
    q_phys = np.hstack([q_ss, q_sc])

    m_phys = proj.T @ mhh[:n_tot, :n_tot] @ proj
    k_phys = proj.T @ khh[:n_tot, :n_tot] @ proj
    k_ee_e0 = np.diag(np.asarray(table.eigns[6 : 6 + n_e], dtype=float))
    freq_hz_e0 = np.sqrt(np.maximum(np.diag(k_ee_e0), 0.0)) / (2.0 * math.pi)

    return {
        "Q_phys": q_phys,
        "M_phys": m_phys,
        "K_ee_E0": k_ee_e0,
        "freq_hz_E0": freq_hz_e0,
        "align_error": align_err,
        "rigid_error": rigid_err,
        "n_elastic": n_e,
        "op2_eigenvectors": data[6 : 6 + n_e],
        "op2_node_lookup": lookup,
    }


def rigid_control_derivatives_at_cg(row, cg_basic_m):
    """Transfer RT CBAERO rigid controls from the CSV reference point to current CG."""
    old = np.array([float(row[f"cg_{axis}_m"]) for axis in ("x", "y", "z")])
    arm = T_FRD @ (old-np.asarray(cg_basic_m, dtype=float))
    lengths = np.array([float(row["bref"]), float(row["cref"]), float(row["bref"])])
    values = {}
    for label, suffix in (("de", "delta_e"), ("da", "delta_a"), ("dr", "dr")):
        force = np.array([float(row[f"C{axis}_{suffix}"]) for axis in ("X", "Y", "Z")])
        moment = np.array([float(row[f"C{axis}_{suffix}"]) for axis in ("l", "m", "n")])
        values[label] = moment+np.cross(arm,force)/lengths
    return {"rigid_cm_de": values["de"][1], "rigid_cl_da": values["da"][0],
            "rigid_cn_dr": values["dr"][2], "rigid_cl_dr": values["dr"][0]}


def solve_static_aeroelastic_point(
    q_phys: np.ndarray,
    k_ee_e0: np.ndarray,
    *,
    q_pa: float,
    e_ratio: float,
    sref: float,
    cref: float,
    bref: float,
    alpha_trim_rad: float,
    de_trim_rad: float,
    da_trim_rad: float = 0.0,
    dr_trim_rad: float = 0.0,
    rigid_cn_dr: float | None = None,
    rigid_cl_dr: float | None = None,
    tip_chord_vectors: tuple | None = None,
    rigid_cm_de: float | None = None,
    rigid_cl_da: float | None = None,
    rigid_cl_alpha: float | None = None,
    rigid_cm_alpha: float | None = None,
    phi_monitors: dict[str, np.ndarray] | None = None,
    tip_chords: tuple[float, float] = (1.0, 1.0),
    b_half_ref_m: float = 7.5,
) -> dict[str, Any]:
    """Solve static aeroelastic equilibrium & extract derivative increments, effectiveness, NP shift, and tip deformations.

    Physical coordinates in Q_phys (6 + n_e) x (6 + n_e + 3):
      rows 0..5: FRD [Fx, Fy, Fz, L_roll, M_pitch, N_yaw] / q_bar
      cols 0..5: FRD [x, y, z, phi, theta(+alpha), psi(-beta)]
      cols 6..6+n_e-1: elastic generalized coords eta
      cols 6+n_e..6+n_e+2: [delta_e(rad), delta_a(rad), delta_r(rad)]
    """
    n_e = k_ee_e0.shape[0]
    _require(q_phys.shape == (6 + n_e, 6 + n_e + 3), f"Q_phys shape mismatch: {q_phys.shape}")

    q_re = q_phys[:6, 6 : 6 + n_e]
    q_er = q_phys[6:, :6]
    q_ee = q_phys[6:, 6 : 6 + n_e]
    q_ec = q_phys[6:, 6 + n_e :]
    q_rr = q_phys[:6, :6]
    q_rc = q_phys[:6, 6 + n_e :]

    k_ee = float(e_ratio) * np.asarray(k_ee_e0, dtype=float)
    a_mat = k_ee - float(q_pa) * q_ee

    # Static divergence margin: smallest positive eigenvalue of K_ee * v = q_D * Q_ee * v
    # Solve generalized eigenvalue problem Q_ee * v = lambda * K_ee * v -> q_D = 1 / max(real(lambda) > 0)
    from scipy.linalg import eig

    lam_div = eig(q_ee, k_ee, right=False)
    pos_real = [float(z.real) for z in lam_div if abs(z.imag) < 1e-6 * max(abs(z.real), 1.0) and z.real > 1e-12]
    q_div_pa = (1.0 / max(pos_real)) if pos_real else float("inf")
    q_div_ratio = q_div_pa / max(float(q_pa), 1e-6)

    # Elastic modal sensitivity to [alpha(+theta), beta(-psi), delta_e, delta_a]
    rhs_inputs = float(q_pa) * np.column_stack([q_er[:, 4], -q_er[:, 5], q_ec[:, 0], q_ec[:, 1], q_ec[:, 2]])
    eta_sens = np.linalg.solve(a_mat, rhs_inputs)  # (n_e, 4)

    # Force/moment elastic increments (FRD) per unit [alpha, beta, de, da], divided by q_bar
    df_el_per_q = q_re @ eta_sens  # (6, 4)
    df_rig_per_q = np.column_stack([q_rr[:, 4], -q_rr[:, 5], q_rc[:, 0], q_rc[:, 1], q_rc[:, 2]])

    denom = np.array([sref, sref, sref, sref * bref, sref * cref, sref * bref], dtype=float)[:, None]
    dc_el = df_el_per_q / denom  # columns: [d/dalpha, d/dbeta, d/dde, d/dda]
    dc_rig_caero = df_rig_per_q / denom

    # Control effectiveness ratios using provided multi-fidelity rigid baseline (fallback to CAERO rigid)
    cm_de_rig = float(rigid_cm_de) if rigid_cm_de is not None and abs(rigid_cm_de) > 1e-8 else float(dc_rig_caero[4, 2])
    cl_da_rig = float(rigid_cl_da) if rigid_cl_da is not None and abs(rigid_cl_da) > 1e-8 else float(dc_rig_caero[3, 3])
    eta_de = 1.0 + float(dc_el[4, 2]) / cm_de_rig if abs(cm_de_rig) > 1e-10 else float("nan")
    eta_da = 1.0 + float(dc_el[3, 3]) / cl_da_rig if abs(cl_da_rig) > 1e-10 else float("nan")
    eta_de_caero = 1.0 + float(dc_el[4, 2]) / float(dc_rig_caero[4, 2]) if abs(dc_rig_caero[4, 2]) > 1e-10 else float("nan")
    eta_da_caero = 1.0 + float(dc_el[3, 3]) / float(dc_rig_caero[3, 3]) if abs(dc_rig_caero[3, 3]) > 1e-10 else float("nan")

    cn_dr = float(rigid_cn_dr) if rigid_cn_dr is not None and abs(rigid_cn_dr) > 1e-8 else float(dc_rig_caero[5, 4])
    cl_dr = float(rigid_cl_dr) if rigid_cl_dr is not None and abs(rigid_cl_dr) > 1e-8 else float(dc_rig_caero[3, 4])
    eta_dr = 1. + float(dc_el[5, 4])/cn_dr if abs(cn_dr) > 1e-10 else float("nan")
    eta_dr_roll = 1. + float(dc_el[3, 4])/cl_dr if abs(cl_dr) > 1e-10 else float("nan")
    eta_dr_caero = 1. + float(dc_el[5, 4])/float(dc_rig_caero[5, 4]) if abs(dc_rig_caero[5, 4]) > 1e-10 else float("nan")

    # Effective neutral point shift: SM = -Cm_alpha / CL_alpha (with CL_alpha ~ -CZ_alpha*cos(a) + CX_alpha*sin(a))
    # Using exact small-angle or provided rigid CL_alpha, Cm_alpha:
    cl_a_rig = float(rigid_cl_alpha) if rigid_cl_alpha is not None else float(-dc_rig_caero[2, 0])
    cm_a_rig = float(rigid_cm_alpha) if rigid_cm_alpha is not None else float(dc_rig_caero[4, 0])
    dcl_a_el = float(-dc_el[2, 0] * math.cos(alpha_trim_rad) + dc_el[0, 0] * math.sin(alpha_trim_rad))
    dcm_a_el = float(dc_el[4, 0])
    sm_rig = -cm_a_rig / cl_a_rig if abs(cl_a_rig) > 1e-8 else float("nan")
    sm_flex = -(cm_a_rig + dcm_a_el) / (cl_a_rig + dcl_a_el) if abs(cl_a_rig + dcl_a_el) > 1e-8 else float("nan")
    delta_sm_el = sm_flex - sm_rig
    delta_x_np_m = delta_sm_el * float(cref)

    # Elastic modal amplitude at trim state (alpha_trim, beta=0, de_trim, da_trim)
    u_trim = np.array([float(alpha_trim_rad), 0.0, float(de_trim_rad), float(da_trim_rad), float(dr_trim_rad)], dtype=float)
    eta_trim = eta_sens @ u_trim  # (n_e,)

    # Physical wingtip static deflection & elastic twist (relative to wing root)
    tip_metrics: dict[str, float] = {}
    if phi_monitors is not None:
        w_vals, twist_vals = [], []
        for idx, side in enumerate(("left", "right")):
            u_tip = phi_monitors[f"{side}_wingtip"] @ eta_trim
            u_root = phi_monitors[f"{side}_wingroot"] @ eta_trim
            u_tip_le = phi_monitors[f"{side}_wingtip_le"] @ eta_trim
            u_tip_te = phi_monitors[f"{side}_wingtip_te"] @ eta_trim
            u_root_le = phi_monitors[f"{side}_wingroot_le"] @ eta_trim
            u_root_te = phi_monitors[f"{side}_wingroot_te"] @ eta_trim

            w_rel = float(u_tip[2] - u_root[2])  # BASIC +Z upward deflection relative to wing root
            # Nose-up elastic twist relative to wing root: positive when LE moves up relative to TE
            chord = tip_chord_vectors[idx] if tip_chord_vectors is not None else (tip_chords[idx], 0.)
            du = (u_tip_le-u_root_le) - (u_tip_te-u_root_te)
            twist_rad = math.radians(elastic_tip_twist_deg(du, chord))
            tip_metrics[f"{side}_w_tip_m"] = w_rel
            tip_metrics[f"{side}_twist_tip_deg"] = math.degrees(twist_rad)
            w_vals.append(abs(w_rel))
            twist_vals.append(abs(math.degrees(twist_rad)))
        max_w = max(w_vals)
        tip_metrics["max_abs_w_tip_m"] = max_w
        tip_metrics["J_S_k"] = max_w / max(float(b_half_ref_m), 1.0)
        tip_metrics["max_abs_twist_deg"] = max(twist_vals)

    return {
        "dC_el_alpha": dc_el[:, 0].tolist(),
        "dC_el_beta": dc_el[:, 1].tolist(),
        "dC_el_de": dc_el[:, 2].tolist(),
        "dC_el_da": dc_el[:, 3].tolist(),
        "dC_el_dr": dc_el[:, 4].tolist(),
        "dC_rig_caero_dr": dc_rig_caero[:, 4].tolist(),
        "eta_dr": float(eta_dr),
        "eta_dr_roll": float(eta_dr_roll),
        "eta_dr_caero": float(eta_dr_caero),
        "dC_rig_caero_alpha": dc_rig_caero[:, 0].tolist(),
        "dC_rig_caero_de": dc_rig_caero[:, 2].tolist(),
        "dC_rig_caero_da": dc_rig_caero[:, 3].tolist(),
        "eta_de": float(eta_de),
        "eta_da": float(eta_da),
        "eta_de_caero": float(eta_de_caero),
        "eta_da_caero": float(eta_da_caero),
        "delta_SM_el": float(delta_sm_el),
        "delta_x_np_m": float(delta_x_np_m),
        "q_div_pa": float(q_div_pa),
        "q_div_ratio": float(q_div_ratio),
        "eta_trim": eta_trim.tolist(),
        "tip": tip_metrics,
    }


def build_maneuver_nodal_forces(
    model: Any,
    aero_cache: dict[str, np.ndarray],
    *,
    mach: float,
    q_pa: float,
    n_z_trim: float,
    total_mass_kg: float,
    alpha_trim_rad: float,
    de_trim_rad: float,
    cl_caero_flex_per_rad: float,
    cl_de_caero_flex_per_rad: float,
    sref: float,
    maneuver_factor: float = MANEUVER_LOAD_FACTOR,
    gamma: float = GAMMA_AIR,
) -> dict[int, np.ndarray]:
    """Map coupled 2.5g maneuver lifting-surface & fuselage aerodynamic loads conservatively onto skin GRIDs.

    The 11 lifting surfaces carry their exact coupled aeroelastic lift share at the 2.5g maneuver state
    (using box-wise Van Dyke Piston Theory for Ma >= 6 or chord/span box-weighted CAERO lift for Ma <= 4),
    while the lifting fuselage skin carries the exact remaining balance L_fuse = 2.5*n_z*m*g - L_surfaces.
    """
    from scipy.spatial import cKDTree

    comp_to_pid = {
        "elev": 1, "fuselage": 2, "l_aileron": 3, "l_m_wing": 4, "l_tail": 5,
        "l_wing": 6, "r_aileron": 7, "r_m_wing": 8, "r_tail": 9, "r_wing": 10, "l_rudder": 11, "r_rudder": 12,
    }
    pid_nodes: dict[int, list[int]] = {pid: [] for pid in range(1, 13)}
    pid_seen: dict[int, set[int]] = {pid: set() for pid in range(1, 13)}
    for e in model.elements.values():
        if e.type == "CTRIA3" and e.pid in pid_seen:
            for nid in e.node_ids:
                nid_i = int(nid)
                if nid_i not in pid_seen[e.pid]:
                    pid_seen[e.pid].add(nid_i)
                    pid_nodes[e.pid].append(nid_i)
    pid_trees = {
        pid: (nids, cKDTree(np.array([model.nodes[n].xyz for n in nids], dtype=float)))
        for pid, nids in pid_nodes.items() if nids
    }

    centers = aero_cache["centers"]
    normals = aero_cache["normals"]
    areas = aero_cache["areas"]
    comps = [str(c) for c in aero_cache["components"]]
    d1 = aero_cache["D1JE_z51"] if mach > 1.0 else aero_cache["D1JE_dlm"]

    target_total_lift = float(maneuver_factor) * float(n_z_trim) * float(total_mass_kg) * 9.80665
    alpha_man = float(maneuver_factor) * float(alpha_trim_rad)
    de_man = float(maneuver_factor) * float(de_trim_rad)

    # Box-wise normal pressure weight on the 11 lifting surfaces
    _require(np.asarray(d1).shape == (len(centers), 3), "Expected three control downwash columns")
    n_boxes = len(centers)
    box_forces = np.zeros((n_boxes, 3), dtype=float)
    if mach >= 6.0:
        # 3rd-order Van Dyke local Piston Theory normal pressure at maneuver angle of attack
        m_inf = float(mach)
        a_local = np.clip(alpha_man + d1[:, 0] * de_man, -0.7, 0.7)
        cp_low = (2.0 / m_inf) * (a_local + 0.25 * (gamma + 1.0) * m_inf * a_local ** 2 + ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_local ** 3)
        cp_up_raw = (2.0 / m_inf) * (-a_local + 0.25 * (gamma + 1.0) * m_inf * a_local ** 2 - ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_local ** 3)
        cp_up = np.maximum(cp_up_raw, -2.0 / (gamma * m_inf ** 2))
        dcp = cp_low - cp_up
        box_forces = (float(q_pa) * dcp * areas)[:, None] * normals
    else:
        # Coupled CAERO lifting-surface load: total vertical force on 11 surfaces = q * Sref * (CL_a*alpha + CL_de*de)
        surf_lift_target = float(q_pa) * float(sref) * (float(cl_caero_flex_per_rad) * alpha_man + float(cl_de_caero_flex_per_rad) * de_man)
        surf_lift_target = max(0.25 * target_total_lift, min(0.95 * target_total_lift, surf_lift_target))
        # Weight each box by projected area * normal_z * (1 + control contribution)
        raw_w = areas * np.maximum(normals[:, 2], 0.05) * (alpha_man + 0.4 * d1[:, 0] * de_man)
        if np.sum(raw_w) <= 1e-9:
            raw_w = areas * np.maximum(normals[:, 2], 0.05)
        scale = surf_lift_target / float(np.sum(raw_w * normals[:, 2]))
        box_forces = (scale * raw_w)[:, None] * normals

    # Cap lifting-surface total Z force to [20%, 95%] of total 2.5g lift for physical lifting-body sharing
    surf_fz = float(np.sum(box_forces[:, 2]))
    if surf_fz > 0.95 * target_total_lift and surf_fz > 1.0:
        box_forces *= (0.95 * target_total_lift) / surf_fz
        surf_fz = 0.95 * target_total_lift

    forces_by_nid: dict[int, np.ndarray] = {}
    for b in range(n_boxes):
        pid = comp_to_pid.get(comps[b], 2)
        nids, tree = pid_trees[pid]
        k = min(4, len(nids))
        dists, idxs = tree.query(centers[b], k=k)
        dists = np.atleast_1d(dists)
        idxs = np.atleast_1d(idxs)
        w = 1.0 / np.maximum(dists, 1e-4)
        w /= w.sum()
        fb = box_forces[b]
        for wi, idx in zip(w, idxs):
            nid = nids[int(idx)]
            if nid not in forces_by_nid:
                forces_by_nid[nid] = np.zeros(3, dtype=float)
            forces_by_nid[nid] += wi * fb

    # Distribute remaining lifting-body share uniformly over lower fuselage skin nodes (z <= median z)
    rem_fz = target_total_lift - surf_fz
    if abs(rem_fz) > 1.0:
        f_nids = pid_nodes[2]
        zs = np.array([model.nodes[n].xyz[2] for n in f_nids], dtype=float)
        z_med = float(np.median(zs))
        lower_f = [n for n, z in zip(f_nids, zs) if z <= z_med]
        fz_each = rem_fz / max(len(lower_f), 1)
        for nid in lower_f:
            if nid not in forces_by_nid:
                forces_by_nid[nid] = np.zeros(3, dtype=float)
            forces_by_nid[nid][2] += fz_each

    return forces_by_nid


def prepare_sol101_maneuver_stress_deck(
    case_dir: str | Path,
    structure_include_rel: str,
    model: Any,
    subcase_nodal_forces: list[dict[str, Any]],
    *,
    uses_nsm_19103: bool,
) -> Path:
    """Write a single multi-subcase SOL 101 inertia-relief (PARAM,INREL,-2) deck for 5-Mach 2.5g stress recovery.

    Because thermal E(Ma) scales stiffness linearly while stress under prescribed loads in a linear-elastic
    statically determinate/inertia-relief shell is invariant to uniform E scaling (and displacements scale by 1/e_ratio!),
    ALL 5 Mach subcases can be solved in ONE stiffness decomposition at E0 = 70 GPa!
    """
    cdir = Path(case_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    bulk = new_bulk_model()
    for key, val in (("POST", -1), ("GRDPNT", 0), ("COUPMASS", 1), ("INREL", -2), ("AUTOSPC", "YES")):
        bulk.add_param(key, [val])

    subcase_blocks = []
    for idx, sc in enumerate(subcase_nodal_forces, start=1):
        sid = 100 + idx
        forces_by_nid: dict[int, np.ndarray] = sc["forces_by_nid"]
        for nid, fvec in sorted(forces_by_nid.items()):
            mag = float(np.linalg.norm(fvec))
            if mag > 1e-9:
                bulk.add_force(sid, int(nid), 1.0, [float(fvec[0]), float(fvec[1]), float(fvec[2])], cid=0)
        subcase_blocks.append(
            f"SUBCASE {idx}\n"
            f"  LABEL = {sc['label']}\n"
            f"  LOAD = {sid}\n"
            f"  DISPLACEMENT(PLOT) = ALL\n"
            f"  STRESS(PLOT) = ALL\n"
        )

    write_bulk_include(bulk, cdir / "sol101_loads.bdf", size=16, is_double=True)
    nsm_line = "NSM = 19103\n" if uses_nsm_19103 else ""
    deck = (
        "SOL 101\n"
        "CEND\n"
        "TITLE = CH4 5-MACH 2.5G MANEUVER INERTIA-RELIEF STRESS RECOVERY\n"
        "ECHO = NONE\n"
        f"{nsm_line}"
        + "".join(subcase_blocks)
        + "BEGIN BULK\n"
        + f"INCLUDE '{structure_include_rel}'\n"
        + "INCLUDE 'sol101_loads.bdf'\n"
        + "ENDDATA\n"
    )
    return _write_text(cdir / "main_sol101.bdf", deck)


def parse_sol101_stress_and_tip(
    op2_path: str | Path,
    monitors: dict[str, Any],
    e_ratios: list[float],
    exclude_pids: set[int] | None = None,
    eid_to_pid: dict[int, int] | None = None,
) -> list[dict[str, Any]]:
    """Extract exact CTRIA3 peak von Mises stresses (top/bottom fibers) and scaled tip deflections per subcase."""
    op2 = read_op2(
        str(op2_path),
        include_results=["displacements", "stress.ctria3_stress", "stress.cbeam_stress"],
        build_dataframe=False,
        debug=False,
    )
    results = []
    subcases = sorted(op2.displacements.keys())
    for idx, sc_id in enumerate(subcases):
        e_rat = float(e_ratios[idx]) if idx < len(e_ratios) else 1.0
        disp_tab = op2.displacements[sc_id]
        lookup = {int(n): i for i, (n, kind) in enumerate(disp_tab.node_gridtype) if kind == 1}
        u_all = np.asarray(disp_tab.data[0], dtype=float) / e_rat  # scale displacement by E0 / E(Ma)

        tip_info = {}
        w_abs, tw_abs = [], []
        for side in ("left", "right"):
            w_rel = float(u_all[lookup[monitors[f"{side}_wingtip"]["grid_id"]], 2]
                          - u_all[lookup[monitors[f"{side}_wingroot"]["grid_id"]], 2])
            du = (u_all[lookup[monitors[f"{side}_wingtip_le"]["grid_id"]], :3] - u_all[lookup[monitors[f"{side}_wingroot_le"]["grid_id"]], :3]
                  - u_all[lookup[monitors[f"{side}_wingtip_te"]["grid_id"]], :3] + u_all[lookup[monitors[f"{side}_wingroot_te"]["grid_id"]], :3])
            tw_deg = elastic_tip_twist_deg(du, monitors[f"{side}_tip_chord_xz_m"])
            tip_info[f"{side}_w_tip_m"] = w_rel
            tip_info[f"{side}_twist_tip_deg"] = tw_deg
            w_abs.append(abs(w_rel))
            tw_abs.append(abs(tw_deg))

        # CTRIA3 von Mises stress (column 7 in pyNastran CTRIA3 stress table)
        vm_max = 0.0
        vm_p995 = 0.0
        vm_by_pid: dict[int, float] = {}
        if sc_id in op2.op2_results.stress.ctria3_stress:
            st = op2.op2_results.stress.ctria3_stress[sc_id]
            vm_raw = np.abs(np.asarray(st.data[0, :, 7], dtype=float))
            eids = np.asarray(st.element_node[:, 0], dtype=int)
            if eid_to_pid:
                valid_mask = np.ones(len(eids), dtype=bool)
                for i, eid in enumerate(eids):
                    pid = eid_to_pid.get(int(eid), -1)
                    if exclude_pids and pid in exclude_pids:
                        valid_mask[i] = False
                    else:
                        v = float(vm_raw[i])
                        if v > vm_by_pid.get(pid, 0.0):
                            vm_by_pid[pid] = v
                vm_valid = vm_raw[valid_mask]
            else:
                vm_valid = vm_raw
            if len(vm_valid):
                vm_max = float(np.max(vm_valid))
                vm_p995 = float(np.percentile(vm_valid, 99.5))

        results.append(
            {
                "subcase": int(sc_id),
                "e_ratio": e_rat,
                "max_abs_w_tip_m": max(w_abs) if w_abs else 0.0,
                "max_abs_twist_deg": max(tw_abs) if tw_abs else 0.0,
                "vm_max_pa": vm_max,
                "vm_p995_pa": vm_p995,
                "vm_by_pid_mpa": {str(k): round(v / 1e6, 3) for k, v in sorted(vm_by_pid.items())},
                "tip": tip_info,
            }
        )
    return results


def parse_sol144_f06_summary(f06_path: str | Path) -> dict[str, Any]:
    """Parse native MSC Nastran SOL 144 F06 trim variables, derivatives, and completion check."""
    text = Path(f06_path).read_text(encoding="utf-8", errors="replace")
    has_end = "END OF JOB" in text
    has_fatal = "FATAL MESSAGE" in text.upper()
    mass = native_mass_properties_f06(f06_path) if has_end and not has_fatal else {}

    # Extract TRIM solution values (ANGLEA, ELEV) per subcase
    trim_blocks = []
    for match in re.finditer(
        r"AEROSTATIC STABILITY DERIVATIVES.*?SUBCASE\s+(\d+)|AEROELASTIC TRIM VARIABLES(.*?)(?:\n\s*\n|\f)",
        text,
        re.S,
    ):
        if match.group(2):
            vals = {}
            for line in match.group(2).splitlines():
                m = re.search(r"\b(ANGLEA|ELEV|AIL|URDD3|PITCH)\b\s+\S+\s+([+-]?\d+\.\d+E[+-]\d+)", line)
                if m:
                    vals[m.group(1)] = float(m.group(2))
            if vals:
                trim_blocks.append(vals)

    # Extract stability derivatives (rigid & elastic) printed by Nastran SOL 144
    deriv_tables = []
    for m in re.finditer(
        r"INTERCEPT\s+([+-]?\d+\.\d+E[+-]\d+).*?ANGLEA\s+([+-]?\d+\.\d+E[+-]\d+)",
        text,
        re.S,
    ):
        deriv_tables.append({"intercept": float(m.group(1)), "anglea": float(m.group(2))})

    return {
        "end_of_job": has_end,
        "has_fatal": has_fatal,
        "native_mass": mass,
        "trim_blocks": trim_blocks,
    }


def read_op4_numpy(op4_path):
    """Read 32-bit-word OP4 ASCII/binary dense or sparse real/complex matrices.

    No pyNastran/SciPy dependency; binary Fortran records may be little/big
    endian. ASCII E/D formats and small/big sparse row markers are supported.
    Malformed records, unsupported headers, bounds and nonfinite data fail closed.
    """
    import re
    import struct
    import numpy as np
    from pathlib import Path

    def fail(message):
        raise ValueError(f"Invalid OP4 {op4_path}: {message}")

    def put(a, col, row, values, kind):
        v = np.asarray(values, dtype=float)
        if kind in (3, 4):
            if len(v) % 2:
                fail("unpaired complex values")
            v = v[::2] + 1j*v[1::2]
        if not (1 <= col <= a.shape[1] and 1 <= row <= a.shape[0] and row-1+len(v) <= a.shape[0]):
            fail("matrix bounds")
        a[row-1:row-1+len(v), col-1] = v

    matrices = {}
    with Path(op4_path).open("rb") as stream:
        first = stream.read(4)
        stream.seek(0)
        endian = next((e for e in ("<", ">") if len(first) == 4 and struct.unpack(e+"i", first)[0] == 24), None)
        if endian:
            def record():
                marker = stream.read(4)
                if not marker:
                    return None
                if len(marker) != 4:
                    fail("truncated record")
                n = struct.unpack(endian+"i", marker)[0]
                if n < 0 or n > 2**30:
                    fail("record length")
                block, tail = stream.read(n), stream.read(4)
                if len(block) != n or tail != marker:
                    fail("Fortran record length mismatch")
                return block
            while True:
                header = record()
                if header is None:
                    break
                if len(header) != 24:
                    fail("expected 24-byte matrix header")
                nc, nr, form, kind, raw_name = struct.unpack(endian+"4i8s", header)
                if nc <= 0 or nr == 0 or kind not in (1, 2, 3, 4):
                    fail("matrix header")
                big = nr < 0 or nr > 65535
                a = np.zeros((abs(nr), nc), dtype=complex if kind > 2 else float)
                dtype = np.dtype(endian + ("f4" if kind in (1, 3) else "f8"))
                word_scalar = dtype.itemsize//4
                while True:
                    block = record()
                    if block is None or len(block) < 12:
                        fail("missing column/trailer")
                    col, row, words = struct.unpack(endian+"3i", block[:12])
                    if col == nc+1:
                        break
                    data = block[12:]
                    if words < 0 or len(data) != words*4:
                        fail("column word count")
                    if row:
                        put(a, col, row, np.frombuffer(data, dtype=dtype), kind)
                    else:
                        offset = 0
                        while offset < len(data):
                            if big:
                                count, row = struct.unpack(endian+"2i", data[offset:offset+8]); offset += 8
                                words_run = count-1
                            else:
                                packed = struct.unpack(endian+"i", data[offset:offset+4])[0]; offset += 4
                                words_run, row = packed//65536-1, packed % 65536
                            if words_run <= 0 or words_run % word_scalar:
                                fail("sparse row count")
                            end = offset + words_run*4
                            put(a, col, row, np.frombuffer(data[offset:end], dtype=dtype), kind)
                            offset = end
                name = raw_name.decode("ascii").strip()
                if not np.isfinite(a).all() or name in matrices:
                    fail("nonfinite or duplicate matrix")
                matrices[name] = a
        else:
            import io
            text = io.TextIOWrapper(stream, encoding="ascii")
            digit_mask = bytes.maketrans(b"123456789+-", b"000000000  ")
            numeric_field = re.compile(rb"(?: *[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:E[+-]?\d+)? *\|)+\Z")
            while True:
                header = text.readline()
                if not header:
                    break
                if not header.strip():
                    continue
                try:
                    nc, nr, form, kind = [int(header[i:i+8]) for i in range(0, 32, 8)]
                    name = header[32:40].strip()
                    fmt = re.search(r"(\d+)[ED](\d+)\.(\d+)", header[40:], re.I)
                    per_line, width, precision = map(int, fmt.groups())
                except (ValueError, AttributeError):
                    fail("ASCII header")
                if nc <= 0 or nr == 0 or kind not in (1, 2, 3, 4) or width < 1 or per_line < 1:
                    fail("matrix header")
                canonical_field = b" 0." + b"0"*precision + b"E 00" if width == precision+7 else None
                big = nr < 0 or nr > 65535
                a = np.zeros((abs(nr), nc), dtype=complex if kind > 2 else float)
                col = row = 0
                sparse = False

                def read_values(expected):
                    components = 2 if kind in (3, 4) else 1
                    if expected % components or row < 1 or row-1+expected//components > abs(nr):
                        fail("matrix bounds")
                    start = text.tell()
                    full, rest = divmod(expected, per_line)
                    full_size = full*(per_line*width+1)
                    raw = text.read(full_size+(rest*width+1 if rest else 0))
                    data = raw.encode("ascii")
                    regular = len(data) == full_size+(rest*width+1 if rest else 0)
                    if full and regular:
                        regular = bool(np.all(np.frombuffer(data[:full_size], dtype=np.uint8).reshape(full,-1)[:,-1] == 10))
                    if rest and regular:
                        regular = data[-1:] == b"\n"
                    if regular:
                        buf = data.replace(b"\n", b"")
                    else:
                        # Nonstandard shorter lines still obey the declared field width.
                        text.seek(start)
                        chunks, count = [], 0
                        while count < expected:
                            line = text.readline()
                            if not line or not any(c in line for c in ".EDed"):
                                fail("ASCII numeric field")
                            body = line.rstrip()
                            fields_in_line = (len(body)+width-1)//width
                            if not 1 <= fields_in_line <= per_line:
                                fail("ASCII numeric field")
                            chunks.append(body.ljust(fields_in_line*width))
                            count += fields_in_line
                        if count != expected:
                            fail("ASCII numeric field")
                        buf = "".join(chunks).encode("ascii")
                    buf = buf.replace(b"D", b"E").replace(b"d", b"E").replace(b"e", b"E")
                    if len(buf) != expected*width:
                        fail("ASCII numeric field")
                    fields = np.frombuffer(buf, dtype=np.uint8).reshape(-1, width)
                    separated = np.empty((expected, width+1), dtype=np.uint8)
                    if fields.shape[0] != expected:
                        fail("ASCII numeric field")
                    separated[:, :width] = fields
                    # C-level byte masking validates every canonical field without a regex loop.
                    if canonical_field is not None and buf.translate(digit_mask) == canonical_field*expected:
                        separated[:, width] = ord(" ")
                        buf = separated.tobytes()
                    else:
                        separated[:, width] = ord("|")
                        buf = separated.tobytes()
                        if numeric_field.fullmatch(buf) is None:
                            fail("ASCII numeric field")
                        buf = buf.replace(b"|", b" ")
                    values = np.fromstring(buf, dtype=float, sep=" ", count=expected)
                    if values.size != expected or not np.isfinite(values).all():
                        fail("ASCII numeric field")
                    put(a, col, row, values, kind)

                while True:
                    line = text.readline()
                    if not line:
                        fail("missing ASCII trailer")
                    try:
                        fields = [int(x) for x in line.split()]
                    except ValueError:
                        fail("ASCII numeric field")
                    if len(fields) == 3:
                        col, row, words = fields
                        if col == nc+1:
                            terminal = text.readline()
                            try:
                                value = float(terminal.replace("D", "E").replace("d", "e"))
                            except ValueError:
                                fail("ASCII trailer")
                            if row != 1 or words != 1 or not np.isfinite(value):
                                fail("ASCII trailer")
                            break
                        if not (1 <= col <= nc and 0 <= row <= abs(nr) and words > 0):
                            fail("ASCII row marker")
                        sparse = row == 0
                        if not sparse:
                            read_values(words)
                    elif sparse and len(fields) == (2 if big else 1):
                        if big:
                            words_run, row = fields[0]-1, fields[1]
                        else:
                            words_run, row = fields[0]//65536-1, fields[0] % 65536
                        word_scalar = 2 if kind in (2, 4) else 1
                        if words_run <= 0 or words_run % word_scalar:
                            fail("ASCII row marker")
                        read_values(words_run//word_scalar)
                    else:
                        fail("ASCII row marker")
                if not np.isfinite(a).all() or name in matrices:
                    fail("nonfinite or duplicate matrix")
                matrices[name] = a
    return matrices


def compact_native_basis_op4(op4_path, out_npz_path, num_modes=36, n_ctrl=3):
    """Compact native MHH/KHH/PHDH/EPHI to NPZ; never delete the input here.

    num_modes counts six rigid plus elastic modes; n_ctrl=3 maps ELEV/AIL/RUDDER.
    Preserve every EPOINT row index and up to 2048 uniformly spaced structural
    PHDH rows used by the SOL103/SOL145 alignment. Atomic replace only after
    matrix shapes, finite values, EPOINT isolation and rank are verified.
    """
    import numpy as np
    from pathlib import Path
    basis = read_op4_numpy(op4_path)
    n = int(num_modes)
    nc = int(n_ctrl)
    m, k, p, e = (np.real_if_close(basis[key]) for key in ("MHH", "KHH", "PHDH", "EPHI"))
    if (m.shape != (n+nc, n+nc) or k.shape != m.shape or
            e.shape != (nc, n+nc) or p.ndim != 2 or p.shape[1] != n+nc or
            any(np.iscomplexobj(x) or not np.isfinite(x).all() for x in (m, k, p, e))):
        raise ValueError("Invalid native basis shapes/values")
    erows = np.flatnonzero(np.any(np.abs(p[:, n:]) > 1e-10, axis=1))
    if len(erows) != nc or np.linalg.matrix_rank(e[:, n:]) != nc or not np.allclose(p[erows], e, atol=1e-10, rtol=1e-8):
        raise ValueError("Invalid native EPOINT rows/EPHI")
    structural = np.delete(p[:, :n], erows, axis=0)
    if not len(structural):
        raise ValueError("Empty structural PHDH")
    idx = np.linspace(0, len(structural)-1, min(2048, len(structural)), dtype=int)
    output = Path(out_npz_path)
    tmp = output.with_name(output.name + ".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, MHH=m, KHH=k, EPHI=e, erows=erows,
                            n_struct_rows=len(structural), sample_idx=idx, phdh_sample=structural[idx],
                            num_modes=n, n_ctrl=nc)
    with np.load(tmp, allow_pickle=False) as check:
        if check["phdh_sample"].shape != (len(idx), n):
            raise ValueError("Compact basis verification failed")
    tmp.replace(output)
    return output
