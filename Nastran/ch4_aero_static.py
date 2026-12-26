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
    BASE_STRUCTURE_CONFIG, BASE_KNEE_MSH, CH3_SURROGATES_MAT, CH4_V2_OUTPUT_ROOT, FLUENT_16_CSV, SCULPTOR_SOURCE_DIR,
    CAERO_SUBDIVISION_DEFAULT,
    ELASTIC_MODES_KEEP,
    EPOINT_IDS,
    FLIGHT_CONDITIONS,
    FLIGHT_CONDITIONS_V2,
    MANEUVER_LOAD_FACTOR,
    SOL103_NUM_MODES,
)
from Nastran.ch4_structure import T_FRD, mirror_node_lookup
from Nastran.flutter_speed import cache_key_scale
from Nastran.pynastran_adapter import new_bulk_model, read_bdf_no_xref, render_bulk_data_lines, write_bulk_include
from Nastran.structure_native import native_mass_properties_f06
from Nastran.wide_mach_native import read_matrices

GAMMA_AIR = 1.4
LIFTING_SURFACES = ("l_wing", "r_wing", "l_m_wing", "r_m_wing", "l_aileron", "r_aileron", "l_tail", "r_tail", "elev", "l_rudder", "r_rudder")
VTAIL_COMPONENTS = frozenset({"l_tail", "r_tail", "l_rudder", "r_rudder"})
COMP_SKIN_PID_MAP: dict[str, tuple[int, ...]] = {
    "elev": (1, 2),
    "l_aileron": (3, 6),
    "r_aileron": (7, 10),
    "l_m_wing": (4, 6),
    "r_m_wing": (8, 10),
    "l_wing": (3, 4, 6, 2),
    "r_wing": (7, 8, 10, 2),
    "l_tail": (5, 11, 2),
    "r_tail": (9, 12, 2),
    "l_rudder": (5, 11),
    "r_rudder": (9, 12),
}
# Read-only Step 3 v2 Fluent 24.1 12-zone wall-force anchor (M00_ref REF state, de=0) for Ma <= 4 wing-body interference
FLUENT_1G_LIFT_SHARE_JSON = CH4_V2_OUTPUT_ROOT / "step3_baseline_verify" / "fluent_1g_lift_share.json"
M00_SREF_REF_M2 = 78.970703
# Fallback M00_ref Fluent 1g wall-force & CAERO1 sub3 rigid CZ_alpha anchors:
# mach -> (fc_key, alpha_ref_deg, fluent_surf_fz_N, fluent_surf_fz_fraction, m00_caero_cz_alpha_ref)
DEFAULT_FLUENT_CAERO_INTERF_REF: dict[float, tuple[str, float, float, float, float]] = {
    0.6: ("Ma0p6", 4.540418788791342, 261528.02706, 0.7519783184520638, -1.619805),
    1.4: ("Ma1p4", 3.3956515282882553, 382494.03499, 0.7437481186596733, -1.885428),
    4.0: ("Ma4p0", 11.994155847358527, 283931.4258, 0.5815982292257582, -0.976562),
}
AEROS_FRD_RCSID = 26800001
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


def _caero_2d_coords(p1: np.ndarray, p4: np.ndarray, xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points onto CAERO1 plane (u along +x chord, v along orthogonal span)."""
    p1 = np.asarray(p1, dtype=float)
    p4 = np.asarray(p4, dtype=float)
    pts = np.asarray(xyz, dtype=float)
    e1 = np.array([1.0, 0.0, 0.0], dtype=float)
    v = p4 - p1
    v_orth = v - float(np.dot(v, e1)) * e1
    e2 = v_orth / float(np.linalg.norm(v_orth))
    en = np.cross(e1, e2)
    rel = pts - p1[None, :]
    uv = np.column_stack([rel @ e1, rel @ e2])
    plane_dist = rel @ en
    return uv, plane_dist


def _dedup_spline_nodes_2d(
    p1: np.ndarray,
    p4: np.ndarray,
    node_ids: list[int],
    struct_model: Any,
    *,
    min_2d_dist: float = 5e-3,
) -> list[int]:
    """Deterministically deduplicate coincident upper/lower skin nodes on a CAERO1 plane."""
    unique_ids = sorted({int(n) for n in node_ids})
    if len(unique_ids) <= 1:
        return unique_ids
    xyz = np.asarray([struct_model.nodes[n].xyz for n in unique_ids], dtype=float)
    uv, pdist = _caero_2d_coords(p1, p4, xyz)
    order = sorted(range(len(unique_ids)), key=lambda i: (abs(float(pdist[i])), -float(xyz[i, 2]), unique_ids[i]))
    kept_uv: list[np.ndarray] = []
    kept_ids: list[int] = []
    for i in order:
        if all(float(np.linalg.norm(uv[i] - prev)) >= min_2d_dist for prev in kept_uv):
            kept_uv.append(uv[i])
            kept_ids.append(unique_ids[i])
    return sorted(kept_ids)


def _check_ips_matrix_rcond(caero_card: Any, node_ids: list[int], struct_model: Any) -> tuple[float, float]:
    """Return (min_2d_dist_m, IPS_matrix_rcond) for a SPLINE1 set on its CAERO1 plane."""
    from scipy.spatial.distance import pdist

    xyz = np.asarray([struct_model.nodes[int(n)].xyz for n in node_ids], dtype=float)
    uv, _ = _caero_2d_coords(caero_card.p1, caero_card.p4, xyz)
    n = len(uv)
    if n < 3:
        return 0.0, 0.0
    d2d = pdist(uv)
    min_d = float(np.min(d2d)) if len(d2d) else 0.0
    diff = uv[:, None, :] - uv[None, :, :]
    r2 = np.sum(diff ** 2, axis=-1)
    kmat = np.where(r2 > 1e-30, r2 * np.log(np.maximum(r2, 1e-30)), 0.0)
    pmat = np.column_stack([np.ones(n), uv])
    mat = np.zeros((n + 3, n + 3), dtype=float)
    mat[:3, 3:] = pmat.T
    mat[3:, :3] = pmat
    mat[3:, 3:] = kmat
    sv = np.linalg.svd(mat, compute_uv=False)
    rcond = float(sv[-1] / sv[0]) if sv[0] > 0.0 else 0.0
    return min_d, rcond


def build_symmetric_aero_model_for_case(
    surface_msh: str | Path,
    symmetric_structure_bdf: str | Path,
    out_dir: str | Path,
    *,
    sref: float,
    cref: float,
    bref: float,
    cg_m: list[float] | tuple[float, float, float],
    subdivision: int = CAERO_SUBDIVISION_DEFAULT,
    geometry_config: str | Path = BASE_STRUCTURE_CONFIG,
) -> dict[str, Any]:
    """Generate strictly y=0 mirror-symmetric 11-surface aero.bdf and cache bound onto a symmetrized structure.bdf."""
    from collections import defaultdict
    from scipy.spatial import cKDTree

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
    struct = read_bdf_no_xref(symmetric_structure_bdf, punch=True)
    mirror_map = mirror_node_lookup(struct, tol_m=1e-6)
    rbe_refs = {int(r.refgrid) for r in struct.rigid_elements.values()}

    # Build clean un-subdivided CAERO strips from surface mesh (to obtain left strips + elev + spline coords)
    caero_raw = build_caero_model(mesh, cfg, SimpleNamespace(center_of_gravity_xyz=tuple(float(v) for v in cg_m)))
    _require(len({p.component_name for p in caero_raw.patches}) == 11, "Expected 11 lifting surfaces.")
    cleaning = _prepare_clean_caero_patches(caero_raw, cfg, 1)

    mesh_nid_xyz = {int(n.structural_nid): np.asarray(n.xyz, dtype=float) for n in mesh.nodes}
    pid_nodes: dict[int, set[int]] = defaultdict(set)
    for elem in struct.elements.values():
        if elem.type == "CTRIA3" and int(elem.pid) <= 12:
            for n in elem.node_ids:
                ni = int(n)
                if ni not in rbe_refs:
                    pid_nodes[int(elem.pid)].add(ni)
    all_skin = sorted({n for s in pid_nodes.values() for n in s})
    all_skin_tree = cKDTree(np.asarray([struct.nodes[n].xyz for n in all_skin], dtype=float))

    def bind_coords(comp: str, pts: list[np.ndarray]) -> list[int]:
        allowed_pids = COMP_SKIN_PID_MAP[comp]
        pool = sorted({n for p in allowed_pids for n in pid_nodes.get(p, set())})
        pool_tree = cKDTree(np.asarray([struct.nodes[n].xyz for n in pool], dtype=float))
        chosen: set[int] = set()
        for pt in pts:
            d, idx = pool_tree.query(pt, k=1)
            if float(d) > 0.25:
                _, gidx = all_skin_tree.query(pt, k=1)
                chosen.add(all_skin[int(gidx)])
            else:
                chosen.add(pool[int(idx)])
        return sorted(chosen)

    def patch_raw_points(p: Any) -> list[np.ndarray]:
        raw_ids = caero_raw.spline_structural_nodes.get(p.set_id) or caero_raw.spline_structural_nodes.get(p.spline_id) or []
        return [mesh_nid_xyz[int(nid)] for nid in raw_ids if int(nid) in mesh_nid_xyz]

    model = new_bulk_model()
    model.add_paero1(1)
    # FRD aerodynamic reference frame centered at the symmetric CG (y=0 exact):
    # +X_FRD = -X_BASIC (forward), +Y_FRD = +Y_BASIC (starboard), +Z_FRD = -Z_BASIC (down).
    cg_x, cg_z = float(cg_m[0]), float(cg_m[2])
    rcsid = int(getattr(caero_raw, "aeros_rcsid", 0) or AEROS_FRD_RCSID)
    model.add_cord2r(
        rcsid,
        origin=[cg_x, 0.0, cg_z],
        zaxis=[cg_x, 0.0, cg_z - 1.0],
        xzplane=[cg_x - 1.0, 0.0, cg_z],
        rid=0,
    )
    model.add_aeros(float(cref), float(bref), float(sref), acsid=0, rcsid=rcsid)

    specs: list[tuple[str, np.ndarray, np.ndarray, float, float, int, int, list[int]]] = []
    sub = int(subdivision)
    _require(sub >= 1, "subdivision must be >= 1")
    span_target = float(cfg.caero1_target_span_length)
    chord_target = float(cfg.caero1_target_chord_length)

    for p in caero_raw.patches:
        comp = p.component_name
        # Quantize to 0.1 mm (4 decimals) so pyNastran's 8-char CAERO1 writer serializes +/-y identically
        p1 = np.round(np.asarray(p.p1, dtype=float), 4)
        p4 = np.round(np.asarray(p.p4, dtype=float), 4)
        x12 = round(float(p.x12), 4)
        x43 = round(float(p.x43), 4)
        pts = patch_raw_points(p)
        # Match _subdivide_caero bounded-multiplier refinement so sub3 (~2058 boxes) / sub4 (~3342 boxes)
        # preserve ZONA51 Ma=1.4 Mach-box aspect ratios (beta*dy/dx > 1.0 on wing/m_wing/aileron).
        nspan_base = max(1, int(getattr(p, "nspan", 1)))
        nchord_base = max(1, int(getattr(p, "nchord", 1)))
        if comp.startswith("l_"):
            if p1[1] > p4[1]:
                p1, p4, x12, x43 = p4, p1, x43, x12
            span = float(np.linalg.norm(p4 - p1))
            avg_chord = 0.5 * (x12 + x43)
            k_span = min(sub, max(1, int(math.ceil((span / nspan_base) / (span_target / sub)))))
            k_chord = min(sub, max(1, int(math.ceil((avg_chord / nchord_base) / (chord_target / sub)))))
            nspan = nspan_base * k_span
            nchord = nchord_base * k_chord
            l_nodes = bind_coords(comp, pts)
            l_filtered = [n for n in l_nodes if struct.nodes[n].xyz[1] <= 1e-6]
            if len(l_filtered) >= 3:
                l_nodes = sorted(set(l_filtered))
            l_nodes = _dedup_spline_nodes_2d(p1, p4, l_nodes, struct, min_2d_dist=5e-3)
            specs.append((comp, p1.copy(), p4.copy(), x12, x43, nspan, nchord, l_nodes))
            r_comp = "r_" + comp[2:]
            mp1 = p4 * np.array([1.0, -1.0, 1.0])
            mp4 = p1 * np.array([1.0, -1.0, 1.0])
            r_nodes = sorted({mirror_map[n] for n in l_nodes})
            specs.append((r_comp, mp1, mp4, x43, x12, nspan, nchord, r_nodes))
        elif comp == "elev":
            xm = round(0.5 * (p1[0] + p4[0]), 4)
            ym = round(0.5 * (abs(p1[1]) + abs(p4[1])), 4)
            zm = round(0.5 * (p1[2] + p4[2]), 4)
            cm = round(0.5 * (x12 + x43), 4)
            ep1 = np.array([xm, -ym, zm], dtype=float)
            ep4 = np.array([xm, ym, zm], dtype=float)
            span = 2.0 * ym
            k_span = min(sub, max(1, int(math.ceil((span / nspan_base) / (span_target / sub)))))
            k_chord = min(sub, max(1, int(math.ceil((cm / nchord_base) / (chord_target / sub)))))
            nspan = max(2, nspan_base * k_span)
            if nspan % 2 == 1:
                nspan += 1
            nchord = max(1, nchord_base * k_chord)
            raw_nodes = bind_coords(comp, pts)
            left_side = sorted({
                n if struct.nodes[n].xyz[1] <= 1e-6 else mirror_map[n]
                for n in raw_nodes
            })
            left_side = [
                n for n in left_side
                if abs(float(struct.nodes[n].xyz[1])) < 1e-9 or abs(float(struct.nodes[n].xyz[1])) >= 2.5e-3
            ]
            dedup_left = _dedup_spline_nodes_2d(ep1, ep4, left_side, struct, min_2d_dist=5e-3)
            sym_nodes = sorted(set(dedup_left) | {mirror_map[n] for n in dedup_left})
            specs.append((comp, ep1, ep4, cm, cm, nspan, nchord, sym_nodes))

    patches = []
    next_id = int(cfg.caero_id_offset)
    box_comp: dict[int, str] = {}
    for idx, (comp, a, b, ca, cb, nspan, nchord, set_nodes) in enumerate(specs):
        eid = next_id
        count = nspan * nchord
        next_id += count
        model.add_caero1(eid, 1, 1, a, ca, b, cb, nspan=nspan, nchord=nchord)
        sid = 24000001 + idx
        model.add_set1(sid, set_nodes)
        model.add_spline1(25000001 + idx, eid, eid, eid + count - 1, sid, dz=0.0)
        patch = SimpleNamespace(
            eid=eid, p1=a, p4=b, x12=ca, x43=cb,
            nspan=nspan, nchord=nchord, component_name=comp,
            box_ids=list(range(eid, eid + count)),
        )
        patches.append(patch)
        for bid in patch.box_ids:
            box_comp[bid] = comp

    aero_path = out / "aero.bdf"
    _write_text(aero_path, "".join(render_bulk_data_lines(model, size=16, is_double=True)))
    aero_bdf = read_bdf_no_xref(aero_path, punch=True)
    caero_sym = SimpleNamespace(patches=patches)
    _require({p.component_name for p in patches} == set(LIFTING_SURFACES), "Symmetric CAERO missing lifting surfaces.")

    d1_dlm, d2_dlm, ids, defs_dlm = compute_control_downwash(caero_sym, aero_bdf, cref, 0.75)
    d1_z51, d2_z51, ids_z, defs_z51 = compute_control_downwash(caero_sym, aero_bdf, cref, 0.95)
    _require(ids == ids_z, "Box ID mismatch between symmetric DLM and ZONA51 downwash.")

    geom = box_geometry(aero_bdf)
    centers = np.array([geom[b]["corners"].mean(axis=0) for b in ids], dtype=float)
    normals = np.array([-geom[b]["normal"] for b in ids], dtype=float)
    areas = np.array([geom[b]["area"] for b in ids], dtype=float)
    comps = np.asarray([box_comp[b] for b in ids])

    # Hard symmetry & IPS conditioning audit
    area_symmetry: dict[str, dict[str, float]] = {}
    for base in ("wing", "m_wing", "aileron", "tail", "rudder"):
        la = float(areas[comps == f"l_{base}"].sum())
        ra = float(areas[comps == f"r_{base}"].sum())
        rel = abs(la - ra) / max(la, 1e-30)
        _require(rel < 1e-10, f"Symmetric CAERO {base} area asymmetry: L={la}, R={ra}")
        area_symmetry[base] = {"left_m2": la, "right_m2": ra, "rel_diff": rel}

    min_2d_dist = float("inf")
    min_ips_rcond = float("inf")
    set_counts: dict[str, set[int]] = defaultdict(set)
    for eid, sp in sorted(aero_bdf.splines.items()):
        sids = [int(n) for n in aero_bdf.sets[sp.setg].ids]
        set_counts[box_comp[sp.caero]].update(sids)
        md, rc = _check_ips_matrix_rcond(aero_bdf.caeros[sp.caero], sids, struct)
        _require(md >= 4.9e-3, f"Symmetric SPLINE {eid} ({box_comp[sp.caero]}) 2D dist too small: {md:.3e}")
        _require(rc >= 1e-9, f"Symmetric SPLINE {eid} ({box_comp[sp.caero]}) IPS ill-conditioned: rcond={rc:.3e}")
        min_2d_dist = min(min_2d_dist, md)
        min_ips_rcond = min(min_ips_rcond, rc)
    for base in ("wing", "m_wing", "aileron", "tail", "rudder"):
        _require(
            {mirror_map[n] for n in set_counts[f"l_{base}"]} == set_counts[f"r_{base}"],
            f"Symmetric SET1 mirror mismatch on {base}",
        )
    _require({mirror_map[n] for n in set_counts["elev"]} == set_counts["elev"], "Symmetric elev SET1 not mirror-closed.")

    np.savez_compressed(
        out / "aero_geometry_cache.npz",
        box_ids=np.asarray(ids, dtype=int),
        centers=centers,
        normals=normals,
        areas=areas,
        components=comps,
        D1JE_dlm=d1_dlm,
        D2JE_dlm=d2_dlm,
        D1JE_z51=d1_z51,
        D2JE_z51=d2_z51,
    )
    beta_ma14 = math.sqrt(1.4 ** 2 - 1.0)
    box_aspect_audit: dict[str, dict[str, float]] = {}
    for p in patches:
        sp_len = float(np.linalg.norm(np.asarray(p.p4, dtype=float) - np.asarray(p.p1, dtype=float)))
        dy = sp_len / max(int(p.nspan), 1)
        dx = 0.5 * (float(p.x12) + float(p.x43)) / max(int(p.nchord), 1)
        ar = dy / max(dx, 1e-12)
        rec = box_aspect_audit.setdefault(
            p.component_name,
            {"min_dy_over_dx": float("inf"), "max_dy_over_dx": 0.0, "min_beta14_dy_over_dx": float("inf")},
        )
        rec["min_dy_over_dx"] = min(rec["min_dy_over_dx"], ar)
        rec["max_dy_over_dx"] = max(rec["max_dy_over_dx"], ar)
        rec["min_beta14_dy_over_dx"] = min(rec["min_beta14_dy_over_dx"], beta_ma14 * ar)

    return {
        "aero_bdf": str(aero_path),
        "aeros_rcsid": int(rcsid),
        "box_count": len(ids),
        "patches": len(patches),
        "subdivision": sub,
        "cleaning": cleaning,
        "area_symmetry": area_symmetry,
        "box_aspect_audit": box_aspect_audit,
        "min_spline_2d_dist_m": float(min_2d_dist),
        "min_ips_rcond": float(min_ips_rcond),
        "definitions_dlm": defs_dlm,
        "definitions_z51": defs_z51,
        "caero": caero_sym,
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


def prepare_sol144_2p5g_load_deck(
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
    n_z_trim: float = 1.0,
    maneuver_factor: float = MANEUVER_LOAD_FACTOR,
) -> Path:
    """Write native SOL 144 deck with 1g elastic trim (SC 1), 2.5g elastic trim (SC 2), and alpha=5 deg check (SC 3).

    Exports AEROF=ALL, APRES=ALL, GPFORCE=ALL, DISPLACEMENT=ALL, and STRESS=ALL for exact 2.5g cross-checks.
    """
    cdir = Path(case_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    struct = read_bdf_no_xref((cdir / structure_include_rel).resolve(), punch=True)

    refs = {int(r.refgrid) for r in struct.rigid_elements.values()}
    frame_nodes = sorted(
        {
            int(n)
            for e in struct.elements.values()
            if e.type == "CBEAM" and e.pid in (13000005, 13000007)
            for n in e.node_ids
        }
        - refs
    )
    _require(len(frame_nodes) >= 10, "Insufficient independent fuselage frame nodes for 3-2-1 SUPORT1.")
    center_nodes = [n for n in frame_nodes if abs(struct.nodes[n].xyz[1]) < 0.25]
    nid_a = min(center_nodes, key=lambda n: abs(struct.nodes[n].xyz[1]) * 10.0 + abs(struct.nodes[n].xyz[0] - 6.614))
    nid_b = min(
        [n for n in center_nodes if n != nid_a],
        key=lambda n: abs(struct.nodes[n].xyz[1]) * 10.0 + abs(struct.nodes[n].xyz[0] - 25.854),
    )
    nid_c = min(
        [n for n in frame_nodes if struct.nodes[n].xyz[1] > 1.0 and n not in (nid_a, nid_b)],
        key=lambda n: abs(struct.nodes[n].xyz[0] - float(cg_m[0])) - 0.2 * struct.nodes[n].xyz[1],
    )

    bulk = new_bulk_model()
    for key, val in (("POST", -1), ("GRDPNT", 0), ("COUPMASS", 1), ("AESTOL", 1e-8), ("AESMAXIT", 100)):
        bulk.add_param(key, [val])
    bulk.add_suport1(1, [nid_a, nid_b, nid_c], ["123", "23", "3"])

    for aid, label in (
        (5001, "ANGLEA"), (5002, "SIDES"), (5003, "PITCH"), (5004, "ROLL"), (5005, "YAW"),
        (5006, "URDD1"), (5007, "URDD2"), (5008, "URDD3"), (5009, "URDD4"), (5010, "URDD5"), (5011, "URDD6"),
    ):
        bulk.add_aestat(aid, label)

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
            z_axis = np.cross(np.array([1.0, 0.0, 0.0]), y_axis)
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

    fixed_1g = [
        ("SIDES", 0.0), ("PITCH", 0.0), ("ROLL", 0.0), ("YAW", 0.0),
        ("URDD3", float(-n_z_trim * 9.80665)), ("URDD5", 0.0), ("AIL", 0.0), ("RUDDER", 0.0),
    ]
    fixed_2p5g = [
        ("SIDES", 0.0), ("PITCH", 0.0), ("ROLL", 0.0), ("YAW", 0.0),
        ("URDD3", float(-maneuver_factor * n_z_trim * 9.80665)), ("URDD5", 0.0), ("AIL", 0.0), ("RUDDER", 0.0),
    ]
    fixed_a5 = [
        ("ANGLEA", math.radians(5.0)), ("ELEV", 0.0), ("AIL", 0.0), ("RUDDER", 0.0),
        ("SIDES", 0.0), ("PITCH", 0.0), ("ROLL", 0.0), ("YAW", 0.0),
    ]
    bulk.add_trim(1, float(mach), float(q_pa), [k for k, _ in fixed_1g], [v for _, v in fixed_1g], aeqr=1.0)
    bulk.add_trim(2, float(mach), float(q_pa), [k for k, _ in fixed_2p5g], [v for _, v in fixed_2p5g], aeqr=1.0)
    bulk.add_trim(3, float(mach), float(q_pa), [k for k, _ in fixed_a5], [v for _, v in fixed_a5], aeqr=1.0)
    write_bulk_include(bulk, cdir / "sol144_2p5g_trim.bdf", size=16, is_double=True)

    struct_rel = structure_include_rel
    if abs(e_ratio - 1.0) > 1e-9:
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
        f"TITLE = CH4 V2 SOL144 1G_2P5G Ma={mach:.2f} e_ratio={e_ratio:.2f}\n"
        "ECHO = NONE\n"
        f"{nsm_line}"
        "SUPORT1 = 1\n"
        "AEROF = ALL\n"
        "APRES = ALL\n"
        "SUBCASE 1\n"
        "  LABEL = ELASTIC_1G_TRIM_AEQR1\n"
        "  TRIM = 1\n"
        "  DISPLACEMENT(PLOT) = ALL\n"
        "  STRESS(PLOT) = ALL\n"
        "  GPFORCE(PLOT) = ALL\n"
        "SUBCASE 2\n"
        "  LABEL = ELASTIC_2P5G_TRIM_AEQR1\n"
        "  TRIM = 2\n"
        "  DISPLACEMENT(PLOT) = ALL\n"
        "  STRESS(PLOT) = ALL\n"
        "  GPFORCE(PLOT) = ALL\n"
        "SUBCASE 3\n"
        "  LABEL = ELASTIC_ALPHA5_AEQR1\n"
        "  TRIM = 3\n"
        "  DISPLACEMENT(PLOT) = ALL\n"
        "BEGIN BULK\n"
        f"INCLUDE '{struct_rel}'\n"
        f"INCLUDE '{aero_include_rel}'\n"
        "INCLUDE 'sol144_2p5g_trim.bdf'\n"
        "ENDDATA\n"
    )
    return _write_text(cdir / "main_sol144_2p5g.bdf", deck)


def parse_sol144_aerof_box_forces(
    f06_path: str | Path,
    aero_cache: dict[str, np.ndarray],
    *,
    subcase_id: int = 2,
) -> np.ndarray:
    """Parse native Nastran SOL 144 AEROF panel normal forces (T3 * normal) in aero_cache box_ids order."""
    text = Path(f06_path).read_text(encoding="utf-8", errors="replace")
    _require("END OF JOB" in text and "FATAL MESSAGE" not in text.upper(), f"Incomplete or FATAL SOL144 F06: {f06_path}")
    pat = re.compile(
        r"^\s*\d+\s+(\d+)\s+LS\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)\s+([+-]?\d+\.\d+E[+-]\d+)"
    )
    cur_sc: int | None = None
    in_aerof = False
    t3_by_bid: dict[int, float] = {}
    for line in text.splitlines():
        m_sc = re.search(r"\bSUBCASE\s+(\d+)\b", line)
        if m_sc:
            cur_sc = int(m_sc.group(1))
        if "AERODYNAMIC FORCES ON THE AERODYNAMIC ELEMENTS" in line:
            in_aerof = True
            continue
        if in_aerof:
            m = pat.match(line)
            if m:
                if cur_sc == int(subcase_id):
                    t3_by_bid[int(m.group(1))] = float(m.group(4))
            elif "PAGE" in line or "AERODYNAMIC PRESSURES" in line or "TRIM" in line or "DISPLACEMENT" in line:
                in_aerof = False

    box_ids = [int(b) for b in aero_cache["box_ids"]]
    missing = [b for b in box_ids if b not in t3_by_bid]
    _require(not missing, f"SOL144 AEROF subcase {subcase_id} missing {len(missing)} CAERO boxes (e.g. {missing[:5]})")
    normals = np.asarray(aero_cache["normals"], dtype=float)
    t3 = np.array([t3_by_bid[b] for b in box_ids], dtype=float)
    return t3[:, None] * normals


def transfer_rigid_aero_21_to_cg(
    aero_21: np.ndarray | list[float],
    origin_basic_m: np.ndarray | list[float],
    cg_basic_m: np.ndarray | list[float],
    *,
    sref: float,
    cref: float,
    bref: float,
) -> dict[str, Any]:
    """Transfer 21 RT rigid aerodynamic coefficients from moment origin to CG (exact Python parity with rtm_aero.m)."""
    c = np.asarray(aero_21, dtype=float).ravel()
    _require(c.size == 21 and np.all(np.isfinite(c)), f"Expected 21 finite rigid aero coefficients, got shape {c.shape}")
    a_mat = np.zeros((6, 6), dtype=float)
    # Rows: 0=CX, 1=CY, 2=CZ, 3=Cl, 4=Cm, 5=Cn; Cols: 0=ref, 1=alpha, 2=beta, 3=de, 4=da, 5=dr(odd)
    a_mat[0, [0, 1, 3, 5]] = c[[0, 3, 9, 15]]
    a_mat[1, [2, 4, 5]] = c[[6, 12, 16]]
    a_mat[2, [0, 1, 3, 5]] = c[[1, 4, 10, 17]]
    a_mat[3, [2, 4, 5]] = c[[7, 13, 18]]
    a_mat[4, [0, 1, 3, 5]] = c[[2, 5, 11, 19]]
    a_mat[5, [2, 4, 5]] = c[[8, 14, 20]]

    even = np.zeros(6, dtype=float)
    even[[0, 2, 4]] = c[[15, 17, 19]]
    a_mat[[0, 2, 4], 5] = 0.0

    delta = np.asarray(cg_basic_m, dtype=float) - np.asarray(origin_basic_m, dtype=float)
    arm = delta * np.array([1.0, -1.0, 1.0], dtype=float)
    for j in range(6):
        a_mat[3, j] += (arm[1] * a_mat[2, j] - arm[2] * a_mat[1, j]) / float(bref)
        a_mat[4, j] += (arm[2] * a_mat[0, j] - arm[0] * a_mat[2, j]) / float(cref)
        a_mat[5, j] += (arm[0] * a_mat[1, j] - arm[1] * a_mat[0, j]) / float(bref)
    even[3] += (arm[1] * even[2] - arm[2] * even[1]) / float(bref)
    even[4] += (arm[2] * even[0] - arm[0] * even[2]) / float(cref)
    even[5] += (arm[0] * even[1] - arm[1] * even[0]) / float(bref)

    moment_3x3_per_q = float(sref) * (np.array([float(bref), float(cref), float(bref)], dtype=float)[:, None] * a_mat[3:6, 3:6])
    return {
        "A_6x6": a_mat,
        "even_6": even,
        "moment_3x3_per_q": moment_3x3_per_q,
        "CX0": float(a_mat[0, 0]),
        "CZ0": float(a_mat[2, 0]),
        "Cm0": float(a_mat[4, 0]),
        "CX_alpha": float(a_mat[0, 1]),
        "CZ_alpha": float(a_mat[2, 1]),
        "Cm_alpha": float(a_mat[4, 1]),
        "CX_de": float(a_mat[0, 3]),
        "CZ_de": float(a_mat[2, 3]),
        "Cm_de": float(a_mat[4, 3]),
        "Cl_da": float(a_mat[3, 4]),
        "Cl_dr": float(a_mat[3, 5]),
        "Cn_dr": float(a_mat[5, 5]),
    }


@lru_cache(maxsize=4)
def _load_ch3_mat_cache(ch3_mat_path_str: str) -> dict[str, Any]:
    from scipy.io import loadmat

    mat = loadmat(ch3_mat_path_str, simplify_cells=True)
    m = mat["model"]
    d = m["data"]
    return {
        "ids": np.asarray(d["ids"], dtype=int),
        "x": np.asarray(d["x"], dtype=float),
        "u": np.asarray(d["u"], dtype=float),
        "lower": np.asarray(d["lower"], dtype=float),
        "upper": np.asarray(d["upper"], dtype=float),
        "machs": np.asarray(d["machs"], dtype=float),
        "alpha": np.asarray(d["alpha"], dtype=float),
        "geometry": np.asarray(d["geometry"], dtype=float),
        "high": np.asarray(d["high"], dtype=float),
        "corrected": np.asarray(m["corrected"], dtype=float),
    }


def load_ch3_fluent_rigid_aero(
    mach: float,
    *,
    shape_id: int | None = None,
    x_m: list[float] | tuple[float, float, float] | np.ndarray | None = None,
    cg_basic_m: list[float] | np.ndarray | None = None,
    fluent_csv_path: str | Path | None = None,
    ch3_mat_path: str | Path = CH3_SURROGATES_MAT,
) -> dict[str, Any]:
    """Load Ch3/Fluent 21 rigid aero coefficients with explicit provenance and optional CG transfer."""
    import csv

    cache = _load_ch3_mat_cache(str(Path(ch3_mat_path).resolve()))
    mach_idx = int(np.argmin(np.abs(cache["machs"] - float(mach))))
    _require(abs(float(cache["machs"][mach_idx]) - float(mach)) < 1e-6, f"Unsupported Mach {mach} in {ch3_mat_path}")
    sl = slice(mach_idx * 21, (mach_idx + 1) * 21)
    alpha_ref_rad = float(cache["alpha"][mach_idx])
    provenance: dict[str, Any] = {"mach": float(mach), "ch3_mat_path": str(Path(ch3_mat_path).resolve())}

    if fluent_csv_path is not None and shape_id is not None:
        csv_p = Path(fluent_csv_path).resolve()
        with csv_p.open(encoding="utf-8-sig", newline="") as f:
            matches = [
                r for r in csv.DictReader(f)
                if int(r.get("geometry_id", r.get("shape_id", -999))) == int(shape_id)
                and abs(float(r["mach"]) - float(mach)) < 1e-6
            ]
        _require(len(matches) == 1, f"Expected unique Fluent CSV row for shape_id={shape_id}, Ma={mach} in {csv_p}")
        row = matches[0]
        col_order = (
            "CX0", "CZ0", "Cm0",
            "CX_alpha_per_rad", "CZ_alpha_per_rad", "Cm_alpha_per_rad",
            "CY_beta_per_rad", "Cl_beta_per_rad", "Cn_beta_per_rad",
            "CX_delta_e_per_rad", "CZ_delta_e_per_rad", "Cm_delta_e_per_rad",
            "CY_delta_a_per_rad", "Cl_delta_a_per_rad", "Cn_delta_a_per_rad",
            "CX_dr_per_rad", "CY_dr_per_rad", "CZ_dr_per_rad",
            "Cl_dr_per_rad", "Cm_dr_per_rad", "Cn_dr_per_rad",
        )
        aero_21 = np.array(
            [float(row[k]) if k in row else float(row[k.replace("_per_rad", "")]) for k in col_order],
            dtype=float,
        )
        idx_mat = int(np.where(cache["ids"] == int(shape_id))[0][0])
        geom = cache["geometry"][idx_mat]
        origin = geom[:3].copy()
        sref, cref, bref = float(geom[9]), float(geom[10]), float(geom[11])
        if "alpha_ref_deg" in row and row["alpha_ref_deg"]:
            alpha_ref_rad = math.radians(float(row["alpha_ref_deg"]))
        provenance.update(source="native_fluent_csv", fluent_csv_path=str(csv_p), shape_id=int(shape_id))
    elif shape_id is not None:
        hits = np.where(cache["ids"] == int(shape_id))[0]
        _require(len(hits) == 1, f"shape_id={shape_id} not found in {ch3_mat_path}")
        idx = int(hits[0])
        geom = cache["geometry"][idx]
        origin = geom[:3].copy()
        sref, cref, bref = float(geom[9]), float(geom[10]), float(geom[11])
        high_row = cache["high"][idx, sl]
        if np.all(np.isfinite(high_row)):
            aero_21 = high_row.copy()
            provenance.update(source="ch3_mat_native_fluent_high", shape_id=int(shape_id))
        else:
            aero_21 = cache["corrected"][idx, sl].copy()
            provenance.update(source="ch3_mat_fluent_corrected", shape_id=int(shape_id))
    elif x_m is not None:
        xm = np.asarray(x_m, dtype=float).ravel()
        _require(xm.size == 3 and np.all(np.isfinite(xm)), f"Expected 3D finite x_m, got {x_m}")
        u_q = 2.0 * (xm - cache["lower"]) / np.maximum(cache["upper"] - cache["lower"], 1e-12) - 1.0
        dists = np.linalg.norm(cache["u"] - u_q[None, :], axis=1)
        best = int(np.argmin(dists))
        if float(dists[best]) < 1e-7:
            sid = int(cache["ids"][best])
            geom = cache["geometry"][best]
            origin = geom[:3].copy()
            sref, cref, bref = float(geom[9]), float(geom[10]), float(geom[11])
            high_row = cache["high"][best, sl]
            if np.all(np.isfinite(high_row)):
                aero_21 = high_row.copy()
                provenance.update(source="ch3_mat_native_fluent_high_exact_xm", shape_id=sid, x_m=xm.tolist())
            else:
                aero_21 = cache["corrected"][best, sl].copy()
                provenance.update(source="ch3_mat_fluent_corrected_exact_xm", shape_id=sid, x_m=xm.tolist())
        else:
            from scipy.interpolate import RBFInterpolator

            rbf_c = RBFInterpolator(cache["u"], cache["corrected"][:, sl], kernel="thin_plate_spline", degree=1)
            rbf_g = RBFInterpolator(cache["u"], cache["geometry"], kernel="thin_plate_spline", degree=1)
            aero_21 = np.asarray(rbf_c(u_q[None, :])[0], dtype=float)
            geom = np.asarray(rbf_g(u_q[None, :])[0], dtype=float)
            origin = geom[:3].copy()
            sref, cref, bref = float(geom[9]), float(geom[10]), float(geom[11])
            provenance.update(
                source="ch3_mat_fluent_corrected_tps_interp",
                x_m=xm.tolist(),
                nearest_shape_id=int(cache["ids"][best]),
                nearest_u_dist=float(dists[best]),
            )
    else:
        raise ValueError("Provide shape_id or x_m to load_ch3_fluent_rigid_aero.")

    out: dict[str, Any] = {
        "aero_21": aero_21,
        "alpha_ref_rad": alpha_ref_rad,
        "origin_basic_m": origin.tolist(),
        "sref": sref,
        "cref": cref,
        "bref": bref,
        "provenance": provenance,
    }
    if cg_basic_m is not None:
        out["transferred"] = transfer_rigid_aero_21_to_cg(
            aero_21, origin, cg_basic_m, sref=sref, cref=cref, bref=bref
        )
    return out


def _resolve_piston_calibration_factors(
    q_phys_raw: np.ndarray,
    *,
    calibration: tuple[float, float] | dict[str, float] | None = None,
    fluent_moment_3x3: np.ndarray | None = None,
    qbar_pa: float | None = None,
) -> tuple[float, float, dict[str, Any] | None]:
    """Resolve and validate (k_wing, k_vtail) regional piston calibration factors."""
    if calibration is None and fluent_moment_3x3 is None:
        return 1.0, 1.0, None
    _require(not (calibration is not None and fluent_moment_3x3 is not None),
             "Pass either calibration=(k_wing, k_vtail) or fluent_moment_3x3, not both.")
    if calibration is not None:
        if isinstance(calibration, dict):
            k_wing = float(calibration["k_wing"])
            k_vtail = float(calibration["k_vtail"])
        else:
            vals = list(calibration)
            _require(len(vals) == 2, f"Expected (k_wing, k_vtail), got {calibration}")
            k_wing, k_vtail = float(vals[0]), float(vals[1])
        _require(math.isfinite(k_wing) and 0.1 <= k_wing <= 1.5, f"Wing piston calibration out of range: {k_wing:.4f}")
        _require(math.isfinite(k_vtail) and 0.01 <= k_vtail <= 1.5, f"V-tail piston calibration out of range: {k_vtail:.4f}")
        return k_wing, k_vtail, {"k_wing": k_wing, "k_vtail": k_vtail, "calibrated": True, "mode": "explicit_factors"}

    _require(qbar_pa is not None and float(qbar_pa) > 0.0, "Positive qbar_pa is required with fluent_moment_3x3.")
    m_flu = np.asarray(fluent_moment_3x3, dtype=float)
    _require(m_flu.shape == (3, 3) and np.all(np.isfinite(m_flu)), "Expected finite 3x3 fluent_moment_3x3.")
    m_pis = float(qbar_pa) * q_phys_raw[3:6, -3:]
    _require(
        abs(m_pis[1, 0]) > 1e-6 and abs(m_pis[0, 1]) > 1e-6 and abs(m_pis[2, 2]) > 1e-6,
        "Degenerate raw piston rigid control moment matrix.",
    )
    k_wing = float(0.5 * (abs(m_flu[1, 0] / m_pis[1, 0]) + abs(m_flu[0, 1] / m_pis[0, 1])))
    k_vtail = float(abs(m_flu[2, 2] / m_pis[2, 2]))
    _require(math.isfinite(k_wing) and 0.1 <= k_wing <= 1.5, f"Wing piston calibration out of range: {k_wing:.4f}")
    _require(math.isfinite(k_vtail) and 0.01 <= k_vtail <= 1.5, f"V-tail piston calibration out of range: {k_vtail:.4f}")
    return k_wing, k_vtail, {
        "k_wing": k_wing,
        "k_vtail": k_vtail,
        "calibrated": True,
        "mode": "fluent_moment_3x3",
        "m_flu": m_flu,
        "m_pis": m_pis,
    }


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
    calibration: tuple[float, float] | dict[str, float] | None = None,
    fluent_moment_3x3: np.ndarray | None = None,
    qbar_pa: float | None = None,
) -> dict[str, Any]:
    """Build hypersonic static generalized aerodynamic matrix Q_phys via 3rd-order Van Dyke Local Piston Theory.

    Uses the exact 11-lifting-surface box geometry & Nastran SOL 103 modal basis (phi_skin_basic: n_skin x 3 x n_modes).
    Optionally applies Fluent wing/V-tail regional calibration via calibration=(k_wing, k_vtail) or fluent_moment_3x3.
    Returns Q_phys in physical FRD-CG coordinates (6 + n_e) x (6 + n_e + 3) normalized by q_bar, matching Nastran QHH!
    """
    from scipy.spatial import cKDTree

    m_inf = float(mach)
    _require(m_inf > 1.5, f"Piston theory requires supersonic/hypersonic Mach, got {m_inf}")

    a0 = max(0.0, float(alpha_ref_rad))
    c1 = 0.5 * (gamma + 1.0) * m_inf * a0
    c2 = 0.25 * (gamma + 1.0) * (m_inf * a0) ** 2
    dcp_low_da = (2.0 / m_inf) * (1.0 + c1 + c2)
    cp_up_raw = (2.0 / m_inf) * (-a0 + 0.25 * (gamma + 1.0) * m_inf * a0 ** 2 - ((gamma + 1.0) / 12.0) * m_inf ** 2 * a0 ** 3)
    cp_vac = -2.0 / (gamma * m_inf ** 2)
    if cp_up_raw <= cp_vac:
        dcp_up_da = 0.0
    else:
        dcp_up_da = -(2.0 / m_inf) * max(0.0, 1.0 - c1 + c2)
    dcp_net_da_raw = float(dcp_low_da - dcp_up_da)

    _require(np.asarray(d1_ctrl).shape == (len(centers), 3), "Expected three control downwash columns")
    n_boxes = len(centers)
    n_modes = phi_skin_basic.shape[2]
    tree = cKDTree(skin_xyz_basic)
    k_nn = min(8, len(skin_xyz_basic))

    def interp_disp(query_pts: np.ndarray) -> np.ndarray:
        dists, idxs = tree.query(query_pts, k=k_nn)
        w = 1.0 / np.maximum(dists, 1e-4) ** 2
        w /= w.sum(axis=1, keepdims=True)
        return np.einsum("qk,qkdm->qdm", w, phi_skin_basic[idxs])

    dx = 0.05
    u_c = interp_disp(centers)
    u_fwd = interp_disp(centers + np.array([dx, 0.0, 0.0]))
    u_bwd = interp_disp(centers - np.array([dx, 0.0, 0.0]))
    du_dx = (u_fwd - u_bwd) / (2.0 * dx)

    h_box = np.einsum("bdm,bd->bm", u_c, normals)
    alpha_box = -np.einsum("bdm,bd->bm", du_dx, normals)

    cg = np.asarray(cg_basic_m, dtype=float)
    r_arm = centers - cg[None, :]
    rigid_u_basic = np.zeros((n_boxes, 3, 6), dtype=float)
    rigid_slope_basic = np.zeros((n_boxes, 6), dtype=float)
    for j in range(3):
        rigid_u_basic[:, :, j] = T_FRD[:, j][None, :]
    for j in range(3):
        omega_basic = T_FRD[:, j]
        rigid_u_basic[:, :, 3 + j] = np.cross(omega_basic[None, :], r_arm)
        rigid_slope_basic[:, 3 + j] = -np.einsum("d,bd->b", np.cross(omega_basic, np.array([1.0, 0.0, 0.0])), normals)

    h_rigid = np.einsum("bdm,bd->bm", rigid_u_basic, normals)
    h_all = np.hstack([h_rigid, h_box])
    alpha_all = np.hstack([rigid_slope_basic, alpha_box, d1_ctrl])

    areas_arr = np.asarray(areas, dtype=float)
    weights_raw = dcp_net_da_raw * areas_arr
    q_phys_raw = (h_all.T * weights_raw[None, :]) @ alpha_all

    k_wing, k_vtail, cal_meta = _resolve_piston_calibration_factors(
        q_phys_raw,
        calibration=calibration,
        fluent_moment_3x3=fluent_moment_3x3,
        qbar_pa=qbar_pa,
    )
    if cal_meta is None:
        return {
            "Q_phys": q_phys_raw,
            "dcp_net_da": dcp_net_da_raw,
            "dcp_net_da_raw": dcp_net_da_raw,
            "dcp_low_da": float(dcp_low_da),
            "dcp_up_da": float(dcp_up_da),
            "h_all": h_all,
            "alpha_all": alpha_all,
            "box_force_per_q_basis": (weights_raw[:, None] * alpha_all),
            "calibration": {"k_wing": 1.0, "k_vtail": 1.0, "calibrated": False},
        }

    comp_arr = np.asarray([str(c) for c in components])
    _require(comp_arr.shape == areas_arr.shape, "Component/area shape mismatch.")
    is_vtail = np.isin(comp_arr, list(VTAIL_COMPONENTS))
    panel_scale = np.where(is_vtail, k_vtail, k_wing)
    dcp_cal = dcp_net_da_raw * panel_scale
    _require(np.all(np.isfinite(dcp_cal)) and np.all(dcp_cal > 0.0), "Calibrated dcp_net_da must be strictly positive.")

    weights = dcp_cal * areas_arr
    q_phys_cal = (h_all.T * weights[None, :]) @ alpha_all

    cal_info: dict[str, Any] = {
        "k_wing": float(k_wing),
        "k_vtail": float(k_vtail),
        "calibrated": True,
        "mode": cal_meta["mode"],
        "vtail_panel_count": int(is_vtail.sum()),
        "wing_panel_count": int((~is_vtail).sum()),
    }
    if "m_flu" in cal_meta:
        m_flu = cal_meta["m_flu"]
        m_pis = cal_meta["m_pis"]
        m_cal = float(qbar_pa) * q_phys_cal[3:6, -3:]

        def _ratios(m_num: np.ndarray) -> dict[str, float]:
            return {
                "de_My": float(m_num[1, 0] / m_flu[1, 0]),
                "da_Mx": float(m_num[0, 1] / m_flu[0, 1]),
                "dr_Mx": float(m_num[0, 2] / m_flu[0, 2]) if abs(m_flu[0, 2]) > 1e-6 else float("nan"),
                "dr_Mz": float(m_num[2, 2] / m_flu[2, 2]),
            }

        cal_info["raw_piston_over_fluent"] = _ratios(m_pis)
        cal_info["calibrated_piston_over_fluent"] = _ratios(m_cal)

    return {
        "Q_phys": q_phys_cal,
        "dcp_net_da": dcp_cal,
        "dcp_net_da_raw": dcp_net_da_raw,
        "dcp_low_da": float(dcp_low_da),
        "dcp_up_da": float(dcp_up_da),
        "panel_calibration_scale": panel_scale,
        "h_all": h_all,
        "alpha_all": alpha_all,
        "box_force_per_q_basis": (weights[:, None] * alpha_all),
        "calibration": cal_info,
    }


def compute_ch4_fluent_piston_calibration(
    aero_cache: dict[str, np.ndarray],
    *,
    mach: float,
    q_pa: float,
    cg_basic_m: list[float] | np.ndarray,
    alpha_ref_rad: float,
    sref: float | None = None,
    cref: float | None = None,
    bref: float | None = None,
    shape_id: int | None = None,
    x_m: list[float] | tuple[float, float, float] | np.ndarray | None = None,
    fluent_moment_3x3: np.ndarray | None = None,
    rigid_aero_21: np.ndarray | list[float] | None = None,
    origin_basic_m: list[float] | np.ndarray | None = None,
    fluent_csv_path: str | Path | None = None,
    ch3_mat_path: str | Path = CH3_SURROGATES_MAT,
    gamma: float = GAMMA_AIR,
) -> dict[str, Any]:
    """Calibrate (k_wing, k_vtail) at Ma >= 6 against Ch3/Fluent rigid control moment derivatives with provenance."""
    centers = np.asarray(aero_cache["centers"], dtype=float)
    normals = np.asarray(aero_cache["normals"], dtype=float)
    areas = np.asarray(aero_cache["areas"], dtype=float)
    comps = [str(c) for c in aero_cache["components"]]
    d1 = np.asarray(aero_cache["D1JE_z51"], dtype=float)
    cg = np.asarray(cg_basic_m, dtype=float)

    provenance: dict[str, Any]
    if fluent_moment_3x3 is not None:
        m_flu = np.asarray(fluent_moment_3x3, dtype=float)
        provenance = {"source": "explicit_fluent_moment_3x3", "mach": float(mach)}
    elif rigid_aero_21 is not None:
        _require(
            origin_basic_m is not None and sref is not None and cref is not None and bref is not None,
            "origin_basic_m, sref, cref, bref are required with rigid_aero_21.",
        )
        tr = transfer_rigid_aero_21_to_cg(
            rigid_aero_21, origin_basic_m, cg, sref=float(sref), cref=float(cref), bref=float(bref)
        )
        m_flu = float(q_pa) * tr["moment_3x3_per_q"]
        provenance = {"source": "explicit_rigid_aero_21", "mach": float(mach)}
    else:
        loaded = load_ch3_fluent_rigid_aero(
            mach,
            shape_id=shape_id,
            x_m=x_m,
            cg_basic_m=cg,
            fluent_csv_path=fluent_csv_path,
            ch3_mat_path=ch3_mat_path,
        )
        m_flu = float(q_pa) * loaded["transferred"]["moment_3x3_per_q"]
        provenance = dict(loaded["provenance"])

    # Rigid control moments depend only on box geometry + CG + alpha_ref + D1JE_z51 (zero dummy elastic mode)
    phi_zero = np.zeros((min(8, len(centers)), 3, 1), dtype=float)
    xyz_dummy = centers[: len(phi_zero)]
    res = compute_piston_theory_static_q(
        centers,
        normals,
        areas,
        comps,
        phi_zero,
        xyz_dummy,
        cg,
        d1,
        mach=float(mach),
        alpha_ref_rad=float(alpha_ref_rad),
        gamma=float(gamma),
        fluent_moment_3x3=m_flu,
        qbar_pa=float(q_pa),
    )
    info = dict(res["calibration"])
    info["mach"] = float(mach)
    info["alpha_ref_deg"] = math.degrees(float(alpha_ref_rad))
    info["fluent_moment_3x3_Nm_rad"] = m_flu.tolist()
    info["provenance"] = provenance
    return info


def summarize_fluent_12zone_wall_forces(zone_fz_basic_n: dict[str, float]) -> dict[str, Any]:
    """Summarize 12-zone Fluent basic-frame Fz wall forces into lifting-surface vs fuselage components."""
    norm = {str(k).strip().lower(): float(v) for k, v in zone_fz_basic_n.items()}
    missing = [z for z in LIFTING_SURFACES if z not in norm]
    _require(not missing, f"Fluent 12-zone wall forces missing lifting-surface zones: {missing}")
    fuse_keys = [k for k in ("fuslage", "fuselage") if k in norm]
    _require(bool(fuse_keys), "Fluent 12-zone wall forces missing fuselage zone ('fuslage' or 'fuselage').")
    _require(all(math.isfinite(norm[z]) for z in LIFTING_SURFACES) and all(math.isfinite(norm[k]) for k in fuse_keys),
             "Non-finite value in Fluent 12-zone wall forces.")

    vtail_fz = float(sum(norm[z] for z in LIFTING_SURFACES if z in VTAIL_COMPONENTS))
    wing_elev_fz = float(sum(norm[z] for z in LIFTING_SURFACES if z not in VTAIL_COMPONENTS))
    surf_fz = wing_elev_fz + vtail_fz
    fuse_fz = float(sum(norm[k] for k in fuse_keys))
    tot_fz = surf_fz + fuse_fz
    _require(abs(tot_fz) > 1e-6, f"Degenerate Fluent 12-zone total Fz={tot_fz}")
    return {
        "lifting_surfaces_fz_N": surf_fz,
        "wing_elev_fz_N": wing_elev_fz,
        "vtail_fz_N": vtail_fz,
        "fuselage_fz_N": fuse_fz,
        "total_fz_N": tot_fz,
        "lifting_surface_fz_fraction": surf_fz / tot_fz,
        "fuselage_fz_fraction": fuse_fz / tot_fz,
        "zone_fz_basic_N": norm,
    }


def compute_ch4_fluent_caero_interference(
    mach: float,
    *,
    cz_caero_alpha_m00: float | None = None,
    cz_caero_alpha_shape: float | None = None,
    cz_caero_de: float | None = None,
    rigid_aero_for_trim: dict[str, Any] | None = None,
    fluent_1g_json: str | Path | None = FLUENT_1G_LIFT_SHARE_JSON,
    fluent_lift_share_override: dict[str, Any] | None = None,
    q_pa: float | None = None,
    sref: float | None = None,
) -> dict[str, Any]:
    """Compute Fluent-anchored Ma <= 4 wing-body interference factor k_surf_interf and elevator factor k_de.

    Because CAERO1 omits the lifting fuselage, bare DLM/ZONA51 panels miss fuselage-to-wing upwash/carryover
    interference while flat-plate ZONA51 overpredicts Ma=1.4 elevator lift slope. By default anchors k_surf_interf
    to Step 3 v2 M00_ref 12-zone Fluent 24.1 wall forces (de=0) and k_de to each configuration's Ch3/Fluent CZ_de.
    When fluent_lift_share_override is supplied (e.g. Step 9 Stage B per-shape native Fluent 12-zone REF wall forces),
    calibrates k_surf_interf directly against that shape's own CAERO1 cz_caero_alpha_shape (and CZ_de) with full
    provenance logging and zero ad-hoc clamping.
    """
    m = float(mach)
    matched_m = next((mk for mk in DEFAULT_FLUENT_CAERO_INTERF_REF if abs(mk - m) < 1e-3), None)
    if matched_m is None:
        return {
            "calibrated": False,
            "mach": m,
            "k_surf_interf": 1.0,
            "k_de": 1.0,
            "provenance": {"source": "unlisted_mach_unity_fallback", "mach": m},
        }

    fc_key, alpha_ref_deg, flu_surf_fz_n, flu_surf_frac, default_cz_a_m00 = DEFAULT_FLUENT_CAERO_INTERF_REF[matched_m]
    fc_v2 = next(c for c in FLIGHT_CONDITIONS_V2 if abs(c.mach - matched_m) < 1e-6)
    tr_rig = rigid_aero_for_trim.get("transferred", rigid_aero_for_trim) if isinstance(rigid_aero_for_trim, dict) else {}

    source = "builtin_m00_fluent_1g_wall_force_anchor"
    json_path_str: str | None = None
    override_meta: dict[str, Any] = {}
    q_ref_pa = float(fc_v2.q_pa)
    sref_ref_m2 = M00_SREF_REF_M2
    cz_a_ref = float(cz_caero_alpha_m00) if cz_caero_alpha_m00 is not None else float(default_cz_a_m00)
    cz_a_source = "explicit_m00_cz_caero_alpha" if cz_caero_alpha_m00 is not None else "default_m00_cz_caero_alpha"
    k_bounds = (0.8, 3.0)
    k_de_bounds = (0.2, 2.5)
    override_entry: dict[str, Any] | None = None

    if fluent_lift_share_override is not None:
        _require(isinstance(fluent_lift_share_override, dict), "fluent_lift_share_override must be a dict.")
        parent_meta = {
            k: fluent_lift_share_override[k]
            for k in ("source", "config_name", "source_file", "case_id")
            if k in fluent_lift_share_override
        }
        if "per_mach" in fluent_lift_share_override and isinstance(fluent_lift_share_override["per_mach"], dict):
            _require(fc_key in fluent_lift_share_override["per_mach"],
                     f"fluent_lift_share_override['per_mach'] missing {fc_key}")
            override_entry = dict(fluent_lift_share_override["per_mach"][fc_key])
        elif fc_key in fluent_lift_share_override and isinstance(fluent_lift_share_override[fc_key], dict):
            override_entry = dict(fluent_lift_share_override[fc_key])
        else:
            override_entry = dict(fluent_lift_share_override)
        for k, v in parent_meta.items():
            override_entry.setdefault(k, v)

        q_ref_pa = float(override_entry.get("q_pa", q_pa if q_pa is not None else fc_v2.q_pa))
        sref_ref_m2 = float(override_entry.get("sref", sref if sref is not None else M00_SREF_REF_M2))
        _require(q_ref_pa > 0.0 and sref_ref_m2 > 0.0, f"Invalid override q_pa={q_ref_pa} or sref={sref_ref_m2}")

        if "alpha_deg" in override_entry:
            alpha_ref_deg = float(override_entry["alpha_deg"])
        elif "alpha_ref_deg" in override_entry:
            alpha_ref_deg = float(override_entry["alpha_ref_deg"])
        elif "alpha_ref_rad" in override_entry:
            alpha_ref_deg = math.degrees(float(override_entry["alpha_ref_rad"]))
        elif isinstance(rigid_aero_for_trim, dict) and "alpha_ref_rad" in rigid_aero_for_trim:
            alpha_ref_deg = math.degrees(float(rigid_aero_for_trim["alpha_ref_rad"]))
        else:
            raise ValueError("fluent_lift_share_override requires alpha_deg / alpha_ref_deg / alpha_ref_rad.")
        _require(math.isfinite(alpha_ref_deg) and abs(alpha_ref_deg) > 0.1,
                 f"Invalid override alpha_ref_deg={alpha_ref_deg}")

        zone_summary: dict[str, Any] | None = None
        if "zone_fz_basic_N" in override_entry and override_entry["zone_fz_basic_N"] is not None:
            zone_summary = summarize_fluent_12zone_wall_forces(override_entry["zone_fz_basic_N"])
            flu_surf_fz_n = float(zone_summary["lifting_surfaces_fz_N"])
            flu_surf_frac = float(zone_summary["lifting_surface_fz_fraction"])
            override_meta["total_fz_N"] = float(zone_summary["total_fz_N"])
            override_meta["fuselage_fz_N"] = float(zone_summary["fuselage_fz_N"])
            override_meta["wing_elev_fz_N"] = float(zone_summary["wing_elev_fz_N"])
            override_meta["vtail_fz_N"] = float(zone_summary["vtail_fz_N"])
            override_meta["wall_force_input"] = "12zone_fz_basic_N"
        elif "lifting_surfaces_fz_N" in override_entry and override_entry["lifting_surfaces_fz_N"] is not None:
            flu_surf_fz_n = float(override_entry["lifting_surfaces_fz_N"])
            if "lifting_surface_fz_fraction" in override_entry and override_entry["lifting_surface_fz_fraction"] is not None:
                flu_surf_frac = float(override_entry["lifting_surface_fz_fraction"])
            elif "total_fz_N" in override_entry and abs(float(override_entry["total_fz_N"])) > 1e-6:
                flu_surf_frac = flu_surf_fz_n / float(override_entry["total_fz_N"])
            else:
                flu_surf_frac = float("nan")
            if "total_fz_N" in override_entry:
                override_meta["total_fz_N"] = float(override_entry["total_fz_N"])
            override_meta["wall_force_input"] = "lifting_surfaces_fz_N"
        elif "lifting_surface_fz_fraction" in override_entry and override_entry["lifting_surface_fz_fraction"] is not None:
            flu_surf_frac = float(override_entry["lifting_surface_fz_fraction"])
            _require(0.05 < flu_surf_frac < 1.2, f"Override lifting_surface_fz_fraction out of bounds: {flu_surf_frac}")
            if "total_fz_N" in override_entry and override_entry["total_fz_N"] is not None:
                tot_fz_ov = float(override_entry["total_fz_N"])
            elif "CZ0" in tr_rig:
                tot_fz_ov = -q_ref_pa * sref_ref_m2 * float(tr_rig["CZ0"])
            else:
                raise ValueError(
                    "fluent_lift_share_override with lifting_surface_fz_fraction requires total_fz_N or rigid_aero_for_trim['CZ0']."
                )
            flu_surf_fz_n = flu_surf_frac * tot_fz_ov
            override_meta["total_fz_N"] = float(tot_fz_ov)
            override_meta["wall_force_input"] = "lifting_surface_fz_fraction"
        else:
            raise ValueError(
                "fluent_lift_share_override requires zone_fz_basic_N, lifting_surfaces_fz_N, or lifting_surface_fz_fraction."
            )

        if "cz_caero_alpha" in override_entry and override_entry["cz_caero_alpha"] is not None:
            cz_a_ref = float(override_entry["cz_caero_alpha"])
            cz_a_source = "override_cz_caero_alpha"
        elif cz_caero_alpha_shape is not None:
            cz_a_ref = float(cz_caero_alpha_shape)
            cz_a_source = "shape_q_phys"
        source = str(override_entry.get("source", "per_shape_native_fluent_wall_forces"))
        for mk in ("config_name", "case_id", "source_file"):
            if mk in override_entry and override_entry[mk] is not None:
                override_meta[mk] = str(override_entry[mk])
        k_bounds = (0.4, 4.5)
        k_de_bounds = (0.15, 3.0)
    elif fluent_1g_json is not None:
        jp = Path(fluent_1g_json)
        if jp.is_file():
            data = json.loads(jp.read_text(encoding="utf-8"))
            pm = data.get("per_mach", {})
            if fc_key in pm:
                entry = pm[fc_key]
                alpha_ref_deg = float(entry["alpha_deg"])
                flu_surf_fz_n = float(entry["lifting_surfaces_fz_N"])
                flu_surf_frac = float(entry["lifting_surface_fz_fraction"])
                source = "step3_fluent_1g_lift_share_json"
                json_path_str = str(jp.resolve())

    _require(cz_a_ref < -1e-6, f"Expected negative CAERO CZ_alpha ({cz_a_source}), got {cz_a_ref}")

    # Pure-slope affine mode when ALPHA_p5 wall forces or explicit dFz_surf/dalpha are supplied:
    # separates geometric-twist zero-AoA lift Fz_surf_0 from the alpha slope so strongly twisted wings
    # (+11..14 deg) neither inflate k_surf_interf nor distort 2.5g extrapolation.
    slope_mode = "fluent_ref_secant"
    fz_surf_zero_n = 0.0
    dfz_surf_dalpha: float | None = None
    alpha_p5_surf_fz_n: float | None = None
    alpha_p5_surf_frac: float | None = None
    delta_alpha_deg_used: float | None = None
    if override_entry is not None:
        if override_entry.get("alpha_p5_zone_fz_basic_N") is not None:
            p5_sum = summarize_fluent_12zone_wall_forces(override_entry["alpha_p5_zone_fz_basic_N"])
            alpha_p5_surf_fz_n = float(p5_sum["lifting_surfaces_fz_N"])
            alpha_p5_surf_frac = float(p5_sum["lifting_surface_fz_fraction"])
        elif override_entry.get("alpha_p5_lifting_surfaces_fz_N") is not None:
            alpha_p5_surf_fz_n = float(override_entry["alpha_p5_lifting_surfaces_fz_N"])
            if override_entry.get("alpha_p5_total_fz_N") is not None and abs(float(override_entry["alpha_p5_total_fz_N"])) > 1e-6:
                alpha_p5_surf_frac = alpha_p5_surf_fz_n / float(override_entry["alpha_p5_total_fz_N"])

        if override_entry.get("dfz_surf_dalpha_N_per_rad") is not None:
            dfz_surf_dalpha = float(override_entry["dfz_surf_dalpha_N_per_rad"])
            _require(math.isfinite(dfz_surf_dalpha) and dfz_surf_dalpha > 0.0,
                     f"Expected positive finite dfz_surf_dalpha_N_per_rad, got {dfz_surf_dalpha}")
            slope_mode = "fluent_explicit_slope_affine"
        elif alpha_p5_surf_fz_n is not None:
            if override_entry.get("alpha_p5_deg") is not None:
                delta_alpha_deg_used = float(override_entry["alpha_p5_deg"]) - alpha_ref_deg
            else:
                delta_alpha_deg_used = float(override_entry.get("delta_alpha_deg", 5.0))
            _require(math.isfinite(delta_alpha_deg_used) and abs(delta_alpha_deg_used) > 0.1,
                     f"Invalid delta_alpha_deg={delta_alpha_deg_used}")
            dfz_surf_dalpha = (alpha_p5_surf_fz_n - flu_surf_fz_n) / math.radians(delta_alpha_deg_used)
            _require(math.isfinite(dfz_surf_dalpha) and dfz_surf_dalpha > 0.0,
                     f"Non-positive Fluent ALPHA_p5 - REF lifting-surface slope: {dfz_surf_dalpha:.1f} N/rad")
            slope_mode = "fluent_ref_alpha_p5_affine"

    if dfz_surf_dalpha is not None:
        cn_surf_flu = dfz_surf_dalpha / (q_ref_pa * sref_ref_m2)
        fz_surf_zero_n = float(flu_surf_fz_n - dfz_surf_dalpha * math.radians(alpha_ref_deg))
        k_bounds = (0.4, 3.5)
    else:
        cn_surf_flu = flu_surf_fz_n / (q_ref_pa * sref_ref_m2 * math.radians(alpha_ref_deg))

    k_surf_interf = float(cn_surf_flu / (-cz_a_ref))
    _require(
        k_bounds[0] <= k_surf_interf <= k_bounds[1],
        f"Ma={m} k_surf_interf out of physical bounds [{k_bounds[0]}, {k_bounds[1]}]: {k_surf_interf:.4f}",
    )

    k_de = 1.0
    cz_flu_de: float | None = None
    k_de_source = "unity_no_rigid_aero"
    if cz_caero_de is not None and abs(float(cz_caero_de)) > 1e-6:
        if override_entry is not None and (
            override_entry.get("cz_fluent_de") is not None or override_entry.get("CZ_de") is not None
        ):
            cz_flu_de = float(override_entry.get("cz_fluent_de", override_entry.get("CZ_de")))
            k_de = float(cz_flu_de / float(cz_caero_de))
            k_de_source = "override_native_fluent_cz_de_over_caero"
        elif "CZ_de" in tr_rig:
            cz_flu_de = float(tr_rig["CZ_de"])
            k_de = float(cz_flu_de / float(cz_caero_de))
            rig_src = (rigid_aero_for_trim.get("provenance", {}) or {}).get("source") if isinstance(rigid_aero_for_trim, dict) else None
            k_de_source = f"shape_fluent_cz_de_over_caero:{rig_src}" if rig_src else "shape_fluent_cz_de_over_caero"
        if cz_flu_de is not None:
            _require(
                k_de_bounds[0] <= k_de <= k_de_bounds[1],
                f"Ma={m} k_de out of physical bounds [{k_de_bounds[0]}, {k_de_bounds[1]}]: {k_de:.4f}",
            )

    provenance: dict[str, Any] = {
        "source": source,
        "slope_mode": slope_mode,
        "per_shape_override": override_entry is not None,
        "fluent_1g_json": json_path_str,
        "cz_caero_alpha_source": cz_a_source,
        "k_de_source": k_de_source,
        "ref_q_pa": q_ref_pa,
        "ref_sref_m2": sref_ref_m2,
        "m00_q_ref_pa": float(fc_v2.q_pa),
        "m00_sref_m2": M00_SREF_REF_M2,
    }
    if alpha_p5_surf_fz_n is not None:
        provenance["alpha_p5_surf_fz_N"] = alpha_p5_surf_fz_n
    if alpha_p5_surf_frac is not None:
        provenance["alpha_p5_surf_fz_fraction"] = alpha_p5_surf_frac
    if delta_alpha_deg_used is not None:
        provenance["delta_alpha_deg"] = delta_alpha_deg_used
    if dfz_surf_dalpha is not None:
        provenance["dfz_surf_dalpha_N_per_rad"] = float(dfz_surf_dalpha)
    provenance.update(override_meta)

    return {
        "calibrated": True,
        "mach": m,
        "fc_key": fc_key,
        "k_surf_interf": k_surf_interf,
        "k_de": k_de,
        "fz_surf_zero_N": float(fz_surf_zero_n),
        "cn_surf_zero": float(fz_surf_zero_n / (q_ref_pa * sref_ref_m2)),
        "fluent_1g_alpha_ref_deg": alpha_ref_deg,
        "fluent_1g_surf_fz_N": flu_surf_fz_n,
        "fluent_1g_surf_fz_fraction": flu_surf_frac,
        "cn_surf_fluent_per_rad": float(cn_surf_flu),
        "cz_caero_alpha_ref": cz_a_ref,
        "cz_caero_alpha_m00_ref": cz_a_ref,
        "cz_caero_de": float(cz_caero_de) if cz_caero_de is not None else None,
        "cz_fluent_de": cz_flu_de,
        "provenance": provenance,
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


def symmetrize_nodal_forces(
    forces_by_nid: dict[int, np.ndarray],
    model: Any,
    mirror_map: dict[int, int] | None = None,
    *,
    tol_m: float = 1e-6,
) -> tuple[dict[int, np.ndarray], dict[str, float]]:
    """Average each nodal force vector with its y=0 mirror partner and audit global load symmetry."""
    from collections import defaultdict

    mmap = mirror_map if mirror_map is not None else mirror_node_lookup(model, tol_m=tol_m)
    sym: dict[int, np.ndarray] = defaultdict(lambda: np.zeros(3, dtype=float))
    refl = np.array([1.0, -1.0, 1.0], dtype=float)
    for nid, f in forces_by_nid.items():
        fv = np.asarray(f, dtype=float)
        mn = mmap[int(nid)]
        sym[int(nid)] += 0.5 * fv
        sym[mn] += 0.5 * (fv * refl)

    f_tot = np.zeros(3, dtype=float)
    m_tot = np.zeros(3, dtype=float)
    for nid, f in sym.items():
        f_tot += f
        m_tot += np.cross(np.asarray(model.nodes[nid].xyz, dtype=float), f)
    fz = max(abs(float(f_tot[2])), 1e-30)
    stats = {
        "Fx_N": float(f_tot[0]),
        "Fy_N": float(f_tot[1]),
        "Fz_N": float(f_tot[2]),
        "Fy_over_Fz": abs(float(f_tot[1])) / fz,
        "Mx_over_Fz_m": abs(float(m_tot[0])) / fz,
        "Mz_over_Fz_m": abs(float(m_tot[2])) / fz,
    }
    _require(
        stats["Fy_over_Fz"] < 1e-10 and stats["Mx_over_Fz_m"] < 1e-10 and stats["Mz_over_Fz_m"] < 1e-10,
        f"Symmetrized nodal load residual too large: {stats}",
    )
    return dict(sym), stats


def solve_maneuver_2p5g_trim(
    *,
    q_pa: float,
    sref: float,
    n_z_trim: float,
    total_mass_kg: float,
    alpha_ref_rad: float,
    cx0: float,
    cz0: float,
    cm0: float,
    cx_alpha: float,
    cz_alpha: float,
    cm_alpha: float,
    cx_de: float,
    cz_de: float,
    cm_de: float,
    dC_el_alpha: list[float] | np.ndarray | None = None,
    dC_el_de: list[float] | np.ndarray | None = None,
    maneuver_factor: float = MANEUVER_LOAD_FACTOR,
    alpha_guess_rad: float | None = None,
    de_guess_rad: float = 0.0,
    mach: float | None = None,
    trim_mode: str = "auto",
) -> dict[str, Any]:
    """Solve true coupled rigid+elastic maneuver longitudinal trim: CL(alpha, de) = n_z_man*m*g/(q*S), Cm(alpha, de) = 0.

    For Ma >= 6 with maneuver_factor != 1 (or trim_mode="tangent_from_1g"), solves exact 1g coupled trim
    (alpha_1g, de_1g) first and projects smoothly along the exact trimmed dCL/dalpha tangent at 1g. This
    eliminates the spurious ~48 deg fold of linear CZ(alpha)*cos(alpha) and stays C^inf consistent with the
    1g-tangent calibrated piston pressure model. Ma <= 4 and 1g solves retain exact nonlinear body-axis trim.
    """
    from scipy.optimize import brentq

    _require(trim_mode in ("auto", "nonlinear_exact", "tangent_from_1g"), f"Unsupported trim_mode: {trim_mode}")
    dc_a = np.asarray(dC_el_alpha, dtype=float).ravel() if dC_el_alpha is not None else np.zeros(6, dtype=float)
    dc_de = np.asarray(dC_el_de, dtype=float).ravel() if dC_el_de is not None else np.zeros(6, dtype=float)
    _require(dc_a.size == 6 and dc_de.size == 6, "Expected 6-component elastic derivative vectors.")

    a0 = float(alpha_ref_rad)
    # Match ch4_static_query.m: elastic increment dC_el_alpha multiplies total alpha = a0 + (a - a0)
    cx0_eff = float(cx0) + float(dc_a[0]) * a0
    cz0_eff = float(cz0) + float(dc_a[2]) * a0
    cm0_eff = float(cm0) + float(dc_a[4]) * a0
    cxa = float(cx_alpha) + float(dc_a[0])
    cza = float(cz_alpha) + float(dc_a[2])
    cma = float(cm_alpha) + float(dc_a[4])
    cxde = float(cx_de) + float(dc_de[0])
    czde = float(cz_de) + float(dc_de[2])
    cmde = float(cm_de) + float(dc_de[4])
    _require(abs(cmde) > 1e-8, f"Degenerate elevator pitch effectiveness Cm_de={cmde}")

    cl_1g = float(n_z_trim) * float(total_mass_kg) * 9.80665 / (float(q_pa) * float(sref))
    cl_target = float(maneuver_factor) * cl_1g
    a_guess = float(alpha_guess_rad) if alpha_guess_rad is not None else a0

    def _de_of_a(a: float) -> float:
        return -(cm0_eff + cma * (a - a0)) / cmde

    def _cl_of_a(a: float) -> float:
        da = a - a0
        de = _de_of_a(a)
        cx = cx0_eff + cxa * da + cxde * de
        cz = cz0_eff + cza * da + czde * de
        return cx * math.sin(a) - cz * math.cos(a)

    def _solve_exact_cl(cl_tgt: float) -> float | None:
        # Exact 1D bracket search on rising lift branch in [-25 deg, +65 deg]
        grid = np.linspace(math.radians(-25.0), math.radians(65.0), 181)
        vals = np.array([_cl_of_a(float(a)) - cl_tgt for a in grid], dtype=float)
        brackets: list[tuple[float, float, float]] = []
        for i in range(len(grid) - 1):
            v0, v1 = float(vals[i]), float(vals[i + 1])
            if v0 == 0.0:
                brackets.append((abs(float(grid[i]) - a_guess), float(grid[i]), float(grid[i])))
            elif v0 < 0.0 <= v1:
                mid = 0.5 * (float(grid[i]) + float(grid[i + 1]))
                brackets.append((abs(mid - a_guess), float(grid[i]), float(grid[i + 1])))
        if not brackets:
            return None
        brackets.sort(key=lambda item: item[0])
        _, lo, hi = brackets[0]
        return lo if lo == hi else float(brentq(lambda a: _cl_of_a(a) - cl_tgt, lo, hi, xtol=1e-13, rtol=1e-13))

    def _tangent_step_from(a_base: float, cl_tgt: float) -> tuple[float, float]:
        da_b = a_base - a0
        de_b = _de_of_a(a_base)
        cx_b = cx0_eff + cxa * da_b + cxde * de_b
        cz_b = cz0_eff + cza * da_b + czde * de_b
        cl_b = cx_b * math.sin(a_base) - cz_b * math.cos(a_base)
        dcl_da = cxa * math.sin(a_base) + cx_b * math.cos(a_base) - cza * math.cos(a_base) + cz_b * math.sin(a_base)
        dcl_dde = cxde * math.sin(a_base) - czde * math.cos(a_base)
        dcl_da_trimmed = dcl_da - dcl_dde * (cma / cmde)
        _require(abs(dcl_da_trimmed) > 1e-6, f"Degenerate trimmed lift slope dCL/da={dcl_da_trimmed}")
        a_out = a_base + (cl_tgt - cl_b) / dcl_da_trimmed
        return a_out, _de_of_a(a_out)

    use_tangent_from_1g = (trim_mode == "tangent_from_1g") or (
        trim_mode == "auto" and mach is not None and float(mach) >= 6.0 and abs(float(maneuver_factor) - 1.0) > 1e-9
    )
    a_1g_opt: float | None = None
    de_1g_opt: float | None = None
    if use_tangent_from_1g:
        a_1g = _solve_exact_cl(cl_1g)
        if a_1g is None:
            a_1g, _ = _tangent_step_from(a0, cl_1g)
        de_1g = _de_of_a(a_1g)
        a_man, de_man = _tangent_step_from(a_1g, cl_target)
        cl_res = 0.0
        cm_res = cm0_eff + cma * (a_man - a0) + cmde * de_man
        trim_model = "tangent_cl_projection_from_1g"
        a_1g_opt, de_1g_opt = a_1g, de_1g
    else:
        a_exact = _solve_exact_cl(cl_target)
        if a_exact is not None:
            a_man = a_exact
            de_man = _de_of_a(a_man)
            cl_res = _cl_of_a(a_man) - cl_target
            cm_res = cm0_eff + cma * (a_man - a0) + cmde * de_man
            trim_model = "nonlinear_body_axis_exact"
        else:
            # Linearized small-perturbation CZ*cos(a) peaked below cl_target: use exact tangent CL slope at alpha_0
            a_man, de_man = _tangent_step_from(a0, cl_target)
            cl_res = 0.0
            cm_res = cm0_eff + cma * (a_man - a0) + cmde * de_man
            trim_model = "tangent_cl_projection"

    _require(math.isfinite(a_man) and math.isfinite(de_man), f"Nonfinite 2.5g trim: a={a_man}, de={de_man}")
    out = {
        "alpha_man_rad": float(a_man),
        "de_man_rad": float(de_man),
        "alpha_man_deg": math.degrees(float(a_man)),
        "de_man_deg": math.degrees(float(de_man)),
        "cl_target": float(cl_target),
        "cl_residual": float(cl_res),
        "cm_residual": float(cm_res),
        "trim_model": trim_model,
        "converged": True,
    }
    if a_1g_opt is not None and de_1g_opt is not None:
        out["alpha_1g_rad"] = float(a_1g_opt)
        out["alpha_1g_deg"] = math.degrees(float(a_1g_opt))
        out["de_1g_deg"] = math.degrees(float(de_1g_opt))
    return out


def _lower_fuselage_area_weights(model: Any, f_nids: list[int]) -> tuple[list[int], np.ndarray]:
    """Compute tributary projected-area weights for lower fuselage skin nodes (PID 2, z <= median z)."""
    zs = np.array([model.nodes[n].xyz[2] for n in f_nids], dtype=float)
    z_med = float(np.median(zs))
    lower_set = {int(n) for n, z in zip(f_nids, zs) if z <= z_med}
    node_w: dict[int, float] = {n: 0.0 for n in lower_set}
    for e in model.elements.values():
        if e.type == "CTRIA3" and int(e.pid) == 2:
            nids = [int(n) for n in e.node_ids]
            if not any(n in lower_set for n in nids):
                continue
            pts = np.array([model.nodes[n].xyz for n in nids], dtype=float)
            cross = np.cross(pts[1] - pts[0], pts[2] - pts[0])
            proj_area = 0.5 * max(abs(float(cross[2])), 0.1 * float(np.linalg.norm(cross)))
            hit = [n for n in nids if n in lower_set]
            share = proj_area / float(len(hit))
            for n in hit:
                node_w[n] += share
    ordered = sorted(lower_set)
    w = np.array([node_w[n] for n in ordered], dtype=float)
    if float(np.sum(w)) <= 1e-12:
        w = np.ones(len(ordered), dtype=float)
    w /= float(np.sum(w))
    return ordered, w


def _map_box_forces_and_fuselage_remainder(
    model: Any,
    centers: np.ndarray,
    comps: list[str],
    box_forces: np.ndarray,
    target_total_lift: float,
    *,
    area_weighted_fuselage: bool = True,
) -> tuple[dict[int, np.ndarray], float, float]:
    """Conservatively map CAERO box forces onto skin GRIDs and distribute L_fuse remainder on lower fuselage."""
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

    forces_by_nid: dict[int, np.ndarray] = {}
    for b in range(len(centers)):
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

    surf_fz = float(np.sum(box_forces[:, 2]))
    rem_fz = float(target_total_lift) - surf_fz
    if abs(rem_fz) > 1.0 and pid_nodes[2]:
        if area_weighted_fuselage:
            lower_f, weights = _lower_fuselage_area_weights(model, pid_nodes[2])
            for nid, wi in zip(lower_f, weights):
                if nid not in forces_by_nid:
                    forces_by_nid[nid] = np.zeros(3, dtype=float)
                forces_by_nid[nid][2] += rem_fz * float(wi)
        else:
            f_nids = pid_nodes[2]
            zs = np.array([model.nodes[n].xyz[2] for n in f_nids], dtype=float)
            z_med = float(np.median(zs))
            lower_f = [n for n, z in zip(f_nids, zs) if z <= z_med]
            fz_each = rem_fz / max(len(lower_f), 1)
            for nid in lower_f:
                if nid not in forces_by_nid:
                    forces_by_nid[nid] = np.zeros(3, dtype=float)
                forces_by_nid[nid][2] += fz_each
    return forces_by_nid, surf_fz, rem_fz


def extract_sol144_2p5g_nodal_forces(
    f06_path: str | Path,
    model: Any,
    aero_cache: dict[str, np.ndarray],
    *,
    subcase_id: int = 2,
    target_total_lift_n: float | None = None,
    symmetrize: bool = True,
) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Extract native SOL 144 2.5g AEROF box forces, map conservatively to skin GRIDs, and audit symmetry."""
    centers = np.asarray(aero_cache["centers"], dtype=float)
    comps = [str(c) for c in aero_cache["components"]]
    box_forces = parse_sol144_aerof_box_forces(f06_path, aero_cache, subcase_id=subcase_id)
    surf_fz_raw = float(np.sum(box_forces[:, 2]))
    if target_total_lift_n is not None and float(target_total_lift_n) > 0.0:
        _require(
            surf_fz_raw > 0.0,
            f"SOL 144 AEROF lifting-surface Fz={surf_fz_raw:.1f} N is non-positive for positive target lift "
            f"{float(target_total_lift_n):.1f} N (check AEROS RCSID FRD frame {AEROS_FRD_RCSID} and TRIM URDD3 sign).",
        )
    tgt = float(target_total_lift_n) if target_total_lift_n is not None else surf_fz_raw
    forces_by_nid, surf_fz, rem_fz = _map_box_forces_and_fuselage_remainder(
        model, centers, comps, box_forces, tgt, area_weighted_fuselage=True
    )
    sym_stats: dict[str, float] | None = None
    if symmetrize:
        forces_by_nid, sym_stats = symmetrize_nodal_forces(forces_by_nid, model)
    diag = {
        "source": "native_sol144_aerof",
        "f06_path": str(Path(f06_path).resolve()),
        "subcase_id": int(subcase_id),
        "surf_fz_N": surf_fz,
        "rem_fuselage_fz_N": rem_fz,
        "target_lift_N": tgt,
        "surface_lift_fraction": surf_fz / max(tgt, 1e-12),
        "clipped": False,
        "clamped": False,
        "symmetry_stats": sym_stats,
    }
    return forces_by_nid, diag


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
    load_mode: str = "legacy",
    return_diagnostics: bool = False,
    alpha_man_rad: float | None = None,
    de_man_rad: float | None = None,
    rigid_aero_for_trim: dict[str, Any] | None = None,
    dC_el_alpha: list[float] | np.ndarray | None = None,
    dC_el_de: list[float] | np.ndarray | None = None,
    q_phys: np.ndarray | None = None,
    k_ee_e0: np.ndarray | None = None,
    e_ratio: float = 1.0,
    cg_basic_m: list[float] | np.ndarray | None = None,
    alpha_box_elastic: np.ndarray | None = None,
    piston_calibration: tuple[float, float] | dict[str, float] | None = None,
    caero_interference: tuple[float, float] | dict[str, float] | str | None = "auto",
    fluent_1g_json: str | Path | None = FLUENT_1G_LIFT_SHARE_JSON,
    fluent_lift_share_override: dict[str, Any] | None = None,
    sol144_f06_path: str | Path | None = None,
    sol144_subcase_id: int = 2,
    symmetrize: bool = True,
) -> dict[int, np.ndarray] | tuple[dict[int, np.ndarray], dict[str, Any]]:
    """Map coupled 2.5g maneuver lifting-surface & fuselage aerodynamic loads conservatively onto skin GRIDs.

    load_mode="legacy" preserves exact Ch4 v1 behavior for regression compatibility.
    load_mode="physical_v2" eliminates all legacy hacks (no 2.5*alpha_trim, no +-0.7 rad clip, no [25%, 95%] clamp,
    no 0.4*d1*de heuristic), uses true 2.5g coupled trim, Fluent-calibrated piston for Ma>=8, coupled CAERO/SOL144
    modal-panel recovery for Ma<=4, area-weighted lower fuselage remainder, and y=0 mirror symmetrization.
    """
    _require(load_mode in ("legacy", "physical_v2"), f"Unsupported load_mode: {load_mode}")
    centers = np.asarray(aero_cache["centers"], dtype=float)
    normals = np.asarray(aero_cache["normals"], dtype=float)
    areas = np.asarray(aero_cache["areas"], dtype=float)
    comps = [str(c) for c in aero_cache["components"]]
    d1 = np.asarray(aero_cache["D1JE_z51"] if mach > 1.0 else aero_cache["D1JE_dlm"], dtype=float)
    _require(d1.shape == (len(centers), 3), "Expected three control downwash columns")

    target_total_lift = float(maneuver_factor) * float(n_z_trim) * float(total_mass_kg) * 9.80665

    if load_mode == "legacy":
        alpha_man = float(maneuver_factor) * float(alpha_trim_rad)
        de_man = float(maneuver_factor) * float(de_trim_rad)
        clipped = False
        clamped = False
        if mach >= 6.0:
            m_inf = float(mach)
            a_local_raw = alpha_man + d1[:, 0] * de_man
            clipped = bool(np.any((a_local_raw < -0.7) | (a_local_raw > 0.7)))
            a_local = np.clip(a_local_raw, -0.7, 0.7)
            cp_low = (2.0 / m_inf) * (a_local + 0.25 * (gamma + 1.0) * m_inf * a_local ** 2 + ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_local ** 3)
            cp_up_raw = (2.0 / m_inf) * (-a_local + 0.25 * (gamma + 1.0) * m_inf * a_local ** 2 - ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_local ** 3)
            cp_up = np.maximum(cp_up_raw, -2.0 / (gamma * m_inf ** 2))
            dcp = cp_low - cp_up
            box_forces = (float(q_pa) * dcp * areas)[:, None] * normals
        else:
            raw_tgt = float(q_pa) * float(sref) * (float(cl_caero_flex_per_rad) * alpha_man + float(cl_de_caero_flex_per_rad) * de_man)
            clamped = bool(raw_tgt < 0.25 * target_total_lift or raw_tgt > 0.95 * target_total_lift)
            surf_lift_target = max(0.25 * target_total_lift, min(0.95 * target_total_lift, raw_tgt))
            raw_w = areas * np.maximum(normals[:, 2], 0.05) * (alpha_man + 0.4 * d1[:, 0] * de_man)
            if np.sum(raw_w) <= 1e-9:
                raw_w = areas * np.maximum(normals[:, 2], 0.05)
            scale = surf_lift_target / float(np.sum(raw_w * normals[:, 2]))
            box_forces = (scale * raw_w)[:, None] * normals

        surf_fz_pre = float(np.sum(box_forces[:, 2]))
        if surf_fz_pre > 0.95 * target_total_lift and surf_fz_pre > 1.0:
            box_forces *= (0.95 * target_total_lift) / surf_fz_pre
            clamped = True

        forces_by_nid, surf_fz, rem_fz = _map_box_forces_and_fuselage_remainder(
            model, centers, comps, box_forces, target_total_lift, area_weighted_fuselage=False
        )
        if not return_diagnostics:
            return forces_by_nid
        return forces_by_nid, {
            "load_mode": "legacy",
            "mach": float(mach),
            "alpha_trim_deg": math.degrees(float(alpha_trim_rad)),
            "de_trim_deg": math.degrees(float(de_trim_rad)),
            "alpha_man_deg": math.degrees(alpha_man),
            "de_man_deg": math.degrees(de_man),
            "surf_fz_N": surf_fz,
            "rem_fuselage_fz_N": rem_fz,
            "target_lift_N": target_total_lift,
            "surface_lift_fraction": surf_fz / max(target_total_lift, 1e-12),
            "clipped": clipped,
            "clamped": clamped,
            "k_wing": 1.0,
            "k_vtail": 1.0,
        }

    # ==================== load_mode == "physical_v2" ====================
    # 1. Determine true 2.5g trim state (alpha_man, de_man)
    trim_info: dict[str, Any]
    if alpha_man_rad is not None and de_man_rad is not None:
        a_man = float(alpha_man_rad)
        de_man = float(de_man_rad)
        trim_info = {
            "source": "explicit_true_2p5g_trim",
            "alpha_man_deg": math.degrees(a_man),
            "de_man_deg": math.degrees(de_man),
        }
    elif rigid_aero_for_trim is not None:
        tr = rigid_aero_for_trim.get("transferred", rigid_aero_for_trim)
        a0_ref = float(rigid_aero_for_trim.get("alpha_ref_rad", alpha_trim_rad))
        trim_info = solve_maneuver_2p5g_trim(
            q_pa=q_pa,
            sref=sref,
            n_z_trim=n_z_trim,
            total_mass_kg=total_mass_kg,
            alpha_ref_rad=a0_ref,
            cx0=float(tr["CX0"]),
            cz0=float(tr["CZ0"]),
            cm0=float(tr["Cm0"]),
            cx_alpha=float(tr["CX_alpha"]),
            cz_alpha=float(tr["CZ_alpha"]),
            cm_alpha=float(tr["Cm_alpha"]),
            cx_de=float(tr["CX_de"]),
            cz_de=float(tr["CZ_de"]),
            cm_de=float(tr["Cm_de"]),
            dC_el_alpha=dC_el_alpha,
            dC_el_de=dC_el_de,
            maneuver_factor=maneuver_factor,
            alpha_guess_rad=float(alpha_trim_rad),
            de_guess_rad=float(de_trim_rad),
            mach=float(mach),
        )
        trim_info["source"] = "solved_coupled_2p5g_trim"
        a_man = float(trim_info["alpha_man_rad"])
        de_man = float(trim_info["de_man_rad"])
    else:
        raise ValueError(
            "load_mode='physical_v2' requires either (alpha_man_rad, de_man_rad) or rigid_aero_for_trim "
            "to solve true 2.5g trim (legacy 2.5*alpha_trim scaling is forbidden)."
        )

    # 2. Solve coupled elastic modal coordinates eta_man at the true 2.5g trim state if operators provided
    eta_man: np.ndarray | None = None
    alpha_el_box = np.zeros(len(centers), dtype=float)
    if q_phys is not None and k_ee_e0 is not None:
        q_p = np.asarray(q_phys, dtype=float)
        k_ee = float(e_ratio) * np.asarray(k_ee_e0, dtype=float)
        n_e = k_ee.shape[0]
        _require(q_p.shape == (6 + n_e, 6 + n_e + 3), f"Unexpected Q_phys shape {q_p.shape} for n_e={n_e}")
        q_ee = q_p[6:, 6 : 6 + n_e]
        q_er = q_p[6:, :6]
        q_ec = q_p[6:, 6 + n_e :]
        rhs = float(q_pa) * (q_er[:, 4] * a_man + q_ec[:, 0] * de_man)
        eta_man = np.linalg.solve(k_ee - float(q_pa) * q_ee, rhs)
        if alpha_box_elastic is not None:
            ab = np.asarray(alpha_box_elastic, dtype=float)
            _require(ab.shape == (len(centers), n_e), f"alpha_box_elastic shape mismatch: {ab.shape}")
            alpha_el_box = ab @ eta_man

    # 3. Compute physicalized lifting-surface box forces (NO +-0.7 rad clip, NO [25%, 95%] clamp, NO 0.4*d1 hack)
    k_wing = 1.0
    k_vtail = 1.0
    k_surf_interf = 1.0
    k_de = 1.0
    fz_surf_zero_n = 0.0
    caero_interf_meta: dict[str, Any] | None = None
    load_submode = ""

    if mach < 6.0 and sol144_f06_path is not None:
        box_forces = parse_sol144_aerof_box_forces(sol144_f06_path, aero_cache, subcase_id=sol144_subcase_id)
        if target_total_lift > 0.0:
            _require(
                float(np.sum(box_forces[:, 2])) > 0.0,
                f"SOL 144 AEROF lifting-surface Fz={float(np.sum(box_forces[:, 2])):.1f} N is non-positive for positive "
                f"target lift {target_total_lift:.1f} N (check AEROS RCSID FRD frame {AEROS_FRD_RCSID} and TRIM URDD3 sign).",
            )
        load_submode = "native_sol144_aerof"
    elif mach >= 6.0:
        # Fluent-calibrated 3rd-order local piston theory tangent-linearized about 1g trim state
        if piston_calibration is not None:
            if isinstance(piston_calibration, dict):
                k_wing = float(piston_calibration["k_wing"])
                k_vtail = float(piston_calibration["k_vtail"])
            else:
                k_wing, k_vtail = float(piston_calibration[0]), float(piston_calibration[1])
            _require(0.1 <= k_wing <= 1.5 and 0.01 <= k_vtail <= 1.5,
                     f"Invalid piston_calibration: k_wing={k_wing}, k_vtail={k_vtail}")
        comp_arr = np.asarray(comps)
        is_vtail = np.isin(comp_arr, list(VTAIL_COMPONENTS))
        panel_scale = np.where(is_vtail, k_vtail, k_wing)

        m_inf = float(mach)
        a_trim = float(alpha_trim_rad)
        de_trim = float(de_trim_rad)
        # 1g baseline local angle on each box (strictly unclipped!)
        a_loc_1g = a_trim * normals[:, 2] + d1[:, 0] * de_trim
        cp_low_1g = (2.0 / m_inf) * (
            a_loc_1g
            + 0.25 * (gamma + 1.0) * m_inf * a_loc_1g ** 2
            + ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_loc_1g ** 3
        )
        cp_vac = -2.0 / (gamma * m_inf ** 2)
        cp_up_1g_raw = (2.0 / m_inf) * (
            -a_loc_1g
            + 0.25 * (gamma + 1.0) * m_inf * a_loc_1g ** 2
            - ((gamma + 1.0) / 12.0) * m_inf ** 2 * a_loc_1g ** 3
        )
        cp_up_1g = np.maximum(cp_up_1g_raw, cp_vac)
        dcp_1g_cal = panel_scale * (cp_low_1g - cp_up_1g)

        # Exact analytical 3rd-order Van Dyke tangent slope at 1g trim (identical to compute_piston_theory_static_q)
        a0_pos = max(0.0, a_trim)
        c1 = 0.5 * (gamma + 1.0) * m_inf * a0_pos
        c2 = 0.25 * (gamma + 1.0) * (m_inf * a0_pos) ** 2
        dcp_low_da = (2.0 / m_inf) * (1.0 + c1 + c2)
        cp_up_ref = (2.0 / m_inf) * (-a0_pos + 0.25 * (gamma + 1.0) * m_inf * a0_pos ** 2 - ((gamma + 1.0) / 12.0) * m_inf ** 2 * a0_pos ** 3)
        dcp_up_da = 0.0 if cp_up_ref <= cp_vac else -(2.0 / m_inf) * max(0.0, 1.0 - c1 + c2)
        dcp_da_cal = panel_scale * (dcp_low_da - dcp_up_da)

        delta_a_loc = (a_man - a_trim) * normals[:, 2] + d1[:, 0] * (de_man - de_trim) + alpha_el_box
        dcp_man = dcp_1g_cal + dcp_da_cal * delta_a_loc
        box_forces = (float(q_pa) * dcp_man * areas)[:, None] * normals
        load_submode = "fluent_calibrated_tangent_piston_2p5g"
    else:
        # Ma <= 4 (DLM / ZONA51): Fluent-anchored wing-body interference + exact coupled Fz/My split (zero clamp/hack)
        if caero_interference == "auto":
            if q_phys is not None and eta_man is not None:
                q_p_arr = np.asarray(q_phys, dtype=float)
                cz_caero_alpha_shape_val: float | None = float(q_p_arr[2, 4]) / float(sref)
                cz_caero_de_val = float(q_p_arr[2, 6 + len(eta_man)]) / float(sref)
            else:
                cz_caero_alpha_shape_val = -float(cl_caero_flex_per_rad)
                cz_caero_de_val = -float(cl_de_caero_flex_per_rad)
            caero_interf_meta = compute_ch4_fluent_caero_interference(
                mach,
                cz_caero_alpha_shape=cz_caero_alpha_shape_val,
                cz_caero_de=cz_caero_de_val,
                rigid_aero_for_trim=rigid_aero_for_trim,
                fluent_1g_json=fluent_1g_json,
                fluent_lift_share_override=fluent_lift_share_override,
                q_pa=q_pa,
                sref=sref,
            )
            k_surf_interf = float(caero_interf_meta["k_surf_interf"])
            k_de = float(caero_interf_meta["k_de"])
            ref_q = float((caero_interf_meta.get("provenance") or {}).get("ref_q_pa", q_pa))
            fz_surf_zero_n = float(caero_interf_meta.get("fz_surf_zero_N", 0.0)) * (float(q_pa) / max(ref_q, 1e-12))
        elif caero_interference is not None:
            if isinstance(caero_interference, dict):
                k_surf_interf = float(caero_interference["k_surf_interf"])
                k_de = float(caero_interference.get("k_de", 1.0))
                fz_surf_zero_n = float(caero_interference.get("fz_surf_zero_N", 0.0))
            else:
                vals = list(caero_interference)
                _require(len(vals) == 2, f"Expected (k_surf_interf, k_de), got {caero_interference}")
                k_surf_interf, k_de = float(vals[0]), float(vals[1])
            _require(0.4 <= k_surf_interf <= 4.5 and 0.1 <= k_de <= 3.0,
                     f"Invalid caero_interference: k_surf_interf={k_surf_interf}, k_de={k_de}")
            caero_interf_meta = {
                "calibrated": (abs(k_surf_interf - 1.0) > 1e-12 or abs(k_de - 1.0) > 1e-12 or abs(fz_surf_zero_n) > 1e-6),
                "k_surf_interf": k_surf_interf,
                "k_de": k_de,
                "fz_surf_zero_N": fz_surf_zero_n,
                "provenance": {"source": "explicit_factors"},
            }

        if q_phys is not None and eta_man is not None:
            q_p = np.asarray(q_phys, dtype=float)
            n_e = len(eta_man)
            # FRD row 2 is Fz_FRD = -Fz_BASIC; row 4 is My_FRD (nose-up positive).
            # Add exact geometric-twist zero-AoA offset fz_surf_zero_n (zero unless REF+ALPHA_p5 affine mode active)
            # and scale My_alpha_el proportionally to preserve the lifting-surface CP.
            fz_alpha_el_base = float(-float(q_pa) * (q_p[2, 4] * a_man + float(q_p[2, 6 : 6 + n_e] @ eta_man)))
            fz_alpha_el = fz_surf_zero_n + fz_alpha_el_base * k_surf_interf
            cp_scale = (fz_alpha_el / fz_alpha_el_base) if abs(fz_alpha_el_base) > 1e-6 else k_surf_interf
            my_alpha_el = float(float(q_pa) * (q_p[4, 4] * a_man + float(q_p[4, 6 : 6 + n_e] @ eta_man))) * cp_scale
            fz_de = float(-float(q_pa) * (q_p[2, 6 + n_e] * de_man)) * k_de
            load_submode = "coupled_caero_qphys_2p5g"
        else:
            fz_alpha_el = fz_surf_zero_n + float(q_pa) * float(sref) * float(cl_caero_flex_per_rad) * a_man * k_surf_interf
            my_alpha_el = None
            fz_de = float(q_pa) * float(sref) * float(cl_de_caero_flex_per_rad) * de_man * k_de
            load_submode = "coupled_caero_cl_2p5g"

        # 1) Wing/tail alpha + elastic panel distribution (strictly driven by local aerodynamic slope, no 0.4*d1 hack)
        slope_ae = a_man * normals[:, 2] + alpha_el_box
        w_ae = areas * slope_ae
        denom_ae = float(np.sum(w_ae * normals[:, 2]))
        if abs(denom_ae) <= 1e-12:
            w_ae = areas * normals[:, 2]
            denom_ae = float(np.sum(w_ae * normals[:, 2]))
        fn_ae = (fz_alpha_el / denom_ae) * w_ae

        # Match exact Nastran coupled My_alpha_el via smooth longitudinal affine correction (preserving Fz exactly)
        if my_alpha_el is not None and cg_basic_m is not None:
            cg_x = float(cg_basic_m[0])
            # In BASIC coords, upward normal force Fz_b at x_b gives nose-up FRD pitch moment: My_FRD = -(x_b - cg_x) * Fz_b
            dx_b = centers[:, 0] - cg_x
            fz_b = fn_ae * normals[:, 2]
            my_cur = float(-np.sum(dx_b * fz_b))
            s0 = float(np.sum(fz_b))
            if abs(s0) > 1e-6:
                x_bar = float(np.sum(dx_b * fz_b)) / s0
                var_x = float(np.sum(((dx_b - x_bar) ** 2) * fz_b))
                if abs(var_x) > 1e-6:
                    # Multiply fn_ae by (1 + beta * (dx_b - x_bar)): preserves sum(fz_b), shifts My by -beta * var_x
                    beta = -(my_alpha_el - my_cur) / var_x
                    factor = 1.0 + beta * (dx_b - x_bar)
                    # Only apply exact affine closure when all panel weights stay smoothly positive
                    if np.all(factor > 0.1):
                        fn_ae = fn_ae * factor

        # 2) Exact elevator control-surface force strictly on active elevator panels (d1[:, 0] != 0)
        elev_w = areas * d1[:, 0]
        elev_denom = float(np.sum(elev_w * normals[:, 2]))
        fn_de = np.zeros(len(centers), dtype=float)
        if abs(elev_denom) > 1e-12 and abs(fz_de) > 1e-12:
            fn_de = (fz_de / elev_denom) * elev_w

        box_forces = (fn_ae + fn_de)[:, None] * normals

    forces_by_nid, surf_fz, rem_fz = _map_box_forces_and_fuselage_remainder(
        model, centers, comps, box_forces, target_total_lift, area_weighted_fuselage=True
    )

    sym_stats: dict[str, float] | None = None
    if symmetrize:
        forces_by_nid, sym_stats = symmetrize_nodal_forces(forces_by_nid, model)

    diagnostics = {
        "load_mode": "physical_v2",
        "load_submode": load_submode,
        "mach": float(mach),
        "alpha_trim_deg": math.degrees(float(alpha_trim_rad)),
        "de_trim_deg": math.degrees(float(de_trim_rad)),
        "alpha_man_deg": math.degrees(a_man),
        "de_man_deg": math.degrees(de_man),
        "surf_fz_N": float(surf_fz),
        "rem_fuselage_fz_N": float(rem_fz),
        "target_lift_N": float(target_total_lift),
        "surface_lift_fraction": float(surf_fz) / max(float(target_total_lift), 1e-12),
        "clipped": False,
        "clamped": False,
        "k_wing": float(k_wing),
        "k_vtail": float(k_vtail),
        "k_surf_interf": float(k_surf_interf),
        "k_de": float(k_de),
        "fz_surf_zero_N": float(fz_surf_zero_n),
        "caero_interference": caero_interf_meta,
        "trim_info": trim_info,
        "symmetry_stats": sym_stats,
    }
    if return_diagnostics:
        return forces_by_nid, diagnostics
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
    *,
    struct_model: Any | None = None,
    eid_to_area: dict[int, float] | None = None,
    cbeam_eid_to_pid: dict[int, int] | None = None,
    cbeam_eid_to_length: dict[int, float] | None = None,
) -> list[dict[str, Any]]:
    """Extract CTRIA3 unweighted & area-weighted p99.5, local peak EID/PID, CBEAM stresses, and tip deflections."""
    from Nastran.ch4_v2_diagnostics import (
        LIFTING_GROUP_PIDS,
        extract_model_element_geometry_and_rbe3,
        summarize_cbeam_subcase,
        weighted_percentile,
    )

    geom_info = extract_model_element_geometry_and_rbe3(struct_model) if struct_model is not None else None
    pid_map = dict(eid_to_pid) if eid_to_pid is not None else (geom_info["ctria3_pid"] if geom_info is not None else None)
    area_map = dict(eid_to_area) if eid_to_area is not None else (geom_info["ctria3_area"] if geom_info is not None else None)
    cb_pid_map = dict(cbeam_eid_to_pid) if cbeam_eid_to_pid is not None else (geom_info["cbeam_pid"] if geom_info is not None else {})
    cb_len_map = dict(cbeam_eid_to_length) if cbeam_eid_to_length is not None else (geom_info["cbeam_length"] if geom_info is not None else {})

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
        vm_p995_aw = 0.0
        vm_max_eid: int | None = None
        vm_max_pid: int | None = None
        vm_by_pid: dict[int, float] = {}
        by_group: dict[str, dict[str, Any]] = {}
        if sc_id in op2.op2_results.stress.ctria3_stress:
            st = op2.op2_results.stress.ctria3_stress[sc_id]
            vm_raw = np.abs(np.asarray(st.data[0, :, 7], dtype=float))
            eids = np.asarray(st.element_node[:, 0], dtype=int)
            if pid_map:
                valid_mask = np.ones(len(eids), dtype=bool)
                for i, eid in enumerate(eids):
                    pid = pid_map.get(int(eid), -1)
                    if exclude_pids and pid in exclude_pids:
                        valid_mask[i] = False
                    else:
                        v = float(vm_raw[i])
                        if v > vm_by_pid.get(pid, 0.0):
                            vm_by_pid[pid] = v
                vm_valid = vm_raw[valid_mask]
                eids_valid = eids[valid_mask]
            else:
                vm_valid = vm_raw
                eids_valid = eids

            if len(vm_valid):
                peak_i = int(np.argmax(vm_valid))
                vm_max = float(vm_valid[peak_i])
                vm_max_eid = int(eids_valid[peak_i])
                vm_max_pid = int(pid_map.get(vm_max_eid, -1)) if pid_map else None
                vm_p995 = float(np.percentile(vm_valid, 99.5))

                # Per-element max(Z1, Z2) for area-weighted p99.5
                elem_max: dict[int, float] = {}
                for ei, vv in zip(eids_valid, vm_valid):
                    eii = int(ei)
                    vf = float(vv)
                    prev = elem_max.get(eii)
                    if prev is None or vf > prev:
                        elem_max[eii] = vf
                ueids = np.array(list(elem_max.keys()), dtype=int)
                uvals = np.array([elem_max[int(e)] for e in ueids], dtype=float)
                if area_map:
                    uareas = np.array([float(area_map.get(int(e), 0.0)) for e in ueids], dtype=float)
                    vm_p995_aw = weighted_percentile(uvals, uareas, 99.5)
                else:
                    vm_p995_aw = float(np.percentile(uvals, 99.5))

                if pid_map:
                    pids_valid_arr = np.array([pid_map.get(int(e), -1) for e in eids_valid], dtype=int)
                    pids_u_arr = np.array([pid_map.get(int(e), -1) for e in ueids], dtype=int)
                    for gkey, gpids in LIFTING_GROUP_PIDS.items():
                        rmask = np.isin(pids_valid_arr, list(gpids))
                        umask = np.isin(pids_u_arr, list(gpids))
                        if not np.any(rmask):
                            by_group[gkey] = {
                                "p995_mpa": 0.0,
                                "p995_area_weighted_mpa": 0.0,
                                "max_mpa": 0.0,
                                "max_eid": None,
                                "max_pid": None,
                            }
                            continue
                        g_uvals = uvals[umask]
                        g_ueids = ueids[umask]
                        g_pk = int(np.argmax(g_uvals))
                        g_pk_eid = int(g_ueids[g_pk])
                        if area_map:
                            g_uareas = np.array([float(area_map.get(int(e), 0.0)) for e in g_ueids], dtype=float)
                            g_p995_aw = weighted_percentile(g_uvals, g_uareas, 99.5) / 1e6
                        else:
                            g_p995_aw = float(np.percentile(g_uvals, 99.5)) / 1e6
                        by_group[gkey] = {
                            "p995_mpa": float(np.percentile(vm_valid[rmask], 99.5)) / 1e6,
                            "p995_area_weighted_mpa": float(g_p995_aw),
                            "max_mpa": float(g_uvals[g_pk]) / 1e6,
                            "max_eid": g_pk_eid,
                            "max_pid": int(pid_map.get(g_pk_eid, -1)),
                        }

        # CBEAM axial + bending stresses (sxc, sxd, sxe, sxf, smax, smin)
        cbeam_info: dict[str, Any] = {
            "elem_count": 0,
            "max_pa": 0.0,
            "max_mpa": 0.0,
            "max_tension_mpa": 0.0,
            "max_compression_mpa": 0.0,
            "p995_unweighted_mpa": 0.0,
            "p995_length_weighted_mpa": 0.0,
            "max_eid": None,
            "max_pid": None,
            "by_pid": {},
        }
        if sc_id in op2.op2_results.stress.cbeam_stress:
            cb_tab = op2.op2_results.stress.cbeam_stress[sc_id]
            if geom_info is not None:
                cbeam_sum = summarize_cbeam_subcase(cb_tab, geom_info)
                cbeam_info = dict(cbeam_sum, max_pa=float(cbeam_sum["max_mpa"]) * 1e6)
            else:
                cb_data = np.asarray(cb_tab.data[0], dtype=float)
                cb_eids = np.asarray(cb_tab.element_node[:, 0], dtype=int)
                cb_abs = np.max(np.abs(cb_data[:, :6]), axis=1)
                elem_cb: dict[int, float] = {}
                for ei, vv in zip(cb_eids, cb_abs):
                    eii = int(ei)
                    vf = float(vv)
                    prev = elem_cb.get(eii)
                    if prev is None or vf > prev:
                        elem_cb[eii] = vf
                if elem_cb:
                    u_ce = np.array(list(elem_cb.keys()), dtype=int)
                    u_cv = np.array([elem_cb[int(e)] for e in u_ce], dtype=float)
                    pk_c = int(np.argmax(u_cv))
                    pk_ceid = int(u_ce[pk_c])
                    if cb_len_map:
                        u_cl = np.array([float(cb_len_map.get(int(e), 0.0)) for e in u_ce], dtype=float)
                        p995_lw = weighted_percentile(u_cv, u_cl, 99.5) / 1e6
                    else:
                        p995_lw = float(np.percentile(u_cv, 99.5)) / 1e6
                    cbeam_info = {
                        "elem_count": int(len(u_ce)),
                        "max_pa": float(u_cv[pk_c]),
                        "max_mpa": float(u_cv[pk_c]) / 1e6,
                        "max_tension_mpa": float(np.max(cb_data[:, 4])) / 1e6,
                        "max_compression_mpa": float(np.min(cb_data[:, 5])) / 1e6,
                        "p995_unweighted_mpa": float(np.percentile(cb_abs, 99.5)) / 1e6,
                        "p995_length_weighted_mpa": float(p995_lw),
                        "max_eid": pk_ceid,
                        "max_pid": int(cb_pid_map.get(pk_ceid, -1)) if cb_pid_map else None,
                        "by_pid": {},
                    }

        results.append(
            {
                "subcase": int(sc_id),
                "e_ratio": e_rat,
                "max_abs_w_tip_m": max(w_abs) if w_abs else 0.0,
                "max_abs_twist_deg": max(tw_abs) if tw_abs else 0.0,
                "vm_max_pa": vm_max,
                "vm_max_mpa": vm_max / 1e6,
                "vm_max_eid": vm_max_eid,
                "vm_max_pid": vm_max_pid,
                "vm_p995_pa": vm_p995,
                "vm_p995_mpa": vm_p995 / 1e6,
                "vm_p995_area_weighted_pa": vm_p995_aw,
                "vm_p995_area_weighted_mpa": vm_p995_aw / 1e6,
                "vm_by_pid_mpa": {str(k): round(v / 1e6, 3) for k, v in sorted(vm_by_pid.items())},
                "lifting_surface_by_group": by_group,
                "cbeam_stress": cbeam_info,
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
