"""Chapter 4 structural sizing, 5-group analytical mass synthesis, frame RBE3 mount, and Sculptor mapping."""

from __future__ import annotations

import copy
import io
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.ch4_config import (
    BASE_KNEE_BDF,
    BASE_KNEE_MSH,
    BARE_MASS_BASE_KG,
    E0_PA,
    MASS_NS_KG,
    MORPH_DOE_61_ROOT,
    MORPH_KEYS, MORPH_BOUNDS, SCULPTOR_SOURCE_DIR, SCULPTOR_EXE, X_G_STAR_MM,
    NU_MAT,
    RAW_SCALE_FOR_BASELINE,
    RHO_MAT,
    SIZING_GROUPS,
    SIZING_KEYS,
    SIZING_PID_TO_GROUP,
)
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.skinless_model import validate_dependencies

T_FRD = np.diag([-1.0, 1.0, -1.0])
FUSELAGE_FRAME_PIDS = {13000005, 13000007}
PRIMARY_FRAME_PIDS = {13000005}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def normalize_sizing_dict(x_s: dict[str, float] | list[float] | tuple[float, ...] | np.ndarray) -> dict[str, float]:
    """Convert vector or dict into canonical 4D sizing dictionary."""
    if isinstance(x_s, dict):
        result = {k: float(x_s[k]) for k in SIZING_KEYS}
    else:
        arr = np.asarray(x_s, dtype=float).ravel()
        _require(arr.size == len(SIZING_KEYS), f"Expected {len(SIZING_KEYS)} sizing values, got {arr.size}")
        result = {k: float(v) for k, v in zip(SIZING_KEYS, arr)}
    for g in SIZING_GROUPS:
        val = result[g.key]
        _require(math.isfinite(val) and g.lower <= val <= g.upper, f"Sizing scale for {g.key} must be in [{g.lower}, {g.upper}], got {val}")
    return result


def has_nsm_mass_freezing(model: BDF) -> bool:
    """Detect whether model uses NSM19103 mass freezing (MAT1 rho == 0 + NSM cards)."""
    mats = list(model.materials.values())
    has_zero_rho = any(m.type == "MAT1" and float(m.rho or 0.0) == 0.0 for m in mats)
    has_nsm = bool(model.nsms)
    return has_zero_rho and has_nsm


def _element_nsm_map(model: BDF) -> dict[int, float]:
    """Return {eid: nsm_value_per_area_or_length} for NSM cards in the model."""
    out: dict[int, float] = {}
    for nsm_list in model.nsms.values():
        for card in nsm_list:
            if card.type == "NSM":
                for eid in card.ids:
                    out[int(eid)] = out.get(int(eid), 0.0) + float(card.value)
            elif card.type == "NSM1":
                val = float(card.value)
                ids_set = set(int(x) for x in card.ids if isinstance(x, (int, np.integer)))
                for eid, elem in model.elements.items():
                    if elem.pid in ids_set:
                        out[int(eid)] = out.get(int(eid), 0.0) + val
    return out


def _element_geometry_measure(model: BDF, elem) -> tuple[float, np.ndarray]:
    """Return (area_or_length, centroid_xyz) for CTRIA3 / CQUAD4 / CBEAM / CBAR."""
    pts = np.array([model.nodes[nid].xyz for nid in elem.node_ids], dtype=float)
    if elem.type == "CTRIA3":
        area = 0.5 * float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
        return area, pts.mean(axis=0)
    if elem.type == "CQUAD4":
        a1 = 0.5 * float(np.linalg.norm(np.cross(pts[1] - pts[0], pts[2] - pts[0])))
        a2 = 0.5 * float(np.linalg.norm(np.cross(pts[2] - pts[0], pts[3] - pts[0])))
        return a1 + a2, pts.mean(axis=0)
    if elem.type in ("CBEAM", "CBAR"):
        length = float(np.linalg.norm(pts[1] - pts[0]))
        return length, 0.5 * (pts[0] + pts[1])
    raise ValueError(f"Unsupported element type for mass calculation: {elem.type}")


def apply_sizing_to_model(
    model: BDF,
    x_s: dict[str, float] | list[float] | np.ndarray,
    *,
    e_pa: float = E0_PA,
) -> dict[str, Any]:
    """Apply 4D lifting-surface PSHELL physical thickness scaling (and proportional NSM19103 scaling)."""
    scales = normalize_sizing_dict(x_s)
    nsm_frozen = has_nsm_mass_freezing(model)

    # Set material modulus cleanly without altering rho/nu
    for mat in model.materials.values():
        if mat.type == "MAT1":
            mat.e = float(e_pa)
            mat.g = float(e_pa) / (2.0 * (1.0 + float(mat.nu)))

    # Scale PSHELL thicknesses relative to Scheme A [7, 7, 7, 5] mm baseline; NSM19103 scales vs raw [7, 7, 7, 5] mm BDF
    applied_thickness: dict[int, float] = {}
    pid_scale: dict[int, float] = {}
    for g in SIZING_GROUPS:
        lam = scales[g.key]
        lam_raw = lam * g.raw_scale_at_baseline
        for pid in g.pids:
            _require(pid in model.properties, f"Missing expected PSHELL PID {pid} ({g.key})")
            prop = model.properties[pid]
            _require(prop.type == "PSHELL", f"Expected PSHELL for PID {pid}, got {prop.type}")
            old_t = float(prop.t)
            _require(
                abs(old_t - g.raw_bdf_t_m) < 1e-6,
                f"Expected raw BDF thickness {g.raw_bdf_t_m} m for PID {pid} ({g.key}), got {old_t} m",
            )
            new_t = g.baseline_t_m * lam
            prop.t = new_t
            applied_thickness[pid] = new_t
            pid_scale[pid] = lam_raw

    # If model uses NSM19103 reference-mass freezing, scale NSM values of elements in scaled PIDs
    scaled_nsm_count = 0
    if nsm_frozen:
        eid_to_pid = {int(eid): int(elem.pid) for eid, elem in model.elements.items()}
        for nsm_list in model.nsms.values():
            for card in nsm_list:
                if card.type == "NSM":
                    # Each NSM card in this repo carries one element or same-PID elements
                    pids_in_card = {eid_to_pid.get(int(eid)) for eid in card.ids}
                    matched = [pid_scale[p] for p in pids_in_card if p in pid_scale]
                    if matched:
                        _require(
                            len(set(matched)) == 1 and len(pids_in_card) == 1,
                            f"Mixed-PID NSM card cannot be scaled uniformly: {pids_in_card}",
                        )
                        card.value = float(card.value) * matched[0]
                        scaled_nsm_count += 1
                elif card.type == "NSM1":
                    pids_in_card = {int(x) for x in card.ids if isinstance(x, (int, np.integer))}
                    matched = [pid_scale[p] for p in pids_in_card if p in pid_scale]
                    if matched:
                        _require(
                            len(set(matched)) == 1 and len(pids_in_card) == len(matched),
                            f"Mixed-PID NSM1 card cannot be scaled uniformly: {pids_in_card}",
                        )
                        card.value = float(card.value) * matched[0]
                        scaled_nsm_count += 1

    return {
        "x_s": scales,
        "e_pa": float(e_pa),
        "nsm_frozen": nsm_frozen,
        "scaled_nsm_cards": scaled_nsm_count,
        "applied_thickness_m": applied_thickness,
    }


def compute_5group_mass_properties(model: BDF) -> dict[str, dict[str, Any]]:
    """Decompose bare structural mass, CG, and inertia-about-origin into 5 linear groups.

    Groups: 'fixed', 'wi', 'wo', 'tail', 'wr'.
    Uses centroid-lumped element masses (consistent with Chapter 3 pyNastran & Nastran COUPMASS).
    """
    nsm_frozen = has_nsm_mass_freezing(model)
    nsm_map = _element_nsm_map(model) if nsm_frozen else {}
    group_names = ("fixed",) + SIZING_KEYS
    mass_acc = {k: 0.0 for k in group_names}
    mr_acc = {k: np.zeros(3, dtype=float) for k in group_names}
    io_acc = {k: np.zeros((3, 3), dtype=float) for k in group_names}

    for eid, elem in model.elements.items():
        measure, c = _element_geometry_measure(model, elem)
        prop = model.properties[elem.pid]
        if nsm_frozen:
            nsm_val = nsm_map.get(int(eid), 0.0)
            m = nsm_val * measure
        else:
            if prop.type == "PSHELL":
                mat = model.materials[prop.mid1]
                m = float(mat.rho) * float(prop.t) * measure
            elif prop.type in ("PBEAM", "PBAR"):
                mat = model.materials[prop.mid]
                area = float(prop.A[0]) if prop.type == "PBEAM" else float(prop.A)
                m = float(mat.rho) * area * measure
            else:
                m = 0.0
        gkey = SIZING_PID_TO_GROUP.get(int(elem.pid), "fixed")
        mass_acc[gkey] += m
        mr_acc[gkey] += m * c
        r2 = float(np.dot(c, c))
        io_acc[gkey] += m * (r2 * np.eye(3) - np.outer(c, c))

    # Add intrinsic zero-mass CONM2 inertia tensors (present on NSM19103 mapped models) into 'fixed'
    for conm in model.masses.values():
        if conm.type == "CONM2":
            m_c = float(conm.mass)
            xyz = np.asarray(model.nodes[conm.nid].xyz, dtype=float) + np.asarray(conm.X, dtype=float)
            i11, i21, i22, i31, i32, i33 = [float(v) for v in conm.I]
            # Nastran CONM2 stores I11, I21=-Ixy, I22, I31=-Ixz, I32=-Iyz, I33
            i_local = np.array([[i11, i21, i31], [i21, i22, i32], [i31, i32, i33]], dtype=float)
            mass_acc["fixed"] += m_c
            mr_acc["fixed"] += m_c * xyz
            r2 = float(np.dot(xyz, xyz))
            io_acc["fixed"] += i_local + m_c * (r2 * np.eye(3) - np.outer(xyz, xyz))

    groups: dict[str, dict[str, Any]] = {}
    for k in group_names:
        m = mass_acc[k]
        cg = (mr_acc[k] / m).tolist() if m > 0.0 else [0.0, 0.0, 0.0]
        groups[k] = {
            "mass_kg": float(m),
            "cg_basic_m": cg,
            "I_origin_basic_kg_m2": io_acc[k].tolist(),
        }
    return groups


def combine_mass_properties_from_groups(
    groups: dict[str, dict[str, Any]],
    x_s: dict[str, float] | list[float] | np.ndarray,
    x_ns_m: float,
    mass_ns_kg: float = MASS_NS_KG,
    *,
    groups_are_raw_bdf: bool = True,
) -> dict[str, Any]:
    """Exact analytical Steiner synthesis of mass, CG, and BASIC/FRD inertia for any (x_s, x_ns)."""
    scales = normalize_sizing_dict(x_s)
    total_mass = 0.0
    bare_mass = 0.0
    mr = np.zeros(3, dtype=float)
    io = np.zeros((3, 3), dtype=float)

    for k, gdata in groups.items():
        if k == "fixed":
            lam = 1.0
        else:
            lam = scales[k] * (RAW_SCALE_FOR_BASELINE[k] if groups_are_raw_bdf else 1.0)
        m = lam * float(gdata["mass_kg"])
        cg = np.asarray(gdata["cg_basic_m"], dtype=float)
        i_orig = lam * np.asarray(gdata["I_origin_basic_kg_m2"], dtype=float)
        bare_mass += m
        total_mass += m
        mr += m * cg
        io += i_orig

    cg_bare = mr / bare_mass
    r2_bare = float(np.dot(cg_bare, cg_bare))
    i_bare_basic = io - bare_mass * (r2_bare * np.eye(3) - np.outer(cg_bare, cg_bare))

    # Add non-structural point mass at BASIC [x_ns_m, 0, 0]
    p_ns = np.array([float(x_ns_m), 0.0, 0.0], dtype=float)
    m_ns = float(mass_ns_kg)
    total_mass += m_ns
    mr += m_ns * p_ns
    io += m_ns * (float(np.dot(p_ns, p_ns)) * np.eye(3) - np.outer(p_ns, p_ns))

    cg_total = mr / total_mass
    r2_tot = float(np.dot(cg_total, cg_total))
    i_total_basic = io - total_mass * (r2_tot * np.eye(3) - np.outer(cg_total, cg_total))
    i_total_frd = T_FRD @ i_total_basic @ T_FRD.T

    return {
        "bare_mass_kg": float(bare_mass),
        "mass_ns_kg": float(m_ns),
        "total_mass_kg": float(total_mass),
        "delta_bare_mass_kg": float(bare_mass - BARE_MASS_BASE_KG),
        "cg_bare_basic_m": cg_bare.tolist(),
        "cg_total_basic_m": cg_total.tolist(),
        "I_bare_basic_kg_m2": i_bare_basic.tolist(),
        "I_total_basic_kg_m2": i_total_basic.tolist(),
        "I_total_frd_kg_m2": i_total_frd.tolist(),
    }


def frame_rings(model: BDF, pids: set[int] = FUSELAGE_FRAME_PIDS) -> dict[float, set[int]]:
    """Extract fuselage transverse frame ring node sets keyed by rounded x-station (m)."""
    rings: dict[float, set[int]] = defaultdict(set)
    for elem in model.elements.values():
        if elem.type != "CBEAM" or elem.pid not in pids:
            continue
        xyz = np.array([model.nodes[n].xyz for n in elem.node_ids], dtype=float)
        if np.ptp(xyz[:, 0]) < 1e-4:
            rings[round(float(xyz[:, 0].mean()), 4)].update(int(n) for n in elem.node_ids)
    return dict(rings)


def mirror_node_lookup(model: BDF, *, tol_m: float = 1e-6) -> dict[int, int]:
    """Return exact y=0 mirror bijection mapping nid -> partner_nid on a symmetric BDF."""
    from scipy.spatial import cKDTree

    nids = sorted(int(n) for n in model.nodes)
    _require(bool(nids), "Model has no GRID nodes for mirror lookup.")
    xyz = np.asarray([model.nodes[n].xyz for n in nids], dtype=float)
    tree = cKDTree(xyz)
    dists, idxs = tree.query(xyz * np.array([1.0, -1.0, 1.0]), k=1)
    max_err = float(np.max(dists))
    _require(max_err <= float(tol_m), f"Structure failed y=0 mirror lookup: max_err={max_err:.3e} m > {tol_m:.1e} m")
    return {nids[i]: nids[int(j)] for i, j in enumerate(idxs)}


def _frame_ring_support_nodes(
    model: BDF,
    ring_nodes: set[int],
    refs: set[int],
    rbe_by_ref: dict[int, Any],
    *,
    include_rbe_linked: bool,
) -> tuple[list[int], str]:
    """Return (independent_support_nodes, support_kind) for one transverse frame ring."""
    direct_indep = sorted(ring_nodes - refs)
    if len(direct_indep) >= 6:
        xyz = np.array([model.nodes[n].xyz for n in direct_indep], dtype=float)
        if xyz[:, 1].min() < 0.0 < xyz[:, 1].max() and xyz[:, 2].min() < 0.0 < xyz[:, 2].max():
            return direct_indep, "bulkhead_direct"
    if not include_rbe_linked:
        return direct_indep, "bulkhead_direct"
    via_rbe: set[int] = set()
    for rn in ring_nodes:
        rbe = rbe_by_ref.get(int(rn))
        if rbe is None:
            continue
        for grp in rbe.Gijs:
            for g in grp:
                gi = int(g)
                if gi not in refs:
                    via_rbe.add(gi)
    combined = sorted(set(direct_indep) | via_rbe)
    return combined, "ring_frame_skin_rbe3"


def list_symmetric_fuselage_frame_stations(
    bdf_path_or_model: str | Path | BDF,
    *,
    x_min: float = 6.0,
    x_max: float = 11.5,
    include_rbe_linked: bool = True,
    pids: set[int] = FUSELAGE_FRAME_PIDS,
    mirror_tol_m: float = 1e-5,
) -> list[dict[str, Any]]:
    """Return all valid full-rank real fuselage transverse frame stations in [x_min, x_max] m.

    Includes both bulkhead frames (direct independent frame/web nodes) and transverse ring frames
    whose CBEAM nodes are RBE3 refgrids tied to independent circumferential fuselage skin nodes.
    """
    from scipy.spatial import cKDTree

    if isinstance(bdf_path_or_model, BDF):
        model = bdf_path_or_model
    else:
        path = Path(bdf_path_or_model)
        try:
            model = read_bdf_no_xref(path, punch=True)
            if not model.nodes:
                model = read_bdf_no_xref(path, punch=False)
        except Exception:
            model = read_bdf_no_xref(path, punch=False)

    refs = {int(r.refgrid) for r in model.rigid_elements.values()}
    rbe_by_ref = {int(r.refgrid): r for r in model.rigid_elements.values() if r.type == "RBE3"}
    rings = frame_rings(model, pids)
    primary_x = set(frame_rings(model, PRIMARY_FRAME_PIDS).keys())

    stations: list[dict[str, Any]] = []
    for x in sorted(rings):
        if not (float(x_min) - 1e-6 <= x <= float(x_max) + 1e-6):
            continue
        ring_nodes = rings[x]
        support, support_kind = _frame_ring_support_nodes(
            model, ring_nodes, refs, rbe_by_ref, include_rbe_linked=include_rbe_linked
        )
        if len(support) < 6:
            continue
        xyz = np.array([model.nodes[n].xyz for n in support], dtype=float)
        if not (xyz[:, 1].min() < 0.0 < xyz[:, 1].max() and xyz[:, 2].min() < 0.0 < xyz[:, 2].max()):
            continue
        point = np.array([float(x), 0.0, 0.0], dtype=float)
        design, _ = rigid_patch_matrix(xyz, point)
        if np.linalg.matrix_rank(design) != 6:
            continue
        singular = np.linalg.svd(design, compute_uv=False)
        cond = float(singular[0] / singular[-1]) if singular[-1] > 0.0 else float("inf")
        residual = float(np.linalg.norm(np.linalg.pinv(design) @ design - np.eye(6)))
        sup_tree = cKDTree(xyz)
        mdists, _ = sup_tree.query(xyz * np.array([1.0, -1.0, 1.0]), k=1)
        mirror_closed = bool(float(np.max(mdists)) <= float(mirror_tol_m))
        stations.append(
            {
                "x_m": float(x),
                "support_kind": support_kind,
                "is_primary_frame": bool(x in primary_x),
                "frame_node_count": int(len(ring_nodes)),
                "direct_indep_count": int(len(ring_nodes - refs)),
                "support_count": int(len(support)),
                "support_nodes": support,
                "x_span_m": [float(xyz[:, 0].min()), float(xyz[:, 0].max())],
                "condition_number": cond,
                "rigid_reproduction_residual": residual,
                "mirror_closed": mirror_closed,
            }
        )
    return stations


def mount_nonstructural_mass(
    model: BDF,
    x_ns_m: float,
    mass_kg: float = MASS_NS_KG,
    *,
    include_rbe_linked_frames: bool = False,
    enforce_mirror_symmetry: bool = False,
    mirror_tol_m: float = 1e-6,
) -> dict[str, Any]:
    """Mount non-structural CONM2 at BASIC [x_ns_m, 0, 0] via full-rank RBE3 to independent fuselage frame nodes."""
    _require(all(r.type == "RBE3" and not r.Gmi for r in model.rigid_elements.values()), "Unexpected RBE3/RBE2 card.")
    validate_dependencies(model)
    refs = {int(r.refgrid) for r in model.rigid_elements.values()}
    rbe_by_ref = {int(r.refgrid): r for r in model.rigid_elements.values() if r.type == "RBE3"}
    rings = frame_rings(model, FUSELAGE_FRAME_PIDS)
    point = np.array([float(x_ns_m), 0.0, 0.0], dtype=float)

    valid_rings: list[tuple[float, list[int], np.ndarray, str]] = []
    for x, nodes in sorted(rings.items(), key=lambda item: abs(item[0] - point[0])):
        support, skind = _frame_ring_support_nodes(
            model, nodes, refs, rbe_by_ref, include_rbe_linked=include_rbe_linked_frames
        )
        if len(support) < 6:
            continue
        xyz = np.array([model.nodes[n].xyz for n in support], dtype=float)
        if not (xyz[:, 1].min() < 0.0 < xyz[:, 1].max() and xyz[:, 2].min() < 0.0 < xyz[:, 2].max()):
            continue
        design, _ = rigid_patch_matrix(xyz, point)
        if np.linalg.matrix_rank(design) == 6:
            valid_rings.append((x, support, design, skind))
        if len(valid_rings) >= 2:
            break

    _require(bool(valid_rings), f"No full-rank fuselage frame ring available near x_ns={x_ns_m}")
    x_near, support_near, _, kind_near = valid_rings[0]
    # If x_ns lies well between two straddling frames, share across both rings for realistic bay load distribution
    used_frames = [x_near]
    used_kinds = [kind_near]
    support = list(support_near)
    if len(valid_rings) >= 2 and abs(x_near - point[0]) > 0.20:
        x_second, support_second, _, kind_second = valid_rings[1]
        if (x_near - point[0]) * (x_second - point[0]) <= 0.0:
            used_frames.append(x_second)
            used_kinds.append(kind_second)
            support = sorted(set(support_near) | set(support_second))

    support_mirror_closed = False
    if enforce_mirror_symmetry:
        mirror_map = mirror_node_lookup(model, tol_m=mirror_tol_m)
        mirrored_sup = {mirror_map[n] for n in support}
        _require(not (mirrored_sup & refs), "Mirror closure of mass mount frame support hit a dependent RBE3 refgrid.")
        support = sorted(set(support) | mirrored_sup)
        support_mirror_closed = True

    xyz_sup = np.array([model.nodes[n].xyz for n in support], dtype=float)
    design, _ = rigid_patch_matrix(xyz_sup, point)
    _require(np.linalg.matrix_rank(design) == 6, "Selected frame support is rank-deficient.")
    singular = np.linalg.svd(design, compute_uv=False)
    residual = float(np.linalg.norm(np.linalg.pinv(design) @ design - np.eye(6)))
    _require(residual < 1e-10, f"Mass mount rigid reproduction residual too large: {residual}")

    nid = max(model.nodes) + 1
    eid = max([*model.elements, *model.rigid_elements, *model.masses], default=0) + 1
    model.add_grid(nid, point)
    model.add_conm2(eid, nid, float(mass_kg), cid=0, X=[0.0, 0.0, 0.0], I=[0.0] * 6)
    model.add_rbe3(eid + 1, nid, "123456", [1.0], ["123"], [support])
    validate_dependencies(model)
    _require(nid not in refs and not (set(support) & refs), "Mass mount RBE3 has dependent support nodes.")

    return {
        "grid_id": int(nid),
        "conm2_id": int(eid),
        "rbe3_id": int(eid + 1),
        "position_basic_m": point.tolist(),
        "mass_kg": float(mass_kg),
        "support_frames_x_m": used_frames,
        "support_kinds": used_kinds,
        "support_count": len(support),
        "support_mirror_closed": support_mirror_closed,
        "condition_number": float(singular[0] / singular[-1]),
        "rigid_reproduction_residual": residual,
    }


def find_wing_monitor_points(model: BDF) -> dict[str, Any]:
    """Identify identical physical material monitor nodes for left/right wingtips (LE/TE), wingroots, and IMU."""
    points: dict[str, Any] = {}
    for side, inner_pid, outer_pid in (("left", 6, 4), ("right", 10, 8)):
        inner_nodes = {
            int(n) for e in model.elements.values() if e.type == "CTRIA3" and e.pid == inner_pid for n in e.node_ids
        }
        outer_nodes = {
            int(n) for e in model.elements.values() if e.type == "CTRIA3" and e.pid == outer_pid for n in e.node_ids
        }
        all_wing = inner_nodes | outer_nodes
        _require(bool(all_wing), f"Missing {side} wing skin elements.")

        # Wingtip max |y|
        y_abs = {n: abs(float(model.nodes[n].xyz[1])) for n in all_wing}
        y_max = max(y_abs.values())
        tip_nid = max(all_wing, key=lambda n: (y_abs[n], -n))

        # Tip chord station (within 2% of tip span) for LE/TE elastic twist recovery
        y_min_inner = min(abs(float(model.nodes[n].xyz[1])) for n in inner_nodes)
        span_band = max(0.15, 0.03 * (y_max - y_min_inner))
        tip_strip = [n for n in outer_nodes if y_abs[n] >= y_max - span_band]
        if len(tip_strip) < 2:
            tip_strip = sorted(outer_nodes, key=lambda n: -y_abs[n])[:12]
        tip_le = min(tip_strip, key=lambda n: (float(model.nodes[n].xyz[0]), n))
        tip_te = max(tip_strip, key=lambda n: (float(model.nodes[n].xyz[0]), -n))
        chord_tip_m = float(model.nodes[tip_te].xyz[0] - model.nodes[tip_le].xyz[0])
        _require(chord_tip_m > 0.1, f"{side} wingtip LE/TE chord too small: {chord_tip_m}")

        # Wingroot reference nodes (inner edge LE/TE & closest to tip x/z)
        root_strip = [n for n in inner_nodes if abs(abs(float(model.nodes[n].xyz[1])) - y_min_inner) < 0.08]
        if len(root_strip) < 2:
            root_strip = sorted(inner_nodes, key=lambda n: abs(float(model.nodes[n].xyz[1])))[:12]
        root_le = min(root_strip, key=lambda n: (float(model.nodes[n].xyz[0]), n))
        root_te = max(root_strip, key=lambda n: (float(model.nodes[n].xyz[0]), -n))
        tip_xyz = np.asarray(model.nodes[tip_nid].xyz, dtype=float)
        root_nid = min(
            root_strip,
            key=lambda n: float(np.linalg.norm(np.asarray(model.nodes[n].xyz)[[0, 2]] - tip_xyz[[0, 2]])),
        )

        points[f"{side}_wingtip"] = {"grid_id": int(tip_nid), "xyz_basic_m": tip_xyz.tolist()}
        points[f"{side}_wingtip_le"] = {"grid_id": int(tip_le), "xyz_basic_m": model.nodes[tip_le].xyz.tolist()}
        points[f"{side}_wingtip_te"] = {"grid_id": int(tip_te), "xyz_basic_m": model.nodes[tip_te].xyz.tolist()}
        chord = np.asarray(model.nodes[tip_te].xyz) - np.asarray(model.nodes[tip_le].xyz)
        points[f"{side}_wingtip_le_xyz"] = model.nodes[tip_le].xyz.tolist()
        points[f"{side}_wingtip_te_xyz"] = model.nodes[tip_te].xyz.tolist()
        points[f"{side}_tip_chord_xz_m"] = chord[[0, 2]].tolist()
        points[f"{side}_unloaded_twist_deg"] = math.degrees(math.atan2(-chord[2], chord[0]))
        points[f"{side}_wingtip_chord_m"] = chord_tip_m
        points[f"{side}_wingroot"] = {"grid_id": int(root_nid), "xyz_basic_m": model.nodes[root_nid].xyz.tolist()}
        points[f"{side}_wingroot_le"] = {"grid_id": int(root_le), "xyz_basic_m": model.nodes[root_le].xyz.tolist()}
        points[f"{side}_wingroot_te"] = {"grid_id": int(root_te), "xyz_basic_m": model.nodes[root_te].xyz.tolist()}
        points[f"{side}_semi_span_m"] = float(y_max)

    # Half-span reference (average of left/right max |y|; ~7.5 m for baseline)
    points["b_half_ref_m"] = 0.5 * (points["left_semi_span_m"] + points["right_semi_span_m"])

    # Forward fuselage keel IMU station (consistent with Chapter 5 imu_fwd near x=6.617 m)
    frames = frame_rings(model, PRIMARY_FRAME_PIDS)
    x_imu = min(frames, key=lambda x: (0 if 6.0 <= x <= 8.0 else 1, abs(x - 7.0)))
    ventral = [n for n in frames[x_imu] if model.nodes[n].xyz[2] < 0.0]
    imu_nid = min(ventral, key=lambda n: (abs(model.nodes[n].xyz[1]), model.nodes[n].xyz[2], n))
    points["imu_fwd"] = {"grid_id": int(imu_nid), "xyz_basic_m": model.nodes[imu_nid].xyz.tolist(), "frame_x_m": x_imu}
    return points


def write_clean_structure_include(model: BDF, output_path: str | Path, header_comment: str = "") -> bool:
    """Write a pure bulk include BDF (size=16 double, no executive/case control/ENDDATA).

    Returns True if the model uses NSM=19103 (caller must include 'NSM = 19103' in Case Control).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    uses_nsm = has_nsm_mass_freezing(model)

    m = copy.deepcopy(model)
    m.params.clear()
    m.methods.clear()
    m.case_control_deck = None
    m.executive_control_lines = []
    m.system_command_lines = []
    m.sol = None
    m.punch = True

    buf = io.StringIO()
    m.write_bdf(buf, size=16, is_double=True, write_header=False, enddata=False, close=False)
    prefix = f"$ {header_comment}\n" if header_comment else "$ Chapter 4 structural bulk include\n"
    text = prefix + buf.getvalue()
    if not out.is_file() or out.read_text(encoding="utf-8", errors="ignore") != text:
        out.write_text(text, encoding="utf-8", newline="\n")
    return uses_nsm


def resolve_morph_pool_paths(morph_id: int) -> tuple[str, Path, Path]:
    """Return (case_name, surface_msh_path, structure_bdf_path) for an id in 0..60."""
    if morph_id == 0:
        return "M00_ref", BASE_KNEE_MSH, BASE_KNEE_BDF
    _require(1 <= morph_id <= 60, "morph_id must be in 0..60")
    name = f"M{morph_id:02d}"
    folder = MORPH_DOE_61_ROOT / f"MA37B_RT_Morph_DOE_61_{morph_id}"
    msh = folder / f"MA37B_RT_Morph_DOE_61_{morph_id}.msh"
    bdf = folder / "structure" / "structure.bdf"
    _require(msh.is_file(), f"Missing morph surface MSH: {msh}")
    _require(bdf.is_file(), f"Missing morph structure BDF: {bdf}")
    return name, msh, bdf


def prepare_sized_mounted_structure(
    source_bdf: str | Path,
    x_s: dict[str, float] | list[float] | np.ndarray,
    x_ns_m: float,
    output_structure_bdf: str | Path,
    *,
    e_pa: float = E0_PA,
    mass_ns_kg: float = MASS_NS_KG,
    base_model: BDF | None = None,
    groups_baseline: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Load source BDF, apply 4D PSHELL sizing + 4000 kg frame RBE3 mount, write clean bulk include."""
    model = copy.deepcopy(base_model) if base_model is not None else read_bdf_no_xref(source_bdf)
    if groups_baseline is None:
        groups_baseline = compute_5group_mass_properties(model)
    sizing_info = apply_sizing_to_model(model, x_s, e_pa=e_pa)
    groups_after = compute_5group_mass_properties(model)
    mount_info = mount_nonstructural_mass(model, x_ns_m, mass_kg=mass_ns_kg)
    monitors = find_wing_monitor_points(model)
    mass_analytical = combine_mass_properties_from_groups(groups_baseline, x_s, x_ns_m, mass_ns_kg=mass_ns_kg)

    # Verify post-sizing BDF group sum agrees with analytical formula
    bare_post = sum(g["mass_kg"] for g in groups_after.values())
    rel_err = abs(bare_post - mass_analytical["bare_mass_kg"]) / max(mass_analytical["bare_mass_kg"], 1.0)
    _require(rel_err < 1e-10, f"Post-sizing bare mass mismatch: {bare_post} vs {mass_analytical['bare_mass_kg']}")

    uses_nsm = write_clean_structure_include(
        model,
        output_structure_bdf,
        header_comment=f"Ch4 x_s={sizing_info['x_s']} x_ns={x_ns_m:.4f}m E={e_pa/1e9:.2f}GPa",
    )
    return {
        "source_bdf": str(Path(source_bdf).resolve()),
        "structure_bdf": str(Path(output_structure_bdf).resolve()),
        "uses_nsm_19103": uses_nsm,
        "sizing": sizing_info,
        "mount": mount_info,
        "monitors": monitors,
        "mass_properties": mass_analytical,
        "groups_baseline": groups_baseline,
    }


def ensure_nsm_19103_raw_bdf(
    source_raw_bdf: str | Path,
    out_nsm_raw_bdf: str | Path,
) -> Path:
    """Ensure a raw structure BDF uses NSM=19103 mass representation (converting rho>0 baselines if needed)."""
    from pyNastran.bdf.case_control_deck import CaseControlDeck

    src = Path(source_raw_bdf)
    try:
        model = read_bdf_no_xref(src, punch=False)
        is_full_deck = True
    except Exception:
        model = read_bdf_no_xref(src, punch=True)
        is_full_deck = False

    if has_nsm_mass_freezing(model) and is_full_deck:
        return src

    if not has_nsm_mass_freezing(model):
        from Nastran.reference_material_mass import assign_reference_mass, reference_element_masses

        masses = reference_element_masses(model)
        if model.case_control_deck is None:
            model.case_control_deck = CaseControlDeck(["ECHO = NONE"])
        assign_reference_mass(model, masses)
    elif model.case_control_deck is None:
        model.case_control_deck = CaseControlDeck(["ECHO = NONE", "NSM = 19103"])

    model.sol = 103
    model.punch = False
    dst = Path(out_nsm_raw_bdf)
    dst.parent.mkdir(parents=True, exist_ok=True)
    model.write_bdf(str(dst), size=16, is_double=True, enddata=True)
    return dst


def prepare_symmetric_raw_bdf(
    source_raw_bdf: str | Path,
    out_sym_raw_bdf: str | Path,
    *,
    keep_side: str = "left",
    y_tol: float = 2.5e-3,
    write_symmetry_audit_json: str | Path | None = None,
) -> tuple[BDF, dict[str, Any], dict[str, dict[str, Any]]]:
    """Symmetrize a raw BDF once (reusing cached output if present) and return (model, audit, 5group_baseline)."""
    import tempfile
    from Nastran.ch5_rt_ase.symmetrize_structure import audit_structure_symmetry, symmetrize_raw_bdf

    src = Path(source_raw_bdf).resolve()
    sym_raw_path = Path(out_sym_raw_bdf).resolve()
    sym_raw_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path = Path(write_symmetry_audit_json).resolve() if write_symmetry_audit_json is not None else None

    if sym_raw_path.is_file():
        sym_raw_model = read_bdf_no_xref(sym_raw_path, punch=True)
        if audit_path is not None and audit_path.is_file():
            sym_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        else:
            sym_audit = audit_structure_symmetry(sym_raw_model, y_tol=y_tol, coord_tol=1e-9)
        sym_audit["reused_symmetric_raw"] = True
    else:
        with tempfile.TemporaryDirectory(dir=sym_raw_path.parent) as tmp:
            nsm_src = ensure_nsm_19103_raw_bdf(src, Path(tmp) / "raw_nsm19103.bdf")
            sym_audit = symmetrize_raw_bdf(
                nsm_src,
                sym_raw_path,
                y_tol=y_tol,
                keep_side=keep_side,
                write_audit_json=audit_path,
            )
            sym_audit["reused_symmetric_raw"] = False
        sym_raw_model = read_bdf_no_xref(sym_raw_path, punch=True)

    _require(bool(sym_audit["symmetric_ok"]), f"Symmetric raw BDF failed symmetry audit: {sym_audit}")
    _require(sym_audit["rbe3_counts"]["left"] == sym_audit["rbe3_counts"]["right"], "Asymmetric RBE3 left/right counts.")
    _require(sym_audit["crossing_elements"] == 0, f"Crossing elements remain: {sym_audit['crossing_elements']}")
    _require(float(sym_audit["abs_y_cg_m"]) < 1e-12, f"Raw symmetric |y_CG| >= 1e-12 m: {sym_audit['abs_y_cg_m']}")
    _require(sym_audit["ill_conditioned_rbe3_count"] == 0, "Ill-conditioned RBE3 found in symmetric raw BDF.")
    groups_baseline = compute_5group_mass_properties(sym_raw_model)
    return sym_raw_model, sym_audit, groups_baseline


def build_symmetric_ch4_structure(
    source_raw_bdf: str | Path,
    x_s: dict[str, float] | list[float] | np.ndarray,
    x_ns_m: float,
    output_structure_bdf: str | Path,
    *,
    symmetric_raw_bdf_cache: str | Path | None = None,
    sym_raw_model: BDF | None = None,
    sym_audit: dict[str, Any] | None = None,
    groups_baseline: dict[str, dict[str, Any]] | None = None,
    e_pa: float = E0_PA,
    mass_ns_kg: float = MASS_NS_KG,
    keep_side: str = "left",
    y_tol: float = 2.5e-3,
    include_rbe_linked_frames: bool = True,
    write_symmetry_audit_json: str | Path | None = None,
) -> dict[str, Any]:
    """Build strictly y=0 mirror-symmetric Ch4 v2 structure with 4-group sizing, real-frame NSM mount, and 5-group closure."""
    src = Path(source_raw_bdf).resolve()
    out_bdf = Path(output_structure_bdf).resolve()
    out_bdf.parent.mkdir(parents=True, exist_ok=True)

    # 1. Obtain or generate strictly y=0 symmetrized raw (7/7/7/5 mm, NSM=19103) BDF
    if symmetric_raw_bdf_cache is not None:
        sym_raw_path = Path(symmetric_raw_bdf_cache).resolve()
    else:
        sym_raw_path = out_bdf.with_name(f"{out_bdf.stem}_sym_raw.bdf")

    if sym_raw_model is None or sym_audit is None:
        sym_raw_model, sym_audit, loaded_groups = prepare_symmetric_raw_bdf(
            src,
            sym_raw_path,
            keep_side=keep_side,
            y_tol=y_tol,
            write_symmetry_audit_json=write_symmetry_audit_json,
        )
        if groups_baseline is None:
            groups_baseline = loaded_groups
    else:
        _require(bool(sym_audit["symmetric_ok"]), f"Provided symmetric raw BDF failed symmetry audit: {sym_audit}")
        if groups_baseline is None:
            groups_baseline = compute_5group_mass_properties(sym_raw_model)

    # 2. Apply 4D PSHELL sizing & mirror-closed real-frame 4000 kg NSM mount
    model = copy.deepcopy(sym_raw_model)
    sizing_info = apply_sizing_to_model(model, x_s, e_pa=e_pa)
    groups_after = compute_5group_mass_properties(model)
    mount_info = mount_nonstructural_mass(
        model,
        x_ns_m,
        mass_kg=mass_ns_kg,
        include_rbe_linked_frames=include_rbe_linked_frames,
        enforce_mirror_symmetry=True,
    )
    monitors = find_wing_monitor_points(model)
    mass_analytical = combine_mass_properties_from_groups(groups_baseline, x_s, x_ns_m, mass_ns_kg=mass_ns_kg)

    bare_post = sum(g["mass_kg"] for g in groups_after.values())
    rel_err = abs(bare_post - mass_analytical["bare_mass_kg"]) / max(mass_analytical["bare_mass_kg"], 1.0)
    _require(rel_err < 1e-10, f"Post-sizing bare mass mismatch: {bare_post} vs {mass_analytical['bare_mass_kg']}")

    cg_tot = mass_analytical["cg_total_basic_m"]
    i_tot = np.asarray(mass_analytical["I_total_basic_kg_m2"], dtype=float)
    ixx = max(abs(float(i_tot[0, 0])), 1e-30)
    _require(abs(float(cg_tot[1])) < 1e-12, f"Mounted symmetric |y_CG| >= 1e-12 m: {cg_tot[1]}")
    _require(abs(float(i_tot[0, 1])) / ixx < 1e-12, f"Mounted symmetric |Ixy|/Ixx >= 1e-12: {abs(i_tot[0, 1]) / ixx}")
    _require(abs(float(i_tot[1, 2])) / ixx < 1e-12, f"Mounted symmetric |Iyz|/Ixx >= 1e-12: {abs(i_tot[1, 2]) / ixx}")
    _require(bool(mount_info.get("support_mirror_closed")), "Mass mount RBE3 support is not mirror-closed.")

    uses_nsm = write_clean_structure_include(
        model,
        out_bdf,
        header_comment=f"Ch4 v2 symmetric x_s={sizing_info['x_s']} x_ns={x_ns_m:.4f}m E={e_pa/1e9:.2f}GPa",
    )
    frame_stations = [
        st["x_m"]
        for st in list_symmetric_fuselage_frame_stations(
            sym_raw_model, include_rbe_linked=include_rbe_linked_frames
        )
    ]
    return {
        "source_bdf": str(src),
        "symmetric_raw_bdf": str(sym_raw_path),
        "structure_bdf": str(out_bdf),
        "uses_nsm_19103": uses_nsm,
        "sizing": sizing_info,
        "mount": mount_info,
        "monitors": monitors,
        "mass_properties": mass_analytical,
        "groups_baseline": groups_baseline,
        "symmetry_audit": sym_audit,
        "frame_stations_m": frame_stations,
    }


class FromFrozenMap:
    """RT additive body+morph field expressed in the already frozen Knee coordinates."""

    def __init__(self, body, morph):
        self.body, self.morph = body, morph

    def apply(self, points, *, jacobian=False):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        body = self.body
        length, height, width = body.parameters
        span = body.hi - body.lo
        lower = body.lo + np.array([length, -width, 0.])
        upper = body.hi + np.array([0., width, height])
        original = points.copy()
        inside = np.all((points >= lower-1e-7) & (points <= upper+1e-7), axis=1)
        q = points[inside]
        if len(q):
            u = np.clip((q[:, 0]-lower[0])/(upper[0]-lower[0]), 0., 1.)
            for _ in range(30):
                derivative = body.dx(u) + length*body.dhead(u)
                _require(np.all(derivative > 0), "Frozen body is not invertible")
                correction = (body.longitudinal(u)+length*body.head(u)-q[:, 0])/derivative
                u -= correction
                if np.max(np.abs(correction)) < 1e-14:
                    break
            original[inside, 0] = body.longitudinal(u)
            original[inside, 1] = body.lo[1]+(q[:, 1]-lower[1])/(1+2*width/span[1])
            original[inside, 2] = body.lo[2]+(q[:, 2]-lower[2])/(1+height/span[2])
        b, jb = body.apply(original, jacobian=True)
        _require(np.max(np.linalg.norm(b-points, axis=1), initial=0.) < 1e-11, "Frozen body inverse failed")
        m, jm = self.morph.apply(original, jacobian=True)
        mapped = b + m - original
        gradient = (jb + jm - np.eye(3)) @ np.linalg.inv(jb)
        mapped[np.all(m == original, axis=1)] = points[np.all(m == original, axis=1)]
        _require(np.isfinite(mapped).all() and np.all(np.linalg.det(gradient) > 0), "Invalid RT material map")
        return (mapped, gradient) if jacobian else mapped


def generate_continuous_morph_geometry_and_structure(
    name: str,
    x_m: tuple[float, float, float] | list[float],
    out_dir: str | Path,
    *,
    ref_model: BDF | None = None,
    ref_masses: dict[int, float] | None = None,
    allow_run: bool = False,
) -> dict[str, Any]:
    """RT 12-zone Sculptor 3.8 and 2x3x2 material mapping.

    x_m=[SF deg, TW deg, HL mm] uses MORPH_BOUNDS; out_dir is the sole write
    root. ref_model/ref_masses optionally reuse the read-only Knee model/mass
    dictionary. allow_run=False requires existing native CAS/log/MSH; True
    authorizes Sculptor (600 s timeout). No Nastran or SSH is invoked here.
    Existing DEF with different parameters is rejected; upstream stays read-only.
    """
    import os
    import re
    import subprocess
    import sys
    import tempfile
    doe_dir = str(Path(__file__).resolve().parents[1] / "DOE_Calcu_process")
    if doe_dir not in sys.path:
        sys.path.insert(0, doe_dir)
    from DOE_Calcu_process.cas2msh import convert_one
    from DOE_Calcu_process.ma37b_body_structure import SculptorBodyMap
    from Nastran.sculptor_material_map import SculptorMaterialMap, transform_structure
    from Nastran.locked_morph_dual import clone_hardware, write_conserved_input
    from Nastran.reference_material_mass import assign_reference_mass, reference_element_masses
    from project_io.cbaero_fem_reader import read_native_msh

    _require(len(x_m) == 3 and all(math.isfinite(v) and lo <= v <= hi for v, (lo, hi) in zip(x_m, MORPH_BOUNDS)), "Invalid RT x_m")
    _require(Path(name).name == name and name not in (".", ".."), "Invalid geometry name")
    folder = Path(out_dir).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    msh_path, cas = folder / f"{name}.msh", folder / f"{name}.cas"
    definition, log = folder / f"{name}.def", folder / f"{name}.log"
    source_name = "MA37B_Base_New_RudderTwist"
    # All native working files are local copies; Sculptor never runs in the source directory.
    for source in SCULPTOR_SOURCE_DIR.glob(source_name + ".*"):
        dest = folder / source.name
        if not dest.exists():
            shutil.copy2(source, dest)
    vol = folder / (source_name + ".vol")
    names = re.findall(r"(?m)^\t([A-Za-z_]\w*)\s*$", vol.read_text(encoding="utf-8-sig"))
    values = dict.fromkeys(names, 0.)
    values.update(dict(zip(("Lhead", "Hbody", "Wbody"), X_G_STAR_MM)))
    values.update({side+k: float(v) for side in ("L_", "R_") for k, v in zip(MORPH_KEYS, x_m)})
    _require(set(values) == set(names), "RT Sculptor control groups missing")
    text = "\n".join([f"set_mdf\t{source_name}.mdf", *[f"deform_by_group\t{k}\t{v:.17g}" for k, v in values.items()], f"export\t{cas.name}", "exit", ""])
    if definition.exists():
        _require(definition.read_text(encoding="ascii") == text, "Existing DEF differs; preserve native case")
    else:
        definition.write_text(text, encoding="ascii")
    if not (cas.is_file() and log.is_file()):
        _require(allow_run, "Native RT geometry missing; explicit allow_run=True required for Sculptor")
        _require(not cas.exists() and not log.exists(), "Incomplete Sculptor case; preserve for inspection")
        env = os.environ.copy()
        if not any(k.lower() == "optimalsol_license" and v for k, v in env.items()) and os.name == "nt":
            import winreg
            for hive, loc in ((winreg.HKEY_CURRENT_USER, "Environment"), (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment")):
                try:
                    with winreg.OpenKey(hive, loc) as rk:
                        val, _ = winreg.QueryValueEx(rk, "optimalsol_LICENSE")
                    if isinstance(val, str) and val.strip():
                        env["optimalsol_LICENSE"] = os.path.expandvars(val)
                        break
                except OSError:
                    continue
        subprocess.run([str(SCULPTOR_EXE), "-d", str(definition)], cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=600, check=True)
    native_log = log.read_text(encoding="utf-8", errors="replace")
    _require(bool(re.search(r"Version:\s+3\.8(?:\.|\s|$)", native_log)) and "Finished processing" in native_log, "Sculptor 3.8 normal completion missing")
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        converted = convert_one(cas, Path(temp), .001)
        if msh_path.exists():
            _require(msh_path.read_bytes() == converted.read_bytes(), "Native CAS/MSH mismatch")
        else:
            shutil.copy2(converted, msh_path)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        field_def = Path(temp) / "field.def"
        field_def.write_text("\n".join(f"deform_by_group {k} {v}" for k, v in zip(("Lhead", "Hbody", "Wbody"), X_G_STAR_MM)), encoding="ascii")
        body = SculptorBodyMap.from_files(vol, field_def)
        field_def.write_text("\n".join(f"deform_by_group {side+k} {v}" for side in ("L_", "R_") for k, v in zip(MORPH_KEYS, x_m)), encoding="ascii")
        morph = SculptorMaterialMap.from_files(vol, field_def)
    field = FromFrozenMap(body, morph)
    source, mesh = read_native_msh(BASE_KNEE_MSH), read_native_msh(msh_path)
    _require(source.xyz.shape == mesh.xyz.shape, "RT surface topology changed")
    surf_err = float(np.max(np.linalg.norm(field.apply(source.xyz)-mesh.xyz, axis=1)))
    _require(surf_err < 1e-6, f"RT map surface error: {surf_err:.3e} m")
    bdf_path = folder / "structure" / "structure.bdf"
    base = ref_model if ref_model is not None else read_bdf_no_xref(BASE_KNEE_BDF)
    masses = ref_masses if ref_masses is not None else reference_element_masses(base)
    mapped = clone_hardware(base)
    map_diag = transform_structure(mapped, field)
    assign_reference_mass(mapped, masses)
    bdf_path.parent.mkdir(parents=True, exist_ok=True)
    write_conserved_input(mapped, bdf_path, masses)
    return {"name": name, "x_m": list(map(float, x_m)), "surface_msh": str(msh_path), "structure_bdf": str(bdf_path), "surface_map_max_error_m": surf_err, "map_diagnostics": map_diag}
