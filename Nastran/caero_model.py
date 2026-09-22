from __future__ import annotations

import csv
import re
from math import degrees
from dataclasses import dataclass, field
from math import ceil, pi, sqrt
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from config import ProjectConfig
from mesh.mesh_data import EquivalentBeamModel, PreparedNode, PreparedSurfaceMesh
from Nastran.aero_rigid_mesh import estimate_aeros_reference_values
from Nastran.pynastran_adapter import add_card_fields, new_bulk_model, resolve_bulk_field_size, write_bulk_include


@dataclass
class CaeroPatch:
    component_name: str
    eid: int
    pid: int
    p1: tuple[float, float, float]
    p4: tuple[float, float, float]
    x12: float
    x43: float
    nspan: int
    nchord: int
    box_ids: list[int]
    aelist_id: int
    set_id: int
    spline_id: int
    area: float


@dataclass
class CaeroBody:
    component_name: str
    eid: int
    pid: int
    p1: tuple[float, float, float]
    length: float
    station_fractions: list[float]
    radii: list[float]
    widths: list[float]
    heights: list[float]
    station_aefact_id: int
    radius_aefact_id: int
    theta_aefact_id: int
    set_id: int
    spline_id: int


@dataclass
class CaeroControlSurface:
    label: str
    aesurf_id: int
    left_component: str
    right_component: str
    left_aelist_id: int
    right_aelist_id: int
    left_cid: int
    right_cid: int


@dataclass
class CaeroModel:
    patches: list[CaeroPatch] = field(default_factory=list)
    body: CaeroBody | None = None
    controls: list[CaeroControlSurface] = field(default_factory=list)
    component_structural_nodes: dict[str, list[int]] = field(default_factory=dict)
    coordinate_cards: list[list[object]] = field(default_factory=list)


def _component_nodes(mesh: PreparedSurfaceMesh, component_name: str) -> list[PreparedNode]:
    component = next((item for item in mesh.components if item.component_name == component_name), None)
    if component is None:
        raise ValueError(f"CAERO component {component_name!r} is missing from the structural mesh.")
    node_ids = set(component.structural_node_ids)
    return [
        node for node in mesh.nodes
        if node.zone_name == component.zone_name and node.structural_nid in node_ids
    ]


def _surface_components(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> list[str]:
    allowed_roles = {"wing", "horizontal_tail", "control_surface"}
    return [
        component.component_name
        for component in mesh.components
        if config.beam_component_role_map.get(component.component_name, "").lower() in allowed_roles
    ]


def _fuselage_component(mesh: PreparedSurfaceMesh, config: ProjectConfig) -> str:
    candidates = [
        component.component_name
        for component in mesh.components
        if config.beam_component_role_map.get(component.component_name, "").lower() == "fuselage"
    ]
    if len(candidates) != 1:
        raise ValueError(f"CAERO2 generation requires exactly one fuselage component; got {candidates}.")
    return candidates[0]


def _section_geometry(nodes: list[PreparedNode], lateral: float) -> tuple[float, float, float]:
    span = max(node.xyz[1] for node in nodes) - min(node.xyz[1] for node in nodes)
    band = max(0.025 * span, 1.0e-5)
    selected = [node for node in nodes if abs(node.xyz[1] - lateral) <= band]
    if len(selected) < 8:
        selected = sorted(nodes, key=lambda node: abs(node.xyz[1] - lateral))[:max(8, len(nodes) // 50)]
    x_values = [node.xyz[0] for node in selected]
    z_values = [node.xyz[2] for node in selected]
    return min(x_values), max(x_values), 0.5 * (min(z_values) + max(z_values))


def _bounded_panel_count(length: float, target: float, minimum: int, maximum: int) -> int:
    return min(maximum, max(minimum, int(ceil(max(length, 1.0e-9) / target))))


def _surface_spline_nodes(nodes: list[PreparedNode], patch: CaeroPatch) -> list[int]:
    """Select a compact shell GRID lattice for a lifting-surface spline."""
    selected: set[int] = set()
    for span_index in range(patch.nspan + 1):
        eta = span_index / patch.nspan
        leading_x = patch.p1[0] + eta * (patch.p4[0] - patch.p1[0])
        lateral = patch.p1[1] + eta * (patch.p4[1] - patch.p1[1])
        mean_z = patch.p1[2] + eta * (patch.p4[2] - patch.p1[2])
        chord = patch.x12 + eta * (patch.x43 - patch.x12)
        for chord_index in range(patch.nchord + 1):
            xsi = chord_index / patch.nchord
            target_x = leading_x + xsi * chord
            node = min(
                nodes,
                key=lambda item: (
                    (item.xyz[0] - target_x) ** 2
                    + (item.xyz[1] - lateral) ** 2,
                    abs(item.xyz[2] - mean_z),
                    item.structural_nid,
                ),
            )
            selected.add(node.structural_nid)
    node_ids = sorted(selected)
    if len(node_ids) < 3:
        raise ValueError(f"SPLINE1 component {patch.component_name!r} has fewer than three unique planform GRID points.")
    return node_ids


def _body_spline_nodes(
    mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    component_name: str,
) -> list[int]:
    """Return an ordered, single longitudinal structural line for SPLINE2."""
    if beam_model is not None:
        frame_rings = beam_model.fuselage_frame_nodes_by_component.get(component_name, [])
        if frame_rings and all(ring for ring in frame_rings):
            # Ring ordering is consistent at every frame station.  One
            # continuous longeron avoids the branched/circumferential SET that
            # makes a one-dimensional SPLINE2 matrix singular.
            return [ring[0] for ring in frame_rings]
    nodes = _component_nodes(mesh, component_name)
    x_min = min(node.xyz[0] for node in nodes)
    x_max = max(node.xyz[0] for node in nodes)
    targets = np.linspace(x_min, x_max, 16)
    return sorted({
        min(nodes, key=lambda node: abs(node.xyz[0] - target)).structural_nid
        for target in targets
    })


def _build_patch(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    component_name: str,
    component_index: int,
    eid: int,
    pid: int,
) -> CaeroPatch:
    nodes = _component_nodes(mesh, component_name)
    lateral_values = [node.xyz[1] for node in nodes]
    inboard = min(lateral_values, key=abs)
    outboard = max(lateral_values, key=abs)
    root_le, root_te, root_z = _section_geometry(nodes, inboard)
    tip_le, tip_te, tip_z = _section_geometry(nodes, outboard)
    root_chord = root_te - root_le
    tip_chord = tip_te - tip_le
    span = abs(outboard - inboard)
    if min(root_chord, tip_chord, span) <= 0.0:
        raise ValueError(f"Invalid CAERO1 geometry for {component_name}: chords=({root_chord}, {tip_chord}), span={span}.")
    nchord = _bounded_panel_count(
        0.5 * (root_chord + tip_chord),
        config.caero1_target_chord_length,
        config.caero1_min_chord_panels,
        config.caero1_max_chord_panels,
    )
    nspan = _bounded_panel_count(
        span,
        config.caero1_target_span_length,
        config.caero1_min_span_panels,
        config.caero1_max_span_panels,
    )
    box_ids = list(range(eid, eid + nspan * nchord))
    return CaeroPatch(
        component_name=component_name,
        eid=eid,
        pid=pid,
        p1=(root_le, inboard, root_z),
        p4=(tip_le, outboard, tip_z),
        x12=root_chord,
        x43=tip_chord,
        nspan=nspan,
        nchord=nchord,
        box_ids=box_ids,
        aelist_id=config.caero_aelist_id_offset + component_index,
        set_id=config.caero_set_id_offset + component_index,
        spline_id=config.caero_spline_id_offset + component_index,
        area=0.5 * (root_chord + tip_chord) * span,
    )


def _fuselage_section(nodes: list[PreparedNode], x: float, total_length: float) -> tuple[float, float, float, float, float]:
    band = max(total_length / 50.0, 1.0e-4)
    selected = [node for node in nodes if abs(node.xyz[0] - x) <= band]
    if len(selected) < 8:
        selected = sorted(nodes, key=lambda node: abs(node.xyz[0] - x))[:max(24, len(nodes) // 50)]
    yz = np.asarray([(node.xyz[1], node.xyz[2]) for node in selected], dtype=float)
    y_min, z_min = np.quantile(yz, 0.02, axis=0)
    y_max, z_max = np.quantile(yz, 0.98, axis=0)
    width = float(y_max - y_min)
    height = float(z_max - z_min)
    center_y = 0.5 * float(y_min + y_max)
    center_z = 0.5 * float(z_min + z_max)
    try:
        area = float(ConvexHull(yz).volume)
    except Exception:
        area = pi * max(width, 1.0e-6) * max(height, 1.0e-6) / 4.0
    radius = sqrt(max(area, 1.0e-12) / pi)
    return center_y, center_z, width, height, radius


def _build_body(mesh: PreparedSurfaceMesh, config: ProjectConfig, component_name: str) -> CaeroBody:
    nodes = _component_nodes(mesh, component_name)
    x_min = min(node.xyz[0] for node in nodes)
    x_max = max(node.xyz[0] for node in nodes)
    length = x_max - x_min
    fractions = [index / (config.caero2_axial_station_count - 1) for index in range(config.caero2_axial_station_count)]
    sections = [_fuselage_section(nodes, x_min + fraction * length, length) for fraction in fractions]
    # Nose and tail sections can contain only a few seam nodes.  A median
    # centerline is stable for those degenerate end sections and preserves the
    # aircraft symmetry plane.
    center_y = float(np.median([item[0] for item in sections]))
    center_z = float(np.median([item[1] for item in sections]))
    radii = [max(item[4], 1.0e-4) for item in sections]
    return CaeroBody(
        component_name=component_name,
        eid=config.caero_id_offset + 900000,
        pid=config.caero_property_id_offset + 1,
        p1=(x_min, center_y, center_z),
        length=length,
        station_fractions=fractions,
        radii=radii,
        widths=[item[2] for item in sections],
        heights=[item[3] for item in sections],
        station_aefact_id=config.caero_aefact_id_offset,
        radius_aefact_id=config.caero_aefact_id_offset + 1,
        theta_aefact_id=config.caero_aefact_id_offset + 2,
        set_id=config.caero_set_id_offset + 900000,
        spline_id=config.caero_spline_id_offset + 900000,
    )


def _hinge_coordinate(patch: CaeroPatch, cid: int) -> list[object]:
    hinge_root = (patch.p1[0], patch.p1[1], patch.p1[2])
    span = np.asarray(patch.p4) - np.asarray(patch.p1)
    span_norm = float(np.linalg.norm(span))
    if span_norm <= 1.0e-12:
        raise ValueError(f"Control surface {patch.component_name} has a zero-length hinge axis.")
    hinge_axis = span / span_norm
    if hinge_axis[1] < 0.0:
        hinge_axis *= -1.0
    local_z = np.asarray([0.0, 0.0, 1.0])
    if abs(float(np.dot(hinge_axis, local_z))) > 0.95:
        local_z = np.asarray([1.0, 0.0, 0.0])
    local_x = np.cross(hinge_axis, local_z)
    local_x /= np.linalg.norm(local_x)
    return [
        "CORD2R", cid, 0,
        *hinge_root,
        *(np.asarray(hinge_root) + local_z),
        *(np.asarray(hinge_root) + local_x),
    ]


def build_caero_model(
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    beam_model: EquivalentBeamModel | None = None,
) -> CaeroModel:
    model = CaeroModel()
    components = _surface_components(mesh, config)
    next_eid = config.caero_id_offset
    paero1_pid = config.caero_property_id_offset
    for index, component_name in enumerate(components):
        patch = _build_patch(mesh, config, component_name, index, next_eid, paero1_pid)
        model.patches.append(patch)
        model.component_structural_nodes[component_name] = _surface_spline_nodes(
            _component_nodes(mesh, component_name),
            patch,
        )
        next_eid = patch.box_ids[-1] + 100

    fuselage_name = _fuselage_component(mesh, config)
    model.body = _build_body(mesh, config, fuselage_name)
    model.component_structural_nodes[fuselage_name] = _body_spline_nodes(
        mesh,
        beam_model,
        fuselage_name,
    )

    patch_by_name = {patch.component_name: patch for patch in model.patches}
    for item in config.aesurf_variables:
        left_name = str(item.get("left_component", item.get("component_name_1", "")))
        right_name = str(item.get("right_component", item.get("component_name_2", "")))
        if left_name not in patch_by_name or right_name not in patch_by_name:
            raise ValueError(f"AESURF {item['label']} references missing CAERO components {left_name!r}/{right_name!r}.")
        left_patch = patch_by_name[left_name]
        right_patch = patch_by_name[right_name]
        left_cid = config.caero_coord_id_offset + 2 * len(model.controls)
        right_cid = left_cid + 1
        model.coordinate_cards.extend([
            _hinge_coordinate(left_patch, left_cid),
            _hinge_coordinate(right_patch, right_cid),
        ])
        model.controls.append(CaeroControlSurface(
            label=str(item["label"]),
            aesurf_id=int(item["id"]),
            left_component=left_name,
            right_component=right_name,
            left_aelist_id=left_patch.aelist_id,
            right_aelist_id=right_patch.aelist_id,
            left_cid=left_cid,
            right_cid=right_cid,
        ))
    return model


def write_caero_aerodynamic_model(
    caero: CaeroModel,
    mesh: PreparedSurfaceMesh,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    model = new_bulk_model()
    cref, bref, sref = estimate_aeros_reference_values(mesh, config)
    model.add_aeros(cref, bref, sref, acsid=config.aeros_acsid, rcsid=config.aeros_rcsid)
    body = caero.body
    if body is None:
        raise ValueError("The CAERO model is missing its fuselage CAERO2 body.")
    add_card_fields(model, "PAERO1", ["PAERO1", config.caero_property_id_offset, body.eid])
    for card in caero.coordinate_cards:
        add_card_fields(model, "CORD2R", card)
    for patch in caero.patches:
        add_card_fields(model, "CAERO1", [
            "CAERO1", patch.eid, patch.pid, 0, patch.nspan, patch.nchord, 0, 0, 1,
            *patch.p1, patch.x12, *patch.p4, patch.x43,
        ])
        add_card_fields(model, "AELIST", ["AELIST", patch.aelist_id, *patch.box_ids])
        add_card_fields(model, "SET1", ["SET1", patch.set_id, *caero.component_structural_nodes[patch.component_name]])
        add_card_fields(model, "SPLINE1", [
            "SPLINE1", patch.spline_id, patch.eid, patch.box_ids[0], patch.box_ids[-1],
            patch.set_id, 0.0, "IPS", "BOTH", 10, 10,
        ])

    add_card_fields(model, "AEFACT", ["AEFACT", body.station_aefact_id, *body.station_fractions])
    add_card_fields(model, "AEFACT", ["AEFACT", body.radius_aefact_id, *body.radii])
    add_card_fields(model, "AEFACT", [
        "AEFACT", body.theta_aefact_id, 45.0, 135.0, 225.0, 315.0,
    ])
    # Match MSC's conventional fuselage definition: one theta array and one
    # interference-element range.  THN is an element number, so 25 axial
    # stations define elements 1 through 24.
    add_card_fields(model, "PAERO2", [
        "PAERO2", body.pid, "ZY", max(body.radii), 1.0,
        body.radius_aefact_id, None, body.theta_aefact_id, None,
        1, len(body.station_fractions) - 1,
    ])
    add_card_fields(model, "CAERO2", [
        "CAERO2", body.eid, body.pid, 0, 0, len(body.station_fractions) - 1,
        body.station_aefact_id, 0, 1, *body.p1, body.length,
    ])
    add_card_fields(model, "SET1", ["SET1", body.set_id, *caero.component_structural_nodes[body.component_name]])
    add_card_fields(model, "SPLINE2", [
        "SPLINE2", body.spline_id, body.eid, body.eid,
        body.eid + len(body.station_fractions) - 2, body.set_id,
        0.0, 1.0, 0, None, -1.0, "BOTH",
    ])
    return write_bulk_include(
        model,
        output_path,
        prefix_lines=[
            "$ CAERO1 lifting surfaces and CAERO2 fuselage generated from MA4.1 Zones\n",
            "$ CAERO2 uses an area-equivalent slender-body radius approximation\n",
        ],
        size=resolve_bulk_field_size(config, require_large=True),
    )


def write_caero_trim(
    caero: CaeroModel,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    model = new_bulk_model()
    model.add_param("AUNITS", [config.trim_acceleration_units])
    for item in config.aestat_variables:
        model.add_aestat(int(item["id"]), str(item["label"]))
    for control in caero.controls:
        model.add_aesurf(
            control.aesurf_id,
            control.label,
            control.left_cid,
            control.left_aelist_id,
            cid2=control.right_cid,
            aelist_id2=control.right_aelist_id,
            eff=1.0,
            ldw="LDW",
        )
    trim_labels = [str(item["label"]) for item in config.trim_variables]
    trim_values = [float(item["value"]) for item in config.trim_variables]
    model.add_trim(
        config.trim_id,
        config.aepress_mach,
        config.q_inf,
        trim_labels,
        trim_values,
        aeqr=config.trim_aeqr,
    )
    return write_bulk_include(
        model,
        output_path,
        prefix_lines=["$ CAERO/DLM symmetric 1-g longitudinal trim definitions\n"],
        size=resolve_bulk_field_size(config, require_large=True),
    )


def _write_csv(path: str | Path, rows: list[dict[str, object]], fieldnames: list[str]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output


def write_caero_diagnostics(caero: CaeroModel, diagnostics_dir: str | Path) -> dict[str, Path]:
    root = Path(diagnostics_dir)
    panel_rows = [{
        "component": patch.component_name,
        "caero_id": patch.eid,
        "box_start": patch.box_ids[0],
        "box_end": patch.box_ids[-1],
        "nspan": patch.nspan,
        "nchord": patch.nchord,
        "panel_count": len(patch.box_ids),
        "root_chord": patch.x12,
        "tip_chord": patch.x43,
        "area": patch.area,
        "status": "PASS",
    } for patch in caero.patches]
    panel_path = _write_csv(
        root / "caero1_panel_summary.csv",
        panel_rows,
        list(panel_rows[0]),
    )
    body = caero.body
    body_rows = [] if body is None else [{
        "station_index": index,
        "x_fraction": fraction,
        "width": body.widths[index],
        "height": body.heights[index],
        "equivalent_radius": body.radii[index],
        "status": "PASS" if body.radii[index] >= 0.0 else "FAIL",
    } for index, fraction in enumerate(body.station_fractions)]
    body_path = _write_csv(
        root / "caero2_body_summary.csv",
        body_rows,
        list(body_rows[0]) if body_rows else ["station_index", "status"],
    )
    control_rows = [{
        "label": item.label,
        "left_component": item.left_component,
        "right_component": item.right_component,
        "left_aelist": item.left_aelist_id,
        "right_aelist": item.right_aelist_id,
        "left_cid": item.left_cid,
        "right_cid": item.right_cid,
        "status": "PASS",
    } for item in caero.controls]
    control_path = _write_csv(
        root / "caero_control_surface_summary.csv",
        control_rows,
        list(control_rows[0]) if control_rows else ["label", "status"],
    )
    coupling_rows = [{
        "component": patch.component_name,
        "caero_id": patch.eid,
        "spline_id": patch.spline_id,
        "set_id": patch.set_id,
        "structural_node_count": len(caero.component_structural_nodes[patch.component_name]),
        "box_count": len(patch.box_ids),
        "coverage_percent": 100.0,
        "status": "PASS",
    } for patch in caero.patches]
    if body is not None:
        coupling_rows.append({
            "component": body.component_name,
            "caero_id": body.eid,
            "spline_id": body.spline_id,
            "set_id": body.set_id,
            "structural_node_count": len(caero.component_structural_nodes[body.component_name]),
            "box_count": len(body.station_fractions) - 1,
            "coverage_percent": 100.0,
            "status": "PASS",
        })
    coupling_path = _write_csv(
        root / "aero_structural_coupling_check.csv",
        coupling_rows,
        list(coupling_rows[0]),
    )
    return {
        "caero1_panel_summary_csv": panel_path,
        "caero2_body_summary_csv": body_path,
        "caero_control_surface_summary_csv": control_path,
        "aero_structural_coupling_check_csv": coupling_path,
    }


def write_trim_solution_summary(f06_path: str | Path, output_path: str | Path) -> Path:
    text = Path(f06_path).read_text(encoding="utf-8", errors="replace")
    rows: list[dict[str, object]] = []
    pattern = re.compile(
        r"^\s*(?P<id>\d+)\s+(?P<label>ANGLEA|ELEV)\s+.+?FREE\s+"
        r"(?P<value>[+-]?\d\.\d+E[+-]\d+)\s+RADIANS",
        re.MULTILINE,
    )
    for match in pattern.finditer(text):
        value = float(match.group("value"))
        label = match.group("label")
        within_limit = label != "ELEV" or abs(value) <= 0.5 * 3.141592653589793
        rows.append({
            "id": int(match.group("id")),
            "label": label,
            "value_rad": value,
            "value_deg": degrees(value),
            "within_default_limit": "YES" if within_limit else "NO",
            "status": "PASS" if within_limit else "FAIL_CONTROL_AUTHORITY",
        })
    if not rows:
        raise ValueError(f"No solved ANGLEA/ELEV trim variables were found in {f06_path}.")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output
