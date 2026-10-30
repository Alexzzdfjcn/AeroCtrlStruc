from __future__ import annotations

from Nastran.output_layout import open_result

import csv
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable

from config import ProjectConfig
from mesh.mesh_data import EquivalentBeamModel, ExternalAeroPressureModel, PreparedSurfaceMesh, PressureMappingResult
from Nastran.spline_writer import (
    _build_aero_section_sets,
    _build_structural_section_element_sets,
    _build_structural_section_sets,
)


def _preview_ids(ids: Iterable[int], *, limit: int = 50) -> str:
    values = sorted(set(ids))
    preview = ",".join(str(value) for value in values[:limit])
    if len(values) > limit:
        preview += f",...(+{len(values) - limit})"
    return preview


def _append_check_row(
    rows: list[dict[str, object]],
    *,
    category: str,
    reference: str,
    checked_ids: Iterable[int],
    valid_ids: set[int],
    fail_on_duplicates: bool = False,
) -> int:
    checked = list(checked_ids)
    missing = sorted(set(checked).difference(valid_ids))
    duplicate_count = len(checked) - len(set(checked))
    rows.append(
        {
            "category": category,
            "reference": reference,
            "checked_count": len(checked),
            "unique_checked_count": len(set(checked)),
            "missing_count": len(missing),
            "duplicate_count": duplicate_count,
            "status": "FAIL" if missing or (fail_on_duplicates and duplicate_count) else "PASS",
            "missing_ids": _preview_ids(missing),
            "details": "",
        }
    )
    return len(missing) + (duplicate_count if fail_on_duplicates else 0)


def _append_issue_row(
    rows: list[dict[str, object]],
    *,
    category: str,
    reference: str,
    checked_count: int,
    unique_checked_count: int,
    issue_ids: Iterable[int] = (),
    issue_count: int | None = None,
    details: str = "",
    fatal: bool = True,
) -> int:
    issue_values = sorted(set(issue_ids))
    count = len(issue_values) if issue_count is None else issue_count
    rows.append(
        {
            "category": category,
            "reference": reference,
            "checked_count": checked_count,
            "unique_checked_count": unique_checked_count,
            "missing_count": count,
            "duplicate_count": 0,
            "status": ("FAIL" if fatal else "WARNING") if count else "PASS",
            "missing_ids": _preview_ids(issue_values),
            "details": details,
        }
    )
    return count if fatal else 0


def _beam_graph_issues(
    beam_model: EquivalentBeamModel,
    internal_structure_grid_id_offset: int,
) -> tuple[list[int], int]:
    # Internal skeleton nodes are coupled to the shell through RBE3 cards;
    # they are intentionally not part of the equivalent-beam graph itself.
    node_ids = {
        node.nid
        for node in beam_model.beam_nodes
        if node.nid < internal_structure_grid_id_offset
    }
    adjacency: dict[int, set[int]] = defaultdict(set)
    zero_length_eids: list[int] = []
    xyz_by_id = {node.nid: node.xyz for node in beam_model.beam_nodes}
    for element in beam_model.beam_elements:
        ga_xyz = xyz_by_id.get(element.ga)
        gb_xyz = xyz_by_id.get(element.gb)
        if ga_xyz is not None and gb_xyz is not None:
            if sum((left - right) ** 2 for left, right in zip(ga_xyz, gb_xyz)) <= 1.0e-24:
                zero_length_eids.append(element.eid)
        if element.ga not in node_ids or element.gb not in node_ids:
            continue
        adjacency[element.ga].add(element.gb)
        adjacency[element.gb].add(element.ga)

    components = 0
    unvisited = set(node_ids)
    while unvisited:
        components += 1
        queue = deque([unvisited.pop()])
        while queue:
            node_id = queue.popleft()
            for neighbour in adjacency[node_id]:
                if neighbour in unvisited:
                    unvisited.remove(neighbour)
                    queue.append(neighbour)
    return zero_length_eids, components


def _coerce_pressure_mapping(
    pressure_mapping_or_model: PressureMappingResult | ExternalAeroPressureModel,
) -> PressureMappingResult:
    if isinstance(pressure_mapping_or_model, ExternalAeroPressureModel):
        return pressure_mapping_or_model.reference_mapping
    return pressure_mapping_or_model


def write_bdf_reference_check_csv(
    *,
    structural_mesh: PreparedSurfaceMesh,
    aerodynamic_mesh: PreparedSurfaceMesh,
    pressure_mapping: PressureMappingResult | ExternalAeroPressureModel,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
    diagnostics_dir: str | Path,
) -> Path:
    target_dir = Path(diagnostics_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    output_path = target_dir / "bdf_reference_check.csv"

    structural_grid_ids = {node.structural_nid for node in structural_mesh.nodes}
    if beam_model is not None:
        structural_grid_ids.update(node.nid for node in beam_model.beam_nodes)
    aerodynamic_grid_ids = {node.aerodynamic_nid for node in aerodynamic_mesh.nodes}
    aerodynamic_element_ids = {element.aerodynamic_eid for element in aerodynamic_mesh.elements}
    structural_element_ids = {element.structural_eid for element in structural_mesh.elements}

    rows: list[dict[str, object]] = []
    missing_count = 0

    reference_mapping = _coerce_pressure_mapping(pressure_mapping)
    missing_count += _append_check_row(
        rows,
        category="DMIK" if config.external_aero_load_type == "equivalent_force" else "DMIJ",
        reference=(
            "three-direction equivalent force rows -> AEGRID"
            if config.external_aero_load_type == "equivalent_force"
            else "pressure rows -> AEGRID"
        ),
        checked_ids=(record.aerodynamic_nid for record in reference_mapping.nodal_pressures),
        valid_ids=aerodynamic_grid_ids,
    )

    if beam_model is not None and beam_model.rbe3_connections:
        section_connections = [
            connection
            for connection in beam_model.rbe3_connections
            if connection.use_for_spline
        ]
        structural_sets = _build_structural_section_sets(
            structural_mesh,
            beam_model,
            config,
            section_connections,
        )
        aero_nodes_by_section, aero_elements_by_section = _build_aero_section_sets(
            aerodynamic_mesh,
            beam_model,
            config,
            section_connections,
        )
        missing_count += _append_check_row(
            rows,
            category="SPLINE6",
            reference="section AELIST aerodynamic nodes -> AEGRID",
            checked_ids=(grid_id for ids in aero_nodes_by_section.values() for grid_id in ids),
            valid_ids=aerodynamic_grid_ids,
            # STRUC virtual surfaces use a node partition by construction.
            # AERO virtual surfaces may share edge nodes between adjacent
            # element sections, so repeated AELIST nodes are valid there.
            fail_on_duplicates=config.spline_vstype.upper() == "STRUC",
        )
        spline_vstype = config.spline_vstype.upper()
        if spline_vstype == "STRUC":
            structural_elements_by_section = _build_structural_section_element_sets(
                structural_mesh,
                structural_sets,
            )
            vslist_reference = "section VSLIST structural elements -> CTRIA3/CQUAD4"
            vslist_checked_ids = (
                element_id
                for ids in structural_elements_by_section.values()
                for element_id in ids
            )
            vslist_valid_ids = structural_element_ids
        else:
            vslist_reference = "section VSLIST aerodynamic elements -> AETRIA3/AEQUAD4"
            vslist_checked_ids = (
                element_id
                for ids in aero_elements_by_section.values()
                for element_id in ids
            )
            vslist_valid_ids = aerodynamic_element_ids
        missing_count += _append_check_row(
            rows,
            category="SPLINE6",
            reference=vslist_reference,
            checked_ids=vslist_checked_ids,
            valid_ids=vslist_valid_ids,
        )
        missing_count += _append_check_row(
            rows,
            category="SET1",
            reference="section structural nodes -> GRID",
            checked_ids=(grid_id for ids in structural_sets.values() for grid_id in ids),
            valid_ids=structural_grid_ids,
        )
        missing_count += _append_check_row(
            rows,
            category="RBE3",
            reference="REFGRID -> GRID",
            checked_ids=(connection.refgrid for connection in beam_model.rbe3_connections),
            valid_ids=structural_grid_ids,
        )
        missing_count += _append_check_row(
            rows,
            category="RBE3",
            reference="independent GRID ids -> GRID",
            checked_ids=(
                grid_id
                for connection in beam_model.rbe3_connections
                for grid_id in connection.independent_nids
            ),
            valid_ids=structural_grid_ids,
        )

        duplicate_independent_count = sum(
            len(connection.independent_nids) - len(set(connection.independent_nids))
            for connection in beam_model.rbe3_connections
        )
        missing_count += _append_issue_row(
            rows,
            category="RBE3",
            reference="independent GRID ids unique within each RBE3",
            checked_count=sum(len(connection.independent_nids) for connection in beam_model.rbe3_connections),
            unique_checked_count=len(
                {
                    grid_id
                    for connection in beam_model.rbe3_connections
                    for grid_id in connection.independent_nids
                }
            ),
            issue_count=duplicate_independent_count,
            details="duplicate independent GRID references within a single RBE3",
        )

    if beam_model is not None:
        zero_length_eids, component_count = _beam_graph_issues(
            beam_model,
            config.internal_structure_grid_id_offset,
        )
        missing_count += _append_issue_row(
            rows,
            category="BEAM",
            reference="CBAR/CBEAM zero-length elements",
            checked_count=len(beam_model.beam_elements),
            unique_checked_count=len(beam_model.beam_elements),
            issue_ids=zero_length_eids,
            details="element IDs with coincident end GRID coordinates",
            fatal=False,
        )
        missing_count += _append_issue_row(
            rows,
            category="BEAM",
            reference="equivalent-beam graph connected",
            checked_count=sum(
                node.nid < config.internal_structure_grid_id_offset
                for node in beam_model.beam_nodes
            ),
            unique_checked_count=len(
                {
                    node.nid
                    for node in beam_model.beam_nodes
                    if node.nid < config.internal_structure_grid_id_offset
                }
            ),
            issue_count=max(component_count - 1, 0),
            details=(
                f"connected_components={component_count}; "
                "internal-structure nodes are coupled through RBE3 and excluded"
            ),
        )

    with open_result(output_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "reference",
                "checked_count",
                "unique_checked_count",
                "missing_count",
                "duplicate_count",
                "status",
                "missing_ids",
                "details",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    if missing_count:
        failed_rows = [
            (
                row["category"],
                row["reference"],
                row["missing_count"],
                row["duplicate_count"],
                row["details"],
            )
            for row in rows
            if row["status"] == "FAIL"
        ]
        raise ValueError(
            f"BDF reference check failed with {missing_count} missing external/reference ID(s). "
            f"Failed checks: {failed_rows}. See {output_path}."
        )
    return output_path
