from __future__ import annotations

import csv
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
) -> int:
    checked = list(checked_ids)
    missing = sorted(set(checked).difference(valid_ids))
    rows.append(
        {
            "category": category,
            "reference": reference,
            "checked_count": len(checked),
            "unique_checked_count": len(set(checked)),
            "missing_count": len(missing),
            "status": "FAIL" if missing else "PASS",
            "missing_ids": _preview_ids(missing),
        }
    )
    return len(missing)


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

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "reference",
                "checked_count",
                "unique_checked_count",
                "missing_count",
                "status",
                "missing_ids",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    if missing_count:
        raise ValueError(
            f"BDF reference check failed with {missing_count} missing external/reference ID(s). "
            f"See {output_path}."
        )
    return output_path
