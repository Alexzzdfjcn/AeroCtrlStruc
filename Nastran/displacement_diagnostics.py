"""Post-process SOL 144 displacement results for engineering diagnostics."""

from __future__ import annotations

from Nastran.output_layout import open_result

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from config import ProjectConfig
from mesh.mesh_data import EquivalentBeamModel, PreparedSurfaceMesh


_CSV_FIELDS = [
    "group",
    "component_name",
    "node_count",
    "max_translation_m",
    "mean_translation_m",
    "p95_translation_m",
    "max_rotation_rad",
    "mean_rotation_rad",
    "p95_rotation_rad",
    "max_abs_ux_m",
    "max_abs_uy_m",
    "max_abs_uz_m",
    "max_abs_rx_rad",
    "max_abs_ry_rad",
    "max_abs_rz_rad",
    "max_translation_node",
    "max_rotation_node",
]


def _node_labels(
    structural_mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
) -> dict[int, tuple[str, str]]:
    labels: dict[int, tuple[str, str]] = {}
    component_by_zone = {
        component.zone_name: component.component_name
        for component in structural_mesh.components
    }
    for node in structural_mesh.nodes:
        labels.setdefault(
            node.structural_nid,
            ("surface", component_by_zone.get(node.zone_name, node.zone_name)),
        )
    if beam_model is not None:
        for node in beam_model.beam_nodes:
            if node.nid >= config.internal_structure_grid_id_offset:
                group = "internal_structure"
            else:
                group = "equivalent_beam"
            labels[node.nid] = (group, node.component_name)
    return labels


def _summary_row(
    group: str,
    component_name: str,
    node_ids: np.ndarray,
    values: np.ndarray,
) -> dict[str, Any]:
    translations = values[:, :3]
    rotations = values[:, 3:6]
    translation_norm = np.linalg.norm(translations, axis=1)
    rotation_norm = np.linalg.norm(rotations, axis=1)
    max_translation_index = int(np.argmax(translation_norm))
    max_rotation_index = int(np.argmax(rotation_norm))
    return {
        "group": group,
        "component_name": component_name,
        "node_count": int(len(node_ids)),
        "max_translation_m": float(np.max(translation_norm)),
        "mean_translation_m": float(np.mean(translation_norm)),
        "p95_translation_m": float(np.percentile(translation_norm, 95.0)),
        "max_rotation_rad": float(np.max(rotation_norm)),
        "mean_rotation_rad": float(np.mean(rotation_norm)),
        "p95_rotation_rad": float(np.percentile(rotation_norm, 95.0)),
        "max_abs_ux_m": float(np.max(np.abs(translations[:, 0]))),
        "max_abs_uy_m": float(np.max(np.abs(translations[:, 1]))),
        "max_abs_uz_m": float(np.max(np.abs(translations[:, 2]))),
        "max_abs_rx_rad": float(np.max(np.abs(rotations[:, 0]))),
        "max_abs_ry_rad": float(np.max(np.abs(rotations[:, 1]))),
        "max_abs_rz_rad": float(np.max(np.abs(rotations[:, 2]))),
        "max_translation_node": int(node_ids[max_translation_index]),
        "max_rotation_node": int(node_ids[max_rotation_index]),
    }


def write_displacement_summary(
    op2_path: str | Path,
    structural_mesh: PreparedSurfaceMesh,
    beam_model: EquivalentBeamModel | None,
    config: ProjectConfig,
    output_path: str | Path,
) -> Path:
    """Write component-wise translation and rotation statistics from an OP2."""

    from pyNastran.op2.op2 import OP2

    op2 = OP2(debug=False, log=None)
    op2.read_op2(str(op2_path), build_dataframe=False)
    if not op2.displacements:
        raise ValueError(f"No displacement result was found in OP2: {op2_path}")
    displacement = next(iter(op2.displacements.values()))
    node_ids = np.asarray(displacement.node_gridtype[:, 0], dtype=np.int64)
    values = np.asarray(displacement.data[0, :, :6], dtype=float)
    if values.shape[1] != 6:
        raise ValueError(f"Expected six displacement components, got {values.shape}.")

    labels = _node_labels(structural_mesh, beam_model, config)
    grouped_ids: dict[tuple[str, str], list[int]] = defaultdict(list)
    for node_id in node_ids:
        grouped_ids[labels.get(int(node_id), ("unknown", "unknown"))].append(int(node_id))

    rows: list[dict[str, Any]] = []
    for (group, component_name), selected_ids in sorted(grouped_ids.items()):
        selected_id_array = np.asarray(selected_ids, dtype=np.int64)
        selected_indices = np.asarray(
            [index for index, node_id in enumerate(node_ids) if int(node_id) in set(selected_ids)],
            dtype=np.int64,
        )
        rows.append(
            _summary_row(
                group,
                component_name,
                selected_id_array,
                values[selected_indices],
            )
        )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open_result(output, "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return output
