from __future__ import annotations

import csv
from pathlib import Path

from mesh.mesh_data import TecplotDataset

from .fluent_case_reader import read_fluent_ascii_surface
from .tecplot_reader import read_tecplot_surface
from .cbaero_fem_reader import read_cbaero_fem, read_cbaero_msh


def read_surface_mesh(path: str | Path, input_format: str = "auto") -> TecplotDataset:
    source = Path(path)
    resolved_format = input_format.strip().lower()
    if resolved_format == "auto":
        resolved_format = {
            '.cas': 'fluent_ascii_case', '.fem': 'cbaero_fem', '.msh': 'cbaero_msh',
        }.get(source.suffix.lower(), 'tecplot_dat')
    if resolved_format == "fluent_ascii_case":
        return read_fluent_ascii_surface(source)
    if resolved_format == "tecplot_dat":
        return read_tecplot_surface(source)
    if resolved_format == 'cbaero_fem':
        return read_cbaero_fem(source)
    if resolved_format == 'cbaero_msh':
        return read_cbaero_msh(source)
    raise ValueError(f"Unsupported surface mesh input_format: {input_format!r}")


def write_surface_import_summary_csv(dataset: TecplotDataset, output_path: str | Path) -> Path:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"quantity": key, "value": value} for key, value in dataset.metadata.items()]
    rows.extend(
        {
            "quantity": f"zone_{zone.zone_name}_faces",
            "value": zone.element_count,
        }
        for zone in dataset.zones
    )
    with target.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["quantity", "value"])
        writer.writeheader()
        writer.writerows(rows)
    return target
