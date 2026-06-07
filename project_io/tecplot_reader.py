from __future__ import annotations

import pickle
import re
from pathlib import Path

from mesh.mesh_data import TecplotDataset, TecplotZoneData


_ZONE_TYPE_MAP = {
    "FETRIANGLE": "CTRIA3",
    "FETRIANGULAR": "CTRIA3",
    "TRIANGLE": "CTRIA3",
    "FETETRAHEDRON": "CTETRA",
    "FEQUADRILATERAL": "CQUAD4",
    "FEQUAD": "CQUAD4",
    "QUADRILATERAL": "CQUAD4",
    "QUAD": "CQUAD4",
}


def _clean_variable_name(raw_name: str) -> str:
    return raw_name.strip().strip('"').strip("'").strip()


def _parse_dataset_header(lines: list[str]) -> tuple[str | None, list[str], int]:
    title = None
    variables: list[str] = []
    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        upper = stripped.upper()
        if not stripped:
            i += 1
            continue
        if upper.startswith("TITLE"):
            _, _, value = stripped.partition("=")
            title = value.strip().strip('"') if value else None
            i += 1
            continue
        if upper.startswith("VARIABLES"):
            variable_lines = [stripped]
            i += 1
            while i < len(lines):
                next_stripped = lines[i].strip()
                next_upper = next_stripped.upper()
                if next_upper.startswith("ZONE") or next_upper.startswith("DATASETAUXDATA"):
                    break
                if next_stripped:
                    variable_lines.append(next_stripped)
                i += 1
            variables = _extract_variable_names(" ".join(variable_lines))
            continue
        if upper.startswith("ZONE"):
            break
        i += 1
    return title, variables, i


def _extract_variable_names(text: str) -> list[str]:
    _, _, variable_text = text.partition("=")
    quoted = re.findall(r'"([^"]+)"', variable_text)
    if quoted:
        return [_clean_variable_name(name) for name in quoted]
    return [_clean_variable_name(name) for name in re.split(r"[\s,]+", variable_text) if name.strip()]


def _parse_zone_name(header_text: str, default_name: str) -> str:
    quoted = re.search(r'T\s*=\s*"([^"]+)"', header_text, flags=re.IGNORECASE)
    if quoted:
        return quoted.group(1).strip()
    unquoted = re.search(r"\bT\s*=\s*([^,\s]+)", header_text, flags=re.IGNORECASE)
    if unquoted:
        return unquoted.group(1).strip()
    return default_name


def _parse_cell_centered_variables(header_text: str, variables: list[str]) -> set[int]:
    cell_centered: set[int] = set()
    match = re.search(
        r"VARLOCATION\s*=\s*\((.*?)\)",
        header_text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return cell_centered

    body = match.group(1)
    for location_match in re.finditer(r"\[([^\]]+)\]\s*=\s*CELLCENTERED", body, flags=re.IGNORECASE):
        spec = location_match.group(1)
        for part in spec.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start_text, end_text = part.split("-", 1)
                for idx in range(int(start_text), int(end_text) + 1):
                    cell_centered.add(idx - 1)
            else:
                cell_centered.add(int(part) - 1)
    return {idx for idx in cell_centered if 0 <= idx < len(variables)}


def _zone_type_to_element_type(zone_type: str) -> str:
    key = zone_type.strip().upper()
    if key not in _ZONE_TYPE_MAP:
        raise ValueError(f"Unsupported Tecplot zone type: {zone_type}")
    element_type = _ZONE_TYPE_MAP[key]
    if element_type not in {"CTRIA3", "CQUAD4"}:
        raise ValueError(f"Only triangular and quadrilateral surface zones are supported, got {zone_type}")
    return element_type


def _read_zone_header(lines: list[str], start_index: int) -> tuple[str, int]:
    header_lines = [lines[start_index].strip()]
    i = start_index + 1
    paren_balance = header_lines[0].count("(") - header_lines[0].count(")")
    while i < len(lines):
        stripped = lines[i].strip()
        upper = stripped.upper()
        if upper.startswith("ZONE") and paren_balance <= 0:
            break
        if _looks_like_data_line(stripped) and paren_balance <= 0:
            break
        header_lines.append(stripped)
        paren_balance += stripped.count("(") - stripped.count(")")
        i += 1
    return " ".join(header_lines), i


def _looks_like_data_line(text: str) -> bool:
    if not text:
        return False
    first = text.split()[0]
    return bool(re.match(r"^[+-]?(\d+(\.\d*)?|\.\d+)([EeDd][+-]?\d+)?$", first))


def _find_int_field(header_text: str, *names: str) -> int:
    for name in names:
        match = re.search(rf"\b{name}\s*=\s*(\d+)", header_text, flags=re.IGNORECASE)
        if match:
            return int(match.group(1))
    label = "/".join(names)
    raise ValueError(f"ZONE header is missing required field {label}: {header_text}")


def _find_text_field(header_text: str, name: str) -> str:
    match = re.search(rf"\b{name}\s*=\s*([^,\s]+)", header_text, flags=re.IGNORECASE)
    if not match:
        raise ValueError(f"ZONE header is missing required field {name}: {header_text}")
    return match.group(1)


def _collect_tokens_until_next_zone(lines: list[str], start_index: int) -> tuple[list[str], int]:
    tokens: list[str] = []
    i = start_index
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.upper().startswith("ZONE"):
            break
        if stripped and not stripped.startswith("#"):
            tokens.extend(stripped.replace(",", " ").split())
        i += 1
    return tokens, i


def _take_floats(tokens: list[str], cursor: int, count: int) -> tuple[list[float], int]:
    end = cursor + count
    if end > len(tokens):
        raise ValueError(f"Unexpected end of Tecplot data while reading {count} float values")
    values = [float(token.replace("D", "E").replace("d", "e")) for token in tokens[cursor:end]]
    return values, end


def _skip_tokens(cursor: int, count: int, available: int) -> int:
    end = cursor + count
    if end > available:
        raise ValueError(f"Unexpected end of Tecplot data while skipping {count} values")
    return end


def _take_connectivity(tokens: list[str], cursor: int, element_count: int, nodes_per_element: int) -> tuple[list[tuple[int, ...]], int]:
    connectivity: list[tuple[int, ...]] = []
    for _ in range(element_count):
        end = cursor + nodes_per_element
        if end > len(tokens):
            raise ValueError("Unexpected end of Tecplot data while reading connectivity")
        connectivity.append(tuple(int(float(token)) for token in tokens[cursor:end]))
        cursor = end
    return connectivity, cursor


def _first_matching_index(variables: list[str], candidates: tuple[str, ...]) -> int | None:
    normalized = [name.strip().lower() for name in variables]
    for candidate in candidates:
        candidate_lower = candidate.lower()
        if candidate_lower in normalized:
            return normalized.index(candidate_lower)
    for i, name in enumerate(normalized):
        if any(candidate.lower() in name for candidate in candidates):
            return i
    return None


def read_tecplot_surface(path: str | Path) -> TecplotDataset:
    """Read one Tecplot surface `.dat` file into zone-based mesh data.

    The imported coordinates are normalized to the project's internal
    right-handed convention:
    - x: freestream direction
    - y: side direction
    - z: upward direction

    The current Tecplot source files are assumed to use:
    - x: freestream direction
    - y: upward direction
    - z: side direction

    Therefore the reader applies:
    - x_new = x_old
    - y_new = z_old
    - z_new = y_old
    """

    input_path = Path(path)
    if not input_path.exists():
        raise FileNotFoundError(f"Tecplot input file does not exist: {input_path}")

    lines = input_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    title, variables, index = _parse_dataset_header(lines)
    if not variables:
        raise ValueError(f"No VARIABLES section found in Tecplot file: {input_path}")

    x_idx = _first_matching_index(variables, ("x", "coordinatex"))
    y_idx = _first_matching_index(variables, ("y", "coordinatey"))
    z_idx = _first_matching_index(variables, ("z", "coordinatez"))
    pressure_idx = _first_matching_index(variables, ("pressure", "p", "cp"))
    if None in {x_idx, y_idx, z_idx}:
        raise ValueError(f"Could not identify X/Y/Z variables from {variables}")

    zones: list[TecplotZoneData] = []
    zone_counter = 0
    while index < len(lines):
        if not lines[index].strip().upper().startswith("ZONE"):
            index += 1
            continue

        zone_counter += 1
        header_text, data_index = _read_zone_header(lines, index)
        zone_name = _parse_zone_name(header_text, f"ZONE_{zone_counter}")
        node_count = _find_int_field(header_text, "N", "Nodes")
        element_count = _find_int_field(header_text, "E", "Elements")
        zone_type = _find_text_field(header_text, "ZONETYPE")
        element_type = _zone_type_to_element_type(zone_type)
        nodes_per_element = 3 if element_type == "CTRIA3" else 4
        cell_centered = _parse_cell_centered_variables(header_text, variables)
        pressure_location = "none"
        if pressure_idx is not None:
            pressure_location = "cell-centered" if pressure_idx in cell_centered else "node-centered"

        tokens, index = _collect_tokens_until_next_zone(lines, data_index)
        cursor = 0
        variable_data: dict[int, list[float]] = {}
        for variable_index in range(len(variables)):
            count = element_count if variable_index in cell_centered else node_count
            if variable_index in {x_idx, y_idx, z_idx, pressure_idx}:
                values, cursor = _take_floats(tokens, cursor, count)
                variable_data[variable_index] = values
            else:
                cursor = _skip_tokens(cursor, count, len(tokens))

        connectivity, _ = _take_connectivity(tokens, cursor, element_count, nodes_per_element)
        x_values = variable_data[x_idx]
        up_values = variable_data[y_idx]
        side_values = variable_data[z_idx]
        nodes = list(zip(x_values, side_values, up_values))
        pressure_values = variable_data.get(pressure_idx, []) if pressure_idx is not None else []

        zones.append(
            TecplotZoneData(
                zone_index=zone_counter,
                zone_name=zone_name,
                zone_type=zone_type,
                element_type=element_type,
                nodes=nodes,
                pressures=pressure_values,
                elements=connectivity,
                node_count=node_count,
                element_count=element_count,
                pressure_location=pressure_location,
            )
        )

    if not zones:
        raise ValueError(f"No Tecplot ZONE data found in {input_path}")

    return TecplotDataset(zones=zones, variable_names=variables, source_file=str(input_path))


def _same_oriented_connectivity(
    reference: tuple[int, ...],
    candidate: tuple[int, ...],
) -> bool:
    if len(reference) != len(candidate):
        return False
    node_count = len(reference)
    for offset in range(node_count):
        if all(reference[index] == candidate[(index + offset) % node_count] for index in range(node_count)):
            return True
    return False


def validate_surface_dataset_compatibility(
    reference: TecplotDataset,
    candidate: TecplotDataset,
    *,
    reference_label: str,
    candidate_label: str,
) -> None:
    if len(reference.zones) != len(candidate.zones):
        raise ValueError(
            f"{candidate_label} has {len(candidate.zones)} zones, expected {len(reference.zones)} from {reference_label}."
        )

    for zone_index, (reference_zone, candidate_zone) in enumerate(zip(reference.zones, candidate.zones), start=1):
        if reference_zone.zone_name != candidate_zone.zone_name:
            raise ValueError(
                f"ZONE {zone_index} name mismatch between {reference_label} and {candidate_label}: "
                f"{reference_zone.zone_name!r} vs {candidate_zone.zone_name!r}."
            )
        if reference_zone.node_count != candidate_zone.node_count:
            raise ValueError(
                f"ZONE {reference_zone.zone_name!r} node count mismatch between {reference_label} and "
                f"{candidate_label}: {reference_zone.node_count} vs {candidate_zone.node_count}."
            )
        if reference_zone.element_count != candidate_zone.element_count:
            raise ValueError(
                f"ZONE {reference_zone.zone_name!r} element count mismatch between {reference_label} and "
                f"{candidate_label}: {reference_zone.element_count} vs {candidate_zone.element_count}."
            )
        if reference_zone.element_type != candidate_zone.element_type:
            raise ValueError(
                f"ZONE {reference_zone.zone_name!r} element type mismatch between {reference_label} and "
                f"{candidate_label}: {reference_zone.element_type} vs {candidate_zone.element_type}."
            )

        for node_id, (reference_xyz, candidate_xyz) in enumerate(zip(reference_zone.nodes, candidate_zone.nodes), start=1):
            if any(abs(reference_value - candidate_value) > 1.0e-12 for reference_value, candidate_value in zip(reference_xyz, candidate_xyz)):
                raise ValueError(
                    f"ZONE {reference_zone.zone_name!r} node {node_id} coordinate mismatch between "
                    f"{reference_label} and {candidate_label}: {reference_xyz} vs {candidate_xyz}."
                )

        for element_id, (reference_connectivity, candidate_connectivity) in enumerate(
            zip(reference_zone.elements, candidate_zone.elements),
            start=1,
        ):
            if not _same_oriented_connectivity(reference_connectivity, candidate_connectivity):
                raise ValueError(
                    f"ZONE {reference_zone.zone_name!r} element {element_id} connectivity mismatch between "
                    f"{reference_label} and {candidate_label}: {reference_connectivity} vs {candidate_connectivity}."
                )


def validate_zone_name_alignment(
    structural_dataset: TecplotDataset,
    aerodynamic_dataset: TecplotDataset,
    *,
    structural_label: str,
    aerodynamic_label: str,
) -> None:
    structural_zone_names = [zone.zone_name for zone in structural_dataset.zones]
    aerodynamic_zone_names = [zone.zone_name for zone in aerodynamic_dataset.zones]
    if structural_zone_names != aerodynamic_zone_names:
        raise ValueError(
            f"Structural/aerodynamic zone-name mismatch between {structural_label} and {aerodynamic_label}: "
            f"{structural_zone_names} vs {aerodynamic_zone_names}."
        )


def save_parsed_dataset(data: TecplotDataset, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as file:
        pickle.dump(data, file)
    return output


def load_parsed_dataset(path: str | Path) -> TecplotDataset:
    with Path(path).open("rb") as file:
        return pickle.load(file)
