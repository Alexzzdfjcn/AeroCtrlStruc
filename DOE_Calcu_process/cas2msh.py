"""Extract Fluent ASCII wall triangles and write native CBAERO ``.msh``.

With no arguments, recursively convert every ``.cas`` under the MAX37B DOE
root. Each ``.msh`` is written beside its source unless --output-dir is given.  Only Fluent wall face zones are
exported: volume cells and interior faces are intentionally ignored.

The output follows the same native CBAERO layout as ``stl_to_msh.py`` while
preserving the Fluent wall-zone ID as each triangle's CBAERO surface ID.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import sys
from typing import Iterable

import numpy as np

from max37b_common import DEFAULT_ROOT, record_stage

_HELPER = Path(__file__).resolve().parents[2] / "ModelDesign" / "MorphingAircraftMesh" / "stl2msh.py"
if not _HELPER.is_file():
    raise ImportError(f"Missing existing mesh helper: {_HELPER}")
_SPEC = importlib.util.spec_from_file_location("max37b_stl2msh", _HELPER)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
orient_faces = _MODULE.orient_faces


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = DEFAULT_ROOT
DEFAULT_OUTPUT_DIR = None

ZONE_RE = re.compile(
    r"^\(45\s+\((\d+)\s+(\S+)\s+(.+?)\)\(\)\)\s*$",
    re.IGNORECASE,
)
NODE_RE = re.compile(
    r"^\(10\s+\(([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+"
    r"([0-9a-f]+)\s+([0-9a-f]+)\)\(\s*$",
    re.IGNORECASE,
)
FACE_RE = re.compile(
    r"^\(13\s+\(([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+"
    r"([0-9a-f]+)\s+([0-9a-f]+)\)\(\s*$",
    re.IGNORECASE,
)
BINARY_SECTION_RE = re.compile(r"^\((?:20|30)(?:10|13)\b", re.IGNORECASE)


class FluentCaseError(ValueError):
    """Raised when a Fluent case cannot be converted safely."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_ascii_lines(path: Path) -> list[str]:
    with path.open("rb") as stream:
        prefix = stream.read(4096)
    if prefix.startswith(b"\x89HDF\r\n\x1a\n"):
        raise FluentCaseError(
            "HDF5 Fluent cases are not supported; export a legacy ASCII .cas file"
        )
    if b"\x00" in prefix:
        raise FluentCaseError(
            "binary Fluent cases are not supported; export a legacy ASCII .cas file"
        )
    try:
        lines = path.read_text(encoding="ascii").splitlines()
    except UnicodeDecodeError as exc:
        raise FluentCaseError(
            "case is not ASCII; export it from Fluent or Pointwise as a legacy ASCII .cas"
        ) from exc
    if any(BINARY_SECTION_RE.match(line.strip()) for line in lines):
        raise FluentCaseError(
            "binary Fluent node/face sections are not supported; export an ASCII .cas"
        )
    return lines


def _zone_metadata(lines: list[str]) -> dict[int, tuple[str, str]]:
    metadata: dict[int, tuple[str, str]] = {}
    for line in lines:
        match = ZONE_RE.match(line.strip())
        if match:
            # Fluent section indices are hexadecimal, but the IDs printed in
            # section 45 zone declarations are decimal (e.g. face section 'a'
            # is declared as zone '10').
            zone_id = int(match.group(1), 10)
            zone_type = match.group(2).strip('"').lower()
            zone_name = match.group(3).strip().strip('"')
            metadata[zone_id] = (zone_type, zone_name)
    return metadata


def _section_tokens(lines: list[str], start: int, label: str) -> tuple[list[str], int]:
    tokens: list[str] = []
    index = start
    while index < len(lines):
        stripped = lines[index].strip()
        if stripped == "))":
            return tokens, index + 1
        if "(" in stripped or ")" in stripped:
            raise FluentCaseError(
                f"unexpected parenthesis inside {label} section near line {index + 1}"
            )
        tokens.extend(stripped.split())
        index += 1
    raise FluentCaseError(f"unterminated {label} section")


def _parse_nodes(lines: list[str]) -> dict[int, np.ndarray]:
    nodes: dict[int, np.ndarray] = {}
    index = 0
    while index < len(lines):
        match = NODE_RE.match(lines[index].strip())
        if not match:
            index += 1
            continue
        zone_id, first_id, last_id, _node_type, dimension = (
            int(value, 16) for value in match.groups()
        )
        tokens, index = _section_tokens(lines, index + 1, "node")
        if zone_id == 0:
            continue
        if dimension != 3:
            raise FluentCaseError(
                f"node zone {zone_id} has dimension {dimension}; a 3-D case is required"
            )
        node_count = last_id - first_id + 1
        expected = node_count * dimension
        if len(tokens) != expected:
            raise FluentCaseError(
                f"node zone {zone_id} contains {len(tokens)} values; expected {expected}"
            )
        try:
            coordinates = np.asarray(tokens, dtype=np.float64).reshape((node_count, 3))
        except ValueError as exc:
            raise FluentCaseError(f"invalid coordinate in node zone {zone_id}") from exc
        if not np.isfinite(coordinates).all():
            raise FluentCaseError(f"node zone {zone_id} contains NaN or infinite values")
        for offset, coordinate in enumerate(coordinates):
            node_id = first_id + offset
            if node_id in nodes:
                raise FluentCaseError(f"duplicate Fluent node ID {node_id}")
            nodes[node_id] = coordinate
    if not nodes:
        raise FluentCaseError("no ASCII Fluent node sections were found")
    return nodes


def _parse_wall_faces(
    lines: list[str], metadata: dict[int, tuple[str, str]]
) -> tuple[list[tuple[int, int, int]], list[int], Counter[int], int]:
    faces: list[tuple[int, int, int]] = []
    surface_ids: list[int] = []
    zone_counts: Counter[int] = Counter()
    interior_faces = 0
    index = 0
    while index < len(lines):
        match = FACE_RE.match(lines[index].strip())
        if not match:
            index += 1
            continue
        zone_id, first_id, last_id, boundary_type, face_type = (
            int(value, 16) for value in match.groups()
        )
        tokens, index = _section_tokens(lines, index + 1, "face")
        face_count = last_id - first_id + 1
        zone_type, zone_name = metadata.get(zone_id, ("", f"zone_{zone_id}"))
        is_wall = boundary_type == 3 and zone_type == "wall"

        if not is_wall:
            interior_faces += face_count
            continue
        if face_type != 3:
            raise FluentCaseError(
                f"wall zone {zone_id} ({zone_name}) has Fluent face type {face_type}; "
                "only fixed triangular face zones (type 3) are supported"
            )
        expected = face_count * 5
        if len(tokens) != expected:
            raise FluentCaseError(
                f"wall zone {zone_id} ({zone_name}) contains {len(tokens)} face values; "
                f"expected {expected}"
            )
        try:
            records = np.asarray([int(value, 16) for value in tokens], dtype=np.int64)
            records = records.reshape((face_count, 5))
        except ValueError as exc:
            raise FluentCaseError(f"invalid face record in wall zone {zone_id}") from exc

        for node_1, node_2, node_3, cell_0, cell_1 in records:
            if (cell_0 == 0) == (cell_1 == 0):
                raise FluentCaseError(
                    f"wall zone {zone_id} ({zone_name}) contains a face that does not "
                    "have exactly one adjacent volume cell"
                )
            faces.append((int(node_1), int(node_2), int(node_3)))
            surface_ids.append(zone_id)
            zone_counts[zone_id] += 1

    if not faces:
        raise FluentCaseError("no triangular Fluent wall face zones were found")
    return faces, surface_ids, zone_counts, interior_faces


def read_fluent_wall_mesh(
    path: Path, scale_factor: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[int, tuple[str, str]], dict[str, object]]:
    if not np.isfinite(scale_factor) or scale_factor <= 0.0:
        raise ValueError("scale factor must be a finite positive number")
    lines = _read_ascii_lines(path)
    metadata = _zone_metadata(lines)
    nodes = _parse_nodes(lines)
    fluent_faces, surface_ids_list, zone_counts, skipped_faces = _parse_wall_faces(
        lines, metadata
    )

    used_node_ids = sorted({node_id for face in fluent_faces for node_id in face})
    missing = [node_id for node_id in used_node_ids if node_id not in nodes]
    if missing:
        raise FluentCaseError(f"wall faces reference missing Fluent node ID {missing[0]}")
    node_map = {node_id: index for index, node_id in enumerate(used_node_ids)}
    vertices = np.asarray([nodes[node_id] for node_id in used_node_ids], dtype=np.float64)
    vertices *= scale_factor
    faces = np.asarray(
        [[node_map[node_id] for node_id in face] for face in fluent_faces],
        dtype=np.int64,
    )
    surface_ids = np.asarray(surface_ids_list, dtype=np.int64)

    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    twice_area = np.linalg.norm(
        np.cross(
            vertices[faces[:, 1]] - vertices[faces[:, 0]],
            vertices[faces[:, 2]] - vertices[faces[:, 0]],
        ),
        axis=1,
    )
    area_tolerance = max(
        np.finfo(float).eps * max(diagonal * diagonal, 1.0) * 100.0,
        1.0e-30,
    )
    valid = twice_area > 2.0 * area_tolerance
    degenerate_count = int((~valid).sum())
    faces = faces[valid]
    surface_ids = surface_ids[valid]

    canonical = np.sort(faces, axis=1)
    _, first_indices = np.unique(canonical, axis=0, return_index=True)
    first_indices = np.sort(first_indices)
    duplicate_count = len(faces) - len(first_indices)
    faces = faces[first_indices]
    surface_ids = surface_ids[first_indices]

    used_vertices, remapped = np.unique(faces, return_inverse=True)
    vertices = vertices[used_vertices]
    faces = remapped.reshape((-1, 3))
    faces, boundary_edges, nonmanifold_edges, components, consistent, volume = orient_faces(
        vertices, faces
    )
    stats: dict[str, object] = {
        "zone_counts": Counter(int(value) for value in surface_ids),
        "skipped_nonwall_faces": skipped_faces,
        "degenerate_faces_removed": degenerate_count,
        "duplicate_faces_removed": duplicate_count,
        "boundary_edges": boundary_edges,
        "nonmanifold_edges": nonmanifold_edges,
        "components": components,
        "winding_consistent": consistent,
        "signed_volume_magnitude": volume,
    }
    return vertices, faces, surface_ids, metadata, stats


def write_cbaero_msh(
    vertices: np.ndarray,
    faces: np.ndarray,
    surface_ids: np.ndarray,
    output_path: Path,
) -> None:
    if len(faces) != len(surface_ids):
        raise ValueError("surface ID count does not match triangle count")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    try:
        with temporary_path.open("w", encoding="ascii", newline="\n") as stream:
            stream.write(f"{len(vertices):12d}{len(faces):12d}{0:12d}\n")
            for axis in range(3):
                for start in range(0, len(vertices), 4):
                    stream.write(
                        "".join(
                            f"{value:20.12E}"
                            for value in vertices[start:start + 4, axis]
                        )
                    )
                    stream.write("\n")
            for node_1, node_2, node_3 in faces + 1:
                stream.write(f"{node_1:12d}{node_2:12d}{node_3:12d}\n")
            for surface_id in surface_ids:
                stream.write(f"{1:12d}{int(surface_id):12d}\n")
        validate_cbaero_msh(temporary_path, Counter(int(value) for value in surface_ids))
        temporary_path.replace(output_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def validate_cbaero_msh(path: Path, expected_zones: Counter[int]) -> tuple[int, int]:
    tokens = path.read_text(encoding="ascii").split()
    if len(tokens) < 3:
        raise ValueError("generated MSH is missing its header")
    node_count, triangle_count, third_value = map(int, tokens[:3])
    if node_count <= 0 or triangle_count <= 0 or third_value != 0:
        raise ValueError("generated MSH has an invalid header")
    expected_tokens = 3 + 3 * node_count + 3 * triangle_count + 2 * triangle_count
    if len(tokens) != expected_tokens:
        raise ValueError(
            f"generated MSH has {len(tokens)} tokens; expected {expected_tokens}"
        )
    coordinate_end = 3 + 3 * node_count
    connectivity_end = coordinate_end + 3 * triangle_count
    coordinates = np.asarray(tokens[3:coordinate_end], dtype=np.float64)
    connectivity = np.asarray(tokens[coordinate_end:connectivity_end], dtype=np.int64)
    attributes = np.asarray(tokens[connectivity_end:], dtype=np.int64).reshape((-1, 2))
    if not np.isfinite(coordinates).all():
        raise ValueError("generated MSH contains non-finite coordinates")
    if connectivity.min() < 1 or connectivity.max() > node_count:
        raise ValueError("generated MSH contains an out-of-range node index")
    if not np.all(attributes[:, 0] == 1):
        raise ValueError("generated MSH contains a surface type other than 1")
    actual_zones = Counter(int(value) for value in attributes[:, 1])
    if actual_zones != expected_zones:
        raise ValueError(
            f"generated MSH surface IDs {actual_zones} do not match {expected_zones}"
        )
    return node_count, triangle_count


def convert_one(input_case: Path, output_dir: Path, scale_factor: float) -> Path:
    input_case = input_case.resolve()
    if not input_case.is_file():
        raise FileNotFoundError(f"input Fluent case does not exist: {input_case}")
    print(f"\nInput : {input_case}")
    vertices, faces, surface_ids, metadata, stats = read_fluent_wall_mesh(
        input_case, scale_factor
    )
    output_path = output_dir.resolve() / f"{input_case.stem}.msh"
    if output_path.exists():
        print(f"Old SHA-256: {_sha256(output_path)}")
    write_cbaero_msh(vertices, faces, surface_ids, output_path)
    node_count, triangle_count = validate_cbaero_msh(
        output_path, Counter(int(value) for value in surface_ids)
    )

    extents = np.ptp(vertices, axis=0)
    watertight = stats["boundary_edges"] == 0 and stats["nonmanifold_edges"] == 0
    print(f"Output: {output_path}")
    print(f"New SHA-256: {_sha256(output_path)}")
    print(f"Nodes : {node_count:,}")
    print(f"Tris  : {triangle_count:,}")
    print(f"Extent: X={extents[0]:.9g}, Y={extents[1]:.9g}, Z={extents[2]:.9g}")
    print(f"Skipped non-wall faces: {stats['skipped_nonwall_faces']:,}")
    print(
        "Clean : "
        f"degenerate={stats['degenerate_faces_removed']}, "
        f"duplicate={stats['duplicate_faces_removed']}"
    )
    print(
        "Topo  : "
        f"watertight={watertight}, winding_consistent={stats['winding_consistent']}, "
        f"components={stats['components']}, boundary_edges={stats['boundary_edges']}, "
        f"nonmanifold_edges={stats['nonmanifold_edges']}"
    )
    print("Wall zones:")
    for zone_id, count in sorted(stats["zone_counts"].items()):
        zone_type, zone_name = metadata.get(zone_id, ("wall", f"zone_{zone_id}"))
        print(f"  ID {zone_id:>3}: {zone_name} ({zone_type}), {count:,} triangles")
    if not watertight:
        print(
            "WARNING: output is not a closed 2-manifold. Inspect the listed topology "
            "counts before running CBAERO."
        )
    print("Validation: CBAERO records, indices, and Fluent surface IDs passed")
    return output_path


def _default_inputs() -> list[Path]:
    return _resolve_inputs([str(DEFAULT_INPUT_DIR)])


def _resolve_inputs(values: Iterable[str]) -> list[Path]:
    paths = []
    for value in values:
        path = Path(value).resolve()
        if path.is_dir():
            paths.extend(p.resolve() for p in path.rglob("*") if p.is_file() and p.suffix.lower() == ".cas")
        elif path.is_file() and path.suffix.lower() == ".cas":
            paths.append(path)
        else:
            raise FileNotFoundError(f"input CAS file or directory does not exist: {path}")
    return sorted(set(paths), key=lambda path: str(path).lower()) if values else _default_inputs()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract Fluent ASCII walls into native CBAERO MSH; defaults to colocated output")
    parser.add_argument("inputs", nargs="*", help=f"CAS files or recursive directories; default: {DEFAULT_INPUT_DIR}")
    parser.add_argument("-o", "--output-dir", type=Path, default=None, help="explicit output directory; default: beside each CAS")
    parser.add_argument("--scale", type=float, default=0.001, help="coordinate scale; default: 0.001 (mm to m)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        inputs = _resolve_inputs(args.inputs)
        if not inputs:
            raise ValueError(f"no .cas files found in {args.inputs or [str(DEFAULT_INPUT_DIR)]}")
        if not np.isfinite(args.scale) or args.scale <= 0:
            raise ValueError("scale must be a finite positive number")
        if args.output_dir and len({path.stem.lower() for path in inputs}) != len(inputs):
            raise ValueError("different input files have the same stem; use colocated output to avoid collisions")
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    failures = []
    for index, input_case in enumerate(inputs, 1):
        print(f"[{index}/{len(inputs)}] {input_case.name}", flush=True)
        try:
            convert_one(input_case, args.output_dir or input_case.parent, args.scale)
        except Exception as exc:
            failures.append(f"{input_case}: {exc}")
            print(f"ERROR converting {input_case}: {exc}", file=sys.stderr, flush=True)
    note_root = args.output_dir.resolve() if args.output_dir else Path(os.path.commonpath([str(path.parent) for path in inputs]))
    record_stage(note_root, "网格转换", [f"状态：{'FAILED' if failures else 'COMPLETED'}；成功 {len(inputs)-len(failures)}/{len(inputs)}",
        f"输入范围：{args.inputs or [str(DEFAULT_INPUT_DIR)]}", f"坐标比例：{args.scale:g}；默认毫米转米；输出与 CAS 同目录同名（显式 -o 时按指定目录）",
        "原始 CAS 只读；保留 Fluent 壁面分区；不含体单元与内部流体面", *failures])
    if failures:
        print(f"Finished with {len(failures)} failed conversion(s).", file=sys.stderr)
        return 1
    print(f"All {len(inputs)} conversions completed.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
