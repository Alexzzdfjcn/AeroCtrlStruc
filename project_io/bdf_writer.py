from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Sequence


def _strip_exponent_zeros(exponent_text: str) -> str:
    sign = ""
    digits = exponent_text
    if digits.startswith(("+", "-")):
        sign = "-" if digits[0] == "-" else ""
        digits = digits[1:]
    digits = digits.lstrip("0") or "0"
    return sign + digits


def _format_scientific(value: float) -> str:
    mantissa, exponent = f"{value:.12e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    if "." not in mantissa:
        mantissa += "."
    return f"{mantissa}e{_strip_exponent_zeros(exponent)}"


def format_float(value: float) -> str:
    """Format floats compactly for free-field BDF cards."""

    if value == 0.0:
        return "0."
    if not math.isfinite(value):
        return str(value)

    abs_value = abs(value)
    if abs_value >= 1.0e7 or abs_value < 1.0e-4:
        return _format_scientific(value)

    rendered = f"{value:.12g}"
    if "e" in rendered.lower():
        rendered = _format_scientific(value)
    elif "." not in rendered:
        rendered += "."
    return rendered


def format_double_float(value: float) -> str:
    """Format floats for double-precision free-field matrix entries."""

    if value == 0.0:
        return "0."
    return f"{value:.12E}".replace("E", "D")


def format_free_field_card(*fields) -> str:
    """Return one Nastran free-field card line."""

    rendered = []
    for field in fields:
        if field is None:
            rendered.append("")
        elif isinstance(field, float):
            rendered.append(format_float(field))
        else:
            rendered.append(str(field))
    return ",".join(rendered) + "\n"


def format_free_field_continuation(
    card_name: str,
    fields: Sequence[object],
    fields_per_line: int = 8,
    first_line_fields_per_line: int | None = None,
) -> list[str]:
    """Return one or more free-field lines with continuation rows.

    The first line begins with ``card_name``. Continuation lines begin with a
    blank first field and then carry the next ``fields_per_line`` payload fields.
    """

    if fields_per_line <= 0:
        raise ValueError("fields_per_line must be positive.")
    first_line_count = fields_per_line if first_line_fields_per_line is None else first_line_fields_per_line
    if first_line_count <= 0:
        raise ValueError("first_line_fields_per_line must be positive.")

    lines: list[str] = []
    start = 0
    while start < len(fields):
        chunk_size = first_line_count if start == 0 else fields_per_line
        chunk = list(fields[start : start + chunk_size])
        prefix = card_name if start == 0 else ""
        lines.append(format_free_field_card(prefix, *chunk))
        start += chunk_size
    if not lines:
        lines.append(format_free_field_card(card_name))
    return lines


def write_lines(path: str | Path, lines: Iterable[str]) -> Path:
    """Write text lines to a file and return the resolved path."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        file.writelines(lines)
    return output_path


def compress_ids_to_thru_fields(ids: Sequence[int]) -> list[object]:
    """Compress sorted integer ids into THRU ranges when helpful."""

    if not ids:
        return []

    unique_ids = sorted(dict.fromkeys(int(value) for value in ids))
    fields: list[object] = []
    start = unique_ids[0]
    previous = start

    def _flush(run_start: int, run_end: int) -> None:
        run_length = run_end - run_start + 1
        if run_length >= 3:
            fields.extend([run_start, "THRU", run_end])
        elif run_length == 2:
            fields.extend([run_start, run_end])
        else:
            fields.append(run_start)

    for value in unique_ids[1:]:
        if value == previous + 1:
            previous = value
            continue
        _flush(start, previous)
        start = value
        previous = value
    _flush(start, previous)
    return fields
