from __future__ import annotations

from Nastran.output_layout import open_result

import sys
from io import StringIO
from pathlib import Path
from typing import Iterable, Sequence

from interpreter import project_python_path
from Nastran.card_comments import CardCommentSpec, format_card_comment_lines
from project_io.bdf_writer import write_lines


def is_pynastran_available() -> bool:
    try:
        import pyNastran  # noqa: F401
    except ModuleNotFoundError:
        return False
    return True


def require_pynastran():
    try:
        from pyNastran.bdf.bdf import BDF, CaseControlDeck, read_bdf
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "pyNastran is required for BDF creation in this project. "
            f"The current interpreter is '{sys.executable}', but the project requires "
            f"'{project_python_path()}'."
        ) from exc
    return BDF, CaseControlDeck, read_bdf


def new_bulk_model():
    BDF, _, _ = require_pynastran()
    model = BDF(debug=False)
    model.punch = True
    return model


def new_case_control_deck(lines: Iterable[str]):
    _, CaseControlDeck, _ = require_pynastran()
    return CaseControlDeck([line.rstrip("\n") for line in lines])


def add_card_fields(model, card_name: str, fields: list[object], comment: str = "") -> None:
    try:
        model.add_card_fields(fields, card_name, comment=comment, has_none=True)
    except TypeError:
        try:
            model.add_card_fields(fields, card_name, comment=comment)
        except TypeError:
            model.add_card_fields(fields, card_name)


def add_reject_card_fields(model, fields: list[object]) -> None:
    model.reject_cards.append(fields)


def fields_need_large(cards: Iterable[Sequence[object]]) -> bool:
    for card in cards:
        for field in card:
            if field is None:
                continue
            if len(str(field)) > 8:
                return True
    return False


def resolve_bulk_field_size(config, require_large: bool = False) -> int:
    configured_format = config.bdf_field_format.lower()
    if configured_format == "large" or require_large:
        return 16
    return 8


def _reject_cards_need_large(model) -> bool:
    for card in getattr(model, "reject_cards", []):
        for field in card:
            if field is None:
                continue
            if len(str(field)) > 8:
                return True
    return False


def _resolved_render_size(model, size: int) -> int:
    return 16 if size == 8 and _reject_cards_need_large(model) else size


def render_bulk_data_lines(model, size: int = 8, is_double: bool = False) -> list[str]:
    resolved_size = _resolved_render_size(model, size)
    reject_cards = list(getattr(model, "reject_cards", []))
    reject_lines = list(getattr(model, "reject_lines", []))
    if hasattr(model, "reject_cards"):
        model.reject_cards = []
    if hasattr(model, "reject_lines"):
        model.reject_lines = []
    bdf_buffer = StringIO()
    try:
        try:
            model.write_bulk_data(
                bdf_buffer,
                size=resolved_size,
                is_double=is_double,
                interspersed=False,
                enddata=False,
                close=False,
                sort_cards=False,
            )
        except TypeError:
            try:
                model.write_bulk_data(
                    bdf_buffer,
                    size=resolved_size,
                    is_double=is_double,
                    interspersed=False,
                    enddata=False,
                    close=False,
                )
            except TypeError:
                model.write_bulk_data(
                    bdf_buffer,
                    size=resolved_size,
                    is_double=is_double,
                    interspersed=False,
                    enddata=False,
                )
    finally:
        if hasattr(model, "reject_cards"):
            model.reject_cards = reject_cards
        if hasattr(model, "reject_lines"):
            model.reject_lines = reject_lines

    lines = bdf_buffer.getvalue().splitlines(keepends=True)
    for reject_line in reject_lines:
        line = str(reject_line)
        if "$REJECT" in line.upper():
            continue
        lines.append(line if line.endswith("\n") else line + "\n")
    for reject_card in reject_cards:
        lines.extend(format_bdf_card(reject_card, size=resolved_size))
    return lines


def inject_card_comments(
    lines: Iterable[str],
    card_comments: dict[str, CardCommentSpec] | None = None,
    size: int = 8,
) -> list[str]:
    if not card_comments:
        return list(lines)

    normalized_comments = {
        card_name: format_card_comment_lines(card_name, size=size)
        for card_name in card_comments
    }
    inserted: set[str] = set()
    output_lines: list[str] = []
    for line in lines:
        stripped = line.lstrip()
        for card_name, comment_lines in normalized_comments.items():
            if card_name in inserted:
                continue
            if stripped.startswith(card_name):
                output_lines.extend(comment_lines)
                inserted.add(card_name)
        output_lines.append(line)
    return output_lines


def format_bdf_card(fields: Sequence[object], size: int = 8) -> list[str]:
    require_pynastran()
    if size == 16:
        from pyNastran.bdf.field_writer_16 import print_card_16

        return print_card_16(list(fields)).splitlines(keepends=True)

    from pyNastran.bdf.field_writer_8 import print_card_8

    return print_card_8(list(fields)).splitlines(keepends=True)


def write_bulk_include(
    model,
    output_path: str | Path,
    prefix_lines: Iterable[str] = (),
    suffix_lines: Iterable[str] = (),
    size: int = 8,
    is_double: bool = False,
    card_comments: dict[str, CardCommentSpec] | None = None,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    resolved_size = _resolved_render_size(model, size)
    bulk_lines = inject_card_comments(
        render_bulk_data_lines(model, size=resolved_size, is_double=is_double),
        card_comments=card_comments,
        size=resolved_size,
    )
    with open_result(output, "w", encoding="utf-8", newline="") as bdf_file:
        for line in prefix_lines:
            bdf_file.write(line if line.endswith("\n") else line + "\n")
        bdf_file.writelines(bulk_lines)
        for line in suffix_lines:
            bdf_file.write(line if line.endswith("\n") else line + "\n")
    return output


def write_case_control_deck(
    output_path: str | Path,
    sol: int,
    title: str,
    executive_lines: Iterable[str],
    case_control_lines: Iterable[str],
    bulk_lines: Iterable[str],
) -> Path:
    executive_line_list = [line.rstrip("\n") for line in executive_lines]
    deck = new_case_control_deck(case_control_lines)
    try:
        case_control_text = deck.write(write_begin_bulk=False)
    except TypeError:
        case_control_text = str(deck).replace("BEGIN BULK", "").rstrip() + "\n"
    lines = [
        f"SOL {sol}\n",
        *[line + "\n" for line in executive_line_list],
        "CEND\n",
        f"TITLE = {title}\n",
        *[line.rstrip() + "\n" for line in case_control_text.splitlines()],
        "BEGIN BULK\n",
        *[line.rstrip() + "\n" for line in bulk_lines],
        "ENDDATA\n",
    ]
    path = write_lines(output_path, lines)
    from Nastran.output_layout import describe_task_directory
    describe_task_directory(Path(output_path).parent,
        parameters={'原生求解序列': f'SOL {sol}', '原生算例标题': title},
        inputs=[Path(output_path).name]+[line.strip() for line in lines if line.lstrip().startswith('INCLUDE ')],
        outputs=[f'{Path(output_path).stem}.f06 / .f04 / .log / .op2'])
    return path


def read_bdf_no_xref(path: str | Path, punch: bool = False):
    _, _, read_bdf = require_pynastran()
    try:
        return read_bdf(path, xref=False, punch=punch, validate=False, debug=False)
    except TypeError:
        return read_bdf(path, xref=False, punch=punch, debug=False)
