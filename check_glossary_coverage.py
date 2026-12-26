"""Read-only checker verifying report symbols/codenames against the workflow glossary.

Parses Section 8 of the unified workflow document as the single source of truth
for mathematical symbols, engineering codenames, abbreviations, and report/JSON
keys, then scans target Markdown reports and flags any unregistered items.
Strictly read-only by default (no solver calls, no target edits).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_GLOSSARY_DOC = Path(
    r"E:\Project\PanxDissertation\大论文\大论文笔记本\气动-结构-控制一体化设计工作流程.md"
)
DEFAULT_SECTION_HEADING = "## 八、"
ENV_GLOSSARY_DOC = "MA37B_GLOSSARY_DOC"

DEFAULT_TARGETS = (
    Path(r"E:\Project\PanxDissertation\大论文\大论文笔记本\章节内容\第三章结果详解与结论.md"),
    Path(r"E:\Project\PanxDissertation\大论文\大论文笔记本\章节内容\第四章结果详解与结论.md"),
    Path(r"E:\Project\PanxDissertation\大论文\大论文笔记本\章节内容\第五章结果详解与结论.md"),
    REPO_ROOT
    / "output"
    / "MA37B_RT_Ch5_ASE_v2"
    / "results_analysis"
    / "Hardware_ASE_Evolution_report.md",
)

# General non-domain terms (units, software, file formats, material grade, Roman numerals)
NON_DOMAIN_ALLOWLIST = frozenset(
    {
        # Software / formats / publishing / standards
        "MATLAB",
        "Python",
        "MEX",
        "CATIA",
        "Sculptor",
        "Fluent",
        "Pointwise",
        "Nastran",
        "MSC",
        "FastPanel",
        "VNote",
        "JSON",
        "CSV",
        "MAT",
        "PNG",
        "PDF",
        "UTF",
        "UTF-8",
        "ASCII",
        "SHA-256",
        "CLI",
        "SSH",
        "URL",
        "HTML",
        "LaTeX",
        "KaTeX",
        "MathJax",
        "DPI",
        "X-37B",
        "T3",
        "2024-T3",
        "BASIC",
        "R2026b",
        "Ctrl+F",
        # Units / dimensions / generic labels
        "Hz",
        "kHz",
        "MHz",
        "Pa",
        "kPa",
        "MPa",
        "GPa",
        "kN",
        "mm",
        "cm",
        "km",
        "deg",
        "rad",
        "dB",
        "kg",
        "ID",
        "3D",
        "2D",
        "1D",
        "4D",
        "7D",
        "II",
        "III",
        "IV",
        "VI",
        "VII",
        "VIII",
        "A-Z",
        "Top-2",
        "results_analysis",
        "vx_assets",
        "DOE_Calcu_process",
        "ch3_cn",
        "ch4_cn",
        "plot_ch3_thesis_cn",
        "plot_ch4_thesis_cn",
        "step8_backsubstitution",
        "step9_aero_backsub",
        "internal_structure",
        "Ch3",
        "Ch4",
        "Ch5",
        "Ch6",
        # Generic math / physics operator words inside formulas
        "RMS",
        "norm",
        "max",
        "min",
        "det",
        "ref",
        "el",
        "ol",
        "cl",
        "trim",
        "peak",
        "pitch",
        "gust",
        "man",
        "bare",
        "struct",
        "allow",
        "nom",
        "base",
        "tip",
        "root",
        "wing",
        "vtail",
        "tail",
        "body",
        "head",
        "eff",
        "hull",
        "joint",
        "int",
        "seq",
        "dyn",
        "odd",
        "even",
        "aw",
        "uw",
        "beam",
        "under",
        "hold",
        "end",
        "att",
        "lon",
        "lat",
        "feas",
        "modes",
        "mirror",
        "phys",
        "surf",
        "interf",
        "only",
    }
)

FILE_EXTENSIONS = (
    ".py",
    ".m",
    ".json",
    ".csv",
    ".md",
    ".png",
    ".pdf",
    ".txt",
    ".bdf",
    ".f06",
    ".f04",
    ".op2",
    ".op4",
    ".mat",
    ".cas",
    ".msh",
    ".bak",
    ".npz",
    ".log",
    ".sh",
    ".dat",
)

# Output / directory / case archive prefixes excluded as filesystem identifiers
PATH_PREFIXES = (
    "MA37B_RT_",
    "MA37B_RudderTwist_",
    "MA37B_Fluent_",
    "fig_",
    "vx_",
    "ch3_",
    "ch4_",
    "ch5_",
    "chapter3_",
    "chapter4_",
    "step",
    "m1_",
    "m2_",
    "m3_",
    "m4_",
    "StageA_",
    "StageB_",
    "D1_",
    "D2_",
    "RouteA_",
    "legacy_",
    "new_vs_",
    "G1_Ma12_",
    "C5a_",
    "native_replay_",
    "native_fluent_",
    "selected_trajectories_",
    "stage_b_",
    "baseline_15s_",
    "pareto_paired_",
    "contribution_decomposition",
    "xw_stress_",
    "modal_",
    "all_native_",
    "imu_station_",
    "physical_gaf",
    "gust_training_",
    "rfa_holdout_",
    "solver_state",
    "validated_hybrid_",
)

LATEX_COMMANDS_IGNORE = frozenset(
    {
        "\\mathrm",
        "\\text",
        "\\mathbf",
        "\\boldsymbol",
        "\\le",
        "\\ge",
        "\\in",
        "\\approx",
        "\\equiv",
        "\\times",
        "\\cdot",
        "\\to",
        "\\sim",
        "\\max",
        "\\min",
        "\\sum",
        "\\frac",
        "\\arctan",
        "\\tan",
        "\\cos",
        "\\sin",
        "\\lg",
        "\\log",
        "\\sqrt",
        "\\lvert",
        "\\rvert",
        "\\lVert",
        "\\rVert",
        "\\mid",
        "\\left",
        "\\right",
        "\\quad",
        "\\qquad",
        "\\circ",
        "\\pm",
        "\\infty",
        "\\succ",
        "\\dots",
        "\\ldots",
        "\\mathbb",
        "\\mathcal",
        "\\hat",
        "\\bar",
        "\\dot",
        "\\Delta",
    }
)

GREEK_TO_ASCII = {
    "\\Lambda": "Lambda",
    "\\Gamma": "Gamma",
    "\\Delta": "Delta",
    "\\theta": "theta",
    "\\delta": "delta",
    "\\alpha": "alpha",
    "\\beta": "beta",
    "\\gamma": "gamma",
    "\\phi": "phi",
    "\\psi": "psi",
    "\\zeta": "zeta",
    "\\sigma": "sigma",
    "\\eta": "eta",
    "\\lambda": "lambda",
    "\\omega": "omega",
    "\\rho": "rho",
    "\\tau": "tau",
    "\\kappa": "kappa",
}


@dataclass(frozen=True)
class GlossaryIndex:
    """Normalized set of registered tokens and wildcard prefixes from Section 8."""

    exact: frozenset[str]
    prefixes: tuple[str, ...]
    raw_entries_count: int

    def contains(self, token: str) -> bool:
        if token in self.exact:
            return True
        compact = re.sub(r"\s+", "", token)
        if compact in self.exact:
            return True
        norm = normalize_math_key(token)
        if norm and norm in self.exact:
            return True
        # Handle SOL 101 <-> SOL101 and Step 8 <-> Step8
        if re.fullmatch(r"SOL\s*\d{3}", token):
            digits = re.sub(r"\D+", "", token)
            if f"SOL{digits}" in self.exact or f"SOL {digits}" in self.exact:
                return True
        if re.fullmatch(r"Step\s*\d+", token):
            digits = re.sub(r"\D+", "", token)
            if f"Step {digits}" in self.exact or f"Step{digits}" in self.exact:
                return True
        # Handle indexed math symbols for k-th condition or i/j-th mode (e.g. n_z,k, SM_k, zeta_ol,j)
        if norm:
            for indexed_pat in (r",[ijk]$", r"_[ijk]$"):
                base = re.sub(indexed_pat, "", norm)
                if base != norm and base in self.exact:
                    return True
            # Handle trailing \Delta-stripped math names (e.g. K_A,ASE <-> DeltaK_A,ASE)
            if f"Delta{norm}" in self.exact:
                return True
            # Handle range notations like C1–C5b, D3_01–D3_12 when all expanded items exist
            if re.search(r"[–—\-]", token):
                expanded = _expand_range_tokens(token)
                if expanded and all(t in self.exact for t in expanded):
                    return True
        # Handle slash-separated composites when every segment is registered (e.g. sub3/sub4, G5/G6)
        if "/" in token and not token.startswith("/") and not token.endswith("/"):
            parts = [p.strip() for p in token.split("/") if p.strip()]
            if len(parts) >= 2 and all(
                (p in self.exact or p in NON_DOMAIN_ALLOWLIST or p in ("S", "A"))
                for p in parts
            ):
                return True
        # Check prefix wildcards (e.g. PM_S_star_*, dC_el_*)
        for pref in self.prefixes:
            if token.startswith(pref) or compact.startswith(pref):
                return True
        return False


def normalize_math_key(expr: str) -> str:
    """Convert a LaTeX math symbol into a canonical searchable ASCII-like key."""
    s = expr.strip().strip("$").strip()
    if not s:
        return ""
    # Unwrap \mathrm{...}, \mathbf{...}, \boldsymbol{...}, \text{...}, \mathcal{...}, \bar{...}, \hat{...}, \dot{...}
    prev = None
    while prev != s:
        prev = s
        s = re.sub(
            r"\\(?:mathrm|mathbf|boldsymbol|text|mathcal|bar|hat|dot)\{([^{}]*)\}",
            r"\1",
            s,
        )
    for latex_g, asc in GREEK_TO_ASCII.items():
        s = re.sub(re.escape(latex_g) + r"(?![A-Za-z])", asc, s)
    s = s.replace("\\,", "").replace("\\ ", "").replace("\\!", "")
    s = s.replace("{", "").replace("}", "")
    s = s.replace("'", "")
    s = re.sub(r"\s+", "", s)
    # Strip trailing punctuation
    s = s.strip(",.;:()[]")
    return s


def _split_top_level_math(expr: str) -> list[str]:
    """Split a LaTeX math list on commas or \\quad only at brace depth 0."""
    expr = re.sub(r"\\(?:quad|qquad|leftrightarrow)", ",", expr)
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in expr:
        if ch == "{":
            depth += 1
            buf.append(ch)
        elif ch == "}":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _expand_range_tokens(text: str) -> set[str]:
    """Expand notation ranges such as D3_01–D3_12, G1–G6, Step 3–Step 9, S0–S6."""
    clean = text.replace("`", "")
    found: set[str] = set()
    # Pattern 1: Prefix + zero-padded/plain integer range: D3_01–D3_12, G1–G6, S0–S6, R1–R7, C1–C4
    for m in re.finditer(
        r"\b([A-Za-z]+(?:[0-9]+_)?|Step\s+)(\d+)\s*[–—\-~]\s*(?:\1)?(\d+)\b",
        clean,
    ):
        prefix, start_s, end_s = m.group(1), m.group(2), m.group(3)
        start_i, end_i = int(start_s), int(end_s)
        if 0 <= start_i <= end_i <= start_i + 65:
            width = len(start_s) if start_s.startswith("0") else 0
            for val in range(start_i, end_i + 1):
                num_s = f"{val:0{width}d}" if width else str(val)
                found.add(f"{prefix}{num_s}".strip())
                found.add(f"{prefix.strip()}{num_s}")
    # Pattern 2: C1–C5b / C1–C5a shorthand
    if "C1–C5b" in clean or "C1-C5b" in clean:
        found.update({"C1", "C2", "C3", "C4", "C4p", "C5a", "C5b"})
    if "C1–C5a" in clean or "C1-C5a" in clean:
        found.update({"C1", "C2", "C3", "C4", "C4p", "C5a"})
    # Pattern 3: SOL 101/103/144/145
    for m in re.finditer(r"\bSOL\s*([0-9]{3}(?:/[0-9]{3})+)\b", clean):
        for code in m.group(1).split("/"):
            found.add(f"SOL{code}")
            found.add(f"SOL {code}")
    # Pattern 4: sub3 / sub4 / sub6 / sub7
    for m in re.finditer(r"\bsub([0-9](?:/[0-9])+)\b", clean):
        for d in m.group(1).split("/"):
            found.add(f"sub{d}")
    # Pattern 5: slash-grouped subscripts like \sigma_{\mathrm{wi/wo/tail/wr}} or \mathrm{GM}_{e/a/r}
    for m in re.finditer(
        r"([A-Za-z\\]+)_\{?(?:\\mathrm\{)?([A-Za-z0-9]+(?:/[A-Za-z0-9]+)+)\}?",
        clean,
    ):
        base = normalize_math_key(m.group(1))
        for part in m.group(2).split("/"):
            found.add(f"{base}_{part}")
    return found


def extract_glossary_section(text: str, section_heading: str = DEFAULT_SECTION_HEADING) -> str:
    """Slice out the glossary section starting from section_heading up to next H2."""
    lines = text.splitlines()
    start_idx = None
    for idx, line in enumerate(lines):
        if line.strip().startswith(section_heading):
            start_idx = idx
            break
    if start_idx is None:
        raise ValueError(f"Glossary section heading '{section_heading}' not found.")
    end_idx = len(lines)
    for idx in range(start_idx + 1, len(lines)):
        if re.match(r"^##\s+", lines[idx]):
            end_idx = idx
            break
    return "\n".join(lines[start_idx:end_idx])


def parse_glossary(glossary_path: Path, section_heading: str = DEFAULT_SECTION_HEADING) -> GlossaryIndex:
    """Parse registered tokens, aliases, math keys, and wildcards from Section 8."""
    if not glossary_path.is_file():
        raise FileNotFoundError(f"Glossary document not found: {glossary_path}")
    text = glossary_path.read_text(encoding="utf-8-sig")
    section = extract_glossary_section(text, section_heading=section_heading)

    exact: set[str] = set()
    prefixes: set[str] = set()
    row_count = 0

    def _register_token(tok: str) -> None:
        tok = tok.strip()
        if not tok:
            return
        # Only code-identifier trailing "_*" patterns are prefix wildcards (never math superscript "^*")
        if re.fullmatch(r"[A-Za-z0-9_]+_\*", tok):
            prefixes.add(tok[:-1])
            exact.add(tok)
            return
        exact.add(tok)
        compact = re.sub(r"\s+", "", tok)
        if compact:
            exact.add(compact)
        norm = normalize_math_key(tok)
        if norm:
            exact.add(norm)
            exact.add(norm.replace("*", ""))
            if "_" in norm and "^" in norm:
                exact.add(norm.split("^", 1)[0])
            if norm.startswith("Delta") and len(norm) > 6:
                exact.add(norm[5:])
            # Register index-stripped base for condition/mode indices (,i / ,j / ,k / _k)
            for idx_pat in (r",[ijk]$", r"_[ijk]$"):
                base = re.sub(idx_pat, "", norm)
                if base != norm and len(base) >= 2:
                    exact.add(base)

    for line in section.splitlines():
        s = line.strip()
        if not s.startswith("|") or not s.endswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 2:
            continue
        # Skip markdown table header and separator rows
        if all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells):
            continue
        if cells[0] in ("标准符号 / 代号", "易混代号", "缩写", "历史代号"):
            continue

        row_count += 1
        # Primary registration columns: col 0 & col 1, plus any explicit backtick keys across row
        key_blob = f"{cells[0]} ; {cells[1]}"
        full_row = " ; ".join(cells)

        # 1) All backticked tokens across the entire row (register exact + slash-split parts)
        for bt in re.findall(r"`([^`\n]+)`", full_row):
            bt_clean = bt.strip()
            # Split assignment expressions like "enforce_training_hull = true"
            if "=" in bt_clean:
                lhs = bt_clean.split("=", 1)[0].strip()
                _register_token(lhs)
            _register_token(bt_clean)
            for part in re.split(r"\s*/\s*|\s*,\s*", bt_clean):
                p = part.strip()
                if p and not re.fullmatch(r"[\d.\-+%]+", p):
                    _register_token(p)
            exact.update(_expand_range_tokens(bt_clean))

        # 2) All inline math expressions in col 0 and col 1 (split only at brace depth 0)
        for m_expr in re.findall(r"\$([^$\n]+)\$", key_blob):
            for piece in _split_top_level_math(m_expr):
                _register_token(piece)
                for sub_sym in extract_math_symbols(piece):
                    _register_token(sub_sym)
            exact.update(_expand_range_tokens(m_expr))

        # 3) Plain acronyms / structured identifiers in col 0 and col 1
        for tok in re.findall(
            r"\b(?:[A-Z0-9]{2,}[A-Za-z0-9_\-]*|[A-Za-z]+_[A-Za-z0-9_\*]+|Step\s+\d+|Stage\s+[AB]|SOL\s*\d{3}|sub\d)\b",
            key_blob,
        ):
            _register_token(tok)

        # 4) Expand notation ranges in col 0, col 1, and col 3
        exact.update(_expand_range_tokens(key_blob))
        if len(cells) >= 4:
            exact.update(_expand_range_tokens(cells[3]))
            for m_expr in re.findall(r"\$([^$\n]+)\$", cells[3]):
                for sub_sym in extract_math_symbols(m_expr):
                    _register_token(sub_sym)

    return GlossaryIndex(
        exact=frozenset(exact),
        prefixes=tuple(sorted(prefixes, key=len, reverse=True)),
        raw_entries_count=row_count,
    )


def extract_math_symbols(expr: str) -> list[str]:
    """Extract structured domain math symbols (subscripted/superscripted) from LaTeX."""
    results: list[str] = []
    # Match structured identifiers like \mathrm{SR}_{\mathrm{aw}}, C_{n\beta,\mathrm{dyn}}, K_A, J_S^D, \Lambda_o, \eta_{\delta_r}
    pattern = re.compile(
        r"(?:\\mathrm\{[A-Za-z0-9]+\}|\\[A-Za-z]+|[A-Za-z])"
        r"(?:_(?:\{(?:[^{}]|\{[^{}]*\})+\}|[A-Za-z0-9]+))"
        r"(?:\^(?:\{(?:[^{}]|\{[^{}]*\})+\}|[A-Za-z0-9\*]+))?"
        r"|(?:\\mathrm\{[A-Za-z]{2,}\}|\\Lambda|\\Gamma)"
        r"|(?:[A-Za-z])(?:\^(?:\{(?:[^{}]|\{[^{}]*\})+\}|[A-Za-z\*]+))"
    )
    for m in pattern.finditer(expr):
        raw = m.group(0)
        if any(raw.startswith(cmd) for cmd in LATEX_COMMANDS_IGNORE if cmd != "\\mathrm"):
            continue
        norm = normalize_math_key(raw)
        if not norm or len(norm) < 2:
            continue
        # Skip pure numeric exponents like 10^-4 or s^-1 or deg^2
        if re.fullmatch(r"[0-9]+(?:\^[\-0-9]+)?", norm):
            continue
        if re.fullmatch(r"(?:s|m|mm|km|rad|deg|kg|N|Pa|Hz|dB)\^[\-0-9]+", norm):
            continue
        if norm in NON_DOMAIN_ALLOWLIST:
            continue
        # Skip single-letter subscripted pure index like w_k? No, w_k IS registered!
        results.append(norm)
    return results


def _is_ignored_token(token: str, extra_ignore: frozenset[str]) -> bool:
    """Return True for filenames, paths, numeric literals, or general non-domain words."""
    if not token or token in NON_DOMAIN_ALLOWLIST or token in extra_ignore:
        return True
    # Pure numbers, ratios, percentages, coordinates, vectors
    if re.fullmatch(r"[\d.\-+/%°^\s,\(\)\[\]–—~=:<>]+", token):
        return True
    if re.fullmatch(r"\d+(?:\.\d+)?\s*(?:s|ms|m|mm|km|kg|t|Hz|dB|Pa|kPa|MPa|GPa|kN|deg|°|%|g|B|GB)", token):
        return True
    # CLI flags or file paths / filenames
    if token.startswith("--") or "/" in token and any(token.endswith(ext) for ext in FILE_EXTENSIONS):
        return True
    if "\\" in token or token.endswith(FILE_EXTENSIONS):
        return True
    # Known filesystem / archive / plot identifiers
    if any(token.startswith(pref) for pref in PATH_PREFIXES):
        return True
    # Strings containing CJK characters
    if re.search(r"[\u4e00-\u9fff]", token):
        return True
    # Plain lowercase English prose words (no underscore, no digits)
    if re.fullmatch(r"[a-z]+", token):
        return True
    # Pure hexadecimal hashes (e.g., git SHA or SHA-256)
    if re.fullmatch(r"[0-9a-f]{7,64}", token):
        return True
    # Mach tag values like Ma0p6, Ma1p4, Ma=0.6, Ma=12
    if re.fullmatch(r"Ma(?:=|\s*)?\d+(?:[p.]\d+)?", token):
        return True
    # Sample range IDs like ID=61–64 or PID=13000006
    if re.fullmatch(r"(?:ID|PID)=\d+(?:[–—\-]\d+)?", token):
        return True
    # Single uppercase letter step-family markers (e.g. `P`, `G`, `R`, `S`, `D`, `C`)
    if re.fullmatch(r"[A-Z]", token):
        return True
    # Pure coordinate or vector literals inside backticks
    if token.startswith("[") and token.endswith("]"):
        return True
    if token.startswith("(") and token.endswith(")"):
        return True
    return False


def scan_markdown_file(
    target_path: Path,
    glossary: GlossaryIndex,
    *,
    include_math: bool = True,
    extra_ignore: frozenset[str] = frozenset(),
    skip_section_heading: str | None = None,
) -> dict[str, list[int]]:
    """Scan a Markdown file and return {unregistered_token: [line_numbers...]}."""
    if not target_path.is_file():
        raise FileNotFoundError(f"Target file not found: {target_path}")
    text = target_path.read_text(encoding="utf-8-sig")
    missing: dict[str, list[int]] = defaultdict(list)

    in_fenced_block = False
    in_skipped_section = False
    for line_no, raw_line in enumerate(text.splitlines(), 1):
        stripped = raw_line.strip()
        if skip_section_heading and stripped.startswith(skip_section_heading):
            in_skipped_section = True
            continue
        if in_skipped_section:
            if re.match(r"^##\s+", raw_line):
                in_skipped_section = False
            else:
                continue
        if stripped.startswith("```"):
            in_fenced_block = not in_fenced_block
            continue
        if in_fenced_block:
            continue

        # Strip markdown image syntax and link targets (keep link display text)
        line = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", raw_line)
        line = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line)

        # 1) Backticked tokens
        def _consume_backtick(m: re.Match[str]) -> str:
            inner = m.group(1).strip()
            if not inner:
                return " "
            # Skip file paths containing '/' or '\' unless short uppercase/alphanumeric alias pair like 6S/6A
            if ("/" in inner or "\\" in inner) and not re.fullmatch(
                r"[A-Za-z0-9_\-]{1,12}/[A-Za-z0-9_\-]{1,12}(?:/[A-Za-z0-9_\-]{1,12})?",
                inner,
            ):
                return " "
            lhs = inner.split("=", 1)[0].strip() if "=" in inner else inner
            # If the whole backtick token is already covered (exact, range, or slash-composite), done
            if _is_ignored_token(lhs, extra_ignore) or glossary.contains(lhs):
                return " "
            candidates = [lhs]
            if "." in lhs and not re.fullmatch(r"[a-zA-Z]\d+(?:\.\d+)+", lhs):
                candidates = [p.strip() for p in lhs.split(".") if p.strip()]
            for cand in candidates:
                if _is_ignored_token(cand, extra_ignore) or glossary.contains(cand):
                    continue
                sub_parts = re.findall(
                    r"\b(?:[A-Z]{2,}[A-Za-z0-9_\-]*|[A-Za-z]+_[A-Za-z0-9_]+|SOL\s*\d{3}|sub\d)\b",
                    cand,
                )
                if " " in cand and sub_parts:
                    for sp in sub_parts:
                        if not _is_ignored_token(sp, extra_ignore) and not glossary.contains(sp):
                            missing[sp].append(line_no)
                elif " " not in cand:
                    missing[cand].append(line_no)
            return " "

        no_bt = re.sub(r"`([^`\n]+)`", _consume_backtick, line)

        # 2) Inline math expressions ($...$)
        def _consume_math(m: re.Match[str]) -> str:
            if include_math:
                for sym in extract_math_symbols(m.group(1)):
                    if _is_ignored_token(sym, extra_ignore):
                        continue
                    if not glossary.contains(sym):
                        missing[sym].append(line_no)
            return " "

        prose = re.sub(r"\$([^$\n]+)\$", _consume_math, no_bt)
        # Strip explicit filenames (e.g., AGENTS.md, mesh_validation.json, report.csv) before bare scan
        ext_alt = "|".join(re.escape(ext.lstrip(".")) for ext in FILE_EXTENSIONS)
        prose = re.sub(rf"\b[A-Za-z0-9_.\-/\\]+\.(?:{ext_alt})\b", " ", prose)

        # 3) Bare domain acronyms, codenames, and snake_case keys in prose
        bare_pattern = re.compile(
            r"\b(?:"
            r"SHA-256"
            r"|SOL\s*\d{3}"
            r"|Step\s+[3-9]"
            r"|Stage\s+[AB]"
            r"|2DOF"
            r"|NSGA-II"
            r"|BTT-LQI"
            r"|MS-RFA|MS-PK|MS-p"
            r"|Route-A"
            r"|C1[–-]C5b"
            r"|[A-Z]{2,}(?:[0-9]+[A-Za-z]*)?"
            r"|[A-Z][0-9]+(?:_[A-Za-z0-9]+|[a-z])?"
            r"|sub[0-9]"
            r"|[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+"
            r")\b"
        )
        for m in bare_pattern.finditer(prose):
            tok = m.group(0).strip()
            if _is_ignored_token(tok, extra_ignore):
                continue
            if not glossary.contains(tok):
                missing[tok].append(line_no)

    return {k: sorted(set(v)) for k, v in sorted(missing.items())}


def resolve_targets(raw_targets: list[str], recursive: bool = False) -> list[Path]:
    """Expand target paths (files or directories) into a deterministic Markdown list."""
    if not raw_targets:
        return [p for p in DEFAULT_TARGETS if p.is_file()]
    resolved: list[Path] = []
    for item in raw_targets:
        p = Path(item)
        if not p.is_absolute():
            p = (Path.cwd() / p).resolve()
        if p.is_dir():
            glob_it = p.rglob("*.md") if recursive else p.glob("*.md")
            resolved.extend(sorted(f for f in glob_it if f.is_file()))
        else:
            resolved.append(p)
    return resolved


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only check verifying that symbols, codenames, abbreviations, and "
            "report field keys in target Markdown documents are registered in Section 8 "
            "of the unified workflow document."
        )
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help=(
            "Target Markdown file(s) or directory(ies) to scan. When omitted, scans the "
            "4 default chapter/stage reports (Ch3, Ch4, Ch5 v1, Ch5 v2)."
        ),
    )
    parser.add_argument(
        "-g",
        "--glossary",
        default=None,
        help=(
            "Path to the unified workflow document containing the glossary. "
            f"Overrides {ENV_GLOSSARY_DOC} env var; default: {DEFAULT_GLOSSARY_DOC}"
        ),
    )
    parser.add_argument(
        "--section-heading",
        default=DEFAULT_SECTION_HEADING,
        help=f"H2 heading prefix marking the glossary section (default: '{DEFAULT_SECTION_HEADING}').",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="When a directory is passed in targets, scan *.md recursively (default: non-recursive).",
    )
    parser.add_argument(
        "--no-include-math",
        action="store_true",
        help="Skip structured LaTeX math symbol extraction inside $...$ (check code keys/acronyms only).",
    )
    parser.add_argument(
        "--ignore",
        action="append",
        default=[],
        metavar="TOKEN",
        help="Extra token to ignore for this run (repeatable, single value per flag).",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Stdout report format: 'text' (default) or 'json'.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        metavar="FILE",
        help="Optional output path to save a JSON report (default: strictly read-only, no file written).",
    )
    parser.add_argument(
        "--list-registered",
        action="store_true",
        help="List parsed glossary statistics and registered tokens, then exit 0 without scanning targets.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    glossary_raw = args.glossary or os.environ.get(ENV_GLOSSARY_DOC) or str(DEFAULT_GLOSSARY_DOC)
    glossary_path = Path(glossary_raw)
    if not glossary_path.is_absolute():
        glossary_path = (Path.cwd() / glossary_path).resolve()

    try:
        glossary = parse_glossary(glossary_path, section_heading=args.section_heading)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[error] {exc}", file=sys.stderr)
        return 2

    if args.list_registered:
        payload = {
            "glossary": str(glossary_path),
            "table_rows": glossary.raw_entries_count,
            "registered_exact_count": len(glossary.exact),
            "registered_prefixes": list(glossary.prefixes),
            "registered_tokens": sorted(glossary.exact),
        }
        if args.format == "json":
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(
                f"Glossary: {glossary_path}\n"
                f"Rows: {glossary.raw_entries_count}, "
                f"Exact keys: {len(glossary.exact)}, "
                f"Prefix wildcards: {len(glossary.prefixes)} {list(glossary.prefixes)}"
            )
        return 0

    targets = resolve_targets(args.targets, recursive=args.recursive)
    if not targets:
        print("[error] No target Markdown files found.", file=sys.stderr)
        return 2

    extra_ignore = frozenset(args.ignore)
    include_math = not args.no_include_math
    per_file: dict[str, dict[str, list[int]]] = {}
    all_missing: set[str] = set()

    for target in targets:
        try:
            skip_heading = (
                args.section_heading
                if target.resolve() == glossary_path.resolve()
                else None
            )
            missing = scan_markdown_file(
                target,
                glossary,
                include_math=include_math,
                extra_ignore=extra_ignore,
                skip_section_heading=skip_heading,
            )
        except FileNotFoundError as exc:
            print(f"[error] {exc}", file=sys.stderr)
            return 2
        per_file[str(target)] = missing
        all_missing.update(missing.keys())

    status = "PASS" if not all_missing else "UNREGISTERED_TOKENS_FOUND"
    report = {
        "status": status,
        "glossary": str(glossary_path),
        "glossary_rows": glossary.raw_entries_count,
        "registered_keys": len(glossary.exact),
        "files_checked": len(targets),
        "unregistered_unique_count": len(all_missing),
        "unregistered_tokens": sorted(all_missing),
        "per_file": per_file,
    }

    if args.json_out:
        out_path = Path(args.json_out)
        if not out_path.is_absolute():
            out_path = (Path.cwd() / out_path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.format == "json":
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(
            f"[{status}] checked={len(targets)} files | "
            f"glossary_rows={glossary.raw_entries_count} (keys={len(glossary.exact)}) | "
            f"unregistered={len(all_missing)}"
        )
        for fpath, fmap in per_file.items():
            if not fmap:
                print(f"  PASS  {fpath}")
            else:
                print(f"  MISS  {fpath} ({len(fmap)} unregistered)")
                for tok, lines in fmap.items():
                    line_preview = ",".join(str(x) for x in lines[:8])
                    if len(lines) > 8:
                        line_preview += f",...(+{len(lines) - 8})"
                    print(f"        - {tok}  [L{line_preview}]")

    return 0 if not all_missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
