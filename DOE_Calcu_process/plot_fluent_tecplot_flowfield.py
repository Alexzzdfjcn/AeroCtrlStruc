"""Batch-render 3D Fluent flowfield figures with Tecplot 360 EX.

Generates per-case 3D oblique views combining surface Cp contours with
translucent Mach-number slices (symmetry plane y=0 and 3 one-sided axial
cross-sections on the far wing side y>=0), editable Tecplot .lay layout files,
and a 1x3 comparison composite figure.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONDITIONS_DIR = (
    REPO_ROOT.parent / "ModelDesign" / "Aerodynamic_calculation" / "FLUENT" / "conditions"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "output" / "MA37_Ma0p6_tecplot_flowfield"
FALLBACK_TECPLOT_EXE = Path(
    r"D:\Program Files\Tecplot\Tecplot 360 EX 2020 R1\bin\tec360.exe"
)

GAMMA_AIR = 1.4
R_AIR = 287.058


@dataclass(frozen=True)
class FlowReference:
    mach: float
    pressure_pa: float
    temperature_k: float
    aoa_deg: float
    gamma: float = GAMMA_AIR
    gas_constant: float = R_AIR

    @property
    def dynamic_pressure_pa(self) -> float:
        return 0.5 * self.gamma * self.pressure_pa * (self.mach ** 2)


@dataclass(frozen=True)
class GeometryBounds:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    @property
    def length_x(self) -> float:
        return self.x_max - self.x_min

    @property
    def half_span_y(self) -> float:
        return max(abs(self.y_min), abs(self.y_max))

    @property
    def height_z(self) -> float:
        return self.z_max - self.z_min


@dataclass(frozen=True)
class AdaptiveRange:
    vmin: float
    vmax: float
    step: float
    levels: tuple[float, ...]
    data_min: float
    data_max: float
    data_p_low: float
    data_p_high: float


@dataclass(frozen=True)
class ViewConfig:
    psi_deg: float = 61.0
    theta_deg: float = 38.0
    alpha_deg: float = -3.0
    view_width_factor: float = 1.32
    sym_translucency: int = 28
    axial_translucency: int = 16
    x_slice_fractions: tuple[float, float, float] = (0.5067, 0.6733, 0.9400)
    image_width: int = 2400
    dpi: int = 300
    colormap_name: str = "Small Rainbow"


def resolve_tecplot_exe(requested: str | None = None, *, dry_run: bool = False) -> Path | None:
    if requested:
        path = Path(requested).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"未找到指定的 Tecplot 可执行文件：{path}")
        return path
    found = shutil.which("tec360.exe") or shutil.which("tec360")
    if found:
        return Path(found).resolve()
    if FALLBACK_TECPLOT_EXE.is_file():
        return FALLBACK_TECPLOT_EXE
    if dry_run:
        return None
    raise FileNotFoundError(
        "未在 PATH 或默认路径找到 tec360.exe，请通过 --tecplot-exe 显式指定。"
    )


def discover_case_dirs(conditions_dir: Path, selected_cases: Sequence[str] | None = None) -> list[Path]:
    if not conditions_dir.is_dir():
        raise FileNotFoundError(f"工况目录不存在：{conditions_dir}")
    all_dirs = sorted(p for p in conditions_dir.iterdir() if p.is_dir())
    if selected_cases:
        want = set(selected_cases)
        matched = [p for p in all_dirs if p.name in want]
        missing = sorted(want - {p.name for p in matched})
        if missing:
            raise FileNotFoundError(f"在 {conditions_dir} 中未找到指定工况：{', '.join(missing)}")
        return matched
    valid = []
    for d in all_dirs:
        if find_case_data_pair(d) is not None:
            valid.append(d)
    if not valid:
        raise FileNotFoundError(f"在 {conditions_dir} 下未发现包含 Fluent cas/dat 的工况子目录。")
    return valid


def find_case_data_pair(case_dir: Path) -> tuple[Path, Path] | None:
    for stem in ("3", "solution"):
        cas = case_dir / f"{stem}.cas"
        dat = case_dir / f"{stem}.dat"
        if cas.is_file() and dat.is_file():
            return cas.resolve(), dat.resolve()
        cas_h5 = case_dir / f"{stem}.cas.h5"
        dat_h5 = case_dir / f"{stem}.dat.h5"
        if cas_h5.is_file() and dat_h5.is_file():
            return cas_h5.resolve(), dat_h5.resolve()
    return None


def parse_aoa_from_name(case_name: str) -> float:
    m = re.search(r"AoA([+-]?\d+(?:\.\d+)?)", case_name, re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"alpha[_=]?([+-]?\d+(?:\.\d+)?)", case_name, re.IGNORECASE)
    if m2:
        return float(m2.group(1))
    return 0.0


def parse_flow_reference(
    case_dir: Path,
    *,
    mach_override: float | None = None,
    pressure_override: float | None = None,
    temperature_override: float | None = None,
) -> FlowReference:
    mach = mach_override
    pressure = pressure_override
    temperature = temperature_override
    aoa = parse_aoa_from_name(case_dir.name)

    jou_files = sorted(case_dir.glob("*.jou"))
    for jou in jou_files:
        text = jou.read_text(encoding="latin1", errors="replace")
        if mach is None:
            m = re.search(r'Mach Number\)"\s*\'\(\s*"([0-9eE.+\-]+)"', text)
            if not m:
                m = re.search(r'mach-number\s+no\s+([0-9eE.+\-]+)', text, re.I)
            if m:
                mach = float(m.group(1))
        if pressure is None:
            m = re.search(r'Gauge Pressure\)"\s*\'\(\s*"([0-9eE.+\-]+)"', text)
            if not m:
                m = re.search(r'gauge-pressure\s+no\s+([0-9eE.+\-]+)', text, re.I)
            if m:
                pressure = float(m.group(1))
        if temperature is None:
            m = re.search(r'Temperature\)"\s*\'\(\s*"([0-9eE.+\-]+)"', text)
            if not m:
                m = re.search(r'temperature\s+no\s+([0-9eE.+\-]+)', text, re.I)
            if m:
                temperature = float(m.group(1))

    if mach is None:
        m = re.search(r"Ma([0-9]+(?:[p.][0-9]+)?)", case_dir.name, re.I)
        if m:
            mach = float(m.group(1).replace("p", "."))
    if mach is None or pressure is None or temperature is None:
        raise ValueError(
            f"无法从 {case_dir} 自动识别来流参考参数 (Ma={mach}, p={pressure}, T={temperature})，"
            "请通过 --mach / --pressure / --temperature 显式传入。"
        )
    return FlowReference(
        mach=mach,
        pressure_pa=pressure,
        temperature_k=temperature,
        aoa_deg=aoa,
    )


def read_surface_dat_bounds_and_pressure(dat_path: Path) -> tuple[GeometryBounds, np.ndarray]:
    """Parse ASCII Tecplot surface .dat (BLOCK format from PressureOut.mcr)."""
    lines = dat_path.read_text(encoding="latin1").splitlines()
    xs_all, ys_all, zs_all, ps_all = [], [], [], []
    i = 0
    while i < len(lines):
        if re.match(r"\s*ZONE\s+T=", lines[i]):
            i += 1
            nodes = elems = 0
            while i < len(lines) and not lines[i].strip().startswith("DT="):
                m = re.search(r"Nodes=(\d+),\s*Elements=(\d+)", lines[i])
                if m:
                    nodes, elems = int(m.group(1)), int(m.group(2))
                i += 1
            i += 1  # skip DT=
            vals: list[float] = []
            need = 3 * nodes + elems
            while i < len(lines) and len(vals) < need:
                vals.extend(float(tok) for tok in lines[i].split())
                i += 1
            if len(vals) >= need and nodes > 0 and elems > 0:
                arr = np.asarray(vals[:need], dtype=float)
                xs_all.append(arr[:nodes])
                ys_all.append(arr[nodes : 2 * nodes])
                zs_all.append(arr[2 * nodes : 3 * nodes])
                ps_all.append(arr[3 * nodes : 3 * nodes + elems])
        else:
            i += 1
    if not xs_all:
        raise ValueError(f"无法从表面数据文件解析任何分区：{dat_path}")
    x = np.concatenate(xs_all)
    y = np.concatenate(ys_all)
    z = np.concatenate(zs_all)
    p = np.concatenate(ps_all)
    bounds = GeometryBounds(
        x_min=float(x.min()),
        x_max=float(x.max()),
        y_min=float(y.min()),
        y_max=float(y.max()),
        z_min=float(z.min()),
        z_max=float(z.max()),
    )
    return bounds, p


def nice_step(span: float, target_intervals: int = 8) -> float:
    if span <= 0:
        return 0.1
    raw = span / max(target_intervals, 1)
    exp = math.floor(math.log10(raw))
    base = 10.0 ** exp
    frac = raw / base
    for cand in (1.0, 1.5, 2.0, 2.5, 5.0, 10.0):
        if frac <= cand:
            return round(cand * base, 10)
    return round(10.0 * base, 10)


def compute_adaptive_cp_range(
    pressures_pa: np.ndarray,
    ref: FlowReference,
    low_pct: float = 0.8,
    high_pct: float = 99.0,
) -> AdaptiveRange:
    cp = (np.asarray(pressures_pa, dtype=float) - ref.pressure_pa) / ref.dynamic_pressure_pa
    cp = cp[np.isfinite(cp)]
    if cp.size == 0:
        raise ValueError("物面 Cp 数据为空或全部非有限值。")
    p_low = float(np.percentile(cp, low_pct))
    p_high = float(np.percentile(cp, high_pct))
    span = max(p_high - p_low, 0.2)
    # Pick a clean step that yields 6..9 intervals so color gradients stay rich and ticks stay tidy
    clean_steps = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 1.0)
    best = None
    for s in clean_steps:
        lo = round(math.floor(p_low / s) * s, 6)
        hi = round(math.ceil(p_high / s) * s, 6)
        n_int = int(round((hi - lo) / s))
        if 5 <= n_int <= 9:
            best = (lo, hi, s, n_int)
            break
    if best is None:
        s = nice_step(span, target_intervals=7)
        lo = round(math.floor(p_low / s) * s, 6)
        hi = round(math.ceil(p_high / s) * s, 6)
        n_int = max(4, int(round((hi - lo) / s)))
    else:
        lo, hi, s, n_int = best
    levels = tuple(round(lo + k * s, 6) for k in range(n_int + 1))
    return AdaptiveRange(
        vmin=levels[0],
        vmax=levels[-1],
        step=s,
        levels=levels,
        data_min=float(cp.min()),
        data_max=float(cp.max()),
        data_p_low=p_low,
        data_p_high=p_high,
    )


def compute_adaptive_mach_range(
    mach_values: np.ndarray,
    ref_mach: float,
    high_pct: float = 99.8,
) -> AdaptiveRange:
    vals = np.asarray(mach_values, dtype=float)
    vals = vals[np.isfinite(vals) & (vals >= 0.0)]
    if vals.size == 0:
        raise ValueError("切片 Mach 数据为空或全部非有限值。")
    p_low = float(np.percentile(vals, 0.5))
    p_high = float(np.percentile(vals, high_pct))
    upper_target = max(p_high, ref_mach * 1.15)
    step = 0.1 if upper_target <= 1.2 else (0.2 if upper_target <= 2.4 else nice_step(upper_target, 8))
    vmin = 0.0
    vmax = round(math.ceil(upper_target / 0.05) * 0.05, 6)
    # Prefer clean multiples of step
    if abs((vmax / step) - round(vmax / step)) > 1e-6:
        if upper_target <= 1.0:
            # Allow 0.0..0.75 (step 0.15) or 0.0..0.80 / 0.90 (step 0.10 or 0.15)
            if vmax in (0.75, 0.90):
                step = 0.15
            elif vmax == 0.80:
                step = 0.10
            else:
                vmax = round(math.ceil(upper_target / step) * step, 6)
        else:
            vmax = round(math.ceil(upper_target / step) * step, 6)
    n_intervals = int(round((vmax - vmin) / step))
    levels = tuple(round(vmin + k * step, 6) for k in range(n_intervals + 1))
    return AdaptiveRange(
        vmin=levels[0],
        vmax=levels[-1],
        step=step,
        levels=levels,
        data_min=float(vals.min()),
        data_max=float(vals.max()),
        data_p_low=p_low,
        data_p_high=p_high,
    )


def compute_slice_geometry(bounds: GeometryBounds, x_fractions: Sequence[float]) -> dict:
    """Compute tight near-field slice boxes scaled to aircraft geometry bounds."""
    L = bounds.length_x
    b_half = bounds.half_span_y
    H = bounds.height_z

    # Symmetry plane (Y=0): tight near-field rectangle capturing nose bow, upper flow & wake
    sym_x_min = bounds.x_min - 0.12 * L
    sym_x_max = bounds.x_max + 0.24 * L
    sym_z_min = bounds.z_min - 0.22 * H
    sym_z_max = bounds.z_max + 0.62 * H
    sym_y_thick = 0.06 * b_half

    # Axial X-planes (3 stations strictly on far wing side Y >= 0, zero occlusion of near wing Y < 0)
    x_positions = [round(bounds.x_min + frac * L, 6) for frac in x_fractions]
    ax_y_min = 0.0
    ax_y_max = 1.40 * b_half
    ax_z_min = bounds.z_min - 0.22 * H
    ax_z_max = bounds.z_max + 0.58 * H
    ax_x_thick = 0.04 * L

    return {
        "sym_box": {
            "x_min": sym_x_min,
            "x_max": sym_x_max,
            "y_min": -sym_y_thick,
            "y_max": sym_y_thick,
            "z_min": sym_z_min,
            "z_max": sym_z_max,
        },
        "axial_x": x_positions,
        "axial_box_yz": {
            "y_min": ax_y_min,
            "y_max": ax_y_max,
            "z_min": ax_z_min,
            "z_max": ax_z_max,
            "x_thick": ax_x_thick,
        },
        "rotate_origin": (
            0.5 * (bounds.x_min + bounds.x_max) + 0.05 * L,
            0.20 * b_half,
            0.5 * (bounds.z_min + bounds.z_max) - 0.02 * H,
        ),
    }


def _slice_constraint_block(
    x_min: float, x_max: float, y_min: float, y_max: float, z_min: float, z_max: float,
    *, origin_mode: str = "corner",
) -> str:
    """Format Tecplot $!SliceAttributes SliceConstraint block.

    origin_mode='corner': Origin = (x_min, y_min, z_min), BoxDimension = (dx, dy, dz).
    origin_mode='center_half': Origin = center, BoxDimension = half-extents.
    """
    dx = x_max - x_min
    dy = y_max - y_min
    dz = z_max - z_min
    if origin_mode == "center_half":
        ox, oy, oz = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max), 0.5 * (z_min + z_max)
        bx, by, bz = 0.5 * dx, 0.5 * dy, 0.5 * dz
    elif origin_mode == "center_full":
        ox, oy, oz = 0.5 * (x_min + x_max), 0.5 * (y_min + y_max), 0.5 * (z_min + z_max)
        bx, by, bz = dx, dy, dz
    else:
        ox, oy, oz = x_min, y_min, z_min
        bx, by, bz = dx, dy, dz
    return (
        "  SliceConstraint\n"
        "    {\n"
        "    Include = Yes\n"
        "    Origin\n"
        "      {\n"
        f"      X = {ox:.8g}\n"
        f"      Y = {oy:.8g}\n"
        f"      Z = {oz:.8g}\n"
        "      }\n"
        "    BoxDimension\n"
        "      {\n"
        f"      X = {bx:.8g}\n"
        f"      Y = {by:.8g}\n"
        f"      Z = {bz:.8g}\n"
        "      }\n"
        "    }"
    )


def render_tecplot_layout_body(
    cas_path: Path,
    dat_path: Path,
    ref: FlowReference,
    bounds: GeometryBounds,
    cp_range: AdaptiveRange,
    ma_range: AdaptiveRange,
    view: ViewConfig,
    *,
    surface_zones: str = "2-6,8-11",
    volume_zone: int = 1,
    slice_origin_mode: str = "center_full",
) -> str:
    """Build reusable Tecplot 360 2020 R1 macro/layout body (shared by .lay and batch .mcr)."""
    geom = compute_slice_geometry(bounds, view.x_slice_fractions)
    sym = geom["sym_box"]
    ax_yz = geom["axial_box_yz"]
    rx, ry, rz = geom["rotate_origin"]

    # Viewer distance far enough to approximate crisp orthographic-like perspective
    L = bounds.length_x
    psi_rad = math.radians(view.psi_deg)
    theta_rad = math.radians(view.theta_deg)
    dist = 20.0 * L
    # Tecplot 3D view angles: Viewer direction in Cartesian coordinates
    # With PSIAngle ~ 65 deg, ThetaAngle ~ 34 deg, viewer sits at (-X, -Y, +Z) looking toward origin:
    # Nose (X_min) is bottom-left, Tail (X_max) is top-right, near wing is Y<0, far wing is Y>0.
    vx = rx - dist * math.sin(psi_rad) * math.sin(theta_rad)
    vy = ry - dist * math.sin(psi_rad) * math.cos(theta_rad)
    vz = rz + dist * math.cos(psi_rad)
    view_width = view.view_width_factor * L

    cp_levels_str = "\n".join(f"{lv:.6g}" for lv in cp_range.levels)
    ma_levels_str = "\n".join(f"{lv:.6g}" for lv in ma_range.levels)

    # Number formatting: clean 2-decimal ticks
    cp_block = f"""$!GlobalContour 1
  Var = |CP_VAR|
  ColorMapName = '{view.colormap_name}'
  DefNumLevels = {len(cp_range.levels)}
  Legend
    {{
    Show = Yes
    IsVertical = No
    ShowHeader = Yes
    HeaderTextShape
      {{
      FontFamily = 'Times New Roman'
      IsBold = Yes
      Height = 2.4
      }}
    NumberTextShape
      {{
      FontFamily = 'Times New Roman'
      Height = 1.95
      }}
    Box
      {{
      BoxType = None
      }}
    LabelIncrement = 1
    XYPos
      {{
      X = 45.0
      Y = 9.5
      }}
    }}
  ColorMapFilter
    {{
    ColorMapDistribution = Continuous
    ContinuousColor
      {{
      CMin = {cp_range.vmin:.6g}
      CMax = {cp_range.vmax:.6g}
      }}
    }}
$!ContourLevels New
  ContourGroup = 1
  RawData
{len(cp_range.levels)}
{cp_levels_str}"""

    ma_block = f"""$!GlobalContour 2
  Var = |MA_VAR|
  ColorMapName = '{view.colormap_name}'
  DefNumLevels = {len(ma_range.levels)}
  Legend
    {{
    Show = Yes
    IsVertical = No
    ShowHeader = Yes
    HeaderTextShape
      {{
      FontFamily = 'Times New Roman'
      IsBold = Yes
      Height = 2.4
      }}
    NumberTextShape
      {{
      FontFamily = 'Times New Roman'
      Height = 1.95
      }}
    Box
      {{
      BoxType = None
      }}
    LabelIncrement = 1
    XYPos
      {{
      X = 91.0
      Y = 9.5
      }}
    }}
  ColorMapFilter
    {{
    ColorMapDistribution = Continuous
    ContinuousColor
      {{
      CMin = {ma_range.vmin:.6g}
      CMax = {ma_range.vmax:.6g}
      }}
    }}
$!ContourLevels New
  ContourGroup = 2
  RawData
{len(ma_range.levels)}
{ma_levels_str}"""

    sym_constraint = _slice_constraint_block(
        sym["x_min"], sym["x_max"], sym["y_min"], sym["y_max"], sym["z_min"], sym["z_max"],
        origin_mode=slice_origin_mode,
    )
    slice_blocks = [
        f"""$!SliceAttributes 1
  ShowGroup = Yes
  SliceSurface = YPlanes
  PrimaryPosition
    {{
    X = {rx:.8g}
    Y = 0.0
    Z = {rz:.8g}
    }}
  Contour
    {{
    Show = Yes
    ContourType = Flood
    FloodColoring = Group2
    UseLightingEffect = No
    }}
  EdgeLayer
    {{
    Show = Yes
    Color = Custom2
    LineThickness = 0.08
    }}
  Effects
    {{
    LightingEffect = Paneled
    UseTranslucency = Yes
    SurfaceTranslucency = {view.sym_translucency}
    }}
{sym_constraint}"""
    ]

    for idx, x_pos in enumerate(geom["axial_x"], start=2):
        half_t = 0.5 * ax_yz["x_thick"]
        c_block = _slice_constraint_block(
            x_pos - half_t,
            x_pos + half_t,
            ax_yz["y_min"],
            ax_yz["y_max"],
            ax_yz["z_min"],
            ax_yz["z_max"],
            origin_mode=slice_origin_mode,
        )
        slice_blocks.append(
            f"""$!SliceAttributes {idx}
  ShowGroup = Yes
  SliceSurface = XPlanes
  PrimaryPosition
    {{
    X = {x_pos:.8g}
    Y = 0.0
    Z = {rz:.8g}
    }}
  Contour
    {{
    Show = Yes
    ContourType = Flood
    FloodColoring = Group2
    UseLightingEffect = No
    }}
  EdgeLayer
    {{
    Show = Yes
    Color = Custom2
    LineThickness = 0.08
    }}
  Effects
    {{
    LightingEffect = Paneled
    UseTranslucency = Yes
    SurfaceTranslucency = {view.axial_translucency}
    }}
{c_block}"""
        )

    for idx in range(5, 9):
        slice_blocks.append(f"$!SliceAttributes {idx}\n  ShowGroup = No")

    slices_text = "\n".join(slice_blocks)
    q_inf = ref.dynamic_pressure_pa

    return f"""#!MC 1410
$!SetStyleBase Factory
$!Page
  Name = 'Flowfield'
  PaperAttributes
    {{
    BackgroundColor = White
    IsTransparent = No
    OrientPortrait = No
    ShowGrid = No
    ShowRuler = No
    ShowPaper = No
    PaperSize = Letter
    }}
$!ReadDataSet  '"STANDARDSYNTAX" "1.0" "FILELIST_Files" "2" "{cas_path}" "{dat_path}" "LoadOption" "MultipleCaseAndData" "UnsteadyOption" "ReadTimeFromDataFiles" "AssignStrandIDs" "Yes" "LoadAdditionalQuantities" "Yes" "SaveUncompressedFiles" "No"'
  DataSetReader = 'Fluent Data Loader'
$!AlterData
  Equation = '{{Cp}} = ({{Pressure}} - {ref.pressure_pa:.10g}) / {q_inf:.10g}'
$!VarSet |CP_VAR| = |NUMVARS|
$!AlterData
  Equation = '{{Ma}} = sqrt({{X Velocity}}**2 + {{Y Velocity}}**2 + {{Z Velocity}}**2) / sqrt({ref.gamma:.6g} * {ref.gas_constant:.6g} * abs({{Temperature}}) + 1e-6)'
$!VarSet |MA_VAR| = |NUMVARS|
$!FrameLayout
  ShowBorder = No
  ShowHeader = No
  BackgroundColor = White
  XYPos
    {{
    X = 0.0
    Y = 0.0
    }}
  Width = 12.0
  Height = 8.0
$!PlotType = Cartesian3D
$!ActiveFieldMaps = [{volume_zone},{surface_zones}]
$!FieldMap [{volume_zone}]
  Mesh
    {{
    Color = Black
    }}
  Contour
    {{
    ContourType = Flood
    FloodColoring = Group2
    UseLightingEffect = No
    }}
  EdgeLayer
    {{
    Show = No
    }}
  Surfaces
    {{
    SurfacesToPlot = None
    }}
  VolumeMode
    {{
    VolumeObjectsToPlot
      {{
      ShowIsosurfaces = No
      ShowSlices = Yes
      ShowStreamtraces = No
      }}
    }}
$!FieldMap [{surface_zones}]
  Mesh
    {{
    Color = Black
    }}
  Contour
    {{
    ContourType = Flood
    FloodColoring = Group1
    UseLightingEffect = Yes
    }}
  EdgeLayer
    {{
    Show = Yes
    Color = Black
    LineThickness = 0.12
    }}
  Surfaces
    {{
    SurfacesToPlot = BoundaryFaces
    }}
  VolumeMode
    {{
    VolumeObjectsToPlot
      {{
      ShowIsosurfaces = No
      ShowSlices = No
      ShowStreamtraces = No
      }}
    }}
  Effects
    {{
    LightingEffect = Gouraud
    UseTranslucency = No
    }}
{cp_block}
{ma_block}
{slices_text}
$!ThreeDAxis
  XDetail {{ VarNum = 1 ShowAxis = No }}
  YDetail {{ VarNum = 2 ShowAxis = No }}
  ZDetail {{ VarNum = 3 ShowAxis = No }}
  AxisMode = XYZDependent
  XYDepXToYRatio = 1
  DepXToYRatio = 1
  DepXToZRatio = 1
  FrameAxis
    {{
    Show = Yes
    Size = 7.0
    LineThickness = 0.25
    XYPos
      {{
      X = 8.0
      Y = 85.0
      }}
    }}
$!GlobalThreeD
  AxisScaleFact {{ X = 1 Y = 1 Z = 1 }}
  RotateOrigin
    {{
    X = {rx:.8g}
    Y = {ry:.8g}
    Z = {rz:.8g}
    }}
  LightSource
    {{
    XYZDirection
      {{
      X = -0.25
      Y = -0.35
      Z = 0.9027735
      }}
    Intensity = 75
    BackgroundLight = 32
    IncludeSpecular = Yes
    SpecularIntensity = 25
    SpecularShininess = 50
    }}
  NearPlaneFraction = 0.05
$!ThreeDView
  PSIAngle = {view.psi_deg:.4f}
  ThetaAngle = {view.theta_deg:.4f}
  AlphaAngle = {view.alpha_deg:.4f}
  ViewerPosition
    {{
    X = {vx:.8g}
    Y = {vy:.8g}
    Z = {vz:.8g}
    }}
  ViewWidth = {view_width:.8g}
$!FieldLayers
  ShowMesh = No
  ShowContour = Yes
  ShowShade = No
  ShowEdge = Yes
$!SliceLayers
  Show = Yes
$!StreamtraceLayers
  Show = No
$!SetStyleBase Config
"""


def render_export_macro(layout_body: str, png_path: Path, image_width: int = 2400) -> str:
    return (
        layout_body
        + f"""$!ExportSetup
  ExportFormat = PNG
  ImageWidth = {image_width}
  UseSuperSampleAntiAliasing = Yes
  SuperSampleFactor = 3
  ExportRegion = CurrentFrame
  ExportFName = '{png_path}'
$!Export
  ExportRegion = CurrentFrame
$!Quit
"""
    )


def render_probe_macro(
    cas_path: Path,
    dat_path: Path,
    ref: FlowReference,
    bounds: GeometryBounds,
    x_fractions: Sequence[float],
    probe_dat_path: Path,
) -> str:
    """Extract raw slices + surface Cp stats when needed for adaptive Mach scaling."""
    geom = compute_slice_geometry(bounds, x_fractions)
    q_inf = ref.dynamic_pressure_pa
    x1, x2, x3 = geom["axial_x"]
    return f"""#!MC 1410
$!ReadDataSet  '"STANDARDSYNTAX" "1.0" "FILELIST_Files" "2" "{cas_path}" "{dat_path}" "LoadOption" "MultipleCaseAndData" "UnsteadyOption" "ReadTimeFromDataFiles" "AssignStrandIDs" "Yes" "LoadAdditionalQuantities" "Yes" "SaveUncompressedFiles" "No"'
  DataSetReader = 'Fluent Data Loader'
$!AlterData
  Equation = '{{Cp}} = ({{Pressure}} - {ref.pressure_pa:.10g}) / {q_inf:.10g}'
$!VarSet |CP_VAR| = |NUMVARS|
$!AlterData
  Equation = '{{Ma}} = sqrt({{X Velocity}}**2 + {{Y Velocity}}**2 + {{Z Velocity}}**2) / sqrt({ref.gamma:.6g} * {ref.gas_constant:.6g} * abs({{Temperature}}) + 1e-6)'
$!VarSet |MA_VAR| = |NUMVARS|
$!SliceAttributes 1
  ShowGroup = Yes
  SliceSurface = YPlanes
  PrimaryPosition {{ Y = 0.0 }}
$!SliceAttributes 2
  ShowGroup = Yes
  SliceSurface = XPlanes
  PrimaryPosition {{ X = {x1:.8g} }}
$!SliceAttributes 3
  ShowGroup = Yes
  SliceSurface = XPlanes
  PrimaryPosition {{ X = {x2:.8g} }}
$!SliceAttributes 4
  ShowGroup = Yes
  SliceSurface = XPlanes
  PrimaryPosition {{ X = {x3:.8g} }}
$!VarSet |Z_BEFORE| = |NUMZONES|
$!ExtractSlices
  Group = 1
  ExtractMode = SingleZone
$!ExtractSlices
  Group = 2
  ExtractMode = SingleZone
$!ExtractSlices
  Group = 3
  ExtractMode = SingleZone
$!ExtractSlices
  Group = 4
  ExtractMode = SingleZone
$!VarSet |Z_START| = (|Z_BEFORE| + 1)
$!VarSet |Z_END| = |NUMZONES|
$!WriteDataSet "{probe_dat_path}"
  IncludeText = No
  IncludeGeom = No
  IncludeCustomLabels = No
  IncludeDataShareLinkage = No
  ZoneList = [|Z_START|-|Z_END|]
  VarPositionList = [1,2,3,|CP_VAR|,|MA_VAR|]
  Binary = No
  UsePointFormat = Yes
  Precision = 6
  TecplotVersionToWrite = TecplotCurrent
$!Quit
"""


def parse_probe_nearfield_mach(
    probe_dat_path: Path, bounds: GeometryBounds, x_fractions: Sequence[float]
) -> np.ndarray:
    """Filter extracted slice points to the tight near-field slice boxes and return Ma array."""
    geom = compute_slice_geometry(bounds, x_fractions)
    sym = geom["sym_box"]
    ax_yz = geom["axial_box_yz"]
    txt = probe_dat_path.read_text(encoding="latin1")
    zones = re.split(r"(?=ZONE\s+T=)", txt)[1:]
    ma_chunks = []
    for idx, z in enumerate(zones):
        m_n = re.search(r"Nodes=(\d+)", z)
        n = int(m_n.group(1)) if m_n else 0
        if "DT=" not in z or n <= 0:
            continue
        data_part = z.split("DT=")[1].split("\n", 1)[1]
        rows = []
        for line in data_part.splitlines():
            parts = line.split()
            if len(parts) == 5:
                try:
                    rows.append([float(v) for v in parts])
                except ValueError:
                    break
            if len(rows) >= n:
                break
        if not rows:
            continue
        arr = np.asarray(rows, dtype=float)
        if idx == 0:
            mask = (
                (arr[:, 0] >= sym["x_min"])
                & (arr[:, 0] <= sym["x_max"])
                & (arr[:, 2] >= sym["z_min"])
                & (arr[:, 2] <= sym["z_max"])
            )
        else:
            mask = (
                (arr[:, 1] >= ax_yz["y_min"])
                & (arr[:, 1] <= ax_yz["y_max"])
                & (arr[:, 2] >= ax_yz["z_min"])
                & (arr[:, 2] <= ax_yz["z_max"])
            )
        if np.any(mask):
            ma_chunks.append(arr[mask, 4])
    if not ma_chunks:
        raise ValueError(f"在近场裁剪盒内未读取到切片马赫数数据：{probe_dat_path}")
    return np.concatenate(ma_chunks)


def run_tecplot_macro(
    tecplot_exe: Path,
    macro_path: Path,
    stdout_path: Path,
    stderr_path: Path,
    *,
    work_dir: Path | None = None,
    timeout_s: int = 300,
) -> int:
    run_cwd = work_dir or macro_path.parent
    batch_log = run_cwd / "batch.log"
    if batch_log.is_file():
        batch_log.unlink()
    cmd = [str(tecplot_exe), "-b", "-p", str(macro_path)]
    with stdout_path.open("w", encoding="utf-8") as fo, stderr_path.open("w", encoding="utf-8") as fe:
        proc = subprocess.run(
            cmd,
            cwd=str(run_cwd),
            stdout=fo,
            stderr=fe,
            timeout=timeout_s,
            check=False,
        )
    return int(proc.returncode)


def set_png_dpi(png_path: Path, dpi: int = 300) -> tuple[int, int]:
    with Image.open(png_path) as im:
        rgb = im.convert("RGB")
        size = rgb.size
        rgb.save(png_path, format="PNG", dpi=(dpi, dpi))
    return size


def _load_serif_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        r"C:\Windows\Fonts\timesbd.ttf",
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\DejaVuSerif-Bold.ttf",
    )
    for fp in candidates:
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=size_px)
            except OSError:
                continue
    return ImageFont.load_default()


def compose_triptych(
    panel_entries: Sequence[tuple[Path, str]],
    output_path: Path,
    *,
    dpi: int = 300,
    panel_width: int = 1600,
) -> tuple[int, int]:
    """Compose 1xN horizontal comparison panel with clean academic labels."""
    if not panel_entries:
        raise ValueError("缺少用于拼接对比组图的单工况图像。")
    images: list[tuple[Image.Image, str]] = []
    for png_path, label in panel_entries:
        with Image.open(png_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w != panel_width:
                new_h = int(round(h * (panel_width / w)))
                rgb = rgb.resize((panel_width, new_h), Image.Resampling.LANCZOS)
            images.append((rgb, label))

    n = len(images)
    pw, ph = images[0][0].size
    margin_x = 40
    margin_top = 84
    margin_bottom = 36
    gap_x = 32
    total_w = 2 * margin_x + n * pw + (n - 1) * gap_x
    total_h = margin_top + ph + margin_bottom

    canvas = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = _load_serif_font(44)

    for idx, (im, label) in enumerate(images):
        x0 = margin_x + idx * (pw + gap_x)
        y0 = margin_top
        canvas.paste(im, (x0, y0))
        # Subtle panel separator / crisp border
        draw.rectangle([x0, y0, x0 + pw - 1, y0 + ph - 1], outline=(220, 220, 220), width=2)
        draw.text((x0 + 18, 22), label, fill=(20, 20, 20), font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG", dpi=(dpi, dpi))
    return canvas.size


def write_documentation(
    output_dir: Path,
    results_dir: Path,
    conditions_dir: Path,
    summary_records: Sequence[dict],
    triptych_path: Path | None,
    *,
    dry_run: bool,
) -> None:
    now_str = datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    status_label = "DRY_RUN" if dry_run else "COMPLETED"

    task_lines = [
        "MA37 早期 Ma=0.6 基准构型 Tecplot 三维流场可视化任务说明",
        f"更新时间：{now_str}",
        f"任务状态：{status_label}",
        "执行入口：DOE_Calcu_process/plot_fluent_tecplot_flowfield.py",
        f"来源数据目录：{conditions_dir.as_posix()}（只读复用原始 Fluent 3.cas / 3.dat 与表面压力数据）",
        f"最终产物目录：{results_dir.as_posix()}",
        "",
        "视图与配色口径：",
        "- 视图类型：三维前上斜视（机头朝左下、顺来流从左向右阅读），纯云图风格（无流线，物面仅勾勒部件边界线）。",
        "- 物理量：物面 9 分区（2-6,8-11）展示压力系数 Cp，空间切片展示当地马赫数 Ma。",
        "- 切片布置：对称面 y=0（透明度 28%）+ 3 个远侧半翼（y>=0）轴向横截面（翼中、翼后、尾翼，透明度 16%）。",
        "- 色标策略：全彩虹传统风格（Small Rainbow），各工况独立自适应刻度，白底、双色标与简洁 XYZ 坐标轴。",
        "",
        "一级子目录与本次状态：",
    ]
    for rec in summary_records:
        cname = rec["case_name"]
        st = rec["status"]
        cp_r = rec["cp_range"]
        ma_r = rec["ma_range"]
        task_lines.append(
            f"- {cname}/：[{st}] 含可编辑 {cname}.lay、批处理渲染宏 {cname}_render.mcr 与 Tecplot 日志；"
            f"自适应 Cp=[{cp_r['vmin']:.2f}, {cp_r['vmax']:.2f}]，Ma=[{ma_r['vmin']:.2f}, {ma_r['vmax']:.2f}]。"
        )
    task_lines.append(
        "- results_analysis/：存放全部单工况高清白底 PNG（300 DPI）、1x3 对比组图、analysis_summary.json 与文件说明.txt。"
    )
    (output_dir / "任务说明.txt").write_text("\n".join(task_lines) + "\n", encoding="utf-8")

    file_lines = [
        "results_analysis 产物清单说明",
        f"更新时间：{now_str}",
        "",
    ]
    for rec in summary_records:
        cname = rec["case_name"]
        aoa = rec["flow_reference"]["aoa_deg"]
        cp_r = rec["cp_range"]
        ma_r = rec["ma_range"]
        file_lines.append(
            f"- {cname}.png：Ma={rec['flow_reference']['mach']:g}、AoA={aoa:g} deg 工况三维斜视流场图"
            f"（物面 Cp=[{cp_r['vmin']:.2f}, {cp_r['vmax']:.2f}]，切片 Ma=[{ma_r['vmin']:.2f}, {ma_r['vmax']:.2f}]，300 DPI 白底 PNG）。"
        )
    if triptych_path is not None:
        file_lines.append(
            f"- {triptych_path.name}：三攻角（0°/5°/15°）1x3 横排对比组图（300 DPI 白底 PNG，带 (a)/(b)/(c) 子图编号）。"
        )
    file_lines.append(
        "- analysis_summary.json：各工况来流参考量、物面几何包围盒、切片站位、实测极值/分位数、自适应色标刻度与图像尺寸记录。"
    )
    (results_dir / "文件说明.txt").write_text("\n".join(file_lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用本机 Tecplot 360 EX 批量生成 Fluent 三维斜视流场图（物面 Cp + 切片 Ma）与可编辑 .lay 布局。"
    )
    parser.add_argument(
        "--conditions-dir",
        type=Path,
        default=DEFAULT_CONDITIONS_DIR,
        help="Fluent 工况父目录，默认为 ModelDesign/Aerodynamic_calculation/FLUENT/conditions。",
    )
    parser.add_argument(
        "--case",
        dest="cases",
        action="append",
        default=None,
        help="仅处理指定工况子目录名（可重复传参）；省略时自动发现全部含 Fluent cas/dat 的工况。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="固定父级输出目录，默认为 output/MA37_Ma0p6_tecplot_flowfield。",
    )
    parser.add_argument(
        "--tecplot-exe",
        type=str,
        default=None,
        help="tec360.exe 可执行文件路径；省略时自动检查 PATH 及默认安装目录。",
    )
    parser.add_argument(
        "--surface-zones",
        type=str,
        default="2-6,8-11",
        help="Tecplot 中飞行器物面壁面分区列表表达式，默认 2-6,8-11。",
    )
    parser.add_argument(
        "--volume-zone",
        type=int,
        default=1,
        help="Tecplot 中三维体流场分区序号，默认 1。",
    )
    parser.add_argument(
        "--x-slices",
        type=float,
        nargs=3,
        default=(0.5067, 0.6733, 0.9400),
        metavar=("X1_FRAC", "X2_FRAC", "X3_FRAC"),
        help="3 个远侧轴向横截面沿全机长度的归一化站位，默认 0.5067 0.6733 0.9400（翼中/翼后/尾翼）。",
    )
    parser.add_argument(
        "--psi",
        type=float,
        default=61.0,
        help="Tecplot 3D 视角 PSI 角 (deg)，默认 61.0。",
    )
    parser.add_argument(
        "--theta",
        type=float,
        default=38.0,
        help="Tecplot 3D 视角 Theta 角 (deg)，默认 38.0。",
    )
    parser.add_argument(
        "--alpha-view",
        type=float,
        default=-3.0,
        help="Tecplot 3D 视角 Alpha 翻滚角 (deg)，默认 -3.0。",
    )
    parser.add_argument(
        "--view-width-factor",
        type=float,
        default=1.32,
        help="视图宽度与全机长度之比，默认 1.32。",
    )
    parser.add_argument(
        "--sym-translucency",
        type=int,
        default=28,
        help="对称面 y=0 切片透明度百分比 (0-99)，默认 28。",
    )
    parser.add_argument(
        "--axial-translucency",
        type=int,
        default=16,
        help="3 个远侧半翼轴向切片透明度百分比 (0-99)，默认 16。",
    )
    parser.add_argument(
        "--slice-origin-mode",
        choices=("corner", "center_half", "center_full"),
        default="center_full",
        help="Tecplot SliceConstraint Origin/BoxDimension 编码方式，默认 center_full。",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=2400,
        help="单工况导出 PNG 像素宽度，默认 2400。",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="输出 PNG 元数据 DPI，默认 300。",
    )
    parser.add_argument(
        "--colormap",
        type=str,
        default="Small Rainbow",
        help="Tecplot 彩虹色标名称，默认 'Small Rainbow'。",
    )
    parser.add_argument(
        "--mach",
        type=float,
        default=None,
        help="显式覆盖来流马赫数（用于不含 .jou 的新算例）。",
    )
    parser.add_argument(
        "--pressure",
        type=float,
        default=None,
        help="显式覆盖来流绝对静压 Pa（用于不含 .jou 的新算例）。",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="显式覆盖来流静温 K（用于不含 .jou 的新算例）。",
    )
    parser.add_argument(
        "--no-triptych",
        action="store_true",
        help="跳过 1xN 横排对比组图合成。",
    )
    parser.add_argument(
        "--compose-only",
        action="store_true",
        help="仅基于已有单工况 PNG 重新合成 1xN 对比组图，不启动 Tecplot。",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="仅核验输入、生成宏与 .lay 文件，不启动 Tecplot。",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    conditions_dir = args.conditions_dir.resolve()
    output_dir = args.output_dir.resolve()
    results_dir = output_dir / "results_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    case_dirs = discover_case_dirs(conditions_dir, args.cases)
    view = ViewConfig(
        psi_deg=args.psi,
        theta_deg=args.theta,
        alpha_deg=args.alpha_view,
        view_width_factor=args.view_width_factor,
        sym_translucency=args.sym_translucency,
        axial_translucency=args.axial_translucency,
        x_slice_fractions=tuple(args.x_slices),
        image_width=args.width,
        dpi=args.dpi,
        colormap_name=args.colormap,
    )

    if args.compose_only:
        panels = []
        letters = "abcdefghijklmnopqrstuvwxyz"
        for idx, cdir in enumerate(case_dirs):
            png = results_dir / f"{cdir.name}.png"
            if not png.is_file():
                raise FileNotFoundError(f"缺少单工况图像：{png}")
            ref = parse_flow_reference(
                cdir,
                mach_override=args.mach,
                pressure_override=args.pressure,
                temperature_override=args.temperature,
            )
            label = f"({letters[idx]}) Ma = {ref.mach:g}, AoA = {ref.aoa_deg:g}\u00b0"
            panels.append((png, label))
        triptych = results_dir / "fig_ma0p6_aoa0_5_15_comparison.png"
        size = compose_triptych(panels, triptych, dpi=args.dpi)
        print(f"已重新合成对比组图：{triptych} ({size[0]}x{size[1]})")
        return 0

    tecplot_exe = resolve_tecplot_exe(args.tecplot_exe, dry_run=args.dry_run)
    summary_records: list[dict] = []
    panel_entries: list[tuple[Path, str]] = []
    letters = "abcdefghijklmnopqrstuvwxyz"

    for idx, cdir in enumerate(case_dirs):
        cname = cdir.name
        pair = find_case_data_pair(cdir)
        if pair is None:
            raise FileNotFoundError(f"工况目录缺少 Fluent cas/dat：{cdir}")
        cas_path, dat_path = pair
        ref = parse_flow_reference(
            cdir,
            mach_override=args.mach,
            pressure_override=args.pressure,
            temperature_override=args.temperature,
        )

        # Read surface geometry bounds and surface pressure distribution
        surf_dat = cdir / f"{cname}.dat"
        if not surf_dat.is_file():
            raise FileNotFoundError(f"未找到用于统计物面包围盒与 Cp 的表面文件：{surf_dat}")
        bounds, pressures = read_surface_dat_bounds_and_pressure(surf_dat)
        cp_range = compute_adaptive_cp_range(pressures, ref)

        case_out_dir = output_dir / cname
        case_out_dir.mkdir(parents=True, exist_ok=True)
        probe_dat = case_out_dir / f"{cname}_slice_probe.dat"
        probe_mcr = case_out_dir / f"{cname}_slice_probe.mcr"

        # Probe near-field slice Mach distribution (reuses existing probe file if present)
        if not args.dry_run:
            if not probe_dat.is_file() or probe_dat.stat().st_size == 0:
                probe_mcr.write_text(
                    render_probe_macro(
                        cas_path, dat_path, ref, bounds, view.x_slice_fractions, probe_dat
                    ),
                    encoding="utf-8",
                )
                rc_probe = run_tecplot_macro(
                    tecplot_exe,
                    probe_mcr,
                    case_out_dir / "probe.stdout.log",
                    case_out_dir / "probe.stderr.log",
                )
                if rc_probe != 0 or not probe_dat.is_file():
                    raise RuntimeError(f"{cname} 切片探针运行失败，退出码 {rc_probe}")
            near_ma = parse_probe_nearfield_mach(probe_dat, bounds, view.x_slice_fractions)
            ma_range = compute_adaptive_mach_range(near_ma, ref.mach)
        else:
            ma_range = compute_adaptive_mach_range(
                np.array([0.0, ref.mach, ref.mach * 1.25]), ref.mach
            )

        lay_path = case_out_dir / f"{cname}.lay"
        render_mcr_path = case_out_dir / f"{cname}_render.mcr"
        png_path = results_dir / f"{cname}.png"

        layout_body = render_tecplot_layout_body(
            cas_path,
            dat_path,
            ref,
            bounds,
            cp_range,
            ma_range,
            view,
            surface_zones=args.surface_zones,
            volume_zone=args.volume_zone,
            slice_origin_mode=args.slice_origin_mode,
        )
        lay_path.write_text(layout_body, encoding="utf-8")
        render_mcr_path.write_text(
            render_export_macro(layout_body, png_path, image_width=args.width),
            encoding="utf-8",
        )

        img_size = None
        if not args.dry_run:
            rc = run_tecplot_macro(
                tecplot_exe,
                render_mcr_path,
                case_out_dir / "render.stdout.log",
                case_out_dir / "render.stderr.log",
                work_dir=case_out_dir,
            )
            if rc != 0 or not png_path.is_file() or png_path.stat().st_size == 0:
                log_tail = ""
                blog = case_out_dir / "batch.log"
                if blog.is_file():
                    log_tail = "\n" + "\n".join(blog.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
                raise RuntimeError(f"{cname} Tecplot 渲染失败，退出码 {rc}{log_tail}")
            img_size = set_png_dpi(png_path, dpi=args.dpi)
            # Remove bulky temporary ASCII probe file once statistics are captured
            if probe_dat.is_file():
                probe_dat.unlink()
            if probe_mcr.is_file():
                probe_mcr.unlink()
            print(
                f"[{idx + 1}/{len(case_dirs)}] {cname}: PNG={img_size[0]}x{img_size[1]} "
                f"Cp=[{cp_range.vmin:.2f},{cp_range.vmax:.2f}] Ma=[{ma_range.vmin:.2f},{ma_range.vmax:.2f}]"
            )
        else:
            print(
                f"[DRY-RUN {idx + 1}/{len(case_dirs)}] {cname}: "
                f"Cp=[{cp_range.vmin:.2f},{cp_range.vmax:.2f}] Ma=[{ma_range.vmin:.2f},{ma_range.vmax:.2f}]"
            )

        geom = compute_slice_geometry(bounds, view.x_slice_fractions)
        summary_records.append(
            {
                "case_name": cname,
                "status": "DRY_RUN" if args.dry_run else "COMPLETED",
                "input_cas": cas_path.as_posix(),
                "input_dat": dat_path.as_posix(),
                "layout_file": lay_path.as_posix(),
                "render_macro": render_mcr_path.as_posix(),
                "output_png": png_path.as_posix(),
                "image_size_px": list(img_size) if img_size else None,
                "dpi": args.dpi,
                "flow_reference": {
                    **asdict(ref),
                    "dynamic_pressure_pa": ref.dynamic_pressure_pa,
                },
                "geometry_bounds": asdict(bounds),
                "axial_slice_x": geom["axial_x"],
                "cp_range": asdict(cp_range),
                "ma_range": asdict(ma_range),
            }
        )
        panel_entries.append(
            (png_path, f"({letters[idx]}) Ma = {ref.mach:g}, AoA = {ref.aoa_deg:g}\u00b0")
        )

    triptych_path: Path | None = None
    triptych_size: tuple[int, int] | None = None
    if not args.dry_run and not args.no_triptych and len(panel_entries) >= 2:
        triptych_path = results_dir / "fig_ma0p6_aoa0_5_15_comparison.png"
        triptych_size = compose_triptych(panel_entries, triptych_path, dpi=args.dpi)
        print(f"已合成对比组图：{triptych_path} ({triptych_size[0]}x{triptych_size[1]})")

    summary_payload = {
        "status": "DRY_RUN" if args.dry_run else "COMPLETED",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "tecplot_exe": tecplot_exe.as_posix() if tecplot_exe else None,
        "view_config": asdict(view),
        "slice_origin_mode": args.slice_origin_mode,
        "surface_zones": args.surface_zones,
        "volume_zone": args.volume_zone,
        "cases": summary_records,
        "triptych_png": triptych_path.as_posix() if triptych_path else None,
        "triptych_size_px": list(triptych_size) if triptych_size else None,
    }
    (results_dir / "analysis_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_documentation(
        output_dir,
        results_dir,
        conditions_dir,
        summary_records,
        triptych_path,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
