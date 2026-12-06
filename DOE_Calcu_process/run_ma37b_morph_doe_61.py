"""61 构型变构 DOE（60 LHS + M00_ref）CBAERO 与 16 构型 5 Ma × 6 状态 Fluent 全链路入口。

默认无 --run 只做准备/核对，不启动外部求解器或 SSH 写操作。
"""
import argparse
from contextlib import contextmanager
import csv
import filecmp
import getpass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import posixpath
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from DOE_Calcu_process import generate_max37b_doe as lhs_mod
from DOE_Calcu_process import ma37b_fluent_multimach as fluent
from DOE_Calcu_process import prepare_ma37b_fluent_meshes as mesher
from DOE_Calcu_process.run_ma37b_knee_backsubstitution import FLIGHTS

AERO = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
MORPH_ROOT = AERO / 'MA37B_Morph_DOE_61'
FLUENT_ROOT = AERO / 'MA37B_Morph_DOE_Fluent_5Mach_6states'
KNEE = AERO / 'MA37B_Base_Knee_Validation'
BASE_FLUENT = AERO / 'MA37B_Base_Knee_Fluent_5Mach_5states'
MORPH_FLUENT = AERO / 'MA37B_Morph_Fluent_Validation'
SCULPTOR_SOURCE = AERO / 'sculptor/MA37B_Base_New'
FREEZE_JSON = PROJECT / 'output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json'
PARAM_XLSX = AERO / 'MAX37B_sculptor_param.xlsx'
GUIDE = PROJECT / 'docs/ma37b_morph_doe_61.md'

BODY = [-521.6359493701269, 16.90827800412832, -321.7924703273953]
MASS = 31535.26710577486
EFFECTIVE_BOUNDS = ((-40., 40.), (0., 2500.), (-25., 30.))
LHS_SAMPLES = 60
LHS_SEED = 42
FLUENT_FIT_LHS = 11
FLUENT_VAL_LHS = 4
VARIANTS = (('De_m15', -15., 0.), ('De_p15', 15., 0.), ('Da_p10', 0., 10.))
ALL_VARIANTS = ('Zero', 'De_p15', 'De_m15', 'Da_p10')
STATES = {
    'REF': ('Zero', 0., 0., 0., 0.),
    'ALPHA_p5': ('Zero', 5., 0., 0., 0.),
    'BETA_p5': ('Zero', 0., 5., 0., 0.),
    'DE_p15': ('De_p15', 0., 0., 15., 0.),
    'DA_p10': ('Da_p10', 0., 0., 0., 10.),
    'DE_m15': ('De_m15', 0., 0., -15., 0.),
}
STANDARD = tuple(STATES)
ATMOSPHERE = ('flow_type', 'temperature_k', 'pressure_pa', 'density_kg_m3',
              'sound_speed_m_s', 'velocity_m_s', 'q_pa')
NUMERIC_INPUTS = ('mach', 'height_km', 'alpha_ref_deg', 'alpha_deg', 'delta_alpha_deg',
                  'beta_deg', 'delta_e_deg', 'delta_a_deg', 'left_aileron_deg', 'right_aileron_deg',
                  'mass_kg', 'load_factor', 'sref_m2', 'cref_m', 'bref_m',
                  'lhead_mm', 'hbody_mm', 'wbody_mm', *ATMOSPHERE[1:])
REUSE_EXTERNAL = 'REUSE_EXISTING_EXTERNAL'
REUSE_SURFACE = 'REUSE_EXISTING_SURFACE_NEW_POINTWISE'

REMOTE_HOST = '10.181.116.53'
REMOTE_USER = 'panx'
REMOTE_BASE = '/home/panx/Documents/' + FLUENT_ROOT.name
NODE_SPECS = {
    '3389': dict(
        port=3389,
        python_bin='/usr/bin/python3',
        fluent_bin='/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent',
        tui_version='24.1',
        env={},
        workers=('worker_3389_a', 'worker_3389_b'),
        nproc_per_worker=64,
    ),
    '6002': dict(
        port=6002,
        python_bin='/opt/anaconda3/bin/python',
        fluent_bin='/ansys_inc/v241/fluent/bin/fluent',
        tui_version='24.1',
        env={'ANSYSLMD_LICENSE_FILE': '1055@localhost'},
        workers=('worker_6002_a',),
        nproc_per_worker=64,
    ),
}

WORKER_SHARD_SCRIPT = '''"""隔离执行单个 64 线程 Fluent 分片，并在本分片首轮结束后自动关闭 FMG 重试未收敛算例一次。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parent


def retry_candidate(result):
    if result.get("settings", {}).get("fmg") == "off":
        return False
    if result.get("status") in {"ITERATION_LIMIT_SAVED", "SAVED_MONITOR_INVALID"}:
        return True
    return (result.get("status") == "FAILED" and
            bool(re.search(r"floating point exception|divergence|迭代|监控窗口",
                           result.get("message", ""), re.I)))


def read_case_ids(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]


def main(argv=None):
    import run_fluent_batch as batch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, help="工作分片名称，如 worker_3389_a")
    parser.add_argument("--cases-file", required=True, help="该分片负责的 case_id 列表文件")
    parser.add_argument("-n", "--nproc", type=int, default=64, help="本分片单例线程数")
    parser.add_argument("--iterations", type=int, default=3000, help="每轮每例最大迭代步")
    parser.add_argument("--min-iterations", type=int, default=1000, help="最早允许收敛停止步数")
    parser.add_argument("--window", type=int, default=200, help="连续监控窗口步数")
    parser.add_argument("--check-every", type=int, default=50, help="收敛检查间隔")
    parser.add_argument("--tol", type=float, default=1e-4, help="六分量归一化峰峰值阈值")
    parser.add_argument("--tui-version", default="24.1", help="Fluent TUI 兼容版本")
    parser.add_argument("--check", action="store_true", help="仅离线校验本分片清单与网格")
    args = parser.parse_args(argv)

    case_ids = read_case_ids(ROOT / args.cases_file if not Path(args.cases_file).is_absolute() else args.cases_file)
    if not case_ids:
        raise ValueError("分片工况列表为空")
    base = ["--all-mach", "-n", str(args.nproc), "--iterations", str(args.iterations),
            "--min-iterations", str(args.min_iterations), "--window", str(args.window),
            "--check-every", str(args.check_every), "--tol", str(args.tol),
            "--gui", "off", "--tui-version", args.tui_version]
    case_args = [v for cid in case_ids for v in ("--case", cid)]
    if args.check:
        return batch.main([*base, "--check", *case_args])
    if not sys.platform.startswith("linux"):
        parser.error("实际计算需要 Linux")

    import fcntl
    lock_path = ROOT / f".{args.worker}.lock"
    status_path = ROOT / "results_analysis" / f"{args.worker}_status.json"
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        all_cases = {c["case_id"]: c for c in batch.read_json(ROOT / batch.MANIFEST)["cases"]}
        assigned = [all_cases[cid] for cid in case_ids]
        state = dict(worker=args.worker, total_cases=len(assigned), nproc=args.nproc,
                     iterations=args.iterations, tol=args.tol, tui_version=args.tui_version,
                     status="RUNNING", phase="first_pass_fmg_on",
                     started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        batch.write_json(status_path, state)
        try:
            print(f"[{args.worker}] 首轮开始：{len(assigned)} 例，{args.nproc} 核，FMG on", flush=True)
            batch.main([*base, "--cluster-worker", "--fmg", "on", *case_args])
            retry = [c["case_id"] for c in assigned if retry_candidate(batch.collect(c))]
            state.update(phase="retry_fmg_off", retry_cases=retry)
            batch.write_json(status_path, state)
            if retry:
                print(f"[{args.worker}] 首轮结束；{len(retry)} 例关闭 FMG 重试一次", flush=True)
                retry_args = [v for cid in retry for v in ("--case", cid)]
                batch.main([*base, "--cluster-worker", "--fmg", "off", "--rerun", *retry_args])
            records = [(c, batch.collect(c)) for c in assigned]
            counts = dict(Counter(r["status"] for _, r in records))
            remaining = [dict(case_id=c["case_id"], status=r["status"], message=r.get("message", ""))
                         for c, r in records if r["status"] != "MONITOR_CONVERGED"]
            state.update(status="COMPLETED" if not remaining else "COMPLETED_WITH_LIMITATIONS",
                         phase="finished", counts=counts, remaining=remaining,
                         completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            batch.write_json(status_path, state)
            print(f"[{args.worker}] 完成：" + json.dumps(counts, ensure_ascii=False), flush=True)
            return int(bool(remaining))
        except BaseException as exc:
            state.update(status="INTERRUPTED_OR_FAILED", message=str(exc))
            batch.write_json(status_path, state)
            raise


if __name__ == "__main__":
    raise SystemExit(main())
'''


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.tmp')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(path)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def equal_number(actual, expected, label, tol=1e-12):
    if not math.isclose(float(actual), float(expected), rel_tol=tol, abs_tol=tol):
        raise ValueError(f'数值不一致：{label} ({actual} != {expected})')


def copy_identical(source, target):
    source, target = Path(source), Path(target)
    if target.exists():
        if not filecmp.cmp(source, target, shallow=False):
            raise FileExistsError('包内已有不同文件，保留现场：' + str(target))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def package_path(root, relative):
    path = Path(root) / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError('包内路径越界：' + str(relative))
    return path


def verify_frozen_baseline():
    freeze = read_json(FREEZE_JSON)
    expected = dict(status='ADOPTED_DISCRETE_BASELINE', parameters_mm=BODY,
                    mass_struct_kg=MASS, mass_ns_kg=4000., x_ns_m=7.35)
    for k, v in expected.items():
        if freeze.get(k) != v:
            raise ValueError(f'冻结底座 {k} 发生变化')
    nominal = lhs_mod.read_ranges(PARAM_XLSX)
    if nominal != [(-40., 40.), (0., 2500.), (-30., 30.)]:
        raise ValueError(f'参数工作簿名义范围不一致：{nominal}')
    return freeze


def _norm_point(params):
    return [(v - lo) / (hi - lo) for v, (lo, hi) in zip(params, EFFECTIVE_BOUNDS)]


def select_fluent_subset(points):
    """基于归一化 [0,1]^3 的确定性 maximin 空间填充抽样，从 M01..M60 选 15 个 Fluent 构型（11 拟合 + 4 验证）。"""
    coords = {p['id']: _norm_point(p['parameters']) for p in points}
    chosen = [0]
    pool = [p['id'] for p in points if p['id'] != 0]
    while len(chosen) < 1 + FLUENT_FIT_LHS + FLUENT_VAL_LHS:
        best_id = max(
            pool,
            key=lambda cand: (
                min(math.dist(coords[cand], coords[sel]) for sel in chosen),
                -cand,
            ),
        )
        chosen.append(best_id)
        pool.remove(best_id)
    lhs_selected = chosen[1:]
    # 从 15 个选中 LHS 中挑选 4 个互距最大且分散于空间内部的点作为独立验证集。
    center = [0.5, 0.5, 0.5]
    first_val = min(lhs_selected, key=lambda sid: (math.dist(coords[sid], center), sid))
    val_ids = [first_val]
    rem = [sid for sid in lhs_selected if sid != first_val]
    while len(val_ids) < FLUENT_VAL_LHS:
        next_val = max(
            rem,
            key=lambda cand: (
                min(math.dist(coords[cand], coords[v]) for v in val_ids),
                -cand,
            ),
        )
        val_ids.append(next_val)
        rem.remove(next_val)
    val_ids = sorted(val_ids)
    fit_ids = [0] + sorted(sid for sid in lhs_selected if sid not in val_ids)
    # 按空间顺序交错切分为 3 组各 5 构型，分配给 3 个 64 线程远端终端。
    ordered = sorted(lhs_selected)
    worker_configs = {
        'worker_3389_a': ordered[0::3],
        'worker_3389_b': ordered[1::3],
        'worker_6002_a': ordered[2::3],
    }
    assert [len(v) for v in worker_configs.values()] == [5, 5, 5]
    return dict(fit_ids=fit_ids, validation_ids=val_ids, fluent15_ids=ordered, worker_configs=worker_configs)


def build_doe_plan():
    verify_frozen_baseline()
    raw = lhs_mod.latin_hypercube(EFFECTIVE_BOUNDS, LHS_SAMPLES, LHS_SEED)
    points = [dict(id=0, name='M00_ref', parameters=[0., 0., 0.], reuse_only=True)]
    for i, vals in enumerate(raw, 1):
        points.append(dict(id=i, name=f'M{i:02d}', parameters=[float(x) for x in vals], reuse_only=False))
    subset = select_fluent_subset(points)
    return dict(
        project=MORPH_ROOT.name,
        fluent_project=FLUENT_ROOT.name,
        body_parameters_mm=BODY,
        structural_mass_kg=MASS,
        nonstructural_mass_kg=4000.,
        x_ns_reference_m=7.35,
        effective_bounds=[list(b) for b in EFFECTIVE_BOUNDS],
        nominal_bounds=[[-40., 40.], [0., 2500.], [-30., 30.]],
        lhs_samples=LHS_SAMPLES,
        lhs_seed=LHS_SEED,
        flights=[dict(mach=m, height_km=h, load_factor=nz) for m, h, nz in FLIGHTS],
        fluent_states=list(STANDARD),
        fluent_subset=subset,
        points=points,
    )


def write_doe_workbook(path, plan):
    from openpyxl import Workbook
    wb = Workbook()
    ws = wb.active
    ws.title = '变构DOE_61'
    ws.append(['序号', '构型名', 'm_wing_SF_deg', 'm_wing_HL_mm', 'tail_deg',
               'Fluent角色', 'Fluent分片', '备注'])
    fit_set = set(plan['fluent_subset']['fit_ids'])
    val_set = set(plan['fluent_subset']['validation_ids'])
    worker_of = {}
    for w, ids in plan['fluent_subset']['worker_configs'].items():
        for sid in ids:
            worker_of[sid] = w
    for p in plan['points']:
        sid = p['id']
        role = '基准拟合(复用28+补2)' if sid == 0 else ('拟合' if sid in fit_set else '独立验证' if sid in val_set else 'CBAERO仅低保真')
        shard = 'worker_6002_a(补2例)' if sid == 0 else worker_of.get(sid, '')
        note = '只读复用采用Knee基准' if sid == 0 else f'LHS seed={LHS_SEED}'
        ws.append([sid, p['name'], *p['parameters'], role, shard, note])
    ws2 = wb.create_sheet('抽样说明')
    ws2.append(['项目', '内容'])
    ws2.append(['固定机身 x_g* (mm)', str(BODY)])
    ws2.append(['裸结构参考质量 (kg)', MASS])
    ws2.append(['有效变构范围', 'm_wing_SF_deg [-40,40], m_wing_HL [0,2500], tail_deg [-25,30]（避开-30°反转三角形）'])
    ws2.append(['CBAERO 规模', '61构型 × 5 Ma × (Zero + De_p15 + De_m15 + Da_p10) + Ma0.6 FastPanel'])
    ws2.append(['Fluent 规模', '16构型(12拟合+4独立验证) × 5 Ma × 6状态 = 480点（复用M00 28例 + 新增452例，60新网格+2复用网格）'])
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)


def stage_plan():
    plan = build_doe_plan()
    MORPH_ROOT.mkdir(parents=True, exist_ok=True)
    (MORPH_ROOT / 'results_analysis').mkdir(exist_ok=True)
    plan_path = MORPH_ROOT / 'morph_doe_61.json'
    if plan_path.exists():
        existing = read_json(plan_path)
        if existing.get('points') != plan['points'] or existing.get('fluent_subset') != plan['fluent_subset']:
            raise FileExistsError('已有不同变构 DOE 规划，拒绝覆盖：' + str(plan_path))
    write_json(plan_path, plan)
    write_doe_workbook(MORPH_ROOT / 'MA37B_Morph_DOE_61.xlsx', plan)
    write_morph_descriptions(plan)
    return plan


def write_morph_descriptions(plan):
    (MORPH_ROOT / 'results_analysis/文件说明.txt').write_text(
        'morph_doe_61.json / MA37B_Morph_DOE_61.xlsx：61 构型变构 DOE 规划（M00_ref + 60 LHS）、16 构型 Fluent 拟合/验证划分及 3 路 64 线程分片表。\n'
        'reference_element_masses.npz：从采用 Knee 基准只读提取的逐单元参考质量台账，用于全部 60 个变构构型的结构质量锁定。\n'
        'cbaero_61_summary.json / morph_doe_61_cbaero_coefficients.csv / morph_doe_61_mass_inertia.csv：extract-cbaero 汇总产物。\n',
        encoding='utf-8',
    )
    (MORPH_ROOT / '任务说明.txt').write_text(
        f'最终父级任务：{MORPH_ROOT.name}；固定机身采用 x_g*={BODY} mm，裸结构参考质量 {MASS} kg。\n'
        f'规模：61 构型（M00_ref + 60 LHS seed={LHS_SEED}，有效范围 {EFFECTIVE_BOUNDS}）全算 CBAERO；'
        f'16 构型（12 拟合 + 4 验证）全 5 Ma × 6 状态算 Fluent（见同级 {FLUENT_ROOT.name}）。\n'
        '已有 9 点筛查（MA37B_Morph_9pt_Screening）保留为独立角点/中心外部校验集，不混入 LHS 分布。\n'
        '入口：DOE_Calcu_process/run_ma37b_morph_doe_61.py；详细参数见 docs/ma37b_morph_doe_61.md。\n',
        encoding='utf-8',
    )


def load_plan():
    path = MORPH_ROOT / 'morph_doe_61.json'
    if not path.is_file():
        return stage_plan()
    return read_json(path)


def select_points(plan, subset, ids=None, shard=None):
    all_new = [p for p in plan['points'] if not p['reuse_only']]
    f15 = set(plan['fluent_subset']['fluent15_ids'])
    if ids:
        wanted = set(ids)
        selected = [p for p in all_new if p['id'] in wanted]
    elif subset == 'fluent15':
        selected = [p for p in all_new if p['id'] in f15]
    elif subset == 'rest45':
        selected = [p for p in all_new if p['id'] not in f15]
    elif subset == 'all60':
        selected = all_new
    else:
        raise ValueError('未知 subset：' + str(subset))
    if shard:
        m = re.fullmatch(r'(\d+)/(\d+)', shard.strip())
        if not m:
            raise ValueError('分片格式应为 k/N，如 1/4')
        k, n = int(m.group(1)), int(m.group(2))
        if not 1 <= k <= n:
            raise ValueError('分片号超出范围：' + shard)
        selected = [p for i, p in enumerate(selected) if i % n == k - 1]
    return selected


@contextmanager
def screening_workspace(root):
    from DOE_Calcu_process import run_ma37b_morph_9pt_screening as screening
    from DOE_Calcu_process import ma37b_morph_containment as containment
    replacements = dict(EXTERNAL=root, OUTPUT=root, ANALYSIS=root / 'results_analysis')
    previous = {k: getattr(screening, k) for k in replacements}
    prev_task_root = containment.TASK_ROOT
    try:
        for k, v in replacements.items():
            setattr(screening, k, v)
        containment.TASK_ROOT = root
        yield screening
    finally:
        for k, v in previous.items():
            setattr(screening, k, v)
        containment.TASK_ROOT = prev_task_root


def _check_surface_ok(checks):
    return (
        all(checks[k]['status'] == 'PASS' for k in ('surface', 'mapping', 'oriented_area'))
        and checks['oriented_area']['nonpositive_oriented_triangles'] == 0
        and checks['oriented_area']['minimum_oriented_area_m2'] > 0
        and all(h['shared_edges'] and h['shared_boundary_nodes'] and h['shared_node_step_m'] == 0.
                for h in checks['hinges'].values())
    )


def ensure_baseline_structure(screening, config):
    from pyNastran.bdf.bdf import read_bdf
    from Nastran.reference_material_mass import reference_element_masses, mass_moments
    analysis = MORPH_ROOT / 'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    reference = read_bdf(screening.REFERENCE / 'structure/structure.bdf', xref=False, debug=False)
    masses = reference_element_masses(reference)
    baseline = mass_moments(reference, masses)
    if abs(math.fsum(masses.values()) - MASS) > 1e-9:
        raise ValueError(f'参考质量积分与冻结质量偏差超限：{math.fsum(masses.values()) - MASS}')
    npz = analysis / 'reference_element_masses.npz'
    if not npz.is_file():
        np.savez(npz, element_ids=np.array(list(masses.keys()), dtype=np.int64),
                 mass_kg=np.array(list(masses.values()), dtype=np.float64))
    _, comparison = screening.prepare_baseline(reference, baseline, config)
    return reference, masses, baseline, comparison


def _structure_check_worker(point, case, baseline, comparison):
    from pyNastran.bdf.bdf import read_bdf
    with screening_workspace(MORPH_ROOT) as screening:
        config, _ = screening.check_inputs()
        reference = read_bdf(screening.REFERENCE / 'structure/structure.bdf', xref=False, debug=False)
        with np.load(MORPH_ROOT / 'results_analysis/reference_element_masses.npz') as ledger:
            masses = dict(zip(map(int, ledger['element_ids']), map(float, ledger['mass_kg'])))
        field0 = screening.load_fields(point)
        screening.validate_structure(point, field0, reference, masses, baseline, config, case, comparison)
        for key in ('geometry_and_connection', 'readback_connection', 'mass_lock', 'containment'):
            if case.get(key, {}).get('status') != 'PASS':
                case['status'] = 'FAIL'
                write_json(MORPH_ROOT / point['name'] / 'geometry_summary.json', case)
                raise ValueError(f'{point["name"]} 结构校验 {key} 未通过')
        case['status'] = 'PASS'
        write_json(MORPH_ROOT / point['name'] / 'geometry_summary.json', case)
        return point['name']


def stage_geometry(plan, subset, ids, variants_mode, run, structure_workers=1):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    selected = select_points(plan, subset, ids)
    if not run:
        ready = sum((MORPH_ROOT / p['name'] / 'geometry_summary.json').is_file() for p in selected)
        return dict(stage='geometry', status='PREPARED_NOT_RUN', subset=subset,
                    selected=len(selected), already_completed=ready, external_calls=dict(Sculptor=0))
    calls = dict(Sculptor=0)
    results = []
    pending_structure = []
    with screening_workspace(MORPH_ROOT) as screening:
        config, _ = screening.check_inputs()
        reference, masses, baseline, comparison = ensure_baseline_structure(screening, config)
        zero_orig = screening.read_native_msh(screening.ZERO / (screening.ZERO.name + '.msh'))
        knee_msh = screening.read_native_msh(screening.REFERENCE / 'MA37B_Base_Knee.msh')
        for idx, point in enumerate(selected, 1):
            name = point['name']
            summary_path = MORPH_ROOT / name / 'geometry_summary.json'
            if summary_path.is_file():
                existing = read_json(summary_path)
                if (existing.get('status') == 'PASS'
                        and existing.get('parameters') == point['parameters']
                        and (variants_mode == 'zero' or existing.get('deflections_ready'))):
                    print(f'[几何 {idx}/{len(selected)}] {name} 已通过校验，跳过', flush=True)
                    results.append(dict(name=name, status='REUSED_PASS'))
                    continue
            print(f'[几何 {idx}/{len(selected)}] 生成表面 {name} params={point["parameters"]}', flush=True)
            state = dict(external_calls=calls, summary_filename='geometry_live_calls.json')
            folder = MORPH_ROOT / name
            mesh0 = screening.native_geometry(point, folder, state)
            field0 = screening.load_fields(point)
            case = dict(
                name=name,
                id=point['id'],
                parameters=point['parameters'],
                surface=screening.surface_check(mesh0, knee_msh),
                mapping=screening.field_check(field0, zero_orig, mesh0),
                oriented_area=screening.oriented_area_check(field0, zero_orig, mesh0),
                hinges=screening.hinge_check(mesh0, knee_msh),
            )
            if not _check_surface_ok(case):
                case['status'] = 'FAIL'
                write_json(summary_path, case)
                raise ValueError(f'{name}/Zero 表面拓扑/流形/解析法向有向面积/铰链检查失败')
            deflections = {}
            if variants_mode == 'all':
                for variant, de, da in VARIANTS:
                    vfolder = folder / variant
                    vpoint = dict(point, name=f'{name}_{variant}')
                    vmesh = screening.native_geometry(vpoint, vfolder, state, delta_e=de, delta_a=da)
                    vfield = screening.load_fields(point, delta_e=de, delta_a=da)
                    vchecks = dict(
                        surface=screening.surface_check(vmesh, mesh0),
                        mapping=screening.field_check(vfield, zero_orig, vmesh),
                        oriented_area=screening.oriented_area_check(vfield, zero_orig, vmesh),
                        hinges=screening.hinge_check(vmesh, mesh0),
                    )
                    deflections[variant] = vchecks
                    if not _check_surface_ok(vchecks):
                        case.update(deflections=deflections, status='FAIL')
                        write_json(summary_path, case)
                        raise ValueError(f'{name}/{variant} 舵偏表面几何检查失败')
            case.update(deflections=deflections, deflections_ready=(variants_mode == 'all'))
            if structure_workers <= 1:
                screening.validate_structure(point, field0, reference, masses, baseline, config, case, comparison)
                for key in ('geometry_and_connection', 'readback_connection', 'mass_lock', 'containment'):
                    if case.get(key, {}).get('status') != 'PASS':
                        case['status'] = 'FAIL'
                        write_json(summary_path, case)
                        raise ValueError(f'{name} 结构校验 {key} 未通过')
                case['status'] = 'PASS'
                write_json(summary_path, case)
                results.append(dict(name=name, status='PASS'))
            else:
                pending_structure.append((point, case))
    if pending_structure:
        print(f'[结构并行] 启动 {structure_workers} 进程核验 {len(pending_structure)} 构型锁定质量与包络...', flush=True)
        with ProcessPoolExecutor(max_workers=structure_workers) as pool:
            futs = {pool.submit(_structure_check_worker, pt, cs, baseline, comparison): pt['name']
                    for pt, cs in pending_structure}
            done_n = 0
            for fut in as_completed(futs):
                nm = fut.result()
                done_n += 1
                print(f'[结构并行 {done_n}/{len(pending_structure)}] {nm} PASS', flush=True)
                results.append(dict(name=nm, status='PASS'))
    return dict(stage='geometry', status='GEOMETRY_PASS', subset=subset,
                completed=len(results), external_calls=calls)


def run_cbaero_root_isolated(root, calls, resume=True):
    """在独立构型目录内调用 CBAERO 6.0.5，不写任何全局汇总文件，支持多终端并发。"""
    from DOE_Calcu_process import batch_max37b_cbaero as batch
    from DOE_Calcu_process.cbaero_native_compat import supported
    executable = batch.program('cbaero')
    if not supported(executable):
        raise ValueError('本轮只允许已逐字节确认的本机 CBAERO 6.0.5')
    original = batch._run_solver_once

    def counted(*args, **kwargs):
        calls['CBAERO'] += 1
        return original(*args, **kwargs)

    batch._run_solver_once = counted
    try:
        args = ['--root', str(root), '--solver-mode', 'auto', '--run']
        if resume:
            args.append('--resume')
        if batch.main(args):
            raise RuntimeError('CBAERO 项目未通过；失败现场保留：' + str(root))
    finally:
        batch._run_solver_once = original


def _shape_for(point, variant='Zero'):
    name = point['name']
    if point['reuse_only']:
        stem = 'MA37B_Base_Knee' + ('' if variant == 'Zero' else '_' + variant)
        folder = KNEE / variant
        mesh = folder / (stem + '.msh')
    else:
        stem = name + ('' if variant == 'Zero' else '_' + variant)
        folder = MORPH_ROOT / name / variant
        mesh = MORPH_ROOT / name / (name + '.msh') if variant == 'Zero' else folder / (stem + '.msh')
    de, da = next(((de, da) for v, de, da in VARIANTS if v == variant), (0., 0.))
    return dict(id=point['id'], name=stem, folder=folder, msh=mesh,
                parameters=BODY, delta_e=de, delta_a=da)


def _cases_for_point(point, geom_case, trims=None):
    from DOE_Calcu_process import run_ma37b_morph_9pt_screening as screening
    from DOE_Calcu_process.generate_max37b_conditions import read_flight_points, geometry_reference
    from itertools import product
    cfg = read_json(screening.ZERO.parent / 'workflow_config.json')
    flights = read_flight_points(cfg['flight_points'])
    if [(p['mach'], p['height'], p.get('load_factor', 1.)) for p in flights] != list(FLIGHTS):
        raise ValueError('五工况与统一无动力口径不一致')
    refs = geometry_reference(_shape_for(point)['msh'])
    cg = geom_case['mass_properties']['bare_structure']['cg_basic_m']
    rows = []
    for p in flights:
        alphas, betas = ([trims[p['mach']]], [0.]) if trims else (p['alphas'], p['betas'])
        for alpha, beta in product(alphas, betas):
            rows.append(dict(
                case_id=str(len(rows)), height_km=p['height'], mach=p['mach'],
                rho=p['rho'], sound_speed=p['sound'], q_kpa=p['q_kpa'], q_bar=p['q_kpa'] / 100.,
                mass_kg=MASS, cg_m=cg, load_factor=p.get('load_factor', 1.),
                sref=refs[0], cref=refs[1], bref=refs[2], alpha_deg=alpha, beta_deg=beta,
            ))
    return rows


def _prepare_cbaero_projects(point, variants, cases):
    from DOE_Calcu_process import batch_max37b_cbaero as batch
    from DOE_Calcu_process import run_ma37b_morph_9pt_screening as screening
    from DOE_Calcu_process.prepare_max37b_cbaero import plan_projects, write_project
    cfg = read_json(screening.ZERO.parent / 'workflow_config.json')
    for variant in variants:
        item = _shape_for(point, variant)
        for ma, _, _ in FLIGHTS:
            plans = plan_projects([item], {item['name']: [c for c in cases if c['mach'] == ma]},
                                  cfg['templates_by_mach'][str(ma)])
            for p in plans:
                write_project(p)
                refs, axes = batch.read_control(p['input'])
                batch.prepare_text(dict(input=p['input'], mesh=p['mesh'], references=refs, axes=axes),
                                   batch.load_template(cfg['setup']))


def _extract_variant_rows(point, variant, cases):
    from DOE_Calcu_process.extract_cbaero_coefficients import (
        load_completion_records, extract_project, COEFFICIENTS as raw_names,
    )
    from DOE_Calcu_process.prepare_max37b_cbaero import project_tag
    item = _shape_for(point, variant)
    records = load_completion_records(item['folder'])
    rows = []
    for ma, height, _ in FLIGHTS:
        group = [c for c in cases if c['mach'] == ma]
        tag = project_tag(height, ma)
        path = item['folder'] / 'CBAERO' / tag / (item['name'] + '_' + tag + '.cbaero')
        record = records.get(path.relative_to(item['folder']).as_posix())
        values = extract_project(path, item, group, record)
        if 'CBAERO v6.0.5' not in path.with_suffix('.solver.log').read_text(errors='replace'):
            raise ValueError('原生日志版本不为 6.0.5：' + str(path))
        for c in group:
            rows.append(dict(c, **dict(zip(raw_names, values[int(c['case_id'])]))))
    return rows


def _compute_alpha_reference(point, geom_case):
    from DOE_Calcu_process.extract_cbaero_coefficients import calculate_alpha_trim, COEFFICIENTS as raw_names
    cases = _cases_for_point(point, geom_case)
    rows = _extract_variant_rows(point, 'Zero', cases)
    points = []
    for ma, _, _ in FLIGHTS:
        group = [c for c in cases if c['mach'] == ma]
        values = {int(r['case_id']): tuple(r[c] for c in raw_names) for r in rows if r['mach'] == ma}
        alpha, note = calculate_alpha_trim(group, values, MASS, group[0]['load_factor'])
        if alpha is None:
            raise ValueError(point['name'] + ': ' + note)
        points.append(dict(group[0], alpha_deg=alpha, note=note))
    return points, rows


def _run_fastpanel_point(point, alpha_ma06, calls, resume=True):
    from DOE_Calcu_process import batch_max37b_cbaero as batch
    from DOE_Calcu_process import ma37b_lowar_fastpanel_beta as fp
    from DOE_Calcu_process import run_ma37b_morph_9pt_screening as screening
    from DOE_Calcu_process.prepare_ma37b_base_cbaero import write_content
    item = _shape_for(point, 'Zero')
    folder = MORPH_ROOT / point['name'] / 'FastPanel'
    path = folder / (item['name'] + '_FastPanel.cbaero')
    folder.mkdir(exist_ok=True)
    zero = item['folder'] / 'CBAERO/H5km_Ma0p6' / (item['name'] + '_H5km_Ma0p6.cbaero')
    control = fp.replace_axis(zero.read_text(encoding='ascii'), 'Angle of Attack', [alpha_ma06])
    control = fp.replace_axis(control, 'Angle of SideSlip', [0., 5.])
    write_content(path, control.encode('ascii'))
    write_content(path.with_suffix('.msh'), item['msh'].read_bytes())
    template = batch.load_template(screening.ZERO.parent / 'FastPanel_reference/reference.stp')
    setup, _ = fp.mapped_wakes(
        template['data']['.stp'].decode('ascii'),
        fp.mesh_points(template['source'].with_suffix('.msh')),
        fp.mesh_points(item['msh']),
    )
    refs, axes = batch.read_control(path)
    batch.prepare_text(dict(input=path, mesh=path.with_suffix('.msh'), references=refs, axes=axes),
                       dict(template, data=dict(template['data'], **{'.stp': setup.encode('ascii')})))
    run_cbaero_root_isolated(folder, calls, resume=resume)
    records = read_json(folder / 'results_analysis/analysis_summary.json')['projects']
    project = dict(input=path, mesh=path.with_suffix('.msh'), references=refs, axes=axes)
    batch.verify_reusable_result(project, next(r for r in records if Path(r['project']).name == path.name))
    return fp.native_values(project)


def stage_cbaero(plan, subset, mode, shard, ids, run):
    selected = select_points(plan, subset, ids, shard)
    if not run:
        alpha_ready = sum((MORPH_ROOT / p['name'] / 'alpha_reference.json').is_file() for p in selected)
        return dict(stage='cbaero', status='PREPARED_NOT_RUN', subset=subset, mode=mode,
                    shard=shard, selected=[p['name'] for p in selected],
                    alpha_ready=alpha_ready, external_calls=dict(CBAERO=0))
    calls = dict(CBAERO=0)
    done = []
    for idx, point in enumerate(selected, 1):
        name = point['name']
        geom_path = MORPH_ROOT / name / 'geometry_summary.json'
        if not geom_path.is_file():
            raise FileNotFoundError(f'缺少几何验收记录，请先运行 geometry 阶段：{geom_path}')
        geom_case = read_json(geom_path)
        if geom_case.get('status') != 'PASS':
            raise ValueError(f'{name} 几何验收未通过')
        status_path = MORPH_ROOT / name / 'cbaero_status.json'
        status = read_json(status_path) if status_path.is_file() else dict(name=name)
        print(f'[CBAERO {shard or "all"} {idx}/{len(selected)}] {name} mode={mode}', flush=True)

        if mode in ('zero', 'all'):
            cases0 = _cases_for_point(point, geom_case)
            _prepare_cbaero_projects(point, ('Zero',), cases0)
            run_cbaero_root_isolated(_shape_for(point, 'Zero')['folder'], calls, resume=True)
            trims, _ = _compute_alpha_reference(point, geom_case)
            alpha_path = MORPH_ROOT / name / 'alpha_reference.json'
            if alpha_path.exists() and read_json(alpha_path) != trims:
                raise ValueError('已有 alpha_reference.json 与当前提取不一致：' + name)
            write_json(alpha_path, trims)
            status['zero'] = 'PASS'
            write_json(status_path, status)
        else:
            alpha_path = MORPH_ROOT / name / 'alpha_reference.json'
            if not alpha_path.is_file():
                raise FileNotFoundError(f'缺少 alpha_reference.json，请先跑 Zero：{alpha_path}')
            trims = read_json(alpha_path)

        trim_map = {p['mach']: p['alpha_deg'] for p in trims}
        if mode in ('deflections', 'all'):
            if not geom_case.get('deflections_ready'):
                raise ValueError(f'{name} 尚未生成三组舵偏表面，请先运行 geometry --variants all')
            dcases = _cases_for_point(point, geom_case, trims=trim_map)
            for variant, _, _ in VARIANTS:
                _prepare_cbaero_projects(point, (variant,), dcases)
                run_cbaero_root_isolated(_shape_for(point, variant)['folder'], calls, resume=True)
            status['deflections'] = 'PASS'
            write_json(status_path, status)

        if mode in ('fastpanel', 'all'):
            _run_fastpanel_point(point, trim_map[0.6], calls, resume=True)
            status['fastpanel'] = 'PASS'
            write_json(status_path, status)

        done.append(name)
    return dict(stage='cbaero', status='CBAERO_SHARD_PASS', subset=subset, mode=mode,
                shard=shard, completed=len(done), names=done, external_calls=calls)


def _extract_config_cbaero_rows(point, geom_case):
    """按项目标准 FRD 轴系与 make_sheets 口径提取单构型 5 个 Ma 的 15 项模型系数与正负升降舵斜率。"""
    doe_dir = str(PROJECT / 'DOE_Calcu_process')
    if doe_dir not in sys.path:
        sys.path.insert(0, doe_dir)
    import ma37b_base_workflow as base
    import build_max37b_aero_coefficients as build
    import ma37b_lowar_fastpanel_beta as fp
    import batch_max37b_cbaero as batch
    from extract_cbaero_coefficients import COEFFICIENTS as raw_names, EXTRA_HEADERS, SUCCESS

    trims_list, raw_zero = _compute_alpha_reference(point, geom_case)
    trims = {p['mach']: p['alpha_deg'] for p in trims_list}
    headers = base.condition_headers(dict(columns=list(base.BODY_COLUMNS), structure_config=True))

    def convert(variant, raw_rows):
        item = _shape_for(point, variant)
        return [dict(zip((*headers, *EXTRA_HEADERS), [
            int(r['case_id']), *BODY,
            r['sref'], r['cref'], r['bref'], base.cg_text(r['cg_m']), r['height_km'], r['rho'],
            r['sound_speed'], r['mach'], r['q_kpa'], r['alpha_deg'], r['beta_deg'], item['delta_e'],
            item['delta_a'], r['mass_kg'], r['load_factor'], trims[r['mach']],
            *(r[c] for c in raw_names), item['id'], variant, SUCCESS, '',
        ])) for r in raw_rows]

    zero = convert('Zero', raw_zero)
    delta_by_var = {}
    delta = []
    for variant, _, _ in VARIANTS:
        vrows = convert(variant, _extract_variant_rows(point, variant, _cases_for_point(point, geom_case, trims)))
        delta_by_var[variant] = {r['Ma']: r for r in vrows}
        delta.extend(vrows)
    item = _shape_for(point, 'Zero')
    sheets, _ = build.make_sheets(
        zero, delta, [item], {item['name']: trims_list}, item['folder'],
        _shape_for(point, 'De_p15')['folder'], parameter_columns=base.BODY_COLUMNS,
        condition_headers=headers, identifier=build.BASE_IDENTIFIER,
    )
    table = next(v for v in sheets if v['name'] == '模型系数')

    fp_folder = (KNEE / 'FastPanel') if point['reuse_only'] else (MORPH_ROOT / point['name'] / 'FastPanel')
    fp_path = fp_folder / (item['name'] + '_FastPanel.cbaero')
    refs, axes = batch.read_control(fp_path)
    fp_vals = fp.native_values(dict(input=fp_path, mesh=fp_path.with_suffix('.msh'), references=refs, axes=axes))

    out_rows = []
    de_p, de_m = math.radians(15.), math.radians(-15.)
    for vals in table['rows']:
        row = dict(zip(table['headers'], vals))
        ma = row['Ma']
        c0, _, _ = build.curve_at([r for r in zero if r['Ma'] == ma and r['Beta (deg)'] == 0], trims[ma], 0)
        if ma == 0.6:
            beta_vec, _ = fp.combined_beta(c0, fp_vals[0], fp_vals[1], trims[ma])
            row['CY_beta'], row['Cl_beta'], row['Cn_beta'] = beta_vec[4], beta_vec[6], beta_vec[8]
        cp = build.control_at(delta_by_var['De_p15'][ma])
        cm = build.control_at(delta_by_var['De_m15'][ma])
        out = dict(
            id=point['id'], case=point['name'], Ma=ma, height_km=row['H (km)'],
            load_factor=next(n for m, _, n in FLIGHTS if m == ma),
            m_wing_SF_deg=point['parameters'][0], m_wing_HL_mm=point['parameters'][1], tail_deg=point['parameters'][2],
            Sref_m2=row['Sref (m2)'], Cref_m=row['Cref (m)'], Bref_m=row['Bref (m)'],
            Xref_BASIC_m=row['Xref_A (m)'], Yref_BASIC_m=row['Yref_A (m)'], Zref_BASIC_m=row['Zref_A (m)'],
            alpha_ref_deg=row['alpha_trim (deg)'], alpha0_rad=row['alpha0 (rad)'],
            CL0=c0[0], CD0=c0[1], CS0=c0[2],
            CX0=row['CX0'], CX_alpha=row['CX_alpha'], CX_delta_e=row['CX_delta_e'],
            CZ0=row['CZ0'], CZ_alpha=row['CZ_alpha'], CZ_delta_e=row['CZ_delta_e'],
            Cm0=row['Cm0'], Cm_alpha=row['Cm_alpha'], Cm_delta_e=row['Cm_delta_e'],
            CY_beta=row['CY_beta'], CY_delta_a=row['CY_delta_a'],
            Cl_beta=row['Cl_beta'], Cl_delta_a=row['Cl_delta_a'],
            Cn_beta=row['Cn_beta'], Cn_delta_a=row['Cn_delta_a'],
            CX_delta_e_p15=(cp[3] - c0[3]) / de_p,
            CZ_delta_e_p15=(cp[5] - c0[5]) / de_p,
            Cm_delta_e_p15=(cp[7] - c0[7]) / de_p,
            CX_delta_e_m15=(cm[3] - c0[3]) / de_m,
            CZ_delta_e_m15=(cm[5] - c0[5]) / de_m,
            Cm_delta_e_m15=(cm[7] - c0[7]) / de_m,
            beta_method='Fast_Panel_0_to_5deg' if ma == 0.6 else 'native_0_to_2deg',
        )
        if not all(math.isfinite(out[k]) for k in build.PARAMETERS):
            raise ValueError('模型系数存在非有限值：' + point['name'])
        out_rows.append(out)
    return out_rows


def _mass_inertia_row(point, geom_case):
    bare = geom_case['mass_properties']['bare_structure']
    comb = geom_case['mass_properties']['combined']
    bi = bare['inertia_cg_frd_kg_m2']
    ci = comb['inertia_cg_frd_kg_m2']
    return dict(
        id=point['id'], case=point['name'],
        m_wing_SF_deg=point['parameters'][0], m_wing_HL_mm=point['parameters'][1], tail_deg=point['parameters'][2],
        bare_mass_kg=bare['mass_kg'],
        bare_cg_basic_x_m=bare['cg_basic_m'][0], bare_cg_basic_y_m=bare['cg_basic_m'][1], bare_cg_basic_z_m=bare['cg_basic_m'][2],
        bare_Ixx_frd_kg_m2=bi[0][0], bare_Iyy_frd_kg_m2=bi[1][1], bare_Izz_frd_kg_m2=bi[2][2],
        bare_Ixy_frd_kg_m2=bi[0][1], bare_Ixz_frd_kg_m2=bi[0][2], bare_Iyz_frd_kg_m2=bi[1][2],
        combined_mass_kg=comb['mass_kg'],
        combined_cg_basic_x_m=comb['cg_basic_m'][0], combined_cg_basic_y_m=comb['cg_basic_m'][1], combined_cg_basic_z_m=comb['cg_basic_m'][2],
        combined_Ixx_frd_kg_m2=ci[0][0], combined_Iyy_frd_kg_m2=ci[1][1], combined_Izz_frd_kg_m2=ci[2][2],
        combined_Ixy_frd_kg_m2=ci[0][1], combined_Ixz_frd_kg_m2=ci[0][2], combined_Iyz_frd_kg_m2=ci[1][2],
    )


def stage_extract_cbaero(plan):
    """汇总全部已完成 CBAERO 的构型（M00_ref + M01..M60）为统一 CSV 与摘要，不启动求解器。"""
    doe_dir = str(PROJECT / 'DOE_Calcu_process')
    if doe_dir not in sys.path:
        sys.path.insert(0, doe_dir)
    import build_max37b_aero_coefficients as build

    rows = []
    mass_rows = []
    completed = []
    pending = []
    m00_max_diff = None
    for p in plan['points']:
        name = p['name']
        if p['reuse_only']:
            precheck = MORPH_ROOT / 'M00_ref/structure/results_analysis/precheck_structure.json'
            if not precheck.is_file():
                pending.append(name)
                continue
            geom_case = read_json(precheck)
            mass_rows.append(_mass_inertia_row(p, geom_case))
            m00_rows = _extract_config_cbaero_rows(p, geom_case)
            # 核对 M00_ref 75 项系数与历史基准表严格一致（<1e-12）
            ref_csv = KNEE / 'results_analysis/NSGA2_Knee_native_aero_coefficients.csv'
            with ref_csv.open(encoding='utf-8-sig', newline='') as f:
                ref_by_ma = {float(r['Ma']): r for r in csv.DictReader(f)}
            diffs = [abs(r[c] - float(ref_by_ma[r['Ma']][c])) for r in m00_rows for c in build.PARAMETERS]
            m00_max_diff = max(diffs)
            if m00_max_diff >= 1e-12:
                raise ValueError(f'M00_ref 提取系数与历史基准表偏差超限：{m00_max_diff}')
            rows.extend(m00_rows)
            completed.append(name)
            continue
        geom_path = MORPH_ROOT / name / 'geometry_summary.json'
        status_path = MORPH_ROOT / name / 'cbaero_status.json'
        if not (geom_path.is_file() and status_path.is_file()):
            pending.append(name)
            continue
        geom_case = read_json(geom_path)
        st = read_json(status_path)
        mass_rows.append(_mass_inertia_row(p, geom_case))
        if not (st.get('zero') == 'PASS' and st.get('deflections') == 'PASS' and st.get('fastpanel') == 'PASS'):
            pending.append(name)
            continue
        rows.extend(_extract_config_cbaero_rows(p, geom_case))
        completed.append(name)
    out_dir = MORPH_ROOT / 'results_analysis'
    if rows:
        write_csv(out_dir / 'morph_doe_61_cbaero_coefficients.csv', rows)
    if mass_rows:
        write_csv(out_dir / 'morph_doe_61_mass_inertia.csv', mass_rows)
    summary = dict(
        stage='extract-cbaero',
        status='ALL_61_COMPLETED' if not pending else 'PARTIAL_COMPLETED',
        completed_configs=len(completed),
        pending_configs=len(pending),
        pending_names=pending,
        extracted_rows=len(rows),
        mass_rows=len(mass_rows),
        m00_baseline_source=str(KNEE),
        m00_baseline_max_diff=m00_max_diff,
    )
    write_json(out_dir / 'cbaero_61_summary.json', summary)
    return summary


# ---------- Fluent 16 构型 × 5 Ma × 6 状态（452 新增 + 28 只读复用） ----------

def load_fluent_atmosphere():
    cases = read_json(BASE_FLUENT / 'cases_manifest.json')['cases']
    atm = {c['mach']: c for c in cases if c['state'] == 'REF'}
    if sorted(atm) != [0.6, 1.4, 4.0, 8.0, 12.0]:
        raise ValueError('历史大气参考缺少 5 个 Ma')
    return atm


def make_fluent_case(point, alpha_points, atmosphere, mach, state, sample_use, worker, index):
    ap = next(p for p in alpha_points if math.isclose(p['mach'], mach, abs_tol=1e-9))
    old = atmosphere[mach]
    for key in ('height_km', 'load_factor', 'mass_kg'):
        equal_number(ap[key], old[key], f'{point["name"]}/{key}')
    equal_number(ap['mass_kg'], MASS, '裸结构质量')
    equal_number(ap['rho'], old['density_kg_m3'], 'rho')
    equal_number(ap['sound_speed'], old['sound_speed_m_s'], 'sound_speed')
    equal_number(ap['q_kpa'] * 1000., old['q_pa'], 'q_pa')
    variant, daoa, beta, de, da = STATES[state]
    alpha_deg = ap['alpha_deg'] + daoa
    a, b = math.radians(alpha_deg), math.radians(beta)
    name = point['name']
    return dict(
        index=index, geometry_id=point['id'], morph_case=name, worker=worker, state=state,
        case_id=f"MA37B_Fluent_{point['id']}_Ma{fluent.mach_tag(mach)}_{state}",
        sample_use=sample_use, stage=worker, variant=variant,
        mesh=f'{name}/{variant}/{name}_{variant}_external.cas',
        lhead_mm=BODY[0], hbody_mm=BODY[1], wbody_mm=BODY[2],
        m_wing_SF_deg=point['parameters'][0], m_wing_HL_mm=point['parameters'][1], tail_deg=point['parameters'][2],
        height_km=ap['height_km'], mach=mach, alpha_ref_deg=ap['alpha_deg'],
        alpha_deg=alpha_deg, delta_alpha_deg=daoa, beta_deg=beta,
        delta_e_deg=de, delta_a_deg=da, left_aileron_deg=da, right_aileron_deg=-da,
        mass_kg=ap['mass_kg'], load_factor=ap['load_factor'],
        sref_m2=ap['sref'], cref_m=ap['cref'], bref_m=ap['bref'],
        moment_origin_basic_m=ap['cg_m'],
        flow_direction_basic=[math.cos(a) * math.cos(b), -math.sin(b), math.sin(a) * math.cos(b)],
        **{key: old[key] for key in ATMOSPHERE},
    )


def verify_reused_m00_baseline(m00_point, m00_alpha, atmosphere):
    """核验 M00_ref 既有 28 个 MONITOR_CONVERGED 原生 Fluent 记录（排除未收敛的 Ma0.6 ALPHA_p5 与缺失的 Ma0.6 DE_m15）。"""
    packages = {}
    for root in (BASE_FLUENT, MORPH_FLUENT):
        csv_path = root / 'results_analysis' / f'{root.name}_Ma0p6_1p4_4_8_12_coefficients.csv'
        packages[root] = (read_json(root / 'cases_manifest.json')['cases'], read_csv(csv_path), csv_path)
    reused = []
    for ma, _, _ in FLIGHTS:
        for state in STANDARD:
            if ma == 0.6 and state in ('ALPHA_p5', 'DE_m15'):
                continue  # 这 2 例作为新增算例重算/补算，确保 M00 全 30/30 收敛
            root = MORPH_FLUENT if state == 'DE_m15' or (ma == 1.4 and state == 'ALPHA_p5') else BASE_FLUENT
            manifest, rows, csv_path = packages[root]
            sid = 0 if root == MORPH_FLUENT else 61
            source_case = next(c for c in manifest if c['geometry_id'] == sid and c['mach'] == ma and c['state'] == state)
            row = next(r for r in rows if r['case_id'] == source_case['case_id'])
            if row['status'] != 'MONITOR_CONVERGED':
                raise ValueError(f'复用基准未收敛：{source_case["case_id"]} ({row["status"]})')
            expected = make_fluent_case(m00_point, m00_alpha, atmosphere, ma, state, '拟合(复用)', 'reused_m00', len(reused) + 1)
            for key in NUMERIC_INPUTS:
                if key != 'sound_speed_m_s':
                    equal_number(row[key], expected[key], f'm00/{key}')
                equal_number(source_case[key], expected[key], f'm00_manifest/{key}')
            scales = fluent.coeff_scales(expected)
            for load, comp, scale in zip(fluent.LOADS, fluent.COMPONENTS, scales):
                equal_number(float(row[load]) / scale, float(row[comp]), f'm00/{comp}')
            reused.append(dict(
                expected,
                source_package=str(root), source_csv=str(csv_path),
                source_case_id=source_case['case_id'], status=row['status'],
                iteration=int(row['iteration']), solver_profile=row['solver_profile'],
                max_coefficient_range=float(row['max_coefficient_range']),
                replacement_note='关闭FMG重算替代旧Knee轻微警告' if (ma == 1.4 and state == 'ALPHA_p5') else '',
                **{k: float(row[k]) for k in (*fluent.LOADS, *fluent.COMPONENTS)},
            ))
    if len(reused) != 28:
        raise ValueError(f'M00 只读复用数量应为 28，实际 {len(reused)}')
    return reused


def portable_runner(source, names_map):
    mapping = {state: values[0] for state, values in STATES.items()}
    start = source.index('STATES = {\n')
    end = source.index('\nREQUIRED_STATES =', start)
    replacements = {
        'PROJECT = "MA37B_Base_New_Fluent_5Mach_5states"': f'PROJECT = "{FLUENT_ROOT.name}"',
        source[start:end]: 'STATES = ' + repr(mapping),
        'Path(f"MA37B_DOE_Base_New_{case[\'geometry_id\']}")': f'Path({names_map!r}[case["geometry_id"]])',
        '"index", "case_id", "geometry_id", "state", "sample_use", "stage",':
        '"index", "case_id", "geometry_id", "morph_case", "worker", "state", "sample_use", "stage",',
        '                make_journal(case, settings, template, args.gui, args.plot_coefficients, args.plot_every)\n':
        '                journal = make_journal(case, settings, template, args.gui, args.plot_coefficients, args.plot_every)\n'
        '                prepared = ROOT / "prepared_journals" / case_directory(case).relative_to(ROOT) / "run.jou"\n'
        '                if not prepared.resolve().is_relative_to(ROOT):\n'
        '                    raise ValueError("准备journal目录越界")\n'
        '                prepared.parent.mkdir(parents=True, exist_ok=True)\n'
        '                prepared.write_text(journal, encoding="utf-8")\n',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Fluent 来源接口变化：' + old[:80])
        source = source.replace(old, new)
    return source


def build_fluent_plan(plan, alpha_by_id, atmosphere):
    by_id = {p['id']: p for p in plan['points']}
    fit_set = set(plan['fluent_subset']['fit_ids'])
    worker_configs = plan['fluent_subset']['worker_configs']
    cases = []
    geometries = []
    # M00_ref 2 份已有复用外场网格（Zero 用于 Ma0.6 ALPHA_p5，De_m15 用于 Ma0.6 DE_m15）
    for variant in ('Zero', 'De_m15'):
        stem = f'M00_ref_{variant}'
        geometries.append(dict(
            geometry_id=0, morph_case='M00_ref', variant=variant, worker='worker_6002_a',
            surface_action=REUSE_EXTERNAL,
            surface_mesh=f'M00_ref/{variant}/{stem}.cas',
            mesh=f'M00_ref/{variant}/{stem}_external.cas',
            pointwise_log=f'results_analysis/{stem}_external.pointwise.log',
            source_cas=str(KNEE / variant / ('MA37B_Base_Knee' + ('' if variant == 'Zero' else '_' + variant) + '.cas')),
            source_external_mesh=str(MORPH_FLUENT / f'M00_ref/{variant}/{stem}_external.cas'),
            source_pointwise_log=str(MORPH_FLUENT / f'results_analysis/{stem}_external.pointwise.log'),
        ))
    # 15 个新增 LHS 构型，按 worker 顺序生成 60 份新网格 + 450 新增算例
    for worker in ('worker_3389_a', 'worker_3389_b', 'worker_6002_a'):
        for sid in worker_configs[worker]:
            p = by_id[sid]
            name = p['name']
            use = '拟合' if sid in fit_set else '独立验证'
            for variant in ALL_VARIANTS:
                stem = f'{name}_{variant}'
                src = (MORPH_ROOT / name / f'{name}.cas' if variant == 'Zero'
                       else MORPH_ROOT / name / variant / f'{stem}.cas')
                geometries.append(dict(
                    geometry_id=sid, morph_case=name, variant=variant, worker=worker,
                    surface_action=REUSE_SURFACE,
                    surface_mesh=f'{name}/{variant}/{stem}.cas',
                    mesh=f'{name}/{variant}/{stem}_external.cas',
                    pointwise_log=f'results_analysis/{stem}_external.pointwise.log',
                    source_cas=str(src),
                ))
            for ma, _, _ in FLIGHTS:
                for state in STANDARD:
                    cases.append(make_fluent_case(p, alpha_by_id[sid], atmosphere, ma, state, use, worker, len(cases) + 1))
    # M00_ref 2 个新增补算工况（均归属 worker_6002_a）
    for state in ('ALPHA_p5', 'DE_m15'):
        cases.append(make_fluent_case(by_id[0], alpha_by_id[0], atmosphere, 0.6, state,
                                      '拟合(基准补齐)', 'worker_6002_a', len(cases) + 1))
    if len(cases) != 452 or len(geometries) != 62:
        raise ValueError(f'Fluent 规划规模异常：cases={len(cases)}, geometries={len(geometries)}')
    return cases, geometries


def stage_fluent_prepare(plan, tclsh, run):
    atmosphere = load_fluent_atmosphere()
    by_id = {p['id']: p for p in plan['points']}
    alpha_by_id = {0: read_json(KNEE / 'results_analysis/alpha_reference.json')}
    for sid in plan['fluent_subset']['fluent15_ids']:
        name = by_id[sid]['name']
        ap = MORPH_ROOT / name / 'alpha_reference.json'
        gp = MORPH_ROOT / name / 'geometry_summary.json'
        if not (ap.is_file() and gp.is_file()):
            raise FileNotFoundError(f'构型 {name} 缺少 geometry_summary.json 或 alpha_reference.json')
        if read_json(gp).get('status') != 'PASS' or not read_json(gp).get('deflections_ready'):
            raise ValueError(f'构型 {name} 四套表面尚未全部通过校验')
        alpha_by_id[sid] = read_json(ap)

    reused = verify_reused_m00_baseline(by_id[0], alpha_by_id[0], atmosphere)
    cases, geometries = build_fluent_plan(plan, alpha_by_id, atmosphere)
    names_map = {p['id']: p['name'] for p in plan['points']}

    FLUENT_ROOT.mkdir(parents=True, exist_ok=True)
    (FLUENT_ROOT / 'results_analysis').mkdir(exist_ok=True)
    for item in geometries:
        copy_identical(item['source_cas'], package_path(FLUENT_ROOT, item['surface_mesh']))
        if item['surface_action'] == REUSE_EXTERNAL:
            item['reused_mesh_checks'] = mesher.validate_mesh(
                Path(item['source_cas']), Path(item['source_external_mesh']), Path(item['source_pointwise_log'])
            )
            copy_identical(item['source_external_mesh'], package_path(FLUENT_ROOT, item['mesh']))
            copy_identical(item['source_pointwise_log'], package_path(FLUENT_ROOT, item['pointwise_log']))

    # 写服务器脚本与清单
    src_dir = PROJECT / 'DOE_Calcu_process'
    runner_text = portable_runner((src_dir / 'ma37b_fluent_multimach.py').read_text(encoding='utf-8'), names_map)
    (FLUENT_ROOT / 'run_fluent_batch.py').write_text(runner_text, encoding='utf-8', newline='\n')
    (FLUENT_ROOT / 'fluent_case.jou.in').write_text(
        (src_dir / 'ma37b_fluent_multimach.jou.in').read_text(encoding='utf-8'), encoding='utf-8', newline='\n'
    )
    (FLUENT_ROOT / 'run_fluent_batch.sh').write_text(
        (src_dir / 'ma37b_fluent_multimach.sh').read_text(encoding='utf-8'), encoding='utf-8', newline='\n'
    )
    (FLUENT_ROOT / 'run_worker_shard.py').write_text(WORKER_SHARD_SCRIPT, encoding='utf-8', newline='\n')
    if GUIDE.is_file():
        shutil.copyfile(GUIDE, FLUENT_ROOT / '运行说明.md')

    worker_cases = {w: [c['case_id'] for c in cases if c['worker'] == w]
                    for w in ('worker_3389_a', 'worker_3389_b', 'worker_6002_a')}
    for w, cids in worker_cases.items():
        (FLUENT_ROOT / f'{w}_cases.txt').write_text('\n'.join(cids) + '\n', encoding='utf-8', newline='\n')
    node_meshes = {
        '3389': sorted({g['mesh'] for g in geometries if g['worker'] in ('worker_3389_a', 'worker_3389_b')}),
        '6002': sorted({g['mesh'] for g in geometries if g['worker'] == 'worker_6002_a'}),
    }
    worker_plan = dict(worker_cases={k: len(v) for k, v in worker_cases.items()}, node_meshes=node_meshes,
                       nodes=NODE_SPECS, remote_base=REMOTE_BASE)
    write_json(FLUENT_ROOT / 'worker_plan.json', worker_plan)

    manifest = dict(
        mesh_unit='mm', coefficient_frame='FRD', thrust_N=0.,
        body_parameters_mm=BODY, structural_mass_kg=MASS, nonstructural_mass_kg=4000.,
        x_ns_basic_m=[7.35, 0., 0.],
        gas_model='inherited_ideal_gas_constant_cp_Sutherland_SA',
        geometries=geometries, cases=cases, reused_baseline_cases=reused,
    )
    write_json(FLUENT_ROOT / 'cases_manifest.json', manifest)
    write_csv(FLUENT_ROOT / '计算工况.csv', cases)
    write_csv(FLUENT_ROOT / 'reused_baseline_cases.csv', reused)

    # 离线渲染 452 份 journal
    spec = importlib.util.spec_from_file_location('morph_doe_fluent_pkg', FLUENT_ROOT / 'run_fluent_batch.py')
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    settings = dict(iterations=3000, min_iterations=1000, window=200, check_every=50, tui_version='24.1')
    tpl = (FLUENT_ROOT / 'fluent_case.jou.in').read_text(encoding='utf-8')
    for c in cases:
        target = package_path(FLUENT_ROOT, 'prepared_journals') / batch.case_directory(c).relative_to(FLUENT_ROOT) / 'run.jou'
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(batch.make_journal(c, settings, tpl, 'off'), encoding='utf-8')

    summary = dict(
        status='INPUTS_PREPARED', new_cases=len(cases), reused_baseline_cases=len(reused),
        total_validation_points=len(cases) + len(reused),
        pointwise_new_external_meshes=60, pointwise_reused_external_meshes=2,
        prepared_journals=len(cases),
        worker_counts={k: len(v) for k, v in worker_cases.items()},
        external_calls=dict(Pointwise=0, Fluent=0, SSH=0),
        fluent_solver='NOT_RUN',
    )
    if run:
        checks = []
        with tempfile.TemporaryDirectory(prefix='.pointwise-', dir=FLUENT_ROOT) as td:
            scratch = Path(td)
            glyph = scratch / 'external_mesh.glf'
            glyph.write_text(mesher.GLYPH, encoding='ascii')
            for idx, item in enumerate(geometries, 1):
                src = package_path(FLUENT_ROOT, item['surface_mesh'])
                tgt = package_path(FLUENT_ROOT, item['mesh'])
                log = package_path(FLUENT_ROOT, item['pointwise_log'])
                if tgt.exists() and log.exists():
                    stats = mesher.validate_mesh(src, tgt, log)
                    st = 'READ_ONLY_REUSED' if item['surface_action'] == REUSE_EXTERNAL else 'REVALIDATED_LOCAL_MESH'
                    print(f'[网格 {idx}/{len(geometries)}] 复用校验通过 {item["mesh"]}', flush=True)
                else:
                    if item['surface_action'] == REUSE_EXTERNAL:
                        raise FileNotFoundError('复用外场网格缺失：' + str(tgt))
                    staging = scratch / tgt.name
                    summary['external_calls']['Pointwise'] += 1
                    print(f'[网格 {idx}/{len(geometries)}] Pointwise 生成 {item["mesh"]}', flush=True)
                    with log.open('wb') as stream:
                        subprocess.run(
                            [str(tclsh), str(glyph), str(src), str(staging)],
                            cwd=scratch, env=mesher.pointwise_env(), stdout=stream,
                            stderr=subprocess.STDOUT, check=True, timeout=360,
                        )
                    stats = mesher.validate_mesh(src, staging, log)
                    staging.rename(tgt)
                    st = 'CREATED_AND_CHECKED'
                checks.append(dict(mesh=item['mesh'], status=st, **stats))
        summary['external_mesh_checks'] = checks
        subprocess.run(
            [sys.executable, '-B', '-X', 'utf8', str(FLUENT_ROOT / 'run_fluent_batch.py'),
             '--all-mach', '--check', '-n', '64', '--iterations', '3000', '--tol', '1e-4',
             '--gui', 'off', '--tui-version', '24.1'],
            cwd=FLUENT_ROOT, check=True,
        )
        summary['status'] = 'LOCAL_CHECK_PASSED'
        summary['server_input_check'] = 'PASSED'

    write_json(FLUENT_ROOT / 'results_analysis/analysis_summary.json', summary)
    (FLUENT_ROOT / 'results_analysis/文件说明.txt').write_text(
        'analysis_summary.json：16构型5Ma×6状态Fluent包准备与62份网格校验摘要。\n'
        '*.pointwise.log：60份新建与2份复用外流场Pointwise原生日志。\n'
        'worker_*_status.json：服务器3路64线程分片实时运行状态。\n',
        encoding='utf-8',
    )
    (FLUENT_ROOT / '任务说明.txt').write_text(
        f'最终父级任务：{FLUENT_ROOT.name}；16构型（12拟合+4验证）×5Ma×6状态=480点（452新增+28只读复用M00）。\n'
        f'当前状态：{summary["status"]}；外场网格62份（60新建+2复用）。\n'
        '远端切分：3389 开 worker_3389_a(150例,64核) + worker_3389_b(150例,64核)；6002 开 worker_6002_a(152例,64核)。\n'
        '收敛口径：3000步上限、1000步起200步窗口、六系数峰峰值<=1e-4、每50步检查、首轮后未收敛关闭FMG重试一次。\n',
        encoding='utf-8',
    )
    return summary


# ---------- 双节点 SSH 上传、校验与 3 路 64 线程 nohup 启动 ----------

def _ssh_exec(client, command, timeout=120):
    chan = client.get_transport().open_session()
    chan.settimeout(timeout)
    chan.exec_command(command)
    out, err = [], []
    started = time.monotonic()
    while time.monotonic() - started < timeout:
        if chan.recv_ready():
            out.append(chan.recv(131072))
        if chan.recv_stderr_ready():
            err.append(chan.recv_stderr(131072))
        if chan.exit_status_ready() and not chan.recv_ready() and not chan.recv_stderr_ready():
            return dict(exit_code=chan.recv_exit_status(),
                        stdout=b''.join(out).decode('utf-8', 'replace'),
                        stderr=b''.join(err).decode('utf-8', 'replace'))
        time.sleep(0.05)
    chan.close()
    raise TimeoutError('远端命令超时：' + command[:100])


def _get_password(password_env):
    pw = os.environ.pop(password_env, None) if password_env else None
    return pw if pw else getpass.getpass('SSH password: ')


def _upload_file_if_needed(sftp, local_path, remote_path):
    parts = posixpath.dirname(remote_path).split('/')
    cur = ''
    for part in parts:
        if not part:
            continue
        cur += '/' + part
        try:
            sftp.stat(cur)
        except FileNotFoundError:
            sftp.mkdir(cur)
    local_size = local_path.stat().st_size
    try:
        if sftp.stat(remote_path).st_size == local_size and remote_path.endswith('_external.cas'):
            return 'SKIPPED_SAME_SIZE'
    except FileNotFoundError:
        pass
    sftp.put(str(local_path), remote_path, confirm=True)
    if sftp.stat(remote_path).st_size != local_size:
        raise ValueError('上传大小不一致：' + remote_path)
    return 'UPLOADED'


def stage_fluent_deploy(nodes, run, password_env):
    worker_plan = read_json(FLUENT_ROOT / 'worker_plan.json')
    summary = read_json(FLUENT_ROOT / 'results_analysis/analysis_summary.json')
    if summary.get('status') != 'LOCAL_CHECK_PASSED':
        raise ValueError('本地 62 份外流场网格与 452 例 --check 尚未通过，禁止上传部署')
    import paramiko
    pw = _get_password(password_env)
    common_files = [
        'cases_manifest.json', 'fluent_case.jou.in', 'run_fluent_batch.py',
        'run_fluent_batch.sh', 'run_worker_shard.py', 'worker_plan.json',
        '计算工况.csv', 'reused_baseline_cases.csv', '任务说明.txt',
        'worker_3389_a_cases.txt', 'worker_3389_b_cases.txt', 'worker_6002_a_cases.txt',
    ]
    if (FLUENT_ROOT / '运行说明.md').is_file():
        common_files.append('运行说明.md')
    report = dict(deployed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), nodes={})
    try:
        for node_key in nodes:
            spec = NODE_SPECS[node_key]
            assigned_meshes = worker_plan['node_meshes'][node_key]
            print(f'[SSH {node_key}] 连接 {REMOTE_HOST}:{spec["port"]}...', flush=True)
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(REMOTE_HOST, port=spec['port'], username=REMOTE_USER, password=pw,
                           timeout=20, allow_agent=False, look_for_keys=False)
            try:
                env_res = _ssh_exec(
                    client,
                    f'hostname; nproc; df -h /home/panx/Documents; {spec["python_bin"]} --version; test -x {spec["fluent_bin"]} && echo FLUENT_READY',
                )
                if env_res['exit_code'] != 0 or 'FLUENT_READY' not in env_res['stdout']:
                    raise RuntimeError(f'节点 {node_key} 环境校验失败：{env_res}')
                if not run:
                    report['nodes'][node_key] = dict(status='PROBED_NOT_UPLOADED', env=env_res['stdout'].strip(),
                                                     planned_meshes=len(assigned_meshes))
                    continue

                sftp = client.open_sftp()
                try:
                    uploaded_files = list(common_files) + list(assigned_meshes)
                    for i, rel in enumerate(uploaded_files, 1):
                        lp = FLUENT_ROOT / rel
                        rp = REMOTE_BASE + '/' + rel
                        act = _upload_file_if_needed(sftp, lp, rp)
                        if i <= 13 or act == 'UPLOADED' or i == len(uploaded_files):
                            print(f'[上传 {node_key} {i}/{len(uploaded_files)}] {act}: {rel}', flush=True)
                    sftp.chmod(REMOTE_BASE + '/run_fluent_batch.sh', 0o755)
                finally:
                    sftp.close()

                # 校验远端全部已上传外场网格 SHA256
                local_digests = {
                    rel: hashlib.sha256((FLUENT_ROOT / rel).read_bytes()).hexdigest()
                    for rel in assigned_meshes
                }
                vcode = (
                    "import hashlib,json,pathlib; p=pathlib.Path('.'); "
                    "print(json.dumps({str(x):hashlib.sha256(x.read_bytes()).hexdigest() "
                    "for x in p.rglob('*_external.cas')}))"
                )
                vres = _ssh_exec(client, f'cd {shlex.quote(REMOTE_BASE)} && {spec["python_bin"]} -c {shlex.quote(vcode)}', timeout=180)
                if vres['exit_code'] != 0:
                    raise RuntimeError(f'节点 {node_key} 远端哈希校验失败：{vres["stderr"]}')
                remote_digests = json.loads(vres['stdout'])
                for rel, dig in local_digests.items():
                    if remote_digests.get(rel) != dig:
                        raise ValueError(f'节点 {node_key} 网格 SHA256 不一致：{rel}')
                print(f'[校验 {node_key}] 全部 {len(assigned_meshes)} 份外流场网格 SHA256 一致', flush=True)

                # 对该节点的每个 worker 执行远端 --check，然后 nohup 启动
                launched = {}
                for worker in spec['workers']:
                    chk = _ssh_exec(
                        client,
                        f'cd {shlex.quote(REMOTE_BASE)} && {spec["python_bin"]} -B -X utf8 run_worker_shard.py '
                        f'--worker {worker} --cases-file {worker}_cases.txt -n {spec["nproc_per_worker"]} '
                        f'--iterations 3000 --tol 1e-4 --tui-version {spec["tui_version"]} --check',
                        timeout=120,
                    )
                    if chk['exit_code'] != 0:
                        raise RuntimeError(f'远端 --check 失败 ({node_key}/{worker}): {chk["stderr"] or chk["stdout"]}')
                    env_exports = ' '.join(f'{k}={shlex.quote(v)}' for k, v in spec['env'].items())
                    tmpdir = f'{REMOTE_BASE}/tmp_{worker}'
                    log_file = f'nohup_{worker}.log'
                    cmd = (
                        f'cd {shlex.quote(REMOTE_BASE)} && mkdir -p {shlex.quote(tmpdir)} results_analysis && '
                        f'nohup env {env_exports} PYTHON_BIN={shlex.quote(spec["python_bin"])} '
                        f'FLUENT_BIN={shlex.quote(spec["fluent_bin"])} TMPDIR={shlex.quote(tmpdir)} '
                        f'{shlex.quote(spec["python_bin"])} -u -B -X utf8 run_worker_shard.py '
                        f'--worker {worker} --cases-file {worker}_cases.txt -n {spec["nproc_per_worker"]} '
                        f'--iterations 3000 --tol 1e-4 --tui-version {spec["tui_version"]} '
                        f'< /dev/null > {shlex.quote(log_file)} 2>&1 & echo $!'
                    )
                    lres = _ssh_exec(client, cmd, timeout=30)
                    if lres['exit_code'] != 0 or not lres['stdout'].strip().isdigit():
                        raise RuntimeError(f'nohup 启动失败 ({node_key}/{worker}): {lres}')
                    pid = int(lres['stdout'].strip())
                    print(f'[已启动 {node_key}/{worker}] PID={pid} ({spec["nproc_per_worker"]} 核)', flush=True)
                    launched[worker] = dict(pid=pid, log=log_file)

                time.sleep(25)
                for worker, info in launched.items():
                    pid = info['pid']
                    inspect = _ssh_exec(
                        client,
                        f'ps -ww -p {pid} -o pid,ppid,etime,args 2>&1; '
                        f'ps -ww --ppid {pid} -o pid,ppid,args 2>&1; '
                        f'tail -n 30 {shlex.quote(REMOTE_BASE + "/" + info["log"])} 2>&1; '
                        f'pgrep -af fluent_mpi | head -n 6 2>&1 || true',
                    )
                    alive = _ssh_exec(client, f'kill -0 {pid}')
                    confirmed = (alive['exit_code'] == 0 and
                                 bool(re.search(r'fluent_mpi|Welcome to ANSYS|开始|运行|\[1/', inspect['stdout'], re.I)))
                    info.update(
                        alive=(alive['exit_code'] == 0),
                        status='RUNNING_CONFIRMED' if confirmed else 'ALIVE_CHECK_LOG' if alive['exit_code'] == 0 else 'EXITED_EARLY',
                        tail=inspect['stdout'][-2000:],
                    )
                report['nodes'][node_key] = dict(status='LAUNCHED', meshes_verified=len(assigned_meshes), workers=launched)
            finally:
                client.close()
    finally:
        del pw
    write_json(FLUENT_ROOT / 'results_analysis/server_deployment.json', report)
    return report


def stage_fluent_status(password_env):
    import paramiko
    pw = _get_password(password_env)
    report = dict(checked_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), nodes={})
    try:
        for node_key, spec in NODE_SPECS.items():
            client = paramiko.SSHClient()
            client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            client.connect(REMOTE_HOST, port=spec['port'], username=REMOTE_USER, password=pw,
                           timeout=20, allow_agent=False, look_for_keys=False)
            try:
                cmd = (
                    f'cd {shlex.quote(REMOTE_BASE)} 2>/dev/null || {{ echo NOT_DEPLOYED; exit 0; }}; '
                    f'echo "=== PROCESSES ==="; ps -eo pid,etime,cmd | grep -E "run_worker_shard|run_fluent_batch|fluent_mpi" | grep -v grep | head -n 20; '
                    f'echo "=== COUNTS ==="; {spec["python_bin"]} -c '
                    + shlex.quote(
                        "import json,pathlib; from collections import Counter; "
                        "p=pathlib.Path('.'); res=[json.loads(f.read_text()) for f in p.rglob('case_result.json')]; "
                        "print(dict(total_done=len(res), status=dict(Counter(r.get('status') for r in res))))"
                    )
                    + '; for w in ' + ' '.join(spec['workers']) + '; do echo "=== $w ==="; tail -n 10 nohup_${w}.log 2>/dev/null || true; done'
                )
                res = _ssh_exec(client, cmd, timeout=30)
                report['nodes'][node_key] = res['stdout']
            finally:
                client.close()
    finally:
        del pw
    return report


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True,
                        choices=('plan', 'geometry', 'cbaero', 'extract-cbaero',
                                 'fluent-prepare', 'fluent-deploy', 'fluent-status'),
                        help='执行阶段')
    parser.add_argument('--subset', default='fluent15', choices=('fluent15', 'rest45', 'all60'),
                        help='geometry/cbaero 阶段构型子集（默认 fluent15）')
    parser.add_argument('--variants', default='all', choices=('all', 'zero'),
                        help='geometry 阶段生成的表面变体（默认 all = Zero+三舵偏）')
    parser.add_argument('--structure-workers', type=int, default=1,
                        help='geometry 阶段并行执行锁定结构质量与包络核验的进程数（默认 1，可设 4 加速）')
    parser.add_argument('--mode', default='all', choices=('zero', 'deflections', 'fastpanel', 'all'),
                        help='cbaero 阶段计算子项（默认 all；Phase 1 可用 zero 优先求 alpha_ref）')
    parser.add_argument('--shard', default=None, help='cbaero 阶段不相交分片 k/N（如 1/4），供 4 终端并行')
    parser.add_argument('--ids', type=int, nargs='+', default=None, help='显式指定构型序号列表（覆盖 --subset）')
    parser.add_argument('--nodes', default='3389,6002', help='fluent-deploy 节点端口列表，逗号分隔')
    parser.add_argument('--tclsh', type=Path, default=mesher.TCLSH, help='Pointwise tclsh.exe 路径')
    parser.add_argument('--password-env', default='MA37B_SSH_PW', help='SSH 密码环境变量名（仅内存读取后即清除）')
    parser.add_argument('--run', action='store_true', help='允许调用外部软件或远端上传启动')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.stage == 'plan':
        out = stage_plan()
        print(json.dumps(dict(status='PLAN_READY', total_configs=len(out['points']),
                              fluent_subset=out['fluent_subset']), ensure_ascii=False), flush=True)
        return 0
    plan = load_plan()
    if args.stage == 'geometry':
        out = stage_geometry(plan, args.subset, args.ids, args.variants, args.run, args.structure_workers)
    elif args.stage == 'cbaero':
        out = stage_cbaero(plan, args.subset, args.mode, args.shard, args.ids, args.run)
    elif args.stage == 'extract-cbaero':
        out = stage_extract_cbaero(plan)
    elif args.stage == 'fluent-prepare':
        out = stage_fluent_prepare(plan, args.tclsh.resolve(), args.run)
    elif args.stage == 'fluent-deploy':
        nodes = [n.strip() for n in args.nodes.split(',') if n.strip()]
        out = stage_fluent_deploy(nodes, args.run, args.password_env)
    elif args.stage == 'fluent-status':
        out = stage_fluent_status(args.password_env)
    else:
        raise ValueError(args.stage)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
