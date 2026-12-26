"""第三章修复隔离流水线：6例限步重算 + 4边界盒角点(61..64) DOE/Fluent + 600例合并。

默认仅检查并打印计划；加 --run 才执行本地计算或远端 SSH 操作。
严禁使用 6001 节点；所有读写均隔离在 MA37B_RT_Morph_Ch3_Repair_* 目录内。
"""
import argparse
import ast
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import csv
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJECT))

import run_ma37b_rt_morph_doe_61 as doe61
from Nastran.rt_common.cluster import get_node_spec, get_ssh_password, open_ssh_client

DATA = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
OLD_DOE = DATA / 'MA37B_RT_Morph_DOE_61'
OLD_FLUENT = DATA / 'MA37B_RT_Morph_DOE_Fluent_5Mach_6states'
REPAIR_DOE = DATA / 'MA37B_RT_Morph_Ch3_Repair_DOE_65'
REPAIR_FLUENT = DATA / 'MA37B_RT_Morph_Ch3_Repair_Fluent'
REMOTE_FLUENT_ROOT = '/home/panx/Documents/MA37B_RT_Morph_Ch3_Repair_Fluent'
REMOTE_LIMIT6 = REMOTE_FLUENT_ROOT + '/limit6_rerun'
REMOTE_CORNERS = REMOTE_FLUENT_ROOT + '/corners120'
REMOTE_OLD_FLUENT = '/home/panx/Documents/MA37B_RT_Morph_DOE_Fluent_5Mach_6states'

PARAMETERS = ('m_wing_SF_deg', 'm_wing_TW_deg', 'm_wing_HL')
CORNER_SPECS = (
    (61, 'C1', -40.0, -15.0, 0.0),
    (62, 'C2', -40.0, -15.0, 2500.0),
    (63, 'C3', -40.0, 15.0, 2500.0),
    (64, 'C4', 40.0, 15.0, 2500.0),
)
CORNER_IDS = tuple(spec[0] for spec in CORNER_SPECS)
FIT_IDS_20 = [0, 7, 13, 19, 20, 27, 40, 41, 43, 49, 55, 58, 61, 62, 63, 64]
VAL_IDS_20 = [3, 31, 36, 60]
BARE_MASS_EXPECTED = 31665.30723232659
SCOPE = 'Ma0p6_1p4_4_8_12'

ALLOWED_NODES = ('3389', '6002')
NODE_CFG = {
    '3389': dict(
        workers=4,
        nproc=56,
        reserve_cores=16,
        fluent_bin='/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent',
        remote_root=REMOTE_CORNERS,
    ),
    '6002': dict(
        workers=1,
        nproc=68,
        reserve_cores=4,
        fluent_bin='/opt/ansys/ansys_inc/v241/fluent/bin/fluent',
        remote_root=REMOTE_CORNERS,
        license_server='1055@192.168.110.5',
    ),
}

# 6例原 ITERATION_LIMIT_SAVED 算例与源路径（严禁接触6001）
LIMIT6_PLAN = (
    dict(
        case_id='MA37B_Fluent_49_Ma1p4_REF',
        node='3389',
        nproc=56,
        mode='continue',
        source_dir=REMOTE_OLD_FLUENT + '/MA37B_RT_Morph_DOE_61_49/Zero/H13km_Ma1p4/REF',
        extra_iters=4000,
        apply_lsq_wfgc=True,
        cfl_override=None,
        solver_profile='multimach_cont_lsq_wfgc',
    ),
    dict(
        case_id='MA37B_Fluent_7_Ma1p4_ALPHA_p5',
        node='3389',
        nproc=56,
        mode='continue',
        source_dir=REMOTE_OLD_FLUENT + '/MA37B_RT_Morph_DOE_61_7/Zero/H13km_Ma1p4/ALPHA_p5',
        extra_iters=4000,
        apply_lsq_wfgc=True,
        cfl_override=None,
        solver_profile='multimach_cont_lsq_wfgc',
    ),
    dict(
        case_id='MA37B_Fluent_40_Ma4_BETA_p5',
        node='3389',
        nproc=56,
        mode='continue',
        source_dir=REMOTE_OLD_FLUENT + '/Ma4_BETA_stability_retry/staged/MA37B_Fluent_40_Ma4_BETA_p5',
        extra_iters=5000,
        apply_lsq_wfgc=False,
        cfl_override=None,
        solver_profile='ma4_beta_staged_lsq_wfgc_no_fmg',
    ),
    dict(
        case_id='MA37B_Fluent_60_Ma4_BETA_p5',
        node='3389',
        nproc=56,
        mode='continue',
        source_dir=REMOTE_OLD_FLUENT + '/Ma4_BETA_stability_retry/staged/MA37B_Fluent_60_Ma4_BETA_p5',
        extra_iters=5000,
        apply_lsq_wfgc=False,
        cfl_override=None,
        solver_profile='ma4_beta_staged_lsq_wfgc_no_fmg',
    ),
    dict(
        case_id='MA37B_Fluent_19_Ma1p4_BETA_p5',
        node='6002',
        nproc=68,
        mode='continue',
        source_dir=REMOTE_OLD_FLUENT + '/MA37B_RT_Morph_DOE_61_19/Zero/H13km_Ma1p4/BETA_p5',
        extra_iters=3000,
        apply_lsq_wfgc=False,
        cfl_override=None,
        solver_profile='multimach_adaptive_cfl_single_smoothing',
    ),
    dict(
        case_id='MA37B_Fluent_60_Ma1p4_ALPHA_p5',
        node='6002',
        nproc=68,
        mode='fresh',
        source_mesh_node='3389',
        source_mesh_path=REMOTE_OLD_FLUENT + '/MA37B_RT_Morph_DOE_61_60/Zero/MA37B_RT_Morph_DOE_61_60_external.cas',
        iterations=6000,
        fmg='on',
        apply_lsq_wfgc=True,
        solver_profile='multimach_adaptive_cfl_single_smoothing',
    ),
)

read, save, require, csv_rows = doe61.read, doe61.save, doe61.require, doe61.csv_rows


_ORIG_DOE61_SAMPLES = doe61.samples


def samples_65():
    rows = _ORIG_DOE61_SAMPLES()
    for sid, label, sf, tw, hl in CORNER_SPECS:
        rows.append(dict(
            id=sid,
            name='M%02d_%s' % (sid, label),
            m_wing_SF_deg=float(sf),
            m_wing_TW_deg=float(tw),
            m_wing_HL=float(hl),
            reuse_only=False,
        ))
    require(len(rows) == 65, '样本数须为65')
    return rows


def shapes_65(delta=False):
    p = doe61.p
    body = doe61.frozen()['x_g_star_mm']
    names = re.findall(r'(?m)^\t([A-Za-z_]\w*)\s*$', p.base.read_text(p.base.only_file(p.SOURCE, '.vol')))
    result = []
    for row in samples_65():
        for variant, de, da, dr in (p.VARIANTS if delta else (('Zero', 0., 0., 0.),)):
            sid = row['id']
            base_root = REPAIR_DOE if sid >= 61 else doe61.ROOT
            name = base_root.name + '_' + str(sid)
            folder = base_root / 'Delta' / name / variant if delta else base_root / name
            if delta:
                name += '_' + variant
            if sid == 0:
                folder = doe61.REFERENCE / 'Delta' / variant if delta else doe61.REFERENCE / 'Zero'
                name = 'MA37B_RT_Base_Knee' + ('_' + variant if delta else '')
            values = dict.fromkeys(names, 0.)
            values.update(body)
            for key in PARAMETERS:
                for side in ('L_', 'R_'):
                    require(side + key in values, '12区变构控制组缺失：' + side + key)
                    values[side + key] = row[key]
            values.update(Elev_deg=de, L_aileron_deg=da, R_aileron_deg=-da, L_rudder_deg=dr, R_rudder_deg=dr)
            require(set(values) == set(names), 'Sculptor控制组不完整')
            result.append(dict(
                id=sid, name=name, folder=folder, variant=variant,
                parameters=tuple(body[c] for c in p.base.BODY_COLUMNS), values=values,
                msh=folder / (name + '.msh'), cas=folder / (name + '.cas'),
                delta_e=de, delta_a=da, delta_r=dr,
            ))
    return result


def mass_state_65(shape):
    sid = shape['id']
    if sid == 0:
        v = read(doe61.REFERENCE / 'Zero/structure/results_analysis/mass_properties.json')
    elif sid >= 61:
        v = read(REPAIR_DOE / (REPAIR_DOE.name + '_' + str(sid)) / 'structure/results_analysis/mass_properties.json')
    else:
        v = read(OLD_DOE / (OLD_DOE.name + '_' + str(sid)) / 'structure/results_analysis/mass_properties.json')
    require(v['status'] == 'PASS', '锁定结构未通过核验：' + str(sid))
    require(abs(v['mass_kg'] - BARE_MASS_EXPECTED) < 1e-6, '裸质量不守恒：' + str(sid))
    return dict(
        bare_mass_kg=v['mass_kg'],
        nonstructural_mass_kg=4000.,
        total_mass_kg=v['mass_kg'] + 4000.,
        cg_basic_m=v['cg_m'],
        inertia_cg_kg_m2=v['inertia_cg_components_kg_m2'],
    )


@contextmanager
def isolated_corners():
    doe61.local_modules()
    p, package = doe61.p, doe61.package
    old_config = p.config
    updates = dict(
        ROOT=REPAIR_DOE,
        DELTA=REPAIR_DOE / 'Delta',
        FAST=REPAIR_DOE / 'FastPanel',
        FLUENT=REPAIR_FLUENT,
        FIT=CORNER_IDS,
        VALIDATION=(),
        shapes=shapes_65,
        mass_state=mass_state_65,
    )
    updates['config'] = lambda: dict(old_config(), root=str(REPAIR_DOE), fixed_body=doe61.frozen()['x_g_star_mm'])
    previous = {k: getattr(p, k) for k in updates}
    old_build, old_split, old_runner = package.build_plan, package.split_manifest, package.portable_runner
    old_doe61_samples, old_doe61_shapes, old_doe61_root, old_doe61_mass = (
        doe61.samples, doe61.shapes, doe61.ROOT, doe61.mass_state
    )
    try:
        for k, v in updates.items():
            setattr(p, k, v)
        doe61.samples = samples_65
        doe61.shapes = shapes_65
        doe61.ROOT = REPAIR_DOE
        doe61.mass_state = mass_state_65
        package.build_plan = doe61.reuse.specialize(old_build, [
            ('len(cases)!=480', 'len(cases)!=120'),
            ('len(geometries)!=64', 'len(geometries)!=16'),
            ('480例/64网格', '120例/16网格'),
        ])
        package.split_manifest = split_corners_manifest

        def runner():
            source = old_runner()
            old = 'mode = fcntl.LOCK_SH if args.cluster_worker else fcntl.LOCK_EX'
            require(old in source, 'Fluent清单锁接口已变化')
            source = source.replace(
                old,
                'mode = fcntl.LOCK_SH if (args.cluster_worker or args.extract_only) else fcntl.LOCK_EX',
            )
            return source

        package.portable_runner = runner
        yield
    finally:
        for k, v in previous.items():
            setattr(p, k, v)
        doe61.samples, doe61.shapes, doe61.ROOT, doe61.mass_state = (
            old_doe61_samples, old_doe61_shapes, old_doe61_root, old_doe61_mass
        )
        package.build_plan, package.split_manifest, package.portable_runner = old_build, old_split, old_runner


def split_corners_manifest(cases):
    require(len(cases) == 120 and len({c['case_id'] for c in cases}) == 120, '须有120个独立角点工况')
    require({c['geometry_id'] for c in cases} == set(CORNER_IDS), '角点构型集合不符')
    nodes = {}
    # 3389: 3构型(61,62,63)=90例，4×56=224核；6002: 1构型(64)=30例，1×68=68核。
    for node, gids in (('3389', [61, 62, 63]), ('6002', [64])):
        cfg = NODE_CFG[node]
        selected = [c for c in cases if c['geometry_id'] in gids]
        groups = {}
        for c in selected:
            groups.setdefault((c['geometry_id'], c['mach']), []).append(c['case_id'])
        require(len(selected) == len(gids) * 30 and all(len(g) == 6 for g in groups.values()), '六状态组不完整')
        queues = [[] for _ in range(cfg['workers'])]
        for i, group in enumerate(groups.values()):
            queues[i % len(queues)].extend(group)
        nodes[node] = dict(
            geometry_ids=gids,
            cases=len(selected),
            meshes=sorted({c['mesh'] for c in selected}),
            workers=[dict(worker=i, nproc=cfg['nproc'], case_ids=q) for i, q in enumerate(queues)],
            fluent_bin=cfg['fluent_bin'],
            remote_root=cfg['remote_root'],
            reserve_cores=cfg['reserve_cores'],
        )
        if cfg.get('license_server'):
            nodes[node]['license_server'] = cfg['license_server']
    assigned = [cid for s in nodes.values() for w in s['workers'] for cid in w['case_ids']]
    require(len(assigned) == len(set(assigned)) == 120 and set(assigned) == {c['case_id'] for c in cases},
            '双节点角点重复或遗漏')
    return dict(nodes=nodes)


def validate_corners_split(cases, split):
    by_id = {c['case_id']: c for c in cases}
    require(len(cases) == len(by_id) == 120 and set(split['nodes']) == set(ALLOWED_NODES), '双节点清单规模不符')
    assigned, owners = [], {}
    for node, spec in split['nodes'].items():
        ids = [cid for w in spec['workers'] for cid in w['case_ids']]
        require(set(ids) <= set(by_id) and len(ids) == spec['cases'], '节点工况集合不符')
        require(sorted({by_id[cid]['mesh'] for cid in ids}) == sorted(spec['meshes']), '节点网格集合不符')
        require(sorted({by_id[cid]['geometry_id'] for cid in ids}) == sorted(spec['geometry_ids']), '节点构型集合不符')
        require([w['worker'] for w in spec['workers']] == list(range(NODE_CFG[node]['workers'])), 'worker编号不符')
        for w in spec['workers']:
            require(1 <= w['nproc'] <= NODE_CFG[node]['nproc'], 'worker核数超出授权上限')
            for cid in w['case_ids']:
                c = by_id[cid]
                key = (c['geometry_id'], c['mach'])
                require(owners.setdefault(key, (node, w['worker'])) == (node, w['worker']), '六状态组跨worker拆分')
        assigned.extend(ids)
    require(len(assigned) == len(set(assigned)) == 120 and set(assigned) == set(by_id), '双节点重复或遗漏')
    require(all(sum((c['geometry_id'], c['mach']) == key for c in cases) == 6 for key in owners), '六状态组不完整')
    return split


def ssh_connect(node, secret):
    require(node in ALLOWED_NODES, '严禁使用节点：' + str(node))
    return open_ssh_client(node, password=secret, timeout=30, keepalive=0)


def remote_exec(client, command, timeout=180):
    _, stdout, stderr = client.exec_command(command, timeout=timeout)
    out = stdout.read().decode('utf-8', 'replace')
    err = stderr.read().decode('utf-8', 'replace')
    rc = stdout.channel.recv_exit_status()
    if rc != 0:
        raise RuntimeError(f'Remote exit {rc}: {err or out}')
    return out


def remote_py(client, code, timeout=180):
    return remote_exec(client, "python3 - <<'MA37B_PY'\n" + code + "\nMA37B_PY", timeout=timeout)


# =====================================================================
# Part 1: 6 例 ITERATION_LIMIT_SAVED 隔离补算（Python 3.8 兼容）
# =====================================================================
LIMIT6_WORKER_SOURCE = r'''#!/usr/bin/env python3
"""Python 3.8 兼容：在隔离目录中续算或重跑 limit6 工况，达到 200 步六分量窗口 <= 1e-4。"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time

REPORTS = ("fx-frd", "fy-frd", "fz-frd", "mx-frd", "my-frd", "mz-frd")
COMPONENTS = ("CX", "CY", "CZ", "Cl", "Cm", "Cn")
LOADS = ("FX_FRD_N", "FY_FRD_N", "FZ_FRD_N", "MX_FRD_Nm", "MY_FRD_Nm", "MZ_FRD_Nm")
FATAL = re.compile(
    r"^\s*(?:error(?:\s+(?:at|object)\b[^:\r\n]*)?:|invalid command\b|"
    r"unknown command\b|fatal error\b)|"
    r"floating point exception|"
    r"divergence detected(?![ \t]*-[ \t]*temporarily reducing courant number\b)|"
    r"amg solver divergence|"
    r"segmentation (?:fault|violation)|license checkout failed|unexpected license problem",
    re.I | re.M,
)
RESIDUAL = re.compile(
    r"^\s*(\d+)[ \t]+((?:[+-]?\d+(?:\.\d*)?[eEdD][+-]?\d+[ \t]+){6})", re.M
)
CFL_MARKER = re.compile(r"^MA37B_CFL (\d+) (\S+)\s*$", re.M)
ITER_MARKER = re.compile(r"^MA37B_ITERATIONS_DONE (\d+) LIMIT\s*$", re.M)
SAVE_MARKER = re.compile(r"^MA37B_SAVE_DONE\s*$", re.M)
CHECKPOINT_FILE = re.compile(r"(?P<stem>[^/\\]*?(?P<step>\d+))\.(?P<kind>cas|dat)(?:\.gz)?", re.I)


def text_file(path):
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def coeff_scales(case):
    f = case["q_pa"] * case["sref_m2"]
    return (f, f, f, f * case["bref_m"], f * case["cref_m"], f * case["bref_m"])


def monitor_rows(path):
    content = text_file(path)
    lines = content.splitlines()
    if lines and not content.endswith("\n"):
        lines.pop()
    rows = []
    positions = None
    columns = 0
    for line in lines:
        header = [name.lower() for name in re.findall(r'"([^"]+)"', line)]
        if all(name in header for name in REPORTS) and "iteration" in header:
            columns = len(header)
            positions = [header.index(name) for name in ("iteration",) + REPORTS]
            continue
        if positions is None or not re.match(r"^\s*\d+\s", line):
            continue
        cells = line.strip().split()
        if len(cells) != columns:
            continue
        iteration = int(cells[positions[0]])
        vals = tuple(float(cells[i].replace("D", "E").replace("d", "e")) for i in positions[1:])
        if not all(map(math.isfinite, vals)):
            raise ValueError("NaN/Inf in forces_moments at step %d" % iteration)
        if rows and iteration == rows[-1][0]:
            continue
        if rows and iteration < rows[-1][0]:
            raise ValueError("Iteration went backwards in %s" % path)
        rows.append((iteration, vals))
    return rows


def window_ranges(rows, iteration, window, scales):
    if len(rows) < window:
        return None
    recent = rows[-window:]
    if [n for n, _ in recent] != list(range(iteration - window + 1, iteration + 1)):
        return None
    return tuple((max(col) - min(col)) / s for col, s in zip(zip(*(v for _, v in recent)), scales))


def stop_solver(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def make_cont_journal(extra_iters, report_name, check_every=50, apply_lsq_wfgc=False, cfl_override=None, relax_override=None):
    lines = [
        '/file/set-tui-version "24.1"',
        '/file/set-batch-options no yes yes no',
        '/file/start-transcript "fluent.trn"',
        '/file/read-case-data "init"',
    ]
    if apply_lsq_wfgc:
        lines.extend([
            '/solve/set/gradient-scheme no yes',
            '/solve/set/warped-face-gradient-correction/enable? yes no',
            '(if (not (and (rpgetvar \'recon/cell-lsq?) (not (rpgetvar \'recon/node-lsq?)))) '
            '(error "MA37B LSQ gradient not applied"))',
            '(begin (newline) (display "MA37B_GRADIENT_READY LSQ_WFGC") (newline))',
        ])
    if cfl_override is not None:
        lines.extend([
            "(rpsetvar 'cpld/sol-steering? #f)",
            '/solve/set/courant-number %g' % cfl_override,
            '(begin (newline) (display "MA37B_CFL_OVERRIDE %g") (newline))' % cfl_override,
        ])
    if relax_override is not None:
        lines.append('/solve/set/advanced/explicit-under-relaxation-value %g' % relax_override)
    # 避免覆盖 init.cas 内原本指向 forces_moments.out 的 report file，改用独立文件名
    lines.extend([
        '/solve/report-files/edit six-components file-name "%s" q' % report_name,
        '(define (ma37b-log-cfl step)',
        '  (newline)',
        '  (display (format #f "MA37B_CFL ~a ~a" step (rpgetvar \'cfl-number)))',
        '  (newline))',
        '(define (ma37b-monitor)',
        '  (let ((step (%inquire-iteration-count)))',
        '    (if (and (> step 0) (= (modulo step %d) 0))' % check_every,
        '        (ma37b-log-cfl step))))',
        '/solve/execute-commands/add-edit ma37b-monitor no 1 "iteration" "(ma37b-monitor)"',
        '/solve/execute-commands/enable ma37b-monitor',
        '/file/cff-files? no',
        '/file/binary-files? yes',
        '(set! checkpoint/exit-filename "./exit-fluent")',
        '/solve/iterate %d' % extra_iters,
        '/solve/execute-commands/disable ma37b-monitor',
        '(let ((step (%inquire-iteration-count)))',
        '  (ma37b-log-cfl step)',
        '  (display (format #f "MA37B_ITERATIONS_DONE ~a LIMIT" step))',
        '  (newline))',
        '/file/write-case-data "solution"',
        '(begin (newline) (display "MA37B_SAVE_DONE") (newline))',
        '/exit yes',
    ])
    return "\n".join(lines) + "\n"


def normalize_checkpoint_any(work, iteration):
    files = {}
    for path in work.iterdir():
        m = CHECKPOINT_FILE.fullmatch(path.name)
        if m and int(m.group("step")) == iteration and path.is_file():
            files[m.group("kind").lower()] = path
    if set(files) == {"cas", "dat"}:
        for kind in ("cas", "dat"):
            dst = work / ("solution." + kind)
            if not dst.exists():
                shutil.copyfile(str(files[kind]), str(dst))
        return True
    return all((work / ("solution." + k)).is_file() for k in ("cas", "dat"))


def run_attempt(work, binary, nproc, case, report_name, start_iter, target_iters, window=200, tol=1e-4, check_every=50, idle_timeout=900):
    started = time.monotonic()
    last_activity = started
    prev_sizes = None
    last_notice = started
    trn = work / "fluent.trn"
    log = work / "fluent.log"
    rep = work / report_name
    stop_req = work / "exit-fluent"
    try:
        stop_req.unlink()
    except FileNotFoundError:
        pass
    scales = coeff_scales(case)
    req_iter = None
    next_check = max(start_iter + window, ((start_iter + window + check_every - 1) // check_every) * check_every)
    cmd = [binary, "3ddp", "-g", "-t%d" % nproc, "-i", "run.jou"]
    print("[START] %s | %s | cwd=%s" % (case["case_id"], " ".join(cmd), work), flush=True)
    with log.open("wb") as fout:
        proc = subprocess.Popen(cmd, cwd=str(work), stdin=subprocess.DEVNULL, stdout=fout,
                                stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                exited = proc.poll() is not None
                native = text_file(trn)
                console = text_file(log)
                if not exited:
                    native = native[:native.rfind("\n") + 1]
                    console = console[:console.rfind("\n") + 1]
                prob = FATAL.search(native) or FATAL.search(console)
                if prob:
                    snippet = prob.string[prob.start():].lstrip().splitlines()[0][:300]
                    raise RuntimeError("Fluent fatal: %s" % snippet)
                rows = monitor_rows(rep)
                iteration = rows[-1][0] if rows else start_iter
                if exited:
                    break
                if req_iter is None and iteration >= next_check and iteration < target_iters:
                    next_check = (iteration // check_every + 1) * check_every
                    ranges = window_ranges(rows, iteration, window, scales)
                    if ranges is not None and max(ranges) <= tol:
                        stop_req.touch()
                        req_iter = iteration
                        print("[CONVERGED_REQ] %s step=%d max_rng=%.3e" % (case["case_id"], iteration, max(ranges)), flush=True)
                now = time.monotonic()
                sizes = tuple(p.stat().st_size if p.exists() else 0 for p in (trn, log, rep))
                if sizes != prev_sizes:
                    last_activity = now
                    prev_sizes = sizes
                elif now - last_activity >= idle_timeout:
                    raise RuntimeError("Idle timeout %ds" % idle_timeout)
                if now - last_notice >= 30:
                    ranges = window_ranges(rows, iteration, window, scales)
                    rtxt = ("%.3e" % max(ranges)) if ranges is not None else "n/a"
                    print("[PROG] %s step=%d/%d max_rng=%s elapsed=%.0fs" % (case["case_id"], iteration, target_iters, rtxt, now - started), flush=True)
                    last_notice = now
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            stop_solver(proc)
            raise
        finally:
            try:
                stop_req.unlink()
            except FileNotFoundError:
                pass
    elapsed = round(time.monotonic() - started, 2)
    rows = monitor_rows(rep)
    if not rows:
        raise RuntimeError("Empty report file %s (rc=%d)" % (report_name, proc.returncode))
    iteration = rows[-1][0]
    ranges = window_ranges(rows, iteration, window, scales)
    max_rng = max(ranges) if ranges is not None else None
    full_text = text_file(trn) + "\n" + text_file(log)
    res_vals = [float(v.replace("D", "E").replace("d", "e"))
                for n, blk in RESIDUAL.findall(full_text) if int(n) == iteration
                for v in blk.split()]
    max_res = max(res_vals) if res_vals else None
    cfls = [float(v) for _, v in CFL_MARKER.findall(full_text) if re.match(r'^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$', v)]
    saved_ok = normalize_checkpoint_any(work, iteration)
    converged = (proc.returncode == 0 and saved_ok and ranges is not None and max_rng <= tol
                 and max_res is not None and math.isfinite(max_res))
    loads = rows[-1][1]
    coeffs = tuple(v / s for v, s in zip(loads, scales))
    out = dict(
        case=case,
        status="MONITOR_CONVERGED" if converged else "ITERATION_LIMIT_SAVED",
        exit_code=proc.returncode,
        iteration=iteration,
        elapsed_seconds=elapsed,
        monitor_request_iteration=req_iter,
        stop_reason="monitor" if req_iter is not None else "limit",
        max_coefficient_range=max_rng,
        max_scaled_residual=max_res,
        min_courant=min(cfls) if cfls else None,
        max_courant=max(cfls) if cfls else None,
        saved_ok=saved_ok,
        native_format="LEGACY",
        report_file=report_name,
        **dict(zip(LOADS, loads)),
        **dict(zip(COMPONENTS, coeffs)),
    )
    return out


def make_fresh_journal(case, template, iterations, fmg, apply_lsq_wfgc):
    def num(x):
        return format(x, ".16g")
    tokens = {k.upper(): num(v) for k, v in case.items() if isinstance(v, (int, float))}
    tokens.update(
        TUI="24.1",
        CASE_ID=case["case_id"],
        FLOW_TYPE=case["flow_type"],
        HIGH_SPEED_NUMERICS="/solve/set/high-speed-numerics/enable? yes" if case["flow_type"] == "hypersonic" else "",
        SOLUTION_LIMITS="",
        FMG_ENABLED="#f" if fmg == "off" else "#t",
        MESH="input_mesh.cas",
        ITERATIONS=str(iterations),
        CHECK_EVERY="50",
        RESIDUAL_PLOT="no",
    )
    for k, v in zip(("NI", "NJ", "NK"), case["flow_direction_basic"]):
        tokens[k] = num(v)
    axes = ("-1 0 0", "0 1 0", "0 0 -1")
    center = " ".join(map(num, case["moment_origin_basic_m"]))
    walls = '("elev" "fuslage" "l_aileron" "l_m_wing" "l_tail" "l_wing" "r_aileron" "r_m_wing" "r_tail" "r_wing" "l_rudder" "r_rudder")'
    reports = []
    for i, name in enumerate(REPORTS):
        opts = ("force force-vector " + axes[i]) if i < 3 else ("moment mom-axis " + axes[i - 3] + " mom-center " + center + " scaled? no")
        reports.append("/solve/report-definitions/add %s %s thread-names %s per-zone? no q" % (name, opts, walls))
    tokens["REPORTS"] = "\n".join(reports)
    tokens["COEFFICIENT_PLOTS"] = ""
    jou = re.sub(r"@([A-Z_0-9]+)@", lambda m: tokens[m.group(1)], template)
    if apply_lsq_wfgc:
        jou = jou.replace(
            "/solve/set/gradient-scheme no no",
            "/solve/set/gradient-scheme no yes\n/solve/set/warped-face-gradient-correction/enable? yes no",
        )
    return jou


def run_one(spec_path):
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    case = spec["case"]
    case_dir = Path(spec["work_dir"])
    binary = spec["fluent_bin"]
    if spec.get("license_server"):
        os.environ["ANSYSLMD_LICENSE_FILE"] = spec["license_server"]
    os.environ["PATH"] = str(Path(binary).parent) + os.pathsep + os.environ.get("PATH", "")
    nproc = spec["nproc"]
    attempts = []

    if spec["mode"] == "continue":
        init_cas = case_dir / "init.cas"
        init_dat = case_dir / "init.dat"
        if not init_cas.is_file() or not init_dat.is_file():
            raise RuntimeError("Missing init.cas/init.dat in %s" % case_dir)
        # 策略阶梯：1) 原设置或LSQ+WFGC续算；2) 关steering、降CFL=2；3) 降CFL=1 & relax=0.25
        ladder = [
            ("attempt1_cont", spec["extra_iters"], spec.get("apply_lsq_wfgc", False), spec.get("cfl_override"), None,
             spec["solver_profile"]),
            ("attempt2_lsq_cfl2", 4000, True, 2.0, 0.25, "cont_lsq_wfgc_cfl2"),
            ("attempt3_lsq_cfl1", 4000, True, 1.0, 0.2, "cont_lsq_wfgc_cfl1"),
        ]
        prev_cas, prev_dat, start_iter = init_cas, init_dat, int(spec.get("start_iter", 3000))
        final_res = None
        for tag, extra, lsq, cfl, rel, prof in ladder:
            w = case_dir / tag
            w.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(prev_cas), str(w / "init.cas"))
            shutil.copyfile(str(prev_dat), str(w / "init.dat"))
            rep = "forces_moments_cont.out"
            (w / "run.jou").write_text(make_cont_journal(extra, rep, 50, lsq, cfl, rel), encoding="utf-8")
            try:
                res = run_attempt(w, binary, nproc, case, rep, start_iter, start_iter + extra)
                res["attempt"] = tag
                res["solver_profile"] = prof
                res["settings"] = dict(extra_iters=extra, apply_lsq_wfgc=lsq, cfl_override=cfl, relax_override=rel,
                                       window=200, tol=1e-4, check_every=50, solver_profile=prof)
                write_json(w / "case_result.json", res)
                attempts.append(dict(tag=tag, status=res["status"], iteration=res["iteration"],
                                     max_rng=res["max_coefficient_range"], max_res=res["max_scaled_residual"]))
                final_res = res
                if res["status"] == "MONITOR_CONVERGED":
                    break
                if res["saved_ok"]:
                    prev_cas, prev_dat, start_iter = w / "solution.cas", w / "solution.dat", res["iteration"]
            except Exception as exc:
                attempts.append(dict(tag=tag, status="FAILED", error=str(exc)))
                print("[ATTEMPT_FAIL] %s %s: %s" % (case["case_id"], tag, exc), flush=True)
    else:
        template = (case_dir / "fluent_case.jou.in").read_text(encoding="utf-8")
        ladder = [
            ("attempt1_fresh_lsq", int(spec.get("iterations", 6000)), spec.get("fmg", "on"), True, "multimach_lsq_wfgc"),
            ("attempt2_fresh_nofmg", 6000, "off", True, "multimach_lsq_wfgc_no_fmg"),
        ]
        final_res = None
        for tag, iters, fmg, lsq, prof in ladder:
            w = case_dir / tag
            w.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(str(case_dir / "input_mesh.cas"), str(w / "input_mesh.cas"))
            (w / "run.jou").write_text(make_fresh_journal(case, template, iters, fmg, lsq), encoding="utf-8")
            try:
                res = run_attempt(w, binary, nproc, case, "forces_moments.out", 0, iters)
                res["attempt"] = tag
                res["solver_profile"] = prof
                res["settings"] = dict(iterations=iters, min_iterations=800, fmg=fmg, apply_lsq_wfgc=lsq,
                                       window=200, tol=1e-4, check_every=50, solver_profile=prof)
                write_json(w / "case_result.json", res)
                attempts.append(dict(tag=tag, status=res["status"], iteration=res["iteration"],
                                     max_rng=res["max_coefficient_range"], max_res=res["max_scaled_residual"]))
                final_res = res
                if res["status"] == "MONITOR_CONVERGED":
                    break
            except Exception as exc:
                attempts.append(dict(tag=tag, status="FAILED", error=str(exc)))
                print("[ATTEMPT_FAIL] %s %s: %s" % (case["case_id"], tag, exc), flush=True)

    summary = dict(case_id=case["case_id"], attempts=attempts,
                   final_status=final_res["status"] if final_res else "FAILED",
                   final_result=final_res)
    write_json(case_dir / "case_result.json", summary)
    print("[DONE] %s status=%s" % (case["case_id"], summary["final_status"]), flush=True)
    return 0 if summary["final_status"] == "MONITOR_CONVERGED" else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--specs", nargs="+", required=True)
    a = p.parse_args()
    rc = 0
    for sp in a.specs:
        rc |= run_one(sp)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _load_old_manifest_cases():
    data = read(OLD_FLUENT / 'cases_manifest.json')['cases']
    return {c['case_id']: c for c in data}


def limit6_stage():
    ast.parse(LIMIT6_WORKER_SOURCE, feature_version=(3, 8))
    secret = get_ssh_password()
    old_cases = _load_old_manifest_cases()
    local_stage = REPAIR_FLUENT / 'limit6_inputs'
    local_stage.mkdir(parents=True, exist_ok=True)
    (local_stage / 'limit6_worker.py').write_text(LIMIT6_WORKER_SOURCE, encoding='utf-8')

    # 把 G60 Zero 外场网格从 3389 经本地临时中转到 6002（绝不接触 6001）
    g60_local = local_stage / 'MA37B_RT_Morph_DOE_61_60_external.cas'
    if not g60_local.is_file():
        c3389 = ssh_connect('3389', secret)
        try:
            with c3389.open_sftp() as sftp:
                src = REMOTE_OLD_FLUENT + '/MA37B_RT_Morph_DOE_61_60/Zero/MA37B_RT_Morph_DOE_61_60_external.cas'
                sftp.get(src, str(g60_local))
        finally:
            c3389.close()

    template_path = HERE / 'ma37b_fluent_multimach.jou.in'
    by_node = {'3389': [], '6002': []}
    for item in LIMIT6_PLAN:
        by_node[item['node']].append(item)

    launched = []
    for node, items in by_node.items():
        cfg = NODE_CFG[node]
        cli = ssh_connect(node, secret)
        try:
            remote_py(cli, f"import pathlib; pathlib.Path({REMOTE_LIMIT6!r}).mkdir(parents=True, exist_ok=True)")
            with cli.open_sftp() as sftp:
                sftp.put(str(local_stage / 'limit6_worker.py'), REMOTE_LIMIT6 + '/limit6_worker.py')
                spec_paths = []
                for item in items:
                    cid = item['case_id']
                    case_obj = old_cases[cid]
                    wdir = REMOTE_LIMIT6 + '/' + cid
                    remote_py(cli, f"import pathlib; pathlib.Path({wdir!r}).mkdir(parents=True, exist_ok=True)")
                    if item['mode'] == 'continue':
                        src = item['source_dir']
                        remote_py(cli, f"""import shutil, pathlib
s=pathlib.Path({src!r}); d=pathlib.Path({wdir!r})
assert (s/'solution.cas').is_file() and (s/'solution.dat').is_file(), f'missing in {{s}}'
if not (d/'init.cas').is_file(): shutil.copy2(str(s/'solution.cas'), str(d/'init.cas'))
if not (d/'init.dat').is_file(): shutil.copy2(str(s/'solution.dat'), str(d/'init.dat'))
if (s/'forces_moments.out').is_file() and not (d/'orig_forces_moments.out').is_file():
    shutil.copy2(str(s/'forces_moments.out'), str(d/'orig_forces_moments.out'))
""")
                    else:
                        remote_mesh = wdir + '/input_mesh.cas'
                        try:
                            st = sftp.stat(remote_mesh)
                            need = st.st_size != g60_local.stat().st_size
                        except OSError:
                            need = True
                        if need:
                            sftp.put(str(g60_local), remote_mesh)
                        sftp.put(str(template_path), wdir + '/fluent_case.jou.in')
                    spec = dict(
                        case=case_obj,
                        work_dir=wdir,
                        fluent_bin=cfg['fluent_bin'],
                        license_server=cfg.get('license_server'),
                        nproc=item['nproc'],
                        mode=item['mode'],
                        start_iter=3000 if item['mode'] == 'continue' else 0,
                        extra_iters=item.get('extra_iters'),
                        iterations=item.get('iterations'),
                        fmg=item.get('fmg', 'on'),
                        apply_lsq_wfgc=item.get('apply_lsq_wfgc', False),
                        cfl_override=item.get('cfl_override'),
                        solver_profile=item['solver_profile'],
                    )
                    sp_remote = wdir + '/spec.json'
                    with sftp.open(sp_remote, 'wb') as f:
                        f.write(json.dumps(spec, ensure_ascii=False, indent=2).encode('utf-8'))
                    spec_paths.append(sp_remote)

            # 3389: 4个独立worker并行(4×56=224核)；6002: 1个worker顺序跑2例(68核)
            if node == '3389':
                groups = [[sp] for sp in spec_paths]
            else:
                groups = [spec_paths]
            node_pids = []
            for wi, grp in enumerate(groups):
                log_p = f'{REMOTE_LIMIT6}/worker_{node}_{wi}.log'
                launch_code = f"""import subprocess, pathlib, json, os
env=os.environ.copy(); env.pop('MA37B_SSH_PASSWORD', None)
args=['nohup','python3','-u',{REMOTE_LIMIT6+'/limit6_worker.py'!r},'--specs']+{grp!r}
with open({log_p!r}, 'ab') as lf:
    p=subprocess.Popen(args, cwd={REMOTE_LIMIT6!r}, env=env, stdin=subprocess.DEVNULL,
                       stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
print(json.dumps(dict(node={node!r}, worker={wi}, pid=p.pid, specs={grp!r})))
"""
                node_pids.append(json.loads(remote_py(cli, launch_code)))
            launched.extend(node_pids)
        finally:
            cli.close()
    save(REPAIR_FLUENT / 'results_analysis/limit6_launch.json', dict(status='LAUNCHED', workers=launched))
    return launched


def limit6_status():
    secret = get_ssh_password()
    out = {}
    for node in ALLOWED_NODES:
        items = [x for x in LIMIT6_PLAN if x['node'] == node]
        cli = ssh_connect(node, secret)
        try:
            code = f"""import json, pathlib, subprocess
r=pathlib.Path({REMOTE_LIMIT6!r})
res={{}}
for cid in {[x['case_id'] for x in items]!r}:
    p=r/cid/'case_result.json'
    if p.is_file():
        d=json.loads(p.read_text())
        fr=d.get('final_result') or {{}}
        res[cid]=dict(final_status=d['final_status'], attempts=d['attempts'],
                      iteration=fr.get('iteration'), max_rng=fr.get('max_coefficient_range'),
                      max_res=fr.get('max_scaled_residual'))
    else:
        res[cid]=dict(final_status='RUNNING_OR_PENDING')
logs={{}}
for lp in sorted(r.glob('worker_*.log')):
    lines=lp.read_text(errors='replace').splitlines()
    logs[lp.name]=lines[-6:]
ps=subprocess.getoutput("ps -eo pid,pcpu,etime,comm,args | grep -E 'limit6_worker|fluent_mpi' | grep -v grep | head -n 20")
print(json.dumps(dict(cases=res, log_tails=logs, procs=ps), ensure_ascii=False))
"""
            out[node] = json.loads(remote_py(cli, code))
        finally:
            cli.close()
    save(REPAIR_FLUENT / 'results_analysis/limit6_status.json', out)
    return out


def limit6_fetch():
    secret = get_ssh_password()
    dst = REPAIR_FLUENT / 'results_analysis/limit6_results'
    dst.mkdir(parents=True, exist_ok=True)
    fetched = {}
    for node in ALLOWED_NODES:
        items = [x for x in LIMIT6_PLAN if x['node'] == node]
        cli = ssh_connect(node, secret)
        try:
            with cli.open_sftp() as sftp:
                for item in items:
                    cid = item['case_id']
                    rp = f'{REMOTE_LIMIT6}/{cid}/case_result.json'
                    lp = dst / f'{cid}.json'
                    sftp.get(rp, str(lp))
                    fetched[cid] = read(lp)
        finally:
            cli.close()
    bad = [cid for cid, v in fetched.items() if v.get('final_status') != 'MONITOR_CONVERGED']
    summary = dict(
        fetched=len(fetched),
        converged=len(fetched) - len(bad),
        not_converged=bad,
        status='ALL_6_CONVERGED' if not bad else 'PARTIAL',
    )
    save(REPAIR_FLUENT / 'results_analysis/limit6_fetch_summary.json', summary)
    # 生成隔离版 480 例全收敛表（仅当 6/6 全收敛时无 limit_saved）
    _write_updated_480_table(fetched)
    return summary


def _recompute_model_row_from_cases(model_row, group_by_state):
    ref = group_by_state['REF']
    for comp in ('CX', 'CZ', 'Cm'):
        model_row[comp + '0'] = ref[comp]
    derivs = (
        ('DR_p15', 'delta_r_deg', 'dr', ('CX', 'CY', 'CZ', 'Cl', 'Cm', 'Cn')),
        ('ALPHA_p5', 'alpha_deg', 'alpha', ('CX', 'CZ', 'Cm')),
        ('BETA_p5', 'beta_deg', 'beta', ('CY', 'Cl', 'Cn')),
        ('DE_p15', 'delta_e_deg', 'delta_e', ('CX', 'CZ', 'Cm')),
        ('DA_p10', 'delta_a_deg', 'delta_a', ('CY', 'Cl', 'Cn')),
    )
    for st, angle, kind, comps in derivs:
        mv = group_by_state[st]
        span = math.radians(float(mv[angle]) - float(ref[angle]))
        for c in comps:
            model_row[f'{c}_{kind}_per_rad'] = (float(mv[c]) - float(ref[c])) / span
    for st in ('REF', 'ALPHA_p5', 'BETA_p5', 'DR_p15', 'DE_p15', 'DA_p10'):
        model_row[st + '_status'] = group_by_state[st]['status']
    no_fmg = [st for st in ('REF', 'ALPHA_p5', 'BETA_p5', 'DE_p15', 'DA_p10', 'DR_p15')
              if str(group_by_state[st].get('solver_profile', '')).endswith('_no_fmg')]
    model_row['complete_six_states'] = 'True' if all(
        group_by_state[st]['status'] == 'MONITOR_CONVERGED' for st in ('REF', 'ALPHA_p5', 'BETA_p5', 'DE_p15', 'DA_p10', 'DR_p15')
    ) else 'False'
    model_row['strict_same_fmg_init'] = 'True' if (model_row['complete_six_states'] == 'True' and not no_fmg) else 'False'
    model_row['no_fmg_states'] = ';'.join(no_fmg)


def _write_updated_480_table(fetched_by_cid):
    old_c_path = OLD_FLUENT / 'results_analysis' / f'{OLD_FLUENT.name}_{SCOPE}_coefficients.csv'
    old_m_path = OLD_FLUENT / 'results_analysis' / f'{OLD_FLUENT.name}_{SCOPE}_model_coefficients.csv'
    c_rows = csv_rows(old_c_path)
    m_rows = csv_rows(old_m_path)
    c_fields = list(c_rows[0])
    m_fields = list(m_rows[0])
    c_by_id = {r['case_id']: r for r in c_rows}
    for cid, payload in fetched_by_cid.items():
        fr = payload.get('final_result')
        if not fr or payload.get('final_status') != 'MONITOR_CONVERGED':
            continue
        r = c_by_id[cid]
        r.update(
            status=fr['status'],
            solver_profile=fr.get('solver_profile', r['solver_profile']),
            native_format=fr.get('native_format', 'LEGACY'),
            stop_reason=fr.get('stop_reason', 'monitor'),
            monitor_request_iteration=fr.get('monitor_request_iteration', ''),
            iteration=fr['iteration'],
            elapsed_seconds=fr['elapsed_seconds'],
            min_courant=fr.get('min_courant', ''),
            max_courant=fr.get('max_courant', ''),
            max_scaled_residual=fr['max_scaled_residual'],
            max_coefficient_range=fr['max_coefficient_range'],
            message='',
            source_reuse=f'{REMOTE_LIMIT6}/{cid}/{fr["attempt"]}',
        )
        for col in ('FX_FRD_N', 'FY_FRD_N', 'FZ_FRD_N', 'MX_FRD_Nm', 'MY_FRD_Nm', 'MZ_FRD_Nm',
                    'CX', 'CY', 'CZ', 'Cl', 'Cm', 'Cn'):
            r[col] = fr[col]

    groups = {}
    for r in c_rows:
        groups.setdefault((int(r['geometry_id']), float(r['mach'])), {})[r['state']] = r
    for mr in m_rows:
        key = (int(mr['geometry_id']), float(mr['mach']))
        _recompute_model_row_from_cases(mr, groups[key])
        if any(groups[key][st]['case_id'] in fetched_by_cid for st in groups[key]):
            mr['solver_profile'] = groups[key]['REF']['solver_profile']
            mr['source_reuse'] = 'limit6_rerun_updated'

    out_dir = REPAIR_FLUENT / 'results_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv_fields(out_dir / 'coefficients_480cases_converged.csv', c_fields, c_rows)
    _write_csv_fields(out_dir / 'model_coefficients_480cases_converged.csv', m_fields, m_rows)
    return dict(
        cases=len(c_rows),
        counts=dict(Counter(r['status'] for r in c_rows)),
        model_rows=len(m_rows),
    )


def _write_csv_fields(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


# =====================================================================
# Part 2: 4 个边界盒角点 (61..64) 本地 DOE + Fluent 准备/部署/合并
# =====================================================================
def corners_geom():
    with isolated_corners():
        doe61.geometry(list(CORNER_IDS))
    return dict(status='PASS', corner_ids=list(CORNER_IDS), nodes=7407, triangles=14810)


def corners_mass(workers=4):
    with isolated_corners():
        p = doe61.p
        with ProcessPoolExecutor(max_workers=workers, initializer=doe61.local_modules) as pool:
            futs = {}
            for s in shapes_65():
                if s['id'] in CORNER_IDS:
                    futs[pool.submit(_prepare_mass_corner, s)] = s
            for fut in as_completed(futs):
                v = fut.result()
                print('[角点锁定结构] %d %.9f kg failed_samples=%d' % (
                    v['shape_id'], v['mass_kg'], v['containment']['wing_tail_rudder_failed_samples']), flush=True)
        # 合并 61 + 4 -> 65 行
        old_rows = csv_rows(OLD_DOE / 'results_analysis/structure_mass_properties.csv')
        fields = list(old_rows[0])
        new_rows = []
        s_map = {r['id']: r for r in samples_65()}
        for s in shapes_65():
            if s['id'] not in CORNER_IDS:
                continue
            v = mass_state_65(s)
            row = dict(
                shape_id=s['id'],
                **dict(zip(p.base.BODY_COLUMNS, s['parameters'])),
                **{k: s_map[s['id']][k] for k in PARAMETERS},
                **{k: v[k] for k in ('bare_mass_kg', 'nonstructural_mass_kg', 'total_mass_kg')},
                **dict(zip(('cg_x_m', 'cg_y_m', 'cg_z_m'), v['cg_basic_m'])),
                **dict(zip(('Ixx_kg_m2', 'Iyy_kg_m2', 'Izz_kg_m2', 'Ixy_kg_m2', 'Ixz_kg_m2', 'Iyz_kg_m2'),
                           v['inertia_cg_kg_m2'])),
            )
            new_rows.append(row)
        merged = old_rows + new_rows
        merged.sort(key=lambda r: int(r['shape_id']))
        require(len(merged) == 65, '质量表须为65行')
        _write_csv_fields(REPAIR_DOE / 'results_analysis/structure_mass_properties.csv', fields, merged)
    return dict(status='PASS', mass_rows=65)


def _prepare_mass_corner(shape):
    with isolated_corners():
        return doe61.prepare_mass_one(shape)


def corners_aero(cbaero_workers=8):
    with isolated_corners():
        p = doe61.p
        ids = list(CORNER_IDS)
        p.prepare_cbaero(False, only_shape_ids=ids)
        doe61.solve(REPAIR_DOE, ids, cbaero_workers)
        p.extract_zero(only_shape_ids=ids)
        p.prepare_cbaero(True, only_shape_ids=ids)
        doe61.solve(REPAIR_DOE / 'Delta', ids, cbaero_workers)
        doe61.fastpanel(ids, cbaero_workers)
        # 检查 FastPanel 系数有限
        for entry in read(REPAIR_DOE / 'FastPanel/projects_manifest.json'):
            path = REPAIR_DOE / 'FastPanel' / entry['project']
            refs, axes = p.native.read_control(path)
            values = p.fp.native_values(dict(input=path, mesh=path.with_suffix('.msh'), references=refs, axes=axes))
            require(all(math.isfinite(v[c]) and abs(v[c]) <= 10 for v in values for c in p.COEFFICIENTS),
                    'FastPanel系数异常：' + str(path))
        finish = doe61.reuse.specialize(p.finish_coefficients, [
            ('len(result)!=305', 'len(result)!=20'),
            ('应为305组模型系数', '应为20组角点模型系数'),
        ])
        new_rows = finish()
        s_map = {r['id']: r for r in samples_65()}
        for r in new_rows:
            r.update({k: s_map[int(r['shape_id'])][k] for k in PARAMETERS})
        old_rows = csv_rows(OLD_DOE / 'results_analysis/rt_morph_61_cbaero_model_coefficients.csv')
        fields = list(old_rows[0])
        merged = old_rows + [{k: r[k] for k in fields} for r in new_rows]
        merged.sort(key=lambda r: (int(r['shape_id']), float(r['mach'])))
        require(len(merged) == 325 and len(fields) == 104, '合并低保真系数表规模不符')
        lift_res = max(abs(float(r['lift_balance_residual_N'])) for r in merged)
        require(lift_res <= 1e-5, '参考攻角升力平衡超差')
        _write_csv_fields(REPAIR_DOE / 'results_analysis/rt_morph_65_cbaero_model_coefficients.csv', fields, merged)
        save(REPAIR_DOE / 'results_analysis/model_coefficients_65.json', merged)
        tmp = REPAIR_DOE / 'results_analysis/rt_base_61_cbaero_model_coefficients.csv'
        if tmp.exists():
            tmp.unlink()
    return dict(status='PASS', cbaero_rows=325, columns=104, max_lift_balance_residual_N=lift_res)


def corners_fluent_prepare():
    with isolated_corners():
        p, package = doe61.p, doe61.package
        cases, geometries = package.build_plan(p.load_points())
        s_map = {r['id']: r for r in samples_65()}
        for c in cases:
            c.update({k: s_map[c['geometry_id']][k] for k in PARAMETERS})
            c['sample_use'] = '拟合'
        target_root = REPAIR_FLUENT / 'corners120'
        target_root.mkdir(parents=True, exist_ok=True)
        # 临时指向 corners120，使网格与日志不和 limit6 混放
        old_f = p.FLUENT
        p.FLUENT = target_root
        try:
            p.ensure(target_root / 'cases_manifest.json',
                     p.base.json_bytes(dict(mesh_unit='mm', coefficient_frame='FRD', cases=cases)))
            split_path = target_root / 'node_split_manifest.json'
            split = read(split_path) if split_path.exists() else split_corners_manifest(cases)
            p.ensure(split_path, p.base.json_bytes(validate_corners_split(cases, split)))
            p.ensure(target_root / 'run_fluent_batch.py', package.portable_runner().encode('utf-8'))
            p.ensure(target_root / 'fluent_case.jou.in', (HERE / 'ma37b_fluent_multimach.jou.in').read_bytes())
            for name in ('watch_and_launch_fluent.py', 'run_ma37b_rt_node_worker.py'):
                p.ensure(target_root / name, (HERE / name).read_bytes())
            save(target_root / 'geometry_manifest.json', geometries)
            mesh_prepare = doe61.reuse.specialize(package.prepare_meshes, [('[Pointwise %d/64]', '[Pointwise %d/16]')])
            mesh_prepare(geometries)
            spec = importlib.util.spec_from_file_location('corner_runner', target_root / 'run_fluent_batch.py')
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
            settings = dict(iterations=3000, min_iterations=800, window=200, tol=1e-4, check_every=50, tui_version='24.1')
            template = (target_root / 'fluent_case.jou.in').read_text(encoding='utf-8')
            for c in cases:
                work = runner.mesh_path(c).parent / 'prepared_journals'
                work.mkdir(exist_ok=True)
                journal = runner.make_journal(c, settings, template, gui='off')
                journal = journal.replace('/file/read-case "input_mesh.cas"', '/file/read-case "../' + runner.mesh_path(c).name + '"')
                p.ensure(work / (runner.flight_tag(c) + '_' + c['state'] + '.jou'), journal.encode('utf-8'))
            subprocess.run([sys.executable, '-B', '-X', 'utf8', str(target_root / 'run_fluent_batch.py'),
                            '--all-mach', '--check'], check=True)
            p.write_csv(target_root / 'results_analysis/fluent_conditions.csv', cases)
            save(target_root / 'results_analysis/package_summary.json', dict(
                status='LOCAL_INPUTS_CHECKED', new_cases=120, new_meshes=16, journals=120,
                wall_zones=12, positive_minimum_cell_volume=True))
        finally:
            p.FLUENT = old_f
    return dict(status='PASS', new_cases=120, new_meshes=16)


def corners_fluent_deploy():
    secret = get_ssh_password()
    root = REPAIR_FLUENT / 'corners120'
    cases = read(root / 'cases_manifest.json')['cases']
    split = validate_corners_split(cases, read(root / 'node_split_manifest.json'))
    by_id = {c['case_id']: c for c in cases}
    common_files = ('node_split_manifest.json', 'run_fluent_batch.py', 'fluent_case.jou.in',
                    'watch_and_launch_fluent.py', 'run_ma37b_rt_node_worker.py')
    results = []
    for node in ALLOWED_NODES:
        spec = split['nodes'][node]
        cfg = NODE_CFG[node]
        selected_cases = []
        for i, cid in enumerate([cid for w in spec['workers'] for cid in w['case_ids']], 1):
            selected_cases.append(dict(by_id[cid], index=i))
        files = list(common_files) + sorted(spec['meshes'])
        cli = ssh_connect(node, secret)
        try:
            manifest_bytes = json.dumps(dict(mesh_unit='mm', coefficient_frame='FRD', cases=selected_cases),
                                        ensure_ascii=False, indent=2).encode('utf-8')
            remote_py(cli, f"import pathlib; pathlib.Path({REMOTE_CORNERS!r}).mkdir(parents=True, exist_ok=True)")
            with cli.open_sftp() as sftp:
                with sftp.open(REMOTE_CORNERS + '/cases_manifest.json', 'wb') as f:
                    f.write(manifest_bytes)
                for idx, rel in enumerate(files, 1):
                    lp = root / rel
                    rp = REMOTE_CORNERS + '/' + rel
                    doe61.reuse.deploy.mkdirs(sftp, str(Path(rp).parent).replace('\\', '/'))
                    need = True
                    try:
                        need = sftp.stat(rp).st_size != lp.stat().st_size
                    except OSError:
                        pass
                    if need:
                        sftp.put(str(lp), rp)
                    print(f'[corners上传 {node} {idx}/{len(files)}] {rel}', flush=True)
            remote_exec(cli, f'cd {shlex.quote(REMOTE_CORNERS)} && python3 -B run_fluent_batch.py --all-mach --check')
            # 直接启动 workers（6002 在 limit6 完成后启动；3389 在 limit6 完成后启动，或通过命令行控制）
            launch_code = f"""import subprocess, pathlib, json, os
r=pathlib.Path({REMOTE_CORNERS!r}); (r/'results_analysis').mkdir(exist_ok=True)
env=os.environ.copy(); env.pop('MA37B_SSH_PASSWORD', None)
env['FLUENT_BIN']={cfg['fluent_bin']!r}
env['PATH']={str(Path(cfg['fluent_bin']).parent)!r}+os.pathsep+env.get('PATH','')
if {cfg.get('license_server')!r}: env['ANSYSLMD_LICENSE_FILE']={cfg.get('license_server')!r}
launched=[]
for w in {spec['workers']!r}:
    wi=w['worker']; logp=r/'results_analysis'/('worker_%s_%d.log'%({node!r},wi))
    with logp.open('ab') as lf:
        p=subprocess.Popen(['nohup','python3','-u',str(r/'run_ma37b_rt_node_worker.py'),
                            '--node',{node!r},'--worker',str(wi)],
                           cwd=str(r), env=env, stdin=subprocess.DEVNULL, stdout=lf,
                           stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    launched.append(dict(worker=wi, pid=p.pid, nproc=w['nproc']))
print(json.dumps(launched))
"""
            workers_out = json.loads(remote_py(cli, launch_code))
            results.append(dict(node=node, cases=len(selected_cases), meshes=len(spec['meshes']), workers=workers_out))
        finally:
            cli.close()
    save(REPAIR_FLUENT / 'results_analysis/corners_launch.json', dict(status='LAUNCHED', nodes=results))
    return results


def corners_fluent_status():
    secret = get_ssh_password()
    out = {}
    for node in ALLOWED_NODES:
        cli = ssh_connect(node, secret)
        try:
            code = f"""import json, pathlib, subprocess
r=pathlib.Path({REMOTE_CORNERS!r})
states={{p.name: json.loads(p.read_text()) for p in (r/'results_analysis').glob('worker_*.json')}} if (r/'results_analysis').is_dir() else {{}}
counts={{}}
for cr in r.rglob('case_result.json'):
    try:
        st=json.loads(cr.read_text()).get('status','?')
        counts[st]=counts.get(st,0)+1
    except Exception:
        pass
ps=subprocess.getoutput("ps -eo pid,pcpu,etime,comm | grep -E 'run_ma37b_rt_node|fluent_mpi' | grep -v grep | head -n 20")
print(json.dumps(dict(states=states, case_status_counts=counts, procs=ps), ensure_ascii=False))
"""
            out[node] = json.loads(remote_py(cli, code))
        finally:
            cli.close()
    save(REPAIR_FLUENT / 'results_analysis/corners_status.json', out)
    return out


def corners_fluent_extract():
    secret = get_ssh_password()
    root = REPAIR_FLUENT / 'corners120'
    out_dir = root / 'results_analysis'
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for node in ALLOWED_NODES:
        cli = ssh_connect(node, secret)
        try:
            code = f"""import os, sys, json, pathlib, fcntl
r=pathlib.Path({REMOTE_CORNERS!r}); os.chdir(str(r)); sys.path.insert(0, str(r))
import run_fluent_batch as batch
with (r/batch.MANIFEST).open(encoding='utf-8') as stream:
    fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
    cases=json.load(stream)['cases']
    batch.export_results(cases, {{c['case_id'] for c in cases}}, 0.)
print(json.dumps(dict(node={node!r}, cases=len(cases))))
"""
            info = json.loads(remote_py(cli, code).splitlines()[-1])
            target = out_dir / ('node_' + node)
            target.mkdir(exist_ok=True)
            with cli.open_sftp() as sftp:
                for name in sftp.listdir(REMOTE_CORNERS + '/results_analysis'):
                    if name.endswith(('.csv', '.json')):
                        sftp.get(REMOTE_CORNERS + '/results_analysis/' + name, str(target / name))
            results.append(info)
        finally:
            cli.close()
    return results


def merge_600():
    # 读取已更新的全收敛 480 例（含 6 例 limit6_rerun）
    ra = REPAIR_FLUENT / 'results_analysis'
    c480_path = ra / 'coefficients_480cases_converged.csv'
    m480_path = ra / 'model_coefficients_480cases_converged.csv'
    require(c480_path.is_file() and m480_path.is_file(), '缺少全收敛480例汇总表，请先执行 limit6-fetch')
    c_old = csv_rows(c480_path)
    m_old = csv_rows(m480_path)
    c_fields = list(c_old[0])
    m_fields = list(m_old[0])

    # 合并角点 120 例（双节点提取结果）
    corners_ra = REPAIR_FLUENT / 'corners120/results_analysis'
    c_new, m_new = [], []
    for node in ALLOWED_NODES:
        nd = corners_ra / ('node_' + node)
        c_matches = list(nd.glob(f'*_{SCOPE}_coefficients.csv'))
        m_matches = list(nd.glob(f'*_{SCOPE}_model_coefficients.csv'))
        require(len(c_matches) == 1 and len(m_matches) == 1, f'缺少节点 {node} 提取表')
        c_new.extend(csv_rows(c_matches[0]))
        m_new.extend(csv_rows(m_matches[0]))

    # 如果 corners 有补算覆盖结果（corners_limit_results/*.json），在此回填
    cr_dir = ra / 'corners_limit_results'
    if cr_dir.is_dir():
        c_new_map = {r['case_id']: r for r in c_new}
        for fp in cr_dir.glob('*.json'):
            payload = read(fp)
            if payload.get('final_status') == 'MONITOR_CONVERGED':
                fr = payload['final_result']
                r = c_new_map[payload['case_id']]
                r.update(
                    status='MONITOR_CONVERGED',
                    solver_profile=fr.get('solver_profile', r['solver_profile']),
                    iteration=fr['iteration'],
                    elapsed_seconds=fr['elapsed_seconds'],
                    max_scaled_residual=fr['max_scaled_residual'],
                    max_coefficient_range=fr['max_coefficient_range'],
                    min_courant=fr.get('min_courant', ''),
                    max_courant=fr.get('max_courant', ''),
                    stop_reason=fr.get('stop_reason', 'monitor'),
                    message='',
                    source_reuse=f'corners_limit_rerun/{payload["case_id"]}',
                )
                for col in ('FX_FRD_N', 'FY_FRD_N', 'FZ_FRD_N', 'MX_FRD_Nm', 'MY_FRD_Nm', 'MZ_FRD_Nm',
                            'CX', 'CY', 'CZ', 'Cl', 'Cm', 'Cn'):
                    r[col] = fr[col]
        groups_new = {}
        for r in c_new:
            groups_new.setdefault((int(r['geometry_id']), float(r['mach'])), {})[r['state']] = r
        for mr in m_new:
            key = (int(mr['geometry_id']), float(mr['mach']))
            _recompute_model_row_from_cases(mr, groups_new[key])

    require(len(c_new) == 120 and len(m_new) == 20, f'角点规模不符：{len(c_new)}/{len(m_new)}')
    s_map = {r['id']: r for r in samples_65()}
    c_all = []
    for r in c_old + c_new:
        row = {k: r.get(k, '') for k in c_fields}
        gid = int(row['geometry_id'])
        row['sample_use'] = '独立验证' if gid in VAL_IDS_20 else '拟合'
        for k in PARAMETERS:
            row[k] = s_map[gid][k]
        c_all.append(row)
    c_all.sort(key=lambda r: (float(r['mach']), r['sample_use'] != '拟合', int(r['geometry_id']), r['state']))
    for i, r in enumerate(c_all, 1):
        r['index'] = i

    m_all = []
    for r in m_old + m_new:
        row = {k: r.get(k, '') for k in m_fields}
        gid = int(row['geometry_id'])
        row['sample_use'] = '独立验证' if gid in VAL_IDS_20 else '拟合'
        for k in PARAMETERS:
            row[k] = s_map[gid][k]
        m_all.append(row)
    m_all.sort(key=lambda r: (float(r['mach']), r['sample_use'] != '拟合', int(r['geometry_id'])))

    counts = dict(Counter(r['status'] for r in c_all))
    require(len(c_all) == 600 and len({r['case_id'] for r in c_all}) == 600, '总工况须为600个独立算例')
    require(len(m_all) == 100, '模型系数须为100行（20构型×5马赫）')
    require(counts.get('ITERATION_LIMIT_SAVED', 0) == 0, f'仍有 ITERATION_LIMIT_SAVED：{counts}')
    require(counts.get('MONITOR_CONVERGED', 0) == 600, f'未达到 600/600 MONITOR_CONVERGED：{counts}')

    # 生成严格对齐列名的 server_case_status_600.csv
    st_fields = list(csv_rows(OLD_FLUENT / 'results_analysis/server_case_status.csv')[0])
    old_st = {r['case_id']: r for r in csv_rows(OLD_FLUENT / 'results_analysis/server_case_status.csv')}
    c_split = read(REPAIR_FLUENT / 'corners120/node_split_manifest.json')['nodes']
    corner_owner = {cid: node for node, sp in c_split.items() for w in sp['workers'] for cid in w['case_ids']}
    limit_owner = {x['case_id']: x['node'] for x in LIMIT6_PLAN}
    st_rows = []
    for r in c_all:
        cid = r['case_id']
        if cid in limit_owner:
            node = limit_owner[cid]
        elif cid in corner_owner:
            node = corner_owner[cid]
        elif cid in old_st:
            node = old_st[cid]['node']
        else:
            node = 'reused_M00_knee'
        st_rows.append(dict(
            node=node,
            case_id=cid,
            geometry_id=r['geometry_id'],
            mach=r['mach'],
            state=r['state'],
            status=r['status'],
            iteration=r['iteration'],
            fmg='off' if str(r.get('solver_profile', '')).endswith('_no_fmg') else 'on',
            fmg_off_attempted=str(r.get('solver_profile', '')).endswith('_no_fmg'),
            retry_queued=(cid in limit_owner),
            elapsed_seconds=r['elapsed_seconds'],
            work=r['run_directory'],
        ))

    # 生成 cases_manifest_600.json（cases 含非 M00 的 570 例，另注 M00 复用 30 例，合计 600）
    old_manifest = read(OLD_FLUENT / 'cases_manifest.json')['cases']
    new_manifest = read(REPAIR_FLUENT / 'corners120/cases_manifest.json')['cases']
    for c in new_manifest:
        c['sample_use'] = '拟合'
    combined_570 = old_manifest + new_manifest
    for i, c in enumerate(combined_570, 1):
        c['index'] = i
    require(len(combined_570) == 570 and len({c['case_id'] for c in combined_570}) == 570, '非M00清单须为570例')
    manifest_600 = dict(
        mesh_unit='mm',
        coefficient_frame='FRD',
        total_cases=600,
        non_m00_cases=570,
        m00_reused_cases=30,
        fit_ids=FIT_IDS_20,
        val_ids=VAL_IDS_20,
        cases=combined_570,
    )

    _write_csv_fields(ra / 'coefficients_600cases.csv', c_fields, c_all)
    _write_csv_fields(ra / 'model_coefficients_600cases.csv', m_fields, m_all)
    _write_csv_fields(ra / 'server_case_status_600.csv', st_fields, st_rows)
    save(ra / 'cases_manifest_600.json', manifest_600)
    summary = dict(
        status='ALL_600_CONVERGED',
        total_cases=600,
        non_m00_cases=570,
        m00_reused_cases=30,
        model_rows=100,
        fit_ids=FIT_IDS_20,
        val_ids=VAL_IDS_20,
        counts=counts,
        iteration_limit_saved=0,
        monitor_converged=600,
    )
    save(ra / 'analysis_summary.json', summary)
    return summary


# =====================================================================
# Part 3: Phase 3 新采用构型 G1-G6 60例隔离原生回代（严禁使用6001）
# =====================================================================
BACKSUB_ROOT = DATA / 'MA37B_RT_Morph_Ch3_Repair_Backsub_Validation'
BACKSUB_FLUENT = DATA / 'MA37B_RT_Morph_Ch3_Repair_Backsub_Fluent_60cases'
BACKSUB_ANALYSIS = BACKSUB_FLUENT / 'results_analysis'
BACKSUB_VAL_ANALYSIS = BACKSUB_ROOT / 'results_analysis'
BACKSUB_REMOTE = '/home/panx/Documents/MA37B_RT_Morph_Ch3_Repair_Backsub_60cases'
BACKSUB_ASSIGNMENT = {
    '3389': [
        (56, ((1, 0.6), (1, 1.4))),
        (56, ((1, 4.0), (1, 8.0))),
        (56, ((1, 12.0), (2, 0.6))),
        (56, ((3, 1.4), (4, 4.0))),
    ],
    '6002': [
        (68, ((5, 8.0), (6, 12.0))),
    ],
}


def _backsub_module():
    import run_ma37b_rt_morph_knee_backsubstitution as mb
    return mb


@contextmanager
def isolated_backsub():
    mb = _backsub_module()
    doe61.local_modules()
    p, package = doe61.p, doe61.package
    old_mb = {k: getattr(mb, k) for k in ('ROOT', 'FLUENT', 'ANALYSIS', 'REMOTE', 'NODES', 'ASSIGNMENT')}
    nodes_2 = {
        '3389': dict(fluent_bin=NODE_CFG['3389']['fluent_bin'], remote_root=BACKSUB_REMOTE),
        '6002': dict(fluent_bin=NODE_CFG['6002']['fluent_bin'], remote_root=BACKSUB_REMOTE,
                     license_server=NODE_CFG['6002']['license_server']),
    }
    mb.ROOT = BACKSUB_ROOT
    mb.FLUENT = BACKSUB_FLUENT
    mb.ANALYSIS = BACKSUB_VAL_ANALYSIS
    mb.REMOTE = BACKSUB_REMOTE
    mb.NODES = nodes_2
    mb.ASSIGNMENT = BACKSUB_ASSIGNMENT
    mb.p = p
    mb.package = package
    original_config = p.config
    original_flights = p.flight_cases
    original_plan = p.plan_projects
    original_fastpanel = p.prepare_fastpanel
    _, points = mb.adopted()
    allowed = {(r['geometry_id'], r['Mach']) for r in points}

    def flight_cases(shape, point=None):
        return [r for r in original_flights(shape, point) if (shape['id'], r['mach']) in allowed]

    def plan_projects(surfaces, cases, template):
        short = [dict(s, name='G%d_%s' % (s['id'], s['variant']),
                      folder=(BACKSUB_ROOT / 'Delta' if s['variant'] != 'Zero' else BACKSUB_ROOT)
                      / ('G%d_%s' % (s['id'], s['variant'])))
                 for s in surfaces]
        return original_plan(short, {s['name']: cases[old['name']] for old, s in zip(surfaces, short)}, template)

    def prepare_fastpanel(only_shape_ids=None):
        adapted = doe61.reuse.specialize(original_fastpanel, [
            ("path=FAST/shape['name']/(shape['name']+'_FastPanel.cbaero')",
             "path=FAST/('G%d'%shape['id'])/('G%d_FastPanel.cbaero'%shape['id'])")])
        return adapted(only_shape_ids=only_shape_ids)

    def backsub_split(cases):
        require(len(cases) == len({c['case_id'] for c in cases}) == 60, '须有60个独立工况')
        groups = {}
        for c in cases:
            groups.setdefault((c['geometry_id'], c['mach']), []).append(c)
        expected = {g for workers in BACKSUB_ASSIGNMENT.values() for _, pairs in workers for g in pairs}
        require(set(groups) == expected and all({c['state'] for c in g} ==
                {'REF', 'ALPHA_p5', 'BETA_p5', 'DE_p15', 'DA_p10', 'DR_p15'} and len(g) == 6
                for g in groups.values()), '10个六状态组不完整')
        nodes = {}
        assigned = []
        for node, workers in BACKSUB_ASSIGNMENT.items():
            queues = []
            for i, (cores, pairs) in enumerate(workers):
                ids = [c['case_id'] for pair in pairs for c in groups[pair]]
                queues.append(dict(worker=i, name='worker_%s_%s' % (node, chr(97 + i)), nproc=cores, case_ids=ids))
                assigned.extend(ids)
            selected = [c for c in cases if c['case_id'] in {v for q in queues for v in q['case_ids']}]
            nodes[node] = dict(**nodes_2[node], cases=len(selected), workers=queues,
                               geometry_ids=sorted({c['geometry_id'] for c in selected}),
                               meshes=sorted({c['mesh'] for c in selected}))
        require(len(assigned) == len(set(assigned)) == 60, '工况重复或遗漏')
        return dict(nodes=nodes)

    changes = [
        (p, dict(ROOT=BACKSUB_ROOT, DELTA=BACKSUB_ROOT / 'Delta', FAST=BACKSUB_ROOT / 'FastPanel',
                 FLUENT=BACKSUB_FLUENT, FIT=(), VALIDATION=tuple(range(1, 7)),
                 shapes=mb.shapes, mass_state=mb.mass_state, flight_cases=flight_cases,
                 plan_projects=plan_projects, prepare_fastpanel=prepare_fastpanel,
                 config=lambda: dict(original_config(), root=str(BACKSUB_ROOT),
                                     fixed_body=doe61.frozen()['x_g_star_mm']))),
        (doe61, dict(ROOT=BACKSUB_ROOT, FLUENT=BACKSUB_FLUENT, shapes=mb.shapes)),
        (package, dict(
            build_plan=doe61.reuse.specialize(package.build_plan, [
                ('len(cases)!=480', 'len(cases)!=60'),
                ('len(geometries)!=64', 'len(geometries)!=24'),
                ('480例/64网格', '60例/24网格'),
            ]),
            split_manifest=backsub_split,
        )),
    ]
    old = [(m, {k: getattr(m, k) for k in u}) for m, u in changes]
    try:
        for m, u in changes:
            for k, v in u.items():
                setattr(m, k, v)
        yield mb
    finally:
        for m, vals in reversed(old):
            for k, v in vals.items():
                setattr(m, k, v)
        for k, v in old_mb.items():
            setattr(mb, k, v)


def _backsub_mass_one(sid):
    with isolated_backsub() as mb:
        shape = mb.shapes()[sid]
        return doe61.prepare_mass_one(shape)


def backsub_local(structure_workers=3, cbaero_workers=8):
    import numpy as np
    BACKSUB_VAL_ANALYSIS.mkdir(parents=True, exist_ok=True)
    BACKSUB_ANALYSIS.mkdir(parents=True, exist_ok=True)
    with isolated_backsub() as mb:
        _, pts = mb.adopted()
        print('[Backsub] adopted G1-G6 full precision:',
              [(r['geometry_id'], r['Mach'], r['x_m']) for r in pts], flush=True)
        # 1. Sculptor 6 构型 x (Zero + 4 Delta) = 30 表面
        mb.geometry()
        # 2. 锁定质量结构映射（spawn 安全调用本模块 _backsub_mass_one）
        with ProcessPoolExecutor(max_workers=structure_workers) as pool:
            for v in pool.map(_backsub_mass_one, range(1, 7)):
                print('[Backsub结构完成] G%d %.9f kg wing_tail_rudder_failed=%d' % (
                    v['shape_id'], v['mass_kg'], v['containment']['wing_tail_rudder_failed_samples']), flush=True)
        rows, validations = [], []
        for s in mb.shapes():
            v = doe61.prepare_mass_one(s)
            require(v['containment']['wing_tail_rudder_failed_samples'] == 0, '翼尾舵包容失败：G%d' % s['id'])
            identity = mb.structure_identity(v['source_bdf'], s['folder'] / 'structure/structure.bdf')
            I = v['inertia_cg_components_kg_m2']
            tensor = np.array([[I[0], -I[3], -I[4]], [-I[3], I[1], -I[5]], [-I[4], -I[5], I[2]]])
            require(np.linalg.eigvalsh(tensor).min() > 0, '裸惯量非SPD')
            save(BACKSUB_VAL_ANALYSIS / ('G%d_structure_validation.json' % s['id']),
                 dict(native=v, identity=identity, minimum_inertia_eigenvalue=float(np.linalg.eigvalsh(tensor).min())))
            validations.append(dict(
                geometry_id=s['id'],
                bare_mass_error_kg=v['mass_kg'] - BARE_MASS_EXPECTED,
                minimum_inertia_eigenvalue=float(np.linalg.eigvalsh(tensor).min()),
                full_containment_status=v['containment']['full_containment_status'],
                wing_tail_rudder_failed_samples=v['containment']['wing_tail_rudder_failed_samples'],
                inherited_fuselage_failed_samples=v['containment']['inherited_fuselage_failed_samples'],
                hardware_identity=identity['status'],
                maximum_element_mass_relative_error=v['reference_element_mass_max_relative_error'],
            ))
            state = mb.mass_state(s)
            rows.append(dict(
                shape_id=s['id'],
                **dict(zip(doe61.p.base.BODY_COLUMNS, s['parameters'])),
                **{k: s['values']['L_' + k] for k in PARAMETERS},
                **{k: state[k] for k in ('bare_mass_kg', 'nonstructural_mass_kg', 'total_mass_kg')},
                **dict(zip(('cg_x_m', 'cg_y_m', 'cg_z_m'), state['cg_basic_m'])),
                **dict(zip(('Ixx_kg_m2', 'Iyy_kg_m2', 'Izz_kg_m2', 'Ixy_kg_m2', 'Ixz_kg_m2', 'Iyz_kg_m2'), I)),
            ))
        mb.write_csv(BACKSUB_VAL_ANALYSIS / 'structure_mass_properties.csv', rows)
        mb.write_csv(BACKSUB_VAL_ANALYSIS / 'structure_validation_summary.csv', validations)
        # 3. CBAERO Zero/Delta + FastPanel (10 groups)
        mb.coefficients(cbaero_workers)
        # 4. Pointwise 24 meshes + 60 prepared journals
        split = mb.prepare_package()
        # 同步轻量化汇总表至 BACKSUB_ANALYSIS 方便 Phase 4 读取
        for fn in ('structure_mass_properties.csv', 'structure_validation_summary.csv',
                   'reference_points.csv', 'cbaero_model_coefficients.csv',
                   'node_split_manifest.json', 'pointwise_validation.json', 'pointwise_mesh_summary.csv'):
            shutil.copy2(str(BACKSUB_VAL_ANALYSIS / fn), str(BACKSUB_ANALYSIS / fn))
        return dict(status='PASS', geometries=6, surfaces=30, operating_pairs=10,
                    meshes=24, cases=60, split_nodes=list(split['nodes']))


def backsub_deploy():
    secret = get_ssh_password()
    cases = read(BACKSUB_FLUENT / 'cases_manifest.json')['cases']
    split = read(BACKSUB_FLUENT / 'node_split_manifest.json')
    require(set(split['nodes']) == set(ALLOWED_NODES), '严禁包含非3389/6002节点')
    by_id = {c['case_id']: c for c in cases}
    common = ('node_split_manifest.json', 'run_fluent_batch.py', 'fluent_case.jou.in',
              'watch_and_launch_fluent.py', 'run_ma37b_rt_node_worker.py')
    results = []
    for node in ALLOWED_NODES:
        spec = split['nodes'][node]
        cfg = NODE_CFG[node]
        selected = [dict(by_id[cid], index=i)
                    for i, cid in enumerate([cid for w in spec['workers'] for cid in w['case_ids']], 1)]
        files = list(common) + sorted(spec['meshes'])
        cli = ssh_connect(node, secret)
        try:
            remote_py(cli, f"import pathlib; pathlib.Path({BACKSUB_REMOTE!r}).mkdir(parents=True, exist_ok=True)")
            with cli.open_sftp() as sftp:
                with sftp.open(BACKSUB_REMOTE + '/cases_manifest.json', 'wb') as f:
                    f.write(json.dumps(dict(mesh_unit='mm', coefficient_frame='FRD', cases=selected),
                                       ensure_ascii=False, indent=2).encode('utf-8'))
                for idx, rel in enumerate(files, 1):
                    lp, rp = BACKSUB_FLUENT / rel, BACKSUB_REMOTE + '/' + rel
                    doe61.reuse.deploy.mkdirs(sftp, str(Path(rp).parent).replace('\\', '/'))
                    try:
                        need = sftp.stat(rp).st_size != lp.stat().st_size
                    except OSError:
                        need = True
                    if need:
                        sftp.put(str(lp), rp)
                    print(f'[backsub上传 {node} {idx}/{len(files)}] {rel}', flush=True)
            remote_exec(cli, f'cd {shlex.quote(BACKSUB_REMOTE)} && python3 -B run_fluent_batch.py --all-mach --check')
            launch_code = f"""import subprocess, pathlib, json, os
r=pathlib.Path({BACKSUB_REMOTE!r}); (r/'results_analysis').mkdir(exist_ok=True)
env=os.environ.copy(); env.pop('MA37B_SSH_PASSWORD', None)
env['FLUENT_BIN']={cfg['fluent_bin']!r}
env['PATH']={str(Path(cfg['fluent_bin']).parent)!r}+os.pathsep+env.get('PATH','')
if {cfg.get('license_server')!r}: env['ANSYSLMD_LICENSE_FILE']={cfg.get('license_server')!r}
out=[]
for w in {spec['workers']!r}:
    wi=w['worker']; logp=r/'results_analysis'/(w['name']+'.log')
    with logp.open('ab') as lf:
        p=subprocess.Popen(['nohup','python3','-u',str(r/'run_ma37b_rt_node_worker.py'),
                            '--node',{node!r},'--worker',str(wi)],
                           cwd=str(r), env=env, stdin=subprocess.DEVNULL, stdout=lf,
                           stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
    out.append(dict(worker=wi, name=w['name'], pid=p.pid, nproc=w['nproc'], cases=len(w['case_ids'])))
print(json.dumps(out))
"""
            launched = json.loads(remote_py(cli, launch_code))
            results.append(dict(node=node, cases=len(selected), meshes=len(spec['meshes']), workers=launched))
        finally:
            cli.close()
    save(BACKSUB_ANALYSIS / 'remote_launch_status.json', dict(status='LAUNCHED', nodes=results))
    return results


def backsub_status():
    secret = get_ssh_password()
    out = {}
    for node in ALLOWED_NODES:
        cli = ssh_connect(node, secret)
        try:
            code = f"""import json, pathlib
r=pathlib.Path({BACKSUB_REMOTE!r})
counts={{}}; nonconv=[]; high_res=[]
for cr in r.rglob('case_result.json'):
    if 'solver_attempts' in str(cr): continue
    try:
        d=json.loads(cr.read_text()); st=d.get('status','?')
        counts[st]=counts.get(st,0)+1
        cid=d.get('case',{{}}).get('case_id', cr.parent.name)
        mr=d.get('max_scaled_residual')
        if st!='MONITOR_CONVERGED':
            nonconv.append((cid, st, d.get('iteration'), d.get('max_coefficient_range'), mr))
        elif mr is not None and mr > 0.1:
            high_res.append((cid, d.get('iteration'), round(mr,4)))
    except Exception: pass
ra=r/'results_analysis'
states={{p.name: json.loads(p.read_text()) for p in sorted(ra.glob('worker_*.json'))}} if ra.is_dir() else {{}}
logs={{p.name: p.read_text(errors='replace').splitlines()[-1][:160] for p in sorted(ra.glob('worker_*.log')) if p.read_text(errors='replace').splitlines()}} if ra.is_dir() else {{}}
print(json.dumps(dict(counts=counts, nonconv=nonconv, high_res=high_res, states=states, logs=logs), ensure_ascii=False))
"""
            out[node] = json.loads(remote_py(cli, code))
        finally:
            cli.close()
    save(BACKSUB_ANALYSIS / 'remote_status.json', out)
    return out


def backsub_collect():
    secret = get_ssh_password()
    with isolated_backsub() as mb:
        split = read(BACKSUB_FLUENT / 'node_split_manifest.json')
        all_rows, all_models, transfers = [], [], []
        for node in ALLOWED_NODES:
            cli = ssh_connect(node, secret)
            try:
                code = f"""import pathlib, os, sys, json, hashlib, fcntl
r=pathlib.Path({BACKSUB_REMOTE!r}); os.chdir(str(r)); sys.path.insert(0, str(r))
import run_fluent_batch as b
with (r/b.MANIFEST).open(encoding='utf-8') as stream:
    fcntl.flock(stream.fileno(), fcntl.LOCK_SH)
    cases=json.load(stream)['cases']
    b.export_results(cases, {{c['case_id'] for c in cases}}, 0.)
files=[]
for p in (r/'results_analysis').iterdir():
    if p.name.startswith({BACKSUB_FLUENT.name+'_'!r}) and p.suffix in ('.csv', '.json'):
        files.append(dict(name=p.name, size=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
print(json.dumps(files))
"""
                files = json.loads(remote_py(cli, code).splitlines()[-1])
                target = BACKSUB_ANALYSIS / ('node_' + node)
                target.mkdir(parents=True, exist_ok=True)
                with cli.open_sftp() as sftp:
                    for f in files:
                        lp = target / f['name']
                        sftp.get(BACKSUB_REMOTE + '/results_analysis/' + f['name'], str(lp))
                        require(lp.stat().st_size == f['size'] and doe61.sha(lp) == f['sha256'], '下载SHA256不符')
                        transfers.append(dict(node=node, **f))
                c_f = next(target.glob('*_coefficients.csv'))
                m_f = next(target.glob('*_model_coefficients.csv'))
                all_rows.extend(csv_rows(c_f))
                all_models.extend(csv_rows(m_f))
            finally:
                cli.close()
        # 应用隔离续算结果（limit1_results/*.json，如 G2 Ma=0.6 DE_p15）
        lr_dir = BACKSUB_ANALYSIS / 'limit1_results'
        if lr_dir.is_dir():
            row_map = {r['case_id']: r for r in all_rows}
            touched_groups = set()
            for fp in sorted(lr_dir.glob('*.json')):
                payload = read(fp)
                if payload.get('final_status') != 'MONITOR_CONVERGED':
                    continue
                cid = payload['case_id']
                r = row_map[cid]
                fr = payload.get('final_result', payload)
                cont_prof = fr.get('solver_profile', '')
                r.update(
                    status='MONITOR_CONVERGED',
                    iteration=fr['iteration'],
                    elapsed_seconds=fr['elapsed_seconds'],
                    max_scaled_residual=fr['max_scaled_residual'],
                    max_coefficient_range=fr['max_coefficient_range'],
                    min_courant=fr.get('min_courant', r.get('min_courant', '')),
                    max_courant=fr.get('max_courant', r.get('max_courant', '')),
                    stop_reason=fr.get('stop_reason', 'monitor'),
                    message=f'limit1_rerun/{cid}/{cont_prof}' if cont_prof else f'limit1_rerun/{cid}',
                )
                if 'source_reuse' in r:
                    r['source_reuse'] = r['message']
                for col in ('FX_FRD_N', 'FY_FRD_N', 'FZ_FRD_N', 'MX_FRD_Nm', 'MY_FRD_Nm', 'MZ_FRD_Nm',
                            'CX', 'CY', 'CZ', 'Cl', 'Cm', 'Cn'):
                    r[col] = fr[col]
                touched_groups.add((int(r['geometry_id']), float(r['mach'])))
            if touched_groups:
                groups = {}
                for r in all_rows:
                    groups.setdefault((int(r['geometry_id']), float(r['mach'])), {})[r['state']] = r
                for mr in all_models:
                    key = (int(mr['geometry_id']), float(mr['mach']))
                    if key in touched_groups:
                        _recompute_model_row_from_cases(mr, groups[key])
        limits = mb.iteration_limits(all_rows, split)
        require(not limits, f'仍有 ITERATION_LIMIT_SAVED 算例：{limits}')
        require(all(r['status'] == 'MONITOR_CONVERGED' and float(r['max_coefficient_range']) <= 1e-4 for r in all_rows),
                '存在未达到 MONITOR_CONVERGED 或监控窗口超限的算例')
        mb.write_csv(BACKSUB_ANALYSIS / 'iteration_limit_cases_by_node.csv', limits, mb.LIMIT_FIELDS)
        mb.validate_models(all_models, all_rows, read(BACKSUB_FLUENT / 'cases_manifest.json')['cases'])
        references = {(int(r['geometry_id']), float(r['mach'])): r for r in all_rows if r['state'] == 'REF'}
        for m in all_models:
            ref = references[int(m['geometry_id']), float(m['mach'])]
            m.update({k: ref[k] for k in ('sref_m2', 'cref_m', 'bref_m', 'q_pa', 'velocity_m_s',
                                          'moment_ref_X_BASIC_m', 'moment_ref_Y_BASIC_m', 'moment_ref_Z_BASIC_m')})
        mb.write_csv(BACKSUB_ANALYSIS / 'native_coefficients.csv', all_rows)
        mb.write_csv(BACKSUB_ANALYSIS / 'native_model_coefficients.csv', all_models)
        # 校验 G6 vs shape_id=31 Ma=12 一致性
        g6_row = next(m for m in all_models if int(m['geometry_id']) == 6 and float(m['mach']) == 12.0)
        m600 = csv_rows(REPAIR_FLUENT / 'results_analysis/model_coefficients_600cases.csv')
        s31_row = next(m for m in m600 if int(m['geometry_id']) == 31 and float(m['mach']) == 12.0)
        g6_cmp = {k: dict(G6=float(g6_row[k]), shape31=float(s31_row[k]),
                          abs_diff=abs(float(g6_row[k]) - float(s31_row[k])))
                  for k in ('CX0', 'CZ0', 'Cm0', 'CZ_alpha_per_rad', 'Cm_alpha_per_rad',
                            'CY_beta_per_rad', 'Cl_beta_per_rad', 'Cn_beta_per_rad',
                            'Cm_delta_e_per_rad', 'Cl_delta_a_per_rad', 'Cn_dr_per_rad')}
        summary = dict(
            iteration_limit_cases=limits,
            transfers=transfers,
            counts=dict(Counter(r['status'] for r in all_rows)),
            validated=True,
            cases=60,
            model_groups=10,
            model_sha256=doe61.sha(BACKSUB_ANALYSIS / 'native_model_coefficients.csv'),
            g6_vs_shape31_ma12=g6_cmp,
        )
        save(BACKSUB_ANALYSIS / 'collection_summary.json', summary)
        save(BACKSUB_VAL_ANALYSIS / 'collection_summary.json', summary)
        shutil.copy2(str(BACKSUB_ANALYSIS / 'native_model_coefficients.csv'),
                     str(BACKSUB_VAL_ANALYSIS / 'native_model_coefficients.csv'))
        return summary


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=(
        'limit6-stage', 'limit6-status', 'limit6-fetch',
        'corners-geom', 'corners-mass', 'corners-aero',
        'corners-fluent-prepare', 'corners-fluent-deploy', 'corners-fluent-status', 'corners-fluent-extract',
        'merge-600',
        'backsub-local', 'backsub-deploy', 'backsub-status', 'backsub-collect',
        'selftest',
    ))
    cli.add_argument('--cbaero-workers', type=int, default=8)
    cli.add_argument('--structure-workers', type=int, default=4)
    cli.add_argument('--run', action='store_true')
    return cli


def selftest():
    ast.parse(LIMIT6_WORKER_SOURCE, feature_version=(3, 8))
    require(len(CORNER_SPECS) == 4 and len(samples_65()) == 65, '65样本自检失败')
    require(len(FIT_IDS_20) == 16 and len(VAL_IDS_20) == 4 and not (set(FIT_IDS_20) & set(VAL_IDS_20)), '集合划分自检失败')
    require(all(x['node'] in ALLOWED_NODES for x in LIMIT6_PLAN), '发现禁用节点')
    print(json.dumps(dict(selftest='PASS', corner_ids=CORNER_IDS, limit6=len(LIMIT6_PLAN), allowed_nodes=ALLOWED_NODES)))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    if args.stage == 'selftest':
        return selftest()
    if not args.run:
        print(json.dumps(dict(stage=args.stage, dry_run=True, repair_doe=str(REPAIR_DOE),
                              repair_fluent=str(REPAIR_FLUENT), allowed_nodes=list(ALLOWED_NODES),
                              corner_ids=list(CORNER_IDS), limit6_cases=len(LIMIT6_PLAN)), ensure_ascii=False))
        return 0
    fn_map = {
        'limit6-stage': limit6_stage,
        'limit6-status': limit6_status,
        'limit6-fetch': limit6_fetch,
        'corners-geom': corners_geom,
        'corners-mass': lambda: corners_mass(args.structure_workers),
        'corners-aero': lambda: corners_aero(args.cbaero_workers),
        'corners-fluent-prepare': corners_fluent_prepare,
        'corners-fluent-deploy': corners_fluent_deploy,
        'corners-fluent-status': corners_fluent_status,
        'corners-fluent-extract': corners_fluent_extract,
        'merge-600': merge_600,
        'backsub-local': lambda: backsub_local(args.structure_workers, args.cbaero_workers),
        'backsub-deploy': backsub_deploy,
        'backsub-status': backsub_status,
        'backsub-collect': backsub_collect,
    }
    res = fn_map[args.stage]()
    print(json.dumps(dict(stage=args.stage, status='COMPLETED', result=res), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
