"""准备无动力 M00/M09 的24例新增 Fluent 工况和12例只读基准；默认零外部调用。"""
import argparse
from contextlib import contextmanager
import csv
import filecmp
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from DOE_Calcu_process import ma37b_fluent_multimach as fluent
from DOE_Calcu_process import prepare_ma37b_fluent_meshes as mesher

AERO = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
OUTPUT = AERO / 'MA37B_Unpowered_M09_Fluent_Validation'
KNEE = AERO / 'MA37B_Base_Knee_Validation'
BASE_FLUENT = AERO / 'MA37B_Base_Knee_Fluent_5Mach_5states'
MORPH_FLUENT = AERO / 'MA37B_Morph_Fluent_Validation'
SCREEN = AERO / 'MA37B_Morph_9pt_Screening'
SCULPTOR_SOURCE = AERO / 'sculptor/MA37B_Base_New'
SCREEN_ANALYSIS = PROJECT / 'output/MA37B_Morph_9pt_Screening/results_analysis'
RECOMMENDATION = PROJECT / 'output/MA37B_Morph_unpowered_unlock_prescreen/results_analysis/recommended_next_fluent_matrix.csv'
GUIDE = PROJECT / 'docs/ma37b_unpowered_m09_fluent_validation.md'
BODY = [-521.6359493701269, 16.90827800412832, -321.7924703273953]
MASS = 31535.26710577486
NAMES = {0: 'M00_ref', 9: 'M09_p40_2500_p30'}
STATES = {
    'REF': ('Zero', 0., 0., 0., 0.),
    'ALPHA_p5': ('Zero', 5., 0., 0., 0.),
    'BETA_p5': ('Zero', 0., 5., 0., 0.),
    'DE_p15': ('De_p15', 0., 0., 15., 0.),
    'DA_p10': ('Da_p10', 0., 0., 0., 10.),
    'DE_m15': ('De_m15', 0., 0., -15., 0.),
    'ALPHA_m2': ('Zero', -2., 0., 0., 0.),
    'ALPHA_p2': ('Zero', 2., 0., 0., 0.),
    'ALPHA_m2_DE_m15': ('De_m15', -2., 0., -15., 0.),
    'ALPHA_p2_DE_m15': ('De_m15', 2., 0., -15., 0.),
    'DE_m10': ('De_m10', 0., 0., -10., 0.),
    'DE_m20': ('De_m20', 0., 0., -20., 0.),
    'ALPHA_m2_DE_m20': ('De_m20', -2., 0., -20., 0.),
    'ALPHA_p2_DE_m20': ('De_m20', 2., 0., -20., 0.),
}
STANDARD = tuple(STATES)[:6]
ATMOSPHERE = ('flow_type', 'temperature_k', 'pressure_pa', 'density_kg_m3',
              'sound_speed_m_s', 'velocity_m_s', 'q_pa')
NUMERIC_INPUTS = ('mach', 'height_km', 'alpha_ref_deg', 'alpha_deg', 'delta_alpha_deg',
                  'beta_deg', 'delta_e_deg', 'delta_a_deg', 'left_aileron_deg', 'right_aileron_deg',
                  'mass_kg', 'load_factor', 'sref_m2', 'cref_m', 'bref_m',
                  'lhead_mm', 'hbody_mm', 'wbody_mm', *ATMOSPHERE[1:])
REUSE_EXTERNAL = 'REUSE_EXISTING_EXTERNAL'
REUSE_SURFACE = 'REUSE_EXISTING_SURFACE_NEW_POINTWISE'
NEW_SURFACE = 'NEW_SCULPTOR_AND_POINTWISE'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def equal_number(actual, expected, label):
    if not math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12):
        raise ValueError('数值不一致：'+label)


def protected_roots():
    return (KNEE, BASE_FLUENT, SCREEN, MORPH_FLUENT, SCULPTOR_SOURCE,
            PROJECT/'output/MA37B_Base_knee_backsubstitution', SCREEN_ANALYSIS.parent,
            RECOMMENDATION.parents[1], PROJECT/'output/MA37B_Morph_Fluent_Validation')


def source_snapshot():
    snapshot = {}
    for root in protected_roots():
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in root.rglob('*'):
            if path.is_file():
                try:
                    stream = path.open('rb')
                except PermissionError:
                    fingerprint = 'LOCKED_STAT_ONLY'
                    print('只读锁定文件，仅记录size/mtime_ns：'+str(path), flush=True)
                else:
                    digest = hashlib.sha256()
                    with stream:
                        for block in iter(lambda: stream.read(1024*1024), b''):
                            digest.update(block)
                    fingerprint = digest.digest()
                stat = path.stat()
                snapshot[str(path)] = (stat.st_size, stat.st_mtime_ns, fingerprint)
        print('只读来源快照：'+root.name, flush=True)
    return snapshot


def package_path(output, relative):
    path = output / relative
    if Path(relative).is_absolute() or not path.resolve().is_relative_to(output.resolve()):
        raise ValueError('包内路径越界：'+str(relative))
    return path


def guard_output(output):
    for source in protected_roots():
        if output.is_relative_to(source.resolve()) or source.resolve().is_relative_to(output):
            raise ValueError('输出目录与只读来源重叠')
    if output.exists():
        for path in output.rglob('*'):
            if path.is_symlink():
                raise ValueError('包内不允许符号链接：'+str(path))
            if (path.name in {'case_result.json', 'forces_moments.out', 'fluent.log', 'fluent.trn'}
                    or path.name.startswith('solution.') or path.name == '.validation_sequence.lock'):
                raise FileExistsError('已有服务器求解现场，不覆盖准备包：'+str(path))


def surface_source(sid, variant):
    stem = 'MA37B_Base_Knee' if sid == 0 else NAMES[sid]
    if variant != 'Zero':
        stem += '_'+variant
    folder = KNEE/variant if sid == 0 else SCREEN/NAMES[sid]
    if sid != 0 and variant != 'Zero':
        folder /= variant
    return folder/(stem+'.cas')


def make_case(alpha, atmosphere, sid, mach, state, batch, index):
    point = next(p for p in alpha[sid] if p['mach'] == mach)
    old = atmosphere[mach]
    for key in ('height_km', 'load_factor', 'mass_kg'):
        equal_number(point[key], old[key], key)
    equal_number(point['mass_kg'], MASS, '裸结构质量')
    for key, other in (('rho', 'density_kg_m3'), ('sound_speed', 'sound_speed_m_s')):
        equal_number(point[key], old[other], key)
    equal_number(point['q_kpa']*1000, old['q_pa'], 'q_pa')
    variant, daoa, beta, de, da = STATES[state]
    a, b = math.radians(point['alpha_deg']+daoa), math.radians(beta)
    name = NAMES[sid]
    return dict(index=index, geometry_id=sid, morph_case=name, batch=batch, state=state,
        case_id=f"MA37B_Fluent_{sid}_Ma{fluent.mach_tag(mach)}_{state}",
        sample_use='无动力成对Fluent验证', stage=f'batch_{batch}',
        variant=variant, mesh=f'{name}/{variant}/{name}_{variant}_external.cas',
        lhead_mm=BODY[0], hbody_mm=BODY[1], wbody_mm=BODY[2],
        m_wing_SF_deg=40. if sid == 9 else 0., m_wing_HL_mm=2500. if sid == 9 else 0.,
        tail_deg=30. if sid == 9 else 0.,
        height_km=point['height_km'], mach=mach, alpha_ref_deg=point['alpha_deg'],
        alpha_deg=point['alpha_deg']+daoa, delta_alpha_deg=daoa, beta_deg=beta,
        delta_e_deg=de, delta_a_deg=da, left_aileron_deg=da, right_aileron_deg=-da,
        mass_kg=point['mass_kg'], load_factor=point['load_factor'],
        sref_m2=point['sref'], cref_m=point['cref'], bref_m=point['bref'],
        moment_origin_basic_m=point['cg_m'],
        flow_direction_basic=[math.cos(a)*math.cos(b), -math.sin(b), math.sin(a)*math.cos(b)],
        **{key: old[key] for key in ATMOSPHERE})


def build_plan(alpha, atmosphere):
    specs = [(9, m, s, 1) for m in (1.4, 4.) for s in STANDARD]
    specs += [(9, 4., 'ALPHA_m2', 2), (9, 4., 'ALPHA_m2_DE_m15', 2),
              (9, 1.4, 'ALPHA_p2', 2), (9, 1.4, 'ALPHA_p2_DE_m15', 2),
              (0, 4., 'ALPHA_m2', 2), (0, 4., 'ALPHA_m2_DE_m20', 2),
              (0, 4., 'DE_m10', 2), (0, 4., 'DE_m20', 2),
              (0, 4., 'ALPHA_p2', 2), (0, 4., 'ALPHA_p2_DE_m20', 2),
              (0, 1.4, 'DE_m20', 2), (0, 1.4, 'ALPHA_p2_DE_m15', 2)]
    cases = [make_case(alpha, atmosphere, sid, mach, state, batch, i)
             for i, (sid, mach, state, batch) in enumerate(specs, 1)]
    geometries = []
    for sid, variants in ((0, ('Zero', 'De_m15', 'De_m10', 'De_m20')),
                          (9, ('Zero', 'De_p15', 'De_m15', 'Da_p10'))):
        for variant in variants:
            name = NAMES[sid]
            action = REUSE_SURFACE if sid == 9 else NEW_SURFACE if variant in ('De_m10', 'De_m20') else REUSE_EXTERNAL
            stem = f'{name}_{variant}'
            item = dict(geometry_id=sid, morph_case=name, variant=variant, surface_action=action,
                        surface_mesh=f'{name}/{variant}/{stem}.cas',
                        mesh=f'{name}/{variant}/{stem}_external.cas',
                        pointwise_log=f'results_analysis/{stem}_external.pointwise.log',
                        source_cas=str(surface_source(sid, variant)) if action != NEW_SURFACE else None)
            if action == REUSE_EXTERNAL:
                item.update(source_external_mesh=str(MORPH_FLUENT/item['mesh']),
                            source_pointwise_log=str(MORPH_FLUENT/item['pointwise_log']))
            geometries.append(item)
    if len({c['case_id'] for c in cases}) != 24 or len({c['mesh'] for c in cases}) != 8:
        raise ValueError('工况或网格数量不符合24/8设计')
    return cases, geometries


def load_inputs():
    freeze = read_json(PROJECT/'output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json')
    expected = dict(status='ADOPTED_DISCRETE_BASELINE', parameters_mm=BODY, mass_struct_kg=MASS,
                    mass_ns_kg=4000., x_ns_m=7.35)
    if any(freeze.get(k) != v for k, v in expected.items()):
        raise ValueError('采用底座/质量布置发生变化')
    g = read_json(SCREEN_ANALYSIS/'geometry_9pt_summary.json')
    cb = read_json(SCREEN_ANALYSIS/'cbaero_9pt_summary.json')
    if g['status'] != 'GEOMETRY_9PT_PASS':
        raise ValueError('3A几何验收状态不一致')
    checks = [g['cases'][NAMES[9]]]
    checks += [cb['cases'][NAMES[9]]['meshes'][v] for v in ('De_p15', 'De_m15', 'Da_p10')]
    if any(c[k]['status'] != 'PASS' for c in checks for k in ('surface', 'mapping', 'oriented_area')):
        raise ValueError('M09的3A/3B表面尚未验收')
    recommendation = read_csv(RECOMMENDATION)
    selected = [r for r in recommendation if r['case'] in NAMES.values() and float(r['Mach']) in (1.4, 4.)]
    if len(selected) != 4 or any(r['status'] != 'RECOMMENDATION_ONLY_NOT_RUN' for r in selected):
        raise ValueError('方案B预筛来源不符合预期')
    alpha = {0: read_json(KNEE/'results_analysis/alpha_reference.json'),
             9: read_json(SCREEN/NAMES[9]/'alpha_reference.json')}
    atmosphere = {c['mach']: c for c in read_json(BASE_FLUENT/'cases_manifest.json')['cases']
                  if c['state'] == 'REF' and c['mach'] in (1.4, 4.)}
    for sid, mach, angle in ((0, 1.4, 3.063121083429576), (0, 4., 10.918559501382703),
                             (9, 1.4, 3.3984287467837766), (9, 4., 11.895358109318487)):
        equal_number(next(p['alpha_deg'] for p in alpha[sid] if p['mach'] == mach), angle, 'alpha_ref')
    return alpha, atmosphere, selected


def verify_baseline_record(row, source_case, expected, work):
    if row['status'] != 'MONITOR_CONVERGED' or row['flow_type'] != expected['flow_type']:
        raise ValueError('基准非监控收敛或Flow Type不同：'+row['case_id'])
    for key in NUMERIC_INPUTS:
        # 历史六分量CSV未导出sound_speed；该量从其manifest核查。
        if key != 'sound_speed_m_s':
            equal_number(row[key], expected[key], key)
        equal_number(source_case[key], expected[key], 'manifest/'+key)
    if (source_case['state'] != expected['state'] or source_case['flow_type'] != expected['flow_type']
            or row['case_id'] != source_case['case_id']):
        raise ValueError('基准工况身份不一致')
    for axis, origin, direction in zip('XYZ', expected['moment_origin_basic_m'], expected['flow_direction_basic']):
        i = 'XYZ'.index(axis)
        equal_number(row[f'moment_ref_{axis}_BASIC_m'], origin, '矩心/'+axis)
        equal_number(source_case['moment_origin_basic_m'][i], origin, 'manifest矩心/'+axis)
        equal_number(source_case['flow_direction_basic'][i], direction, '风向/'+axis)
    scales = fluent.coeff_scales(expected)
    for load, coefficient, scale in zip(fluent.LOADS, fluent.COMPONENTS, scales):
        equal_number(float(row[load])/scale, float(row[coefficient]), coefficient)
    step = int(row['iteration'])
    peak = float(row['max_coefficient_range'])
    if step < 1000 or not math.isfinite(peak) or not 0 <= peak <= 1e-4:
        raise ValueError('历史监控收敛记录未达原判据')
    evidence = 'NATIVE_EXTRACTED_CSV_AND_MANIFEST'
    if work.exists():
        saved = read_json(work/'case_result.json')
        if (saved['case'] != source_case or saved['status'] != row['status'] or saved['exit_code'] != 0
                or saved['settings']['solver_profile'] != row['solver_profile'] or saved['iteration'] != step):
            raise ValueError('原生运行记录不一致')
        rows = fluent.monitor_rows(work/fluent.REPORT)
        if not rows or rows[-1][0] != step:
            raise ValueError('原生末步不一致')
        ranges = fluent.window_ranges(rows, step, saved['settings']['window'], scales)
        if ranges is None or max(ranges) > saved['settings']['tol']:
            raise ValueError('原生监控窗口未收敛')
        equal_number(max(ranges), peak, '原生窗口')
        equal_number(saved['max_coefficient_range'], peak, '原生记录窗口')
        for key, value in zip(fluent.LOADS, rows[-1][1]):
            equal_number(row[key], value, '原生载荷/'+key)
        transcript = fluent.text_file(work/'fluent.trn')+'\n'+fluent.text_file(work/'fluent.log')
        if fluent.FATAL.search(transcript):
            raise ValueError('原生日志包含错误')
        fluent.check_cfl_history(transcript, step, saved['settings']['check_every'],
                                 checkpoint=saved['stop_reason'] == 'monitor', fmg=saved['settings'].get('fmg') != 'off')
        if not (fluent.SAVE_MARKER.search(transcript) or
                fluent.checkpoint_written(transcript, saved.get('checkpoint_files', []))):
            raise ValueError('缺少原生保存证据')
        evidence = 'NATIVE_MONITOR_METADATA_LOG_AND_CSV'
    return evidence


def verify_reused_baseline(alpha, atmosphere):
    packages = {}
    for root in (BASE_FLUENT, MORPH_FLUENT):
        csv_path = root/'results_analysis'/f'{root.name}_Ma0p6_1p4_4_8_12_coefficients.csv'
        packages[root] = (read_json(root/'cases_manifest.json')['cases'], read_csv(csv_path), csv_path)
    reused = []
    for mach in (1.4, 4.):
        for state in STANDARD:
            root = MORPH_FLUENT if state == 'DE_m15' or (mach == 1.4 and state == 'ALPHA_p5') else BASE_FLUENT
            manifest, rows, csv_path = packages[root]
            sid = 0 if root == MORPH_FLUENT else 61
            matches = [c for c in manifest if c['geometry_id'] == sid and c['mach'] == mach and c['state'] == state]
            if len(matches) != 1:
                raise ValueError('历史manifest缺项或重复')
            source_case = matches[0]
            matches = [r for r in rows if r['case_id'] == source_case['case_id']]
            if len(matches) != 1:
                raise ValueError('历史CSV缺项或重复')
            row = matches[0]
            expected = make_case(alpha, atmosphere, 0, mach, state, 0, len(reused)+1)
            work = package_path(root, row['run_directory'])
            if work != root/Path(source_case['mesh']).parent/fluent.flight_tag(source_case)/state:
                raise ValueError('历史算例目录映射不一致')
            evidence = verify_baseline_record(row, source_case, expected, work)
            replacement = mach == 1.4 and state == 'ALPHA_p5'
            if replacement:
                record = read_json(work/'case_result.json')
                if record['settings'].get('fmg') != 'off' or not row['solver_profile'].endswith('_no_fmg'):
                    raise ValueError('Ma1.4 ALPHA_p5必须采用关闭FMG的重算')
            result = dict(expected, source_package=str(root), source_csv=str(csv_path),
                source_case_id=source_case['case_id'], source_run_directory=str(work),
                status=row['status'], iteration=int(row['iteration']), solver_profile=row['solver_profile'],
                max_coefficient_range=float(row['max_coefficient_range']), evidence=evidence,
                local_solution_pair='NOT_VERIFIED_NOT_REQUIRED_FOR_READ_ONLY_CSV_REUSE',
                replacement_note='替代旧Knee轻微收敛警告记录；采用关闭FMG重算的MONITOR_CONVERGED' if replacement else '',
                **{k: float(row[k]) for k in (*fluent.LOADS, *fluent.COMPONENTS)})
            reused.append(result)
    return reused


def portable_runner(source):
    mapping = {state: values[0] for state, values in STATES.items()}
    start = source.index('STATES = {\n')
    end = source.index('\nREQUIRED_STATES =', start)
    replacements = {
        'PROJECT = "MA37B_Base_New_Fluent_5Mach_5states"': f'PROJECT = "{OUTPUT.name}"',
        source[start:end]: 'STATES = '+repr(mapping),
        'Path(f"MA37B_DOE_Base_New_{case[\'geometry_id\']}")': f'Path({NAMES!r}[case["geometry_id"]])',
        '"index", "case_id", "geometry_id", "state", "sample_use", "stage",':
        '"index", "case_id", "geometry_id", "morph_case", "batch", "state", "sample_use", "stage",',
        '                make_journal(case, settings, template, args.gui, args.plot_coefficients, args.plot_every)\n':
        '                journal = make_journal(case, settings, template, args.gui, args.plot_coefficients, args.plot_every)\n'
        '                prepared = ROOT / "prepared_journals" / case_directory(case).relative_to(ROOT) / "run.jou"\n'
        '                if not prepared.resolve().is_relative_to(ROOT):\n'
        '                    raise ValueError("准备journal目录越界")\n'
        '                prepared.parent.mkdir(parents=True, exist_ok=True)\n'
        '                prepared.write_text(journal, encoding="utf-8")\n',
        '全部5个Ma（默认）': '全部2个Ma（默认）',
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Fluent来源接口变化，拒绝不明确适配：'+old[:100])
        source = source.replace(old, new)
    return source


def copy_identical(source, target):
    if target.exists():
        if not filecmp.cmp(source, target, shallow=False):
            raise FileExistsError('包内已有不同文件，保留现场：'+str(target))
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def stage_inputs(output, geometries):
    for item in geometries:
        if item['source_cas']:
            copy_identical(Path(item['source_cas']), package_path(output, item['surface_mesh']))
        if item['surface_action'] == REUSE_EXTERNAL:
            source, mesh, log = (Path(item[k]) for k in ('source_cas', 'source_external_mesh', 'source_pointwise_log'))
            item['reused_mesh_checks'] = mesher.validate_mesh(source, mesh, log)
            copy_identical(mesh, package_path(output, item['mesh']))
            copy_identical(log, package_path(output, item['pointwise_log']))
    (output/'Sculptor_source').mkdir(exist_ok=True)
    for source in SCULPTOR_SOURCE.iterdir():
        if source.is_file():
            copy_identical(source, output/'Sculptor_source'/source.name)


def write_server_package(output):
    sources = PROJECT/'DOE_Calcu_process'
    files = {'ma37b_fluent_multimach.py': 'run_fluent_batch.py',
             'ma37b_fluent_multimach.jou.in': 'fluent_case.jou.in',
             'ma37b_fluent_validation_sequence.py': 'run_validation_sequence.py'}
    for source, target in files.items():
        content = (sources/source).read_text(encoding='utf-8')
        if target == 'run_fluent_batch.py':
            content = portable_runner(content)
        (output/target).write_text(content, encoding='utf-8', newline='\n')
    shell = (sources/'ma37b_fluent_multimach.sh').read_text(encoding='utf-8')
    shell = shell.replace('全部5个Ma', '全部2个Ma').replace('（0.6 1.4 4 8 12）', '（1.4 4）')
    shell = shell.replace('--mach 0.6 4', '--mach 1.4 4')
    (output/'run_fluent_batch.sh').write_text(shell, encoding='utf-8', newline='\n')
    shutil.copyfile(GUIDE, output/'运行说明.md')


@contextmanager
def screening_workspace(output):
    from DOE_Calcu_process import run_ma37b_morph_9pt_screening as screening
    replacements = dict(EXTERNAL=output, OUTPUT=output, ANALYSIS=output/'results_analysis')
    previous = {k: getattr(screening, k) for k in replacements}
    try:
        for key, value in replacements.items():
            setattr(screening, key, value)
        yield screening
    finally:
        for key, value in previous.items():
            setattr(screening, key, value)


def prepare_surfaces(output, geometries, summary):
    with screening_workspace(output) as screening:
        zero = screening.read_native_msh(screening.ZERO/(screening.ZERO.name+'.msh'))
        reference = screening.read_native_msh(KNEE/'Zero/MA37B_Base_Knee.msh')
        for item in geometries:
            if item['surface_action'] != NEW_SURFACE:
                continue
            target = package_path(output, item['surface_mesh'])
            de = -10. if item['variant'] == 'De_m10' else -20.
            point = dict(name=target.stem, parameters=[0., 0., 0.])
            mesh = screening.native_geometry(point, target.parent, summary, delta_e=de)
            field = screening.load_fields(point, delta_e=de)
            checks = dict(surface=screening.surface_check(mesh, reference),
                          field=screening.field_check(field, zero, mesh),
                          oriented_area=screening.oriented_area_check(field, zero, mesh),
                          hinges=screening.hinge_check(mesh, reference))
            summary.setdefault('surface_checks', {})[item['variant']] = checks
            if (any(checks[k]['status'] != 'PASS' for k in ('surface', 'field', 'oriented_area'))
                    or checks['oriented_area']['nonpositive_oriented_triangles'] != 0
                    or checks['oriented_area']['minimum_oriented_area_m2'] <= 0
                    or any(not h['shared_edges'] or not h['shared_boundary_nodes'] or h['shared_node_step_m'] != 0.
                           for h in checks['hinges'].values())):
                raise ValueError(item['variant']+'：表面拓扑/流形/解析法向有向面积/铰链检查失败')


def prepare_external_meshes(output, geometries, tclsh, summary):
    with tempfile.TemporaryDirectory(prefix='.pointwise-', dir=output) as directory:
        scratch = Path(directory)
        glyph = scratch/'external_mesh.glf'
        glyph.write_text(mesher.GLYPH, encoding='ascii')
        for item in geometries:
            source, target, log = (package_path(output, item[k]) for k in ('surface_mesh', 'mesh', 'pointwise_log'))
            if not source.is_file():
                raise FileNotFoundError(source)
            if target.exists():
                stats = mesher.validate_mesh(source, target, log)
                status = 'READ_ONLY_REUSED' if item['surface_action'] == REUSE_EXTERNAL else 'REVALIDATED_LOCAL_MESH'
            else:
                if item['surface_action'] == REUSE_EXTERNAL or log.exists():
                    raise ValueError('复用网格缺失或Pointwise现场不完整，保留现场：'+str(target))
                staging = scratch/target.name
                summary['external_calls']['Pointwise'] += 1
                with log.open('wb') as stream:
                    subprocess.run([str(tclsh), str(glyph), str(source), str(staging)],
                                   cwd=scratch, env=mesher.pointwise_env(), stdout=stream,
                                   stderr=subprocess.STDOUT, check=True, timeout=360)
                stats = mesher.validate_mesh(source, staging, log)
                staging.rename(target)
                status = 'CREATED_AND_CHECKED'
            summary.setdefault('external_mesh_checks', []).append(dict(mesh=item['mesh'], status=status, **stats))


def run_local_pipeline(output, geometries, tclsh, summary):
    prepare_surfaces(output, geometries, summary)
    prepare_external_meshes(output, geometries, tclsh, summary)
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(output/'run_fluent_batch.py'),
                    '--all-mach', '--check', '-n', '128', '--iterations', '3000', '--tol', '1e-4', '--gui', 'off'],
                   cwd=output, check=True)
    summary['server_input_check'] = 'PASSED'


def write_descriptions(output, summary):
    (output/'results_analysis/文件说明.txt').write_text(
        'analysis_summary.json：本次准备状态、计划24新增/12复用/8网格、实际调用数、来源SHA256内存保护结果；非CFD验收报告。\n'
        '*.pointwise.log：M00两份复制的历史网格日志；带--run后另含六份新网格日志。\n'
        '根目录reused_baseline_cases.csv：12个历史原生提取记录、SI参考量/FRD六分量、收敛与证据层次。\n'
        '根目录计算工况.csv/cases_manifest.json：24个待算点及8网格；角度deg、源CAS为mm、气动参考为SI。\n'
        '服务器提取后*_coefficients.csv含全部局部点六分量，*_model_coefficients.csv仅按标准状态算割线。\n', encoding='utf-8')
    directories = '\n'.join(f'- {p.name}：'+('构型网格与嵌套<variant>/H<H>km_Ma<Ma>/<state>原生计算目录。' if p.name in NAMES.values()
        else '只含生成的run.jou；尚无流场。' if p.name == 'prepared_journals'
        else 'Sculptor原来源的工作副本；仅此副本允许本地变形程序写入。' if p.name == 'Sculptor_source'
        else '本次摘要及Pointwise原生日志。' if p.name == 'results_analysis' else '本次未参与。')
        for p in sorted(output.iterdir()) if p.is_dir())
    (output/'任务说明.txt').write_text(
        f'最终父级任务：{OUTPUT.name}；采用M00_ref与M09_p40_2500_p30、Ma1.4/H13km和Ma4/H29km。\n'
        f"本次状态：{summary['status']}；24新增+12只读复用=36点；8外流场网格。\n"
        '网格：2历史外流场复用、4已验收表面仅Pointwise、2新Sculptor+Pointwise；源mm，Fluent缩放0.001一次。\n'
        '服务器规划：单例128线程、3000步上限、1000步起最近200步六系数峰峰值<=1e-4，每50步检查；尚未运行Fluent。\n'
        '状态摘要：results_analysis/analysis_summary.json；完整操作说明：运行说明.md。\n'
        f'入口：{Path(__file__).name}；无参数仅准备；--run为未来两表面/六外场网格流水线及Python --check。\n'
        f'来源依赖：{RECOMMENDATION} -> 本任务离散选点；仅引用M00/M09的Ma1.4/4建议，不表示已经CFD验证。\n'
        f'{KNEE}/results_analysis/alpha_reference.json -> M00参考量；{SCREEN}/{NAMES[9]}/alpha_reference.json -> M09参考量。\n'
        f'{BASE_FLUENT} -> 同点REF大气/速度/动压及9个历史CSV原生提取记录；本机无这9点逐例监控/流场，未补算。\n'
        f'{MORPH_FLUENT} -> 3个监控/运行元数据/日志与CSV复用记录及2份外流场/Pointwise日志的只读复制。\n'
        '其中Ma1.4 ALPHA_p5明确用关闭FMG后的MONITOR_CONVERGED替代旧Knee轻微收敛警告；不覆盖旧记录。\n'
        f'{SCREEN} -> 4份3A/3B已验收表面复制；{SCULPTOR_SOURCE} -> Sculptor_source工作副本。\n'
        '不继承结构求解、控制验证或其它工况成果；裸结构质量31535.26710577486kg，气动矩心保持原参考。\n'
        '顺序：本地无参数准备 -> 另行授权--run（两表面全部严格检查通过后才进入Pointwise） -> 服务器--check -> Batch1 12例 -> Batch2 12例。\n'
        '全部首轮结束后按既有策略对可重算未收敛点关闭FMG重算一次；历史12点不进入执行清单。\n'
        '本次未参与：其它历史目录、Nastran、CBAERO、MATLAB、控制重算、SSH上传；无新增外部软件求解结论。\n'
        f"实际外部调用：{summary['external_calls']}；来源保护：{summary.get('source_protection', {})}。\n"
        '实际一级目录及用途：\n'+directories+'\n', encoding='utf-8')


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='另行授权后才运行2个Sculptor表面和6个Pointwise网格；不运行Fluent')
    parser.add_argument('--tclsh', type=Path, default=mesher.TCLSH, help='仅--run使用的Pointwise tclsh.exe完整路径')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    output = OUTPUT.resolve()
    try:
        guard_output(output)
    except (OSError, ValueError) as exc:
        print('[拒绝覆盖] '+str(exc), file=sys.stderr)
        return 1
    summary = dict(status='INPUTS_PREPARED', new_cases=24, reused_baseline_cases=12, total_validation_points=36,
        first_batch=12, second_batch=12, sculptor_new_surfaces=2, pointwise_new_external_meshes=6,
        pointwise_reused_external_meshes=2, external_meshes=8,
        external_calls=dict(Sculptor=0, Pointwise=0, Fluent=0, CBAERO=0, MATLAB=0, MSC_Nastran=0, SSH=0),
        fluent_solver='NOT_RUN', server_input_check='NOT_RUN_PENDING_SIX_NEW_MESHES',
        summary_filename='analysis_summary.json')
    before = None
    try:
        before = source_snapshot()
        alpha, atmosphere, recommendation = load_inputs()
        cases, geometries = build_plan(alpha, atmosphere)
        reused = verify_reused_baseline(alpha, atmosphere)
        manifest = dict(mesh_unit='mm', coefficient_frame='FRD', thrust_N=0.,
            body_parameters_mm=BODY, structural_mass_kg=MASS, nonstructural_mass_kg=4000.,
            x_ns_basic_m=[7.35, 0., 0.],
            reference_note='各构型原生alpha_reference的裸结构矩心/参考量；全机质量布置的矩转移由下游另行处理',
            gas_model='inherited_ideal_gas_constant_cp_Sutherland_SA',
            recommendation_source=str(RECOMMENDATION), selected_prescreen_records=recommendation,
            geometries=geometries, cases=cases, reused_baseline_cases=reused)
        output.mkdir(parents=True, exist_ok=True)
        (output/'results_analysis').mkdir(exist_ok=True)
        existing = output/'cases_manifest.json'
        if existing.exists() and read_json(existing)['cases'] != cases:
            raise FileExistsError('包内已有不同工况规划，拒绝覆盖')
        stage_inputs(output, geometries)
        write_json(existing, manifest)
        write_csv(output/'计算工况.csv', cases)
        write_csv(output/'reused_baseline_cases.csv', reused)
        write_server_package(output)
        spec = importlib.util.spec_from_file_location('unpowered_fluent_package', output/'run_fluent_batch.py')
        batch = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(batch)
        settings = dict(iterations=3000, check_every=50, tui_version='24.1')
        for case in cases:
            target = package_path(output, 'prepared_journals')/batch.case_directory(case).relative_to(output)/'run.jou'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(batch.make_journal(case, settings, (output/'fluent_case.jou.in').read_text(encoding='utf-8'), 'off'), encoding='utf-8')
        summary.update(prepared_journals=24, reused_native_monitor_cases=sum(r['evidence'] == 'NATIVE_MONITOR_METADATA_LOG_AND_CSV' for r in reused),
                       reused_csv_only_cases=sum(r['evidence'] == 'NATIVE_EXTRACTED_CSV_AND_MANIFEST' for r in reused))
        if args.run:
            run_local_pipeline(output, geometries, args.tclsh.resolve(), summary)
            summary['status'] = 'LOCAL_CHECK_PASSED'
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, StopIteration, subprocess.SubprocessError) as exc:
        summary.update(status='PREPARATION_FAILED', failure_reason=str(exc))
    except KeyboardInterrupt:
        summary.update(status='INTERRUPTED', failure_reason='用户中断')
    finally:
        if before is not None:
            try:
                after = source_snapshot()
                changed = sum(before.get(k) != after.get(k) for k in before.keys() | after.keys())
                locked = sorted({path for snapshot in (before, after) for path, value in snapshot.items()
                                 if value[2] == 'LOCKED_STAT_ONLY'})
                summary['source_protection'] = dict(status='PASSED' if changed == 0 else 'FAILED',
                    checked_files=len(before), changed_files=changed, locked_stat_only_files=len(locked),
                    locked_stat_only_paths=locked, method='SIZE_MTIME_NS_SHA256_IN_MEMORY_WITH_LOCKED_STAT_ONLY_FALLBACK')
                if changed:
                    summary.update(status='SOURCE_PROTECTION_FAILED', failure_reason='只读来源发生变化；保留现场，未回滚')
            except OSError as exc:
                summary.update(status='SOURCE_PROTECTION_FAILED', failure_reason=str(exc),
                               source_protection=dict(status='FAILED', changed_files=None))
        if output.is_dir():
            (output/'results_analysis').mkdir(exist_ok=True)
            write_json(output/'results_analysis/analysis_summary.json', summary)
            write_descriptions(output, summary)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False), flush=True)
    return 0 if summary['status'] in ('INPUTS_PREPARED', 'LOCAL_CHECK_PASSED') else 130 if summary['status'] == 'INTERRUPTED' else 1


if __name__ == '__main__':
    raise SystemExit(main())
