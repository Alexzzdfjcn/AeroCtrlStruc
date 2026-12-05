"""准备冻结底座的27例变构验证及1例Ma1.4攻角复核；--run仅调用Pointwise。"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from DOE_Calcu_process import prepare_ma37b_fluent_meshes as mesher

AERO = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
OUTPUT = AERO / 'MA37B_Morph_Fluent_Validation'
SCREEN = AERO / 'MA37B_Morph_9pt_Screening'
KNEE = AERO / 'MA37B_Base_Knee_Validation'
BASE_FLUENT = AERO / 'MA37B_Base_Knee_Fluent_5Mach_5states'
BODY = [-521.6359493701269, 16.90827800412832, -321.7924703273953]
NAMES = {0: 'M00_ref', 1: 'M01_center', 8: 'M08_p40_2500_m25'}
PARAMETERS = {0: [0., 0., 0.], 1: [0., 1250., 2.5], 8: [40., 2500., -25.]}
STATES = (('REF', 'Zero', 0., 0., 0., 0.), ('ALPHA_p5', 'Zero', 5., 0., 0., 0.),
          ('BETA_p5', 'Zero', 0., 5., 0., 0.), ('DE_p15', 'De_p15', 0., 0., 15., 0.),
          ('DA_p10', 'Da_p10', 0., 0., 0., 10.), ('DE_m15', 'De_m15', 0., 0., -15., 0.))


def read_json(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def source_cas(geometry_id, variant):
    stem = 'MA37B_Base_Knee' if geometry_id == 0 else NAMES[geometry_id]
    if variant != 'Zero':
        stem += '_' + variant
    if geometry_id == 0:
        return KNEE / variant / (stem + '.cas')
    folder = SCREEN / NAMES[geometry_id]
    return (folder if variant == 'Zero' else folder / variant) / (stem + '.cas')


def build_plan(alpha, atmosphere_rows):
    specs = [(0, 0, 1.4, 'ALPHA_p5')]
    specs += [(1, sid, mach, state[0]) for sid, mach in ((1, .6), (8, 1.4)) for state in STATES[:5]]
    specs += [(1, 0, 1.4, 'DE_m15'), (1, 8, 1.4, 'DE_m15')]
    specs += [(2, 1, mach, state[0]) for mach in (8., 12.) for state in STATES[:5]]
    specs += [(2, 1, mach, 'DE_m15') for mach in (8., 12.)]
    specs += [(2, 0, mach, 'DE_m15') for mach in (4., 8., 12.)]
    cases, geometries = [], {}
    for batch, sid, mach, state in specs:
        _, variant, daoa, beta, de, da = next(s for s in STATES if s[0] == state)
        p = next(p for p in alpha[sid] if p['mach'] == mach)
        old = atmosphere_rows[mach]
        if (p['height_km'], p['load_factor']) != (old['height_km'], old['load_factor']):
            raise ValueError('工况与底座不一致')
        if not math.isclose(p['mass_kg'], 31535.26710577486, abs_tol=1e-8):
            raise ValueError('裸结构质量不一致')
        angle, sideslip = math.radians(p['alpha_deg'] + daoa), math.radians(beta)
        name = NAMES[sid]
        mesh = f'{name}/{variant}/{name}_{variant}_external.cas'
        source = source_cas(sid, variant)
        geometries[sid, variant] = dict(geometry_id=sid, variant=variant, source_cas=str(source), mesh=mesh)
        case = dict(index=len(cases)+1, geometry_id=sid, morph_case=name, batch=batch, state=state,
                    case_id=f"MA37B_Fluent_{sid}_Ma{format(mach, 'g').replace('.', 'p')}_{state}",
                    sample_use='底座攻角复核' if batch == 0 else '独立变构增量验证',
                    stage=f'batch_{batch}', mesh=mesh, source_cas=str(source),
                    lhead_mm=BODY[0], hbody_mm=BODY[1], wbody_mm=BODY[2],
                    m_wing_SF_deg=PARAMETERS[sid][0], m_wing_HL_mm=PARAMETERS[sid][1],
                    tail_deg=PARAMETERS[sid][2], height_km=p['height_km'], mach=mach,
                    alpha_ref_deg=p['alpha_deg'], alpha_deg=p['alpha_deg']+daoa, delta_alpha_deg=daoa,
                    beta_deg=beta, delta_e_deg=de, delta_a_deg=da, left_aileron_deg=da, right_aileron_deg=-da,
                    mass_kg=p['mass_kg'], load_factor=p['load_factor'],
                    sref_m2=p['sref'], cref_m=p['cref'], bref_m=p['bref'],
                    moment_origin_basic_m=p['cg_m'],
                    flow_direction_basic=[math.cos(angle)*math.cos(sideslip), -math.sin(sideslip),
                                          math.sin(angle)*math.cos(sideslip)])
        for key in ('flow_type', 'temperature_k', 'pressure_pa', 'density_kg_m3', 'sound_speed_m_s',
                    'velocity_m_s', 'q_pa'):
            case[key] = old[key]
        cases.append(case)
    return cases, list(geometries.values())


def portable_runner(source):
    replacements = {
        'PROJECT = "MA37B_Base_New_Fluent_5Mach_5states"': f'PROJECT = "{OUTPUT.name}"',
        'Path(f"MA37B_DOE_Base_New_{case[\'geometry_id\']}")': f'Path({NAMES!r}[case["geometry_id"]])',
        '"index", "case_id", "geometry_id", "state", "sample_use", "stage",':
        '"index", "case_id", "geometry_id", "morph_case", "batch", "state", "sample_use", "stage",'
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError('Fluent来源接口变化：' + old)
        source = source.replace(old, new)
    return source


def prepare_meshes(output, geometries):
    analysis = output / 'results_analysis'
    results = []
    with tempfile.TemporaryDirectory(prefix='pointwise-', dir=analysis) as directory:
        scratch = Path(directory)
        glyph = scratch / 'external_mesh.glf'
        glyph.write_text(mesher.GLYPH, encoding='ascii')
        for item in geometries:
            source, target = Path(item['source_cas']), output / item['mesh']
            if not target.resolve().is_relative_to(output.resolve()):
                raise ValueError('网格输出越界')
            log = analysis / (target.stem + '.pointwise.log')
            entry = dict(item)
            try:
                if target.exists():
                    stats = mesher.validate_mesh(source, target, log)
                    entry['status'] = 'REUSED'
                else:
                    staging = scratch / target.name
                    if item['geometry_id'] == 0 and item['variant'] == 'Zero':
                        old = BASE_FLUENT / 'MA37B_Base_Knee/Zero/MA37B_Base_Knee_Zero_external.cas'
                        shutil.copyfile(old, staging)
                        shutil.copyfile(BASE_FLUENT / 'results_analysis/MA37B_Base_Knee_Zero_external.pointwise.log', log)
                    else:
                        with log.open('wb') as stream:
                            subprocess.run([str(TCLSH), str(glyph), str(source), str(staging)],
                                           cwd=scratch, env=mesher.pointwise_env(), stdout=stream,
                                           stderr=subprocess.STDOUT, check=True, timeout=360)
                    stats = mesher.validate_mesh(source, staging, log)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    staging.rename(target)
                    entry['status'] = 'CREATED'
                entry.update(stats)
                print(f"[{entry['status']}] {item['mesh']} | {stats['cells']} cells", flush=True)
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                entry.update(status='FAILED', error=str(exc))
                print(f"[FAILED] {item['mesh']} | {exc}", flush=True)
            results.append(entry)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT, help='独立Fluent包目录')
    parser.add_argument('--run', action='store_true', help='运行Pointwise；不启动Fluent或上传')
    parser.add_argument('--tclsh', type=Path, default=mesher.TCLSH, help='Pointwise tclsh.exe')
    args = parser.parse_args(argv)
    output = args.output_dir.resolve()
    global TCLSH
    TCLSH = args.tclsh.resolve()
    freeze = read_json(PROJECT / 'output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json')
    if (freeze['status'] != 'ADOPTED_DISCRETE_BASELINE' or freeze['parameters_mm'] != BODY
            or freeze['mass_ns_kg'] != 4000. or freeze['x_ns_m'] != 7.35):
        raise ValueError('采用底座发生变化')
    geometry = read_json(PROJECT / 'output/MA37B_Morph_9pt_Screening/results_analysis/geometry_9pt_summary.json')
    if geometry['status'] != 'GEOMETRY_9PT_PASS':
        raise ValueError('九点几何尚未通过')
    alpha = {0: read_json(KNEE / 'results_analysis/alpha_reference.json')}
    for sid in (1, 8):
        alpha[sid] = read_json(SCREEN / NAMES[sid] / 'alpha_reference.json')
    old = read_json(BASE_FLUENT / 'cases_manifest.json')
    cases, geometries = build_plan(alpha, {c['mach']: c for c in old['cases'] if c['state'] == 'REF'})
    for item in geometries:
        if not Path(item['source_cas']).is_file():
            raise FileNotFoundError(item['source_cas'])
    manifest = dict(mesh_unit='mm', coefficient_frame='FRD', gas_model='inherited_ideal_gas_constant_cp_Sutherland_SA',
                    body_parameters_mm=BODY, nonstructural_mass_kg=4000., x_ns_basic_m=[7.35, 0., 0.],
                    reference_note='气动计算的矩心及alpha_ref沿用裸结构原参考；全机配平需按3A质量更新矩心',
                    geometries=geometries, cases=cases)
    output.mkdir(parents=True, exist_ok=True)
    analysis = output / 'results_analysis'
    analysis.mkdir(exist_ok=True)
    if list(output.glob('*/**/case_result.json')):
        raise FileExistsError('已有Fluent计算结果，不覆盖准备文件')
    (output / 'cases_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    with (output / '计算工况.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    sources = PROJECT / 'DOE_Calcu_process'
    files = {'ma37b_fluent_multimach.py': 'run_fluent_batch.py',
             'ma37b_fluent_multimach.sh': 'run_fluent_batch.sh',
             'ma37b_fluent_multimach.jou.in': 'fluent_case.jou.in',
             'ma37b_fluent_validation_sequence.py': 'run_validation_sequence.py',
             'ma37b_fluent_multimach_README.md': '批处理参数说明.md'}
    for source, target in files.items():
        text = (sources / source).read_text(encoding='utf-8')
        if target == 'run_fluent_batch.py':
            text = portable_runner(text)
        (output / target).write_text(text, encoding='utf-8', newline='\n')
    shutil.copyfile(PROJECT / 'docs/ma37b_morph_fluent_validation.md', output / '运行说明.md')
    summary = dict(status='INPUTS_PREPARED', cases=len(cases), new_cases=27, baseline_recheck_cases=1,
                   first_batch=12, second_batch=15, meshes=len(geometries), fluent_solver='NOT_RUN_LOCALLY')
    if args.run:
        summary['meshes'] = prepare_meshes(output, geometries)
        failed = sum(m['status'] == 'FAILED' for m in summary['meshes'])
        summary['status'] = 'LOCAL_CHECK_PASSED' if not failed else 'MESH_FAILURES'
        if not failed:
            subprocess.run([sys.executable, '-B', '-X', 'utf8', str(output/'run_fluent_batch.py'),
                            '--check', '-n', '128', '--iterations', '3000', '--tol', '1e-4', '--gui', 'off'], check=True)
    (analysis/'analysis_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (analysis/'文件说明.txt').write_text('analysis_summary.json记录本次输入和网格检查状态。各pointwise.log为原生网格生成或复用证据。\n'
        '计算工况.csv及cases_manifest.json使用mm源网格、SI参考量和FRD六分量；不含服务器密码。\n', encoding='utf-8')
    (output/'任务说明.txt').write_text('最终任务：MA37B_Morph_Fluent_Validation；底座x_g*及4t质量布置沿用x_b_star。\n'
        f"本次状态：{summary['status']}；本机Fluent未运行。报告：results_analysis/analysis_summary.json。\n"
        '来源：Knee_Validation及Morph_9pt_Screening的Zero/De_p15/Da_p10/De_m15源CAS和alpha_reference；\n'
        'Knee_Fluent仅复用M00的Zero外流场网格，不复用计算结果；M00的Ma1.4_ALPHA_p5为独立重新计算。\n'
        'M00_ref保存底座复核及负舵偏工况；M01_center、M08_p40_2500_m25保存对应变构网格和独立算例；\n'
        '嵌套目录：几何状态/H高度_Ma马赫/状态；原生cas/dat、日志及六分量直接存放各算例。\n'
        '顺序：底座1例、第一批12例、第二批15例；首轮FMG开启，全部完成后未收敛且可安全重算的算例关闭FMG重算一次。\n'
        '每次仅1例128线程，3000步上限；1000步起每50步检查最近200步，tol=1e-4；nohup后台运行。\n'
        'FMG关闭重算不是续算；首次记录保存在原工况父级results_analysis/solver_attempts。\n'
        '气体模型沿用底座常比热理想气体/Sutherland/SA；Ma8/12的同口径比较不构成高温气体适用性验证。\n',
        encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k!='meshes'}, ensure_ascii=False), flush=True)
    return int(summary['status'] == 'MESH_FAILURES')


if __name__ == '__main__':
    raise SystemExit(main())
