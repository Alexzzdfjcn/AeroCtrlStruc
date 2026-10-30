"""Independent staged source-to-equivalent SOL101/SOL103 task."""

import json
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import BDF

from Nastran.beam_plate_concept import write_csv
from Nastran.beam_plate_geometry import require, interpolate
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.equivalent_plate_model import EquivalentBuilder
from Nastran.equivalent_plate_static import (body_reference, body_fixture, body_tests, surface_tests,
    prepare_static, native_job, read_static, identify_body, section_nodes, write_input_structure)
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.wingbox_stiffness import clean_model


LABEL = 'EQUIVALENT_PLATE_STRUCTURE'


def settings(config):
    opts = config.equivalent_plate_structure
    root = config.output_dir_path.resolve()
    source = (config.base_dir/opts['source_result_dir']).resolve()
    require(root.name == 'MA37_equivalent_plate_structure' and root.parent == source.parent and root != source,
            'Use the independent fixed equivalent-plate output directory.')
    require(config.unit_system == 'SI' and not config.mass_cases and not config.active_mass_case,
            'Equivalent structure uses SI and source structural material mass only.')
    require(opts.get('normal_modes') == 50 and opts.get('target_edge_m') == .3,
            'This implementation requires the approved 0.30 m / 50-mode configuration.')
    require('sysfield=mapio=no,report=yes,timing=yes' in config.nastran_command_args,
            'Native mapio=no/report/timing options are required.')
    require(opts.get('static_equivalence_limit') == .1, 'Keep the approved 10% static equivalence target.')
    return dict(opts, root=root, source=source)


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def write_json(path, value):
    path.write_text(json.dumps(plain(value), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def conserved_mass(model):
    from Nastran.equivalent_plate_material import Moments
    from Nastran.beam_plate_geometry import rotary_tensor
    total = Moments()
    require(all(m.rho == 0 for m in model.materials.values()), 'Equivalent stiffness cards duplicated structural mass.')
    for card in model.masses.values():
        require(card.type == 'CONM2' and card.mass > 0 and np.linalg.norm(card.X) == 0,
                'Unexpected non-source mass representation.')
        total.add(card.mass, model.nodes[card.nid].xyz, rotary_tensor(card, model))
    return total.properties()


def native_mass_check(directory, expected):
    from Nastran.structure_native import native_mass_properties_f06
    from Nastran.sol103_shell_wingbox import mass_checks
    actual = native_mass_properties_f06(directory/'main_sol101.f06')
    rows = mass_checks(expected, actual, directory.name)
    require(all(r['status'] == 'PASS' for r in rows), 'Material and native static mass moments differ.')
    return dict(status='PASS', native_mass_properties=actual, checks=rows)


def read_equivalent_modes(model, directory, mass):
    from Nastran.flutter_search import read_modal_eigenvalues_f06
    from Nastran.shell_wingbox_sensitivity import identify_physical_rigid_modes
    from Nastran.sol103_shell_wingbox import classify_modes, mass_checks, rigid_residuals
    from Nastran.structure_native import _op2, native_mass_properties_f06
    native = native_mass_properties_f06(directory/'main_sol103.f06')
    checks = mass_checks(mass, native, LABEL)
    require(all(r['status'] == 'PASS' for r in checks), 'Native modal mass moments differ.')
    output = _op2(directory/'main_sol103.op2', ['eigenvectors'])
    require(len(output.eigenvectors) == 1, 'Missing or ambiguous equivalent SOL103 eigenvectors.')
    table = next(iter(output.eigenvectors.values()))
    require(np.isfinite(table.data).all(), 'Nonfinite modal displacement.')
    require({int(n) for n, kind in table.node_gridtype if int(kind) == 1} == set(model.nodes),
            'Equivalent OP2 GRID coverage differs from the BDF.')
    records = read_modal_eigenvalues_f06(directory/'main_sol103.f06')
    rows, _ = classify_modes(records, model, table, LABEL, directory/'main_sol103.f06')
    require(len(rows) == 50 and [r['mode'] for r in rows] == list(map(int, table.modes)) and
            all(abs(r['generalized_mass']-1.) < 1e-5 for r in rows), 'Incomplete or inconsistent MASS-normalized modes.')
    residuals, vectors = rigid_residuals(model, table)
    check = identify_physical_rigid_modes(rows, residuals, vectors)
    require(check['status'] == 'PASS', 'Physical six-rigid-mode verification failed.')
    return dict(status='PASS', modal_check=check, mass_checks=checks, native_mass_properties=native), rows, table


def dependency_check(model):
    from Nastran.wingbox_root_constraints import dependent_dofs
    dependencies = {}
    for r in model.rigid_elements.values():
        if r.type == 'RBE3':
            refs = dependent_dofs(r)
            support = {(n, int(c)) for cs, ids in zip(r.comps, r.Gijs) for n in ids for c in str(cs)}
        else:
            require(r.type == 'RBE2', 'Unsupported equivalent connection type.')
            refs = {(n, int(c)) for n in r.Gmi for c in str(r.cm)}
            support = {(r.gn, c) for c in range(1, 7)}
        for key in refs:
            require(key not in dependencies, 'Repeated dependent degree of freedom.')
            dependencies[key] = support
    done, active = set(), set()
    def visit(key):
        require(key not in active, 'Connection dependency cycle.')
        if key in done:
            return
        active.add(key)
        for other in dependencies[key]&dependencies.keys():
            visit(other)
        active.remove(key); done.add(key)
    for key in dependencies:
        visit(key)
    return dict(status='PASS', dependent_dofs=len(dependencies))


def profile(builder, case, results, *, equivalent):
    from Nastran.beam_shell_connections import rigid_patch_matrix
    rows = []
    for load in case['loads']:
        if 'components' not in load or load['factor'] != 1.:
            continue
        parts = load['components']; comp = parts[-1]; model = case['model']
        source_rows = builder.layout['_'.join(parts) if len(parts) > 1 else comp]
        observation_rows = []
        for row in source_rows:
            r = dict(row)
            r['observation_x'] = float(np.mean([builder.original.nodes[int(row[k])].xyz[0]
                for k in ('front_lower_grid', 'front_upper_grid', 'rear_lower_grid', 'rear_upper_grid')]))
            observation_rows.append(r)
        def observation_point(y):
            return np.array([interpolate(observation_rows, 'observation_x', y), y,
                             interpolate(observation_rows, 'vertical', y)])
        if equivalent:
            nodes = {n for p in parts for n in builder.material_nodes(p)}
        else:
            nodes = {n for eid, e in model.elements.items() if builder.owner(eid) in parts for n in e.node_ids}
        source_poly = builder.footprints[parts[0]]
        root_y = min(source_poly.bounds[1:4:2], key=abs)
        root = observation_point(root_y)
        if comp in ('l_aileron', 'r_aileron', 'elev'):
            root = np.array([source_poly.bounds[0], (source_poly.bounds[1]+source_poly.bounds[3])/2,
                             load['reference'][2]])
        ordered = sorted(nodes, key=lambda n: np.linalg.norm(model.nodes[n].xyz-root))
        found = False
        for radius in (.45, .6, .9, 1.2):
            patch = [n for n in ordered if np.linalg.norm(model.nodes[n].xyz-root) <= radius]
            if len(patch) < 3:
                continue
            D, scale = rigid_patch_matrix([model.nodes[n].xyz for n in patch], root)
            if np.linalg.matrix_rank(D) == 6:
                found = True
                break
        require(found, 'Root motion observation lacks six rigid components.')
        ix, q = results['fields'][load['subcase']]
        root_motion = np.linalg.lstsq(D, np.array([q[ix[n], :3] for n in patch]).ravel(), rcond=None)[0]
        root_motion[3:] /= scale
        stations = np.linspace(root_y, load['reference'][1], 9)
        if comp == 'elev' or abs(stations[-1]-stations[0]) < .1:
            stations = np.linspace(source_poly.bounds[1], source_poly.bounds[3], 9)
        normal, span = np.array(load['normal']), np.array(load['span'])
        for y in stations:
            ids = section_nodes(model, nodes, 1, y)
            pts = np.array([model.nodes[n].xyz for n in ids]); reference = observation_point(y)
            lever = np.cross(np.tile(span, (len(ids), 1)), pts-reference)@normal
            design = np.column_stack((np.ones(len(ids)), lever))
            require(np.linalg.matrix_rank(design) == 2, 'Insufficient chordwise motion observation.')
            values = np.array([q[ix[n], :3] for n in ids])@normal
            fitted = np.linalg.lstsq(design, values, rcond=None)[0]
            rigid = root_motion[:3]+np.cross(root_motion[3:], reference-root)
            rows.append(dict(object=load['object'], kind=load['kind'], y_m=float(y),
                relative_heave_m=float(fitted[0]-rigid@normal),
                relative_twist_rad=float(fitted[1]-root_motion[3:]@span),
                reference_length_m=max(abs(load['reference'][1]-root_y), 1.),
                observation_residual_m=float(np.sqrt(np.mean((design@fitted-values)**2)))))
    return rows


def compare_static(reference, equivalent, ref_profile, eq_profile):
    checks = []
    for name, matrix in reference['matrices'].items():
        other = equivalent['matrices'][name]
        # Work-conjugate coordinates; use one length scale for translations.
        L = 10. if name.startswith('body_') else max(
            (r['reference_length_m'] for r in ref_profile if r['object'] == name), default=1.)
        scale = np.diag([L, L, L, 1., 1., 1.]) if len(matrix) == 6 else np.diag([L, 1.])
        inverse = np.linalg.inv(scale)
        a, b = inverse@matrix@inverse, inverse@other@inverse
        error = float(np.linalg.norm(b-a)/max(np.linalg.norm(a), 1e-30))
        diagonal = float(np.max(abs(np.diag(other)/np.diag(matrix)-1)))
        checks.append(dict(object=name, metric='WORK_CONJUGATE_COMPLIANCE', relative_error=error,
            maximum_diagonal_relative_error=diagonal, diagonal_equivalent_to_source_ratio=(np.diag(other)/np.diag(matrix)).tolist(),
            normalization_length_m=L, limit=.1,
            status='PASS' if max(error, diagonal) <= .1 else 'EQUIVALENCE_TARGET_NOT_MET'))
    for name in dict.fromkeys(r['object'] for r in ref_profile):
        for kind in (0, 1):
            a = [r for r in ref_profile if r['object'] == name and r['kind'] == kind]
            b = [r for r in eq_profile if r['object'] == name and r['kind'] == kind]
            require(len(a) == len(b), 'Mismatched static profile coverage.')
            x = np.array([[r['relative_heave_m']/r['reference_length_m'], r['relative_twist_rad']] for r in a])
            y = np.array([[r['relative_heave_m']/r['reference_length_m'], r['relative_twist_rad']] for r in b])
            error = float(np.linalg.norm(y-x)/max(np.linalg.norm(x), 1e-30))
            checks.append(dict(object=name, kind=kind, metric='ROOT_RELATIVE_HEAVE_TWIST_PROFILE',
                relative_error=error, maximum_heave_difference_m=max(abs(v['relative_heave_m']-u['relative_heave_m']) for u, v in zip(a, b)),
                maximum_twist_difference_rad=max(abs(v['relative_twist_rad']-u['relative_twist_rad']) for u, v in zip(a, b)),
                source_maximum_absolute_heave_m=max(abs(u['relative_heave_m']) for u in a),
                source_maximum_absolute_twist_rad=max(abs(u['relative_twist_rad']) for u in a),
                limit=.1, status='PASS' if error <= .1 else 'EQUIVALENCE_TARGET_NOT_MET'))
    return checks


def publish(root, summary, builder, reference=None, equivalent=None, ref_profile=(), eq_profile=(), modes=(), table=None):
    analysis = root/'results_analysis'; analysis.mkdir(exist_ok=True)
    if builder is not None:
        write_csv(analysis/'plate_region_parameters.csv', builder.parameter_rows)
        write_csv(analysis/'fuselage_beam_parameters.csv', builder.body_sections)
        write_csv(analysis/'material_mapping.csv', builder.assignment)
        write_csv(analysis/'structural_mass_groups.csv', builder.mass_rows)
        write_csv(analysis/'local_connections.csv', builder.connections)
        write_csv(analysis/'component_structural_mass.csv', [dict(component=comp,
            mass_kg=sum(builder.source_data[eid][0] for eid in ids), source_elements=len(ids))
            for comp, ids in builder.material_source_ids.items()])
        write_csv(analysis/'physical_parameter_groups.csv', builder.physical_parameter_groups())
    if reference:
        write_csv(analysis/'reference_static_checks.csv', reference['rows'])
    if equivalent:
        write_csv(analysis/'equivalent_static_checks.csv', equivalent['rows'])
    if reference and equivalent:
        write_csv(analysis/'work_conjugate_compliance.csv', [dict(object=name, row_kind=i, column_kind=j,
            source_compliance=float(a[i, j]), equivalent_compliance=float(equivalent['matrices'][name][i, j]),
            unit=('m/N' if i < 3 and j < 3 else 'rad/(N m)' if i >= 3 and j >= 3 else '1/N')
                if len(a) == 6 else ('m/N' if i == j == 0 else 'rad/(N m)' if i == j == 1 else '1/N'))
            for name, a in reference['matrices'].items() for i in range(len(a)) for j in range(len(a))])
    if ref_profile:
        write_csv(analysis/'reference_static_profiles.csv', ref_profile)
    if eq_profile:
        write_csv(analysis/'equivalent_static_profiles.csv', eq_profile)
    if summary.get('static_comparison'):
        write_csv(analysis/'static_equivalence.csv', summary['static_comparison'])
    if modes:
        write_csv(analysis/'modal_frequencies.csv', modes)
    if builder is not None and summary.get('input_status') == 'PASS':
        from Nastran.equivalent_plate_results import figures
        figures(builder, analysis, ref_profile, eq_profile, modes, table)
    from Nastran.equivalent_plate_results import report
    report(root, summary, builder, modes)
    write_descriptions(root, summary)
    write_json(analysis/'analysis_summary.json', summary)


def write_descriptions(root, summary):
    analysis = root/'results_analysis'
    gui = (f'pyNastranGUI结构：{root / "structure.bdf"}\n' if summary.get('input_status') == 'PASS' else
           '等效结构输入本次尚未通过准备检查；历史结构文件不代表本次准备成功。\n')
    case = summary.get('cases', {}).get('equivalent_sol101', {})
    if case.get('native_status') == 'PASS' and case.get('numerical_status') == 'PASS':
        gui += f'已验收的静力OP2：{root / "equivalent_sol101/main_sol101.op2"}\n'
    gui += f'SOL103状态：{summary.get("modal_status", "NOT_RUN")}；只有该状态PASS时才有本次有效模态结果。\n'
    (analysis/'文件说明.txt').write_text(
        '本目录为单中面等效板—机身梁任务。本次有效状态以analysis_summary.json为准。\n'
        'plate_region_parameters.csv：区域、归一化厚度m、A[N/m]、来源B_source[N]/原生B[N]、D[N m]、S[N/m]及来源质量；MID4的B66表示限制单列，厚度不用于实心质量。\n'
        'fuselage_beam_parameters.csv：轴向/弯曲/扭转/剪切刚度及独立机身识别残差。\n'
        'physical_parameter_groups.csv：按部件、角色和属性分组的实际壁厚m、梁截面m²/m⁴、材料Pa和来源质量kg，供后续物理参数化使用。\n'
        'material_mapping.csv：来源材料角色与区域归属，权重和为1；不将质量插值作为承力连接。\n'
        'structural_mass_groups.csv：转移的已知结构质量kg、实际质心m及完整质心惯量kg m²。\n'
        'reference_static_checks.csv／equivalent_static_checks.csv：27工况原生数值检查。\n'
        'static_equivalence.csv：功共轭柔度及根部相对形态误差，目标10%。\n'
        'work_conjugate_compliance.csv：来源/等效功共轭柔度矩阵逐项值与单位；kind顺序见对应load_cases.json。\n'
        'static_profiles.png：来源／等效响应对照；仅本次实际有效结果。\n'
        'modal_frequencies.csv／elastic_mode_*.png：仅静力门槛通过且实际完成SOL103时产生。\n'
        'equivalent_structure_report.md：方法、实际结果与未解决问题。\n'+gui, encoding='utf-8')
    (root/'任务说明.txt').write_text(
        f'最终父级任务：MA37_equivalent_plate_structure；当前状态：{summary["status"]}。\n'
        '入口：equivalent_plate_structure；配置：project_config_equivalent_plate_structure.json；--run才调用原生求解器。\n'
        '分区单中面广义板、0.30 m初始网格、分段机身梁；静力等效目标10%。\n'
        f'来源：{summary["source_structure"]} → 几何/角色/实际材料质量/刚度；来源历史模态不作本次结果。\n'
        f'角色来源：{Path(summary["source_structure"]).parent / "results_analysis/revised_element_roles.csv"} → 按实际角色归属材料。\n'
        f'截面来源：{root.parent / "MA37_analysis/diagnostics/wing_skeleton_summary.csv"} → 梁线、肋站及安装几何。\n'
        'body_identification：独立机身12项SOL101；reference_sol101：来源全机27项；equivalent_sol101：等效全机27项。\n'
        'sol103：静力门槛通过后才运行50阶MASS；SHFSCL=8 Hz数值估计，V1/V2均空，MSC默认Lanczos收敛容差。\n'
        '静力数值误差：平衡/能量/互等性<1e-4，线性缩放<1e-5；原生质量矩相对范数<1e-3。\n'
        '根目录structure.bdf是等效结构唯一输入；SOL101夹持/加载只在各静力算例内。\n'
        '执行顺序：参数准备 → 机身识别 → 原结构/等效结构静力检查 → 静力等效门槛 → SOL103。\n'
        '报告：results_analysis/equivalent_structure_report.md；原结构、4.96t首版、ASE及其他历史任务本次未参与，不改写、不切换采用关系。\n'
        +gui
        +json.dumps(summary.get('cases', {}), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def run_equivalent(config, *, run_requested=False):
    opts = settings(config); root, source = opts['root'], opts['source']
    protected_dirs = [source, source.parent/'MA37_beam_plate_concept_sol103']
    protected = {p: (p.stat().st_size, p.stat().st_mtime_ns) for d in protected_dirs
                 for p in d.rglob('*') if p.is_file()}
    root.mkdir(parents=True, exist_ok=True); (root/'results_analysis').mkdir(exist_ok=True)
    s = dict(label=LABEL, status='PREPARING', source_structure=str(source/'structure.bdf'),
        run_requested=run_requested, solver_calls=0, adoption_status='INDEPENDENT_EQUIVALENT_STRUCTURE',
        parameter_status='NOT_RUN', input_status='NOT_RUN', numerical_status='NOT_RUN',
        static_equivalence_status='NOT_RUN', modal_status='NOT_RUN', engineering_status='NOT_REVIEWED',
        modal_count_status='NOT_RUN', mesh_convergence_status='NOT_RUN', tolerance_convergence_status='NOT_RUN', cases={})
    builder = reference = equivalent = None; ref_profile = []; eq_profile = []; modes = []; table = None
    try:
        builder = EquivalentBuilder(source, opts['target_edge_m'])
        builder.prepare_panels()
        s['source_material_moments'] = builder.source_total.properties()
        body, released = body_reference(builder)
        clamp, fixture = body_fixture(builder, body)
        body_case = prepare_static(root/'body_identification', body, clamp, body_tests(builder, body))
        body_case['reference_frame_x_m'] = fixture['frame_x_m']
        s['body_reference_boundary_release_count'] = len(released)
        s['fixture'] = fixture
        original = clean_model(builder.original)
        clamp, _ = body_fixture(builder, original)
        tests, double = surface_tests(builder, original)
        reference_case = prepare_static(root/'reference_sol101', original, clamp,
            tests+body_tests(builder, original)+[double])
        s['cases'] = dict(body_identification=dict(status='PREPARED_NOT_RUN', subcases=12),
                         reference_sol101=dict(status='PREPARED_NOT_RUN', subcases=27))
        if not run_requested:
            s['status'] = 'PREPARED_REFERENCE_NOT_RUN'
            return s
        print('Running source body identification (12 SOL101 subcases).', flush=True)
        s['cases']['body_identification'].update(native_job(root/'body_identification', config, 101, s))
        body_results = read_static(body_case)
        s['cases']['body_identification']['numerical_status'] = body_results['status']
        write_csv(root/'results_analysis/body_identification_checks.csv', body_results['rows'])
        require(body_results['status'] == 'PASS', 'Source body SOL101 numerical checks failed.')
        identified = identify_body(builder, body_case, body_results)
        write_csv(root/'results_analysis/identified_body_intervals.csv', identified)
        s['body_identification_status'] = 'PASS' if all(r['status'] == 'PASS' for r in identified) else 'BEAM_REPRESENTATION_LIMITATION'
        print('Running source full structure (27 SOL101 subcases).', flush=True)
        s['cases']['reference_sol101'].update(native_job(root/'reference_sol101', config, 101, s))
        reference = read_static(reference_case)
        s['cases']['reference_sol101']['numerical_status'] = reference['status']
        require(reference['status'] == 'PASS', 'Source full-structure SOL101 numerical checks failed.')
        s['reference_native_mass'] = native_mass_check(root/'reference_sol101', s['source_material_moments'])
        print('Integrating source material into generalized midsurface regions.', flush=True)
        s['parameter_status'] = 'RUNNING'
        builder.mesh_and_parameters(); builder.add_body(identified)
        limited = [r for r in builder.parameter_rows if r['mid4_representation_status'] != 'PASS']
        s['parameter_status'] = ('SOURCE_DERIVED_WITH_MID4_REPRESENTATION_LIMITATION' if limited else
                                 'SOURCE_DERIVED_WITH_SOL101_VERIFICATION_REQUIRED')
        s['constitutive_representation'] = dict(status='LIMITATION' if limited else 'PASS',
            mid4_G33_native_requirement=0., affected_regions=[r['region'] for r in limited],
            maximum_scaled_ABD_omission=max((r['unrepresented_mid4_B66_relative'] for r in limited), default=0.),
            note='Source B66 retained in B_source_N; legal MID4 G33 is zero. SOL101 verifies the resulting approximation.')
        s['mass_properties'] = builder.mass_properties
        s['connection_check'] = builder.connection_check
        s['mesh_quality_cleanup'] = builder.mesh_cleanup
        s['dependency_check'] = dependency_check(builder.model)
        path = root/'structure.bdf'
        with preserve_identical_inputs([path]):
            write_input_structure(builder.model, path)
        reread = BDF(debug=False); reread.read_bdf(str(path), punch=True, validate=False)
        checked = conserved_mass(reread)
        for k in checked:
            require(np.allclose(checked[k], builder.mass_properties[k], rtol=1e-9, atol=1e-8), 'Mass moment write/read mismatch.')
        dependency_check(reread)
        builder.model = reread
        s['input_status'] = 'PASS'
        s['model_counts'] = dict(nodes=len(reread.nodes), shells=sum(e.type in ('CQUAD4','CTRIA3') for e in reread.elements.values()),
            beams=sum(e.type == 'CBEAM' for e in reread.elements.values()), source_material_elements=len(builder.original.elements),
            mass_groups=len(reread.masses), connections=len(reread.rigid_elements))
        tests, double = surface_tests(builder, reread, equivalent=True)
        clamp, _ = body_fixture(builder, reread, equivalent=True)
        eq_case = prepare_static(root/'equivalent_sol101', reread, clamp,
            tests+body_tests(builder, reread, equivalent=True)+[double], structure_path=path)
        print('Running equivalent full structure (27 SOL101 subcases).', flush=True)
        s['cases']['equivalent_sol101'] = dict(subcases=27,
            **native_job(root/'equivalent_sol101', config, 101, s))
        equivalent = read_static(eq_case)
        s['cases']['equivalent_sol101']['numerical_status'] = equivalent['status']
        require(equivalent['status'] == 'PASS', 'Equivalent SOL101 numerical checks failed.')
        s['equivalent_native_mass'] = native_mass_check(root/'equivalent_sol101', checked)
        s['numerical_status'] = 'PASS'
        ref_profile = profile(builder, reference_case, reference, equivalent=False)
        eq_profile = profile(builder, eq_case, equivalent, equivalent=True)
        s['static_comparison'] = compare_static(reference, equivalent, ref_profile, eq_profile)
        passed = all(r['status'] == 'PASS' for r in s['static_comparison'])
        s['static_equivalence_status'] = 'PASS' if passed else 'FAIL'
        s['engineering_status'] = 'STATIC_GATE_PASSED' if passed else 'STATIC_EQUIVALENCE_TARGET_NOT_MET'
        require(passed, 'Static equivalence target 10% not met; SOL103 is gated off.')
        modal_dir = root/'sol103'; modal_dir.mkdir(exist_ok=True)
        deck = modal_dir/'main_sol103.bdf'
        with preserve_identical_inputs([deck]):
            write_case_control_deck(deck, 103, 'MA37 source equivalent plate free-free modes', [],
                ['ECHO=NONE', 'RESVEC=NO', 'SUBCASE 1', ' METHOD=1', ' DISPLACEMENT(PLOT)=ALL'],
                ['PARAM,POST,-1', 'PARAM,GRDPNT,0', 'PARAM,COUPMASS,1',
                 'EIGRL,1,,,50,,,8.,MASS', "INCLUDE '../structure.bdf'"])
        s['cases']['sol103'] = native_job(modal_dir, config, 103, s)
        modal, modes, table = read_equivalent_modes(reread, modal_dir, checked)
        require(modal['status'] == 'PASS', 'Physical six-rigid-mode checks failed.')
        from Nastran.equivalent_plate_results import describe_modes
        describe_modes(builder, modes, table)
        s['cases']['sol103']['native_status'] = 'PASS'
        s.update(status='PASS', modal_status='PASS', modal=modal, engineering_status='FIRST_20_MODE_SHAPES_REQUIRE_REVIEW')
    except Exception as exc:
        s.update(status='FAIL', error=str(exc))
        trace = exc.__traceback__
        while trace is not None:
            values = trace.tb_frame.f_locals
            if trace.tb_frame.f_code.co_name == 'set_plate_properties' and 'r' in values:
                r = values['r']
                s['error_context'] = dict(region=r['id'], component=r['component'],
                    y_min_m=r['lo'], y_max_m=r['hi'], source_elements=len(r['source_ids']))
            trace = trace.tb_next
        if s['parameter_status'] == 'RUNNING':
            s['parameter_status'] = 'FAIL'
        active = s.get('active_case')
        if active and s['cases'][active].get('status') == 'RUNNING':
            s['cases'][active].update(status='FAIL', native_status='FAIL')
        print('Equivalent structure: '+str(exc), flush=True)
    finally:
        s['source_preservation_status'] = 'PASS' if all(p.is_file() and
            (p.stat().st_size, p.stat().st_mtime_ns) == stamp for p, stamp in protected.items()) else 'FAIL'
        if s['source_preservation_status'] != 'PASS':
            s.update(status='FAIL', error='A protected source or first-concept result changed.')
        publish(root, s, builder, reference, equivalent, ref_profile, eq_profile, modes, table)
    return s
