"""Native verification and traceable modal outputs for the locked dual case."""

import copy
import os
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import read_bdf
from scipy.io import savemat

from Nastran.beam_plate_concept import native_completion, write_csv
from Nastran.flutter_search import read_modal_eigenvalues_f06
from Nastran.locked_morph_dual import dump
from Nastran.modal_basis_audit import mirror_skin_samples, reflected_parity, select_elastic_basis
from Nastran.modal_diagnostics import _modal_energy_records
from Nastran.reference_material_mass import check_reference_mass
from Nastran.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native
from Nastran.shell_wingbox_sensitivity import identify_physical_rigid_modes
from Nastran.sol103_shell_wingbox import classify_modes, mass_checks, rigid_residuals
from Nastran.structure_native import _op2, native_mass_properties_f06, solver_messages


def native_job(case, config, solution, *, run_requested):
    case = Path(case);stem = 'main_sol'+str(solution)
    dependencies = [case/(stem+'.bdf')]
    if solution == 101:
        dependencies.append(case/'structure.bdf')
    if fresh_native(case, solution, dependencies):
        return dict(status='REUSED_NORMAL_NATIVE', solution=solution, solver_calls=0)
    if not run_requested:
        raise ValueError('Missing/stale native output; postprocessing cannot submit: '+str(case))
    if os.name == 'nt':
        os.environ.setdefault('COMSPEC', str(Path(os.environ.get('SystemRoot','C:/Windows'))/'System32/cmd.exe'))
    cfg = copy.copy(config)
    cfg.output_dir = str(case);cfg.nastran_run_mode = 'in_place'
    label = case.parent.name if solution == 101 else case.name
    short = {'reference_0':'ref0','mapped_23':'map23','reference_mass_control':'massctl'}.get(label,label)
    scratch = Path('D:/SCRATCH/MA37_locked_dual')/(short+'_'+str(solution))
    scratch.mkdir(parents=True, exist_ok=True)
    cfg.nastran_command_args = [a for a in config.nastran_command_args
                               if not a.lower().startswith(('sdir=', 'sdirectory='))]
    cfg.nastran_command_args += ['sysfield=SCR*(BUFFIO=YES,RAW=YES)', 'sdir='+scratch.as_posix()]
    print('LOCKED_NATIVE_RUNNING '+str(case)+' SOL'+str(solution), flush=True)
    owner = case.parent if solution == 101 else case
    state_path = owner/'results_analysis/analysis_summary.json'
    local_state = json.loads(state_path.read_text(encoding='utf-8'))
    local_state['solver_calls'] = local_state.get('solver_calls', 0)+1
    local_state['native_'+str(solution)+'_status'] = 'RUNNING'
    dump(state_path, local_state)
    try:
        result = run_nastran(case, cfg, bdf_filename=stem+'.bdf')
    except Exception as error:
        local_state['native_'+str(solution)+'_status'] = 'FAILED'
        local_state['native_failure_reason'] = ('PATHNAME_NOT_SPECIFIED_BEFORE_F06' if 'A pathname was not specified' in str(error) else str(error).splitlines()[0])
        dump(state_path,local_state)
        raise
    text = (case/(stem+'.f06')).read_text(errors='replace')
    log = (case/(stem+'.log')).read_text(errors='replace')
    if (result.returncode or result.timed_out or result.has_fatal or 'END OF JOB' not in text
            or 'FATAL MESSAGE' in text or not re.search(r'Analysis complete\s+0', log)):
        local_state['native_'+str(solution)+'_status'] = 'FAILED'
        dump(state_path, local_state)
        raise ValueError('Native SOL'+str(solution)+' failed: '+str(case))
    local_state['native_'+str(solution)+'_status'] = 'NORMAL_END'
    local_state.pop('native_failure_reason',None)
    dump(state_path, local_state)
    return dict(status='NORMAL_END', solution=solution, solver_calls=1,
                elapsed_seconds=result.elapsed_seconds, scratch_directory=str(scratch))


def review_reference_mass_warnings(case, model, physical, stem="main_sol103"):
    """Resolve only verified semidefinite intrinsic-inertia representation warnings."""
    text = (case/(stem+'.f06')).read_text(errors='replace')
    codes = [int(c) for c in re.findall(r'USER WARNING MESSAGE\s+(\d+)', text)]
    if stem == "main_sol103" and not set(codes)-{4698}:
        return native_completion(case, physical)
    if physical['status'] != 'PASS' or set(codes)-{4698,4312,9994}:
        raise ValueError('Unresolved locked-case native warning.')
    ids = [int(eid) for eid in re.findall(r'CONM2 (\d+) HAS NON POSITIVE-DEFINITE INERTIA MATRIX', text)]
    underflow = [int(eid) for eid in re.findall(r'CONM2 with EID=(\d+) near line \d+\s+User information:  I\d\d:[^\n]+exponent will cause underflow, exponent reset to -38\.', text)]
    if len(ids) != codes.count(4312) or len(underflow) != codes.count(9994):
        raise ValueError('Native inertia warning does not match the reviewed representation.')
    minimum = 0.
    for eid in set(ids+underflow):
        card = model.masses.get(eid)
        if card is None or card.type != 'CONM2' or card.mass != 0 or card.cid != 0 or np.any(card.X):
            raise ValueError('Native inertia warning affects an unreviewed physical mass.')
        eig = np.linalg.eigvalsh(card.Inertia())
        relative = float(eig.min()/max(eig.max(),1e-100));minimum = min(minimum,relative)
        if not np.isfinite(eig).all() or relative < -1e-10:
            raise ValueError('Intrinsic material inertia has a negative physical eigenvalue.')
        if eid in underflow and not any(0 < abs(v) < 1e-30 for v in card.I):
            raise ValueError('Underflow warning is not a negligible intrinsic-inertia entry.')
    unresolved = [r for suffix in ('f06','f04','log') for r in solver_messages(case/(stem+'.'+suffix))
                  if r['status'] in ('FAIL','UNVERIFIED')]
    for row in unresolved:
        if (not re.search(r'USER WARNING MESSAGE\s+(?:4698|4312|9994)(?:\.0)?\b',row['message'])
                and row['message'].strip() != 'Warning/Fatal Message Summary           Occurrence'):
            raise ValueError('Unresolved additional native message: '+row['message'])
    return dict(status='REVIEWED_INTRINSIC_SEMIDEFINITE_INERTIA_PENDING_MASS_CONTROL',
                warning_4312_count=len(ids),warning_9994_count=len(underflow),
                minimum_relative_intrinsic_eigenvalue=minimum,
                interpretation='Zero translational mass and rank-deficient section inertia are intentionally additive; no negative physical inertia beyond serialization roundoff.')


def modal_review(case, model, reference_skin):
    analysis = case/'results_analysis'
    state = json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
    output = _op2(case/'main_sol103.op2', ['eigenvectors', 'strain_energy.*'])
    if len(output.eigenvectors) != 1:
        raise ValueError('Missing or ambiguous native eigenvectors.')
    table = next(iter(output.eigenvectors.values()))
    if (len(table.modes) != 50 or not np.isfinite(table.data).all() or
            {int(n) for n,k in table.node_gridtype if int(k)==1} != set(model.nodes)):
        raise ValueError('Expected 50 complete finite native modes with full material GRID coverage.')
    rows, _ = classify_modes(read_modal_eigenvalues_f06(case/'main_sol103.f06'), model, table, case.name, case/'main_sol103.f06')
    residual, vectors = rigid_residuals(model, table)
    physical = identify_physical_rigid_modes(rows, residual, vectors)
    if physical['status'] != 'PASS':
        raise ValueError('The locked configuration has mechanisms or invalid elastic eigenvalues: '+str(physical))
    warning = review_reference_mass_warnings(case, model, physical)
    checks = mass_checks(state['expected_mass_properties'], native_mass_properties_f06(case/'main_sol103.f06'), case.name)
    if any(r['status'] != 'PASS' for r in checks):
        raise ValueError('Reference material/native mass moments do not agree: '+str(checks))
    if len(rows) != 50 or any(abs(r['generalized_mass']-1.) > 1e-5 for r in rows):
        raise ValueError('The native basis is not 50 MASS-normalized modes.')
    pairs, weights, geometry = mirror_skin_samples(reference_skin)
    index = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype)}
    pairs = [[index[a], index[b]] for a, b in pairs]
    parity = reflected_parity(table.data[:, :, :3], pairs, weights)
    rotation = reflected_parity(table.data[:, :, 3:], pairs, weights, axial=True)
    end = max(model.nodes[n].xyz[0] for e in model.elements.values() if e.pid == 2 for n in e.node_ids)
    cap = {eid for eid, e in model.elements.items() if e.pid == 2
           and all(abs(model.nodes[n].xyz[0]-end) < 1e-5 for n in e.node_ids)}
    aft = max(np.mean([model.nodes[n].xyz[0] for n in e.node_ids]) for e in model.elements.values() if e.pid == 13000024)
    assembly = cap | {eid for eid, e in model.elements.items() if e.pid in (13000024, 13000005)
                      and all(abs(model.nodes[n].xyz[0]-aft) < 1e-5 for n in e.node_ids)}
    energy, coverage = defaultdict(lambda: defaultdict(float)), defaultdict(set)
    for tables in vars(output.op2_results.strain_energy).values():
        if not isinstance(tables, dict):
            continue
        for result in tables.values():
            for mode, eid, value in _modal_energy_records(result):
                if mode < 7:
                    continue
                if not np.isfinite(value) or value < -1e-7:
                    raise ValueError('Invalid native material strain energy.')
                energy[mode]['total'] += value
                energy[mode]['cap'] += value if eid in cap else 0.
                energy[mode]['assembly'] += value if eid in assembly else 0.
                energy[mode]['tail'] += value if model.elements[eid].pid == 13000022 else 0.
                energy[mode]['pid_'+str(model.elements[eid].pid)] += value
                coverage[mode].add(eid)
    zeros = defaultdict(Counter)
    text = (case/'main_sol103.f06').read_text(errors='replace')
    for mode, count, kind in re.findall(r'IN SUBCASE\s+1\s+MODE (\d+)\s+THERE ARE (\d+) (BEAM|TRIA3) ELEMENTS HAVING STRAIN ENERGY THAT WERE NUMERICALLY ZERO', text):
        zeros[int(mode)]['CBEAM' if kind == 'BEAM' else 'CTRIA3'] += int(count)
    for i, r in enumerate(rows):
        amplitude = np.linalg.norm(table.data[i, :, :3], axis=1)
        peak = int(amplitude.argmax());nid = int(table.node_gridtype[peak, 0])
        r.update(translation_parity=float(parity[i]), rotation_parity=float(rotation[i]),
                 peak_grid=nid, peak_xyz_m=model.nodes[nid].xyz.tolist(),
                 active_grid_fraction=float(np.mean(amplitude > .2*amplitude.max())), local_candidate=False)
        if r['classification'] != 'ELASTIC':
            continue
        mode = r['mode'];total = energy[mode]['total']
        error = abs(total-r['eigenvalue']/2)/(r['eigenvalue']/2)
        missing = Counter(model.elements[eid].type for eid in set(model.elements)-coverage[mode])
        if missing != zeros[mode] or error >= 1e-3:
            raise ValueError('Incomplete native material energy: '+str((mode, missing, zeros[mode], error)))
        r.update(cap_energy_fraction=energy[mode]['cap']/total,
                 aft_assembly_energy_fraction=energy[mode]['assembly']/total,
                 tail_web_energy_fraction=energy[mode]['tail']/total, energy_relative_error=error)
        r['local_candidate'] = r['active_grid_fraction'] < .005 or max(r['aft_assembly_energy_fraction'], r['tail_web_energy_fraction']) > .5
    selection = select_elastic_basis(rows)
    chosen = []
    for group, key in [('S', 'symmetric_modes'), ('A', 'antisymmetric_modes')]:
        for order, mode in enumerate(selection[key], 1):
            r = next(r for r in rows if r['mode'] == mode)
            chosen.append(dict(group=group, group_order=order, native_mode=mode, frequency_hz=r['frequency_hz'],
                translation_parity=r['translation_parity'], rotation_parity=r['rotation_parity'],
                cap_energy_fraction=r['cap_energy_fraction'], tail_web_energy_fraction=r['tail_web_energy_fraction']))
    write_csv(analysis/'modal_energy_by_property.csv',
        [dict(native_mode=mode,pid=int(key[4:]),strain_energy_J=value,fraction_of_modal_energy=value/part['total'])
         for mode,part in energy.items() for key,value in part.items() if key.startswith('pid_')])
    write_csv(analysis/'modal_frequencies.csv', rows)
    write_csv(analysis/'selected_elastic_basis.csv', chosen)
    write_csv(analysis/'native_mass_checks.csv', checks)
    if selection['status'] == 'PASS':
        indices = [list(map(int, table.modes)).index(r['native_mode']) for r in chosen]
        savemat(analysis/'modal_basis_5S5A.mat', dict(phi=np.moveaxis(table.data[indices].astype(float), 0, -1),
            node_gridtype=table.node_gridtype, xyz_m=np.array([model.nodes[int(n)].xyz for n, k in table.node_gridtype]),
            frequency_hz=np.array(table.mode_cycles)[indices], native_mode_ids=np.array([r['native_mode'] for r in chosen]),
            M_modal=np.eye(10), K_modal=np.diag(np.asarray(table.eigns)[indices]),
            basis_order='S1..S5,A1..A5', normalization='MSC_MASS', coordinate_system='BASIC X aft, Y right, Z up',
            source_bdf=str(case/'main_sol103.bdf'), source_op2=str(case/'main_sol103.op2')), do_compression=True)
    state.update(status='MODAL_NUMERICAL_PASS_PENDING_SHAPE_REVIEW', physical_modes=physical,
        native_status='NORMAL_END', native_warning_review=warning, native_mass_checks=checks,
        modal_basis_selection=selection, mirror_sampling=geometry,
        maximum_energy_relative_error=max(r['energy_relative_error'] for r in rows if r['classification']=='ELASTIC'),
        rigid_fit_max=max(r['rigid_fit_residual'] for r in rows if r['classification']=='RIGID_BODY'),
        first_ten=[r for r in rows if r['classification']=='ELASTIC'][:10])
    if selection['status'] != 'PASS':
        state['status'] = 'MODAL_BASIS_REQUIREMENT_NOT_MET'
    dump(analysis/'analysis_summary.json', state)
    plot_modes(case, model, table, rows)
    print('LOCKED_MODAL_REVIEW '+case.name+' '+json.dumps(selection), flush=True)
    return state


def plot_modes(case, model, table, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.font_manager import FontProperties
    plt.rcParams['font.family'] = FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name()
    plt.rcParams['axes.unicode_minus'] = False
    ids = {int(n):i for i,(n,k) in enumerate(table.node_gridtype)}
    faces = np.array([e.node_ids for e in model.elements.values() if e.pid <= 10])
    lookup = np.array([[ids[n] for n in face] for face in faces])
    xyz = np.array([[model.nodes[n].xyz for n in face] for face in faces])
    view = np.array([.35, -.7, .62]);view /= np.linalg.norm(view)
    horizontal = np.cross([0.,0.,1.], view);horizontal /= np.linalg.norm(horizontal)
    projection = np.array([horizontal, np.cross(view, horizontal)]).T
    order = np.argsort(xyz.mean(axis=1)@view)
    elastic = [r for r in rows if r['classification']=='ELASTIC'][:20]
    figure, axes = plt.subplots(4, 5, figsize=(20, 13))
    scales = []
    for ax, r in zip(axes.flat, elastic):
        i = list(map(int, table.modes)).index(r['mode'])
        u = table.data[i, :, :3].astype(float);amplitude = np.linalg.norm(u, axis=1)
        factor = .65/amplitude.max();deformed = (xyz+factor*u[lookup])@projection
        ax.add_collection(PolyCollection((xyz@projection)[order], facecolors='none', edgecolors='.8', linewidth=.15))
        colors = plt.get_cmap('viridis')(np.linalg.norm(u[lookup],axis=2).mean(axis=1)/amplitude.max())
        ax.add_collection(PolyCollection(deformed[order], facecolors=colors[order], edgecolors='none'))
        ax.autoscale();ax.margins(.03);ax.set_aspect('equal');ax.set_axis_off()
        ax.set_title(f"M{r['mode']}  {r['frequency_hz']:.4f} Hz\np={r['translation_parity']:+.4f}; cap={100*r['cap_energy_fraction']:.3f}%", fontsize=10)
        scales.append(dict(mode=r['mode'], display_factor=factor, maximum_display_displacement_m=.65))
    figure.suptitle(case.name+'：前20阶弹性振型；原生MASS归一化，最大显示平移0.65 m，非实际振幅', fontsize=16)
    figure.subplots_adjust(left=.01,right=.99,bottom=.01,top=.92,wspace=.03,hspace=.1)
    figure.savefig(case/'results_analysis/modal_overview.png', dpi=140);plt.close(figure)
    dump(case/'results_analysis/mode_display_scales.json', scales)
    internal_faces=np.array([e.node_ids for e in model.elements.values() if e.type=='CTRIA3' and e.pid>10])
    internal_lookup=np.array([[ids[n] for n in face] for face in internal_faces])
    internal_xyz=np.array([[model.nodes[n].xyz for n in face] for face in internal_faces])
    beam_nodes=np.array([e.node_ids for e in model.elements.values() if e.type=='CBEAM'])
    beam_lookup=np.array([[ids[n] for n in edge] for edge in beam_nodes])
    beam_xyz=np.array([[model.nodes[n].xyz for n in edge] for edge in beam_nodes])
    from matplotlib.collections import LineCollection
    fig,axes=plt.subplots(2,5,figsize=(20,8));order=np.argsort(internal_xyz.mean(axis=1)@view)
    for ax,r in zip(axes.flat,elastic[:10]):
        i=list(map(int,table.modes)).index(r['mode']);u=table.data[i,:,:3].astype(float)
        peak=np.linalg.norm(u,axis=1).max();factor=.65/peak
        colors=plt.get_cmap('viridis')(np.linalg.norm(u[internal_lookup],axis=2).mean(axis=1)/peak)
        ax.add_collection(PolyCollection(((internal_xyz+factor*u[internal_lookup])@projection)[order],facecolors=colors[order],edgecolors='none'))
        ax.add_collection(LineCollection((beam_xyz+factor*u[beam_lookup])@projection,colors='.35',linewidths=.25,alpha=.45))
        ax.autoscale();ax.margins(.03);ax.set_aspect('equal');ax.set_axis_off();ax.set_title(f"M{r['mode']}  {r['frequency_hz']:.4f} Hz")
    fig.suptitle(case.name+'：前10阶弹性内部梁板；MASS归一化，最大显示平移0.65 m，非实际振幅',fontsize=16)
    fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.9,wspace=.03,hspace=.1)
    fig.savefig(case/'results_analysis/internal_modal_first10.png',dpi=140);plt.close(fig)




def prepare_mass_control(root, config):
    from Nastran.locked_morph_dual import clone_hardware
    from Nastran.structure_sections import _model_mass
    source = read_bdf(root/'reference_0/main_sol103.bdf', xref=False, debug=False)
    model = clone_hardware(source)
    model.nsms.clear();model.masses.clear()
    model.case_control_deck.subcases[0].params.pop('NSM', None)
    for material in model.materials.values():
        material.rho = config.material_properties.density
    case = root/'reference_mass_control';analysis = case/'results_analysis'
    analysis.mkdir(parents=True, exist_ok=True)
    path = analysis/'analysis_summary.json'
    state = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else dict(solver_calls=0)
    from Nastran.cbaero_hybrid_native import preserve_identical_inputs
    with preserve_identical_inputs([case/'main_sol103.bdf']):
        model.write_bdf(case/'main_sol103.bdf', size=16, is_double=True)
    state.update(status='PREPARED_NOT_RUN', usage='MASS_REPRESENTATION_CONTROL_ONLY',
                 source_case=str(root/'reference_0'), expected_mass_properties=_model_mass(model))
    dump(path, state)
    return case, model


def review_mass_control(case, model):
    state = json.loads((case/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
    output = _op2(case/'main_sol103.op2',['eigenvectors'])
    table = next(iter(output.eigenvectors.values()))
    rows,_ = classify_modes(read_modal_eigenvalues_f06(case/'main_sol103.f06'),model,table,case.name,case/'main_sol103.f06')
    residual,vectors=rigid_residuals(model,table)
    physical=identify_physical_rigid_modes(rows,residual,vectors)
    if physical['status']!='PASS':raise ValueError('The material-mass control has invalid physical modes.')
    warning=native_completion(case,physical)
    checks=mass_checks(state['expected_mass_properties'],native_mass_properties_f06(case/'main_sol103.f06'),case.name)
    if any(r['status']!='PASS' for r in checks):raise ValueError('Control native material mass does not match its physical geometry.')
    state.update(status='NORMAL_NATIVE_CONTROL',physical_modes=physical,native_warning_review=warning,native_mass_checks=checks)
    dump(case/'results_analysis/analysis_summary.json',state)
    write_csv(case/'results_analysis/modal_frequencies.csv',rows)
    write_csv(case/'results_analysis/native_mass_checks.csv',checks)
    return state




def compare_mass_representation(root):
    reference=root/'reference_0';control=root/'reference_mass_control'
    model=read_bdf(reference/'main_sol103.bdf',xref=False,debug=False)
    a=next(iter(_op2(reference/'main_sol103.op2',['eigenvectors']).eigenvectors.values()))
    b=next(iter(_op2(control/'main_sol103.op2',['eigenvectors']).eigenvectors.values()))
    if not np.array_equal(a.node_gridtype,b.node_gridtype) or not np.array_equal(a.modes,b.modes):
        raise ValueError('Mass control does not use the same material GRID/modal identities.')
    index={int(n):i for i,(n,k) in enumerate(a.node_gridtype)};weights=np.zeros(len(index))
    for e in model.elements.values():
        if e.pid>10:continue
        xyz=np.array([model.nodes[n].xyz for n in e.node_ids]);area=np.linalg.norm(np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0]))/2
        for n in e.node_ids:weights[index[n]]+=area/3
    weights=np.sqrt(weights)[:,None];rows=[]
    for i in range(6,50):
        u=a.data[i,:,:3].astype(float)*weights;v=b.data[i,:,:3].astype(float)*weights
        u/=np.linalg.norm(u);v/=np.linalg.norm(v)
        difference=float(min(np.linalg.norm(u-v),np.linalg.norm(u+v)))
        rows.append(dict(native_mode=int(a.modes[i]),reference_frequency_hz=float(a.mode_cycles[i]),
            control_frequency_hz=float(b.mode_cycles[i]),frequency_relative_error=float(abs(a.mode_cycles[i]/b.mode_cycles[i]-1)),
            unit_skin_shape_relative_difference=difference,first_twenty_elastic=i<26))
    first=rows[:20];ma=native_mass_properties_f06(reference/'main_sol103.f06');mb=native_mass_properties_f06(control/'main_sol103.f06')
    inertia=float(np.linalg.norm(np.asarray(ma['inertia_cg_kg_m2'])-mb['inertia_cg_kg_m2'])/np.linalg.norm(mb['inertia_cg_kg_m2']))
    result=dict(status='PASS',scope='SAME_GEOMETRY_MASS_FORMULATION_CONTROL_FIRST_20_ELASTIC',
        maximum_first_twenty_frequency_relative_error=max(r['frequency_relative_error'] for r in first),
        maximum_first_twenty_unit_skin_shape_difference=max(r['unit_skin_shape_relative_difference'] for r in first),
        maximum_all_elastic_frequency_relative_error=max(r['frequency_relative_error'] for r in rows),
        inertia_tensor_relative_difference=inertia,mass_relative_difference=abs(ma['mass_kg']/mb['mass_kg']-1),
        cg_distance_m=float(np.linalg.norm(np.array(ma['cg_m'])-mb['cg_m'])),
        frequency_tolerance=.001,unit_skin_shape_tolerance=.01,inertia_tensor_tolerance=.001,
        higher_modes='Listed without a mode-by-mode shape acceptance; close-frequency modes may rotate within their subspace.')
    if (result['maximum_first_twenty_frequency_relative_error']>=.001 or
            result['maximum_first_twenty_unit_skin_shape_difference']>=.01 or inertia>=.001 or
            result['mass_relative_difference']>=1e-6 or result['cg_distance_m']>=1e-5):result['status']='FAIL'
    write_csv(root/'results_analysis/mass_representation_comparison.csv',rows)
    dump(root/'results_analysis/mass_representation_comparison.json',result)
    if result['status']!='PASS':raise ValueError('The reference material mass representation differs materially from the physical control.')
    return result


def total_solver_calls(root):
    return sum(json.loads((root/name/'results_analysis/analysis_summary.json').read_text(encoding='utf-8')).get('solver_calls',0)
               for name in ('reference_0','mapped_23','reference_mass_control')
               if (root/name/'results_analysis/analysis_summary.json').is_file())


def run_checks(options, config, *, run_requested):
    from Nastran.locked_morph_stiffness import prepare_static, static_review
    from Nastran.locked_morph_containment import check_case
    from Nastran.locked_morph_report import write_report
    root = options['output_dir'];path = root/'results_analysis/analysis_summary.json'
    state = json.loads(path.read_text(encoding='utf-8'));state.pop('error',None)
    data = np.load(root/'results_analysis/reference_material_mass.npz')
    masses = dict(zip(map(int, data['element_ids']), map(float, data['mass_kg'])))
    reference_skin = read_bdf(root/'reference_0/main_sol103.bdf', xref=False, debug=False)
    static_template = None
    try:
        for name in ('reference_0','mapped_23'):
            case = root/name;model = read_bdf(case/'main_sol103.bdf', xref=False, debug=False)
            check_reference_mass(model, masses)
            containment_path = case/'results_analysis/containment_summary.json'
            containment = json.loads(containment_path.read_text(encoding='utf-8')) if containment_path.is_file() else {}
            if containment.get('input_mtime_ns') != (case/'main_sol103.bdf').stat().st_mtime_ns:
                containment = check_case(case, config)
            if containment.get('status') != 'PASS':
                raise ValueError('Material containment failed: '+name)
            state['status'] = 'RUNNING_SOL103';dump(path, state)
            native = native_job(case, config, 103, run_requested=run_requested)
            state['solver_calls'] = total_solver_calls(root);dump(path,state)
            modal = modal_review(case, model, reference_skin)
            if modal['modal_basis_selection']['status'] != 'PASS':
                raise ValueError('Required first-ten 5S/5A elastic basis not obtained: '+name)
            static_case, static_template = prepare_static(case, model, static_template)
            state['status'] = 'RUNNING_SOL101';dump(path, state)
            native_static = native_job(case/'stiffness', config, 101, run_requested=run_requested)
            state['solver_calls'] = total_solver_calls(root);dump(path,state)
            stiffness = static_review(case, static_case)
            if stiffness['status'] != 'PASS':
                raise ValueError('Locked stiffness/load transfer verification failed: '+name)
            current = json.loads((case/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
            stiffness['native_warning_review'] = review_reference_mass_warnings(case/'stiffness',static_case['model'],modal['physical_modes'],stem='main_sol101')
            current.update(native_modal_job=native,native_static_job=native_static,stiffness=stiffness,containment=containment)
            if isinstance(current.get('native_warning_review'),dict):
                current['native_warning_review']['status']='REVIEWED_INTRINSIC_SEMIDEFINITE_INERTIA_PENDING_MASS_CONTROL'
            dump(case/'results_analysis/analysis_summary.json', current)
            state['cases'][name].update(status=current['status'],modal_basis_selection=modal['modal_basis_selection'],
                physical_modes=modal['physical_modes'],stiffness=stiffness,containment=containment,
                native_modal_job=native,native_static_job=native_static)
            dump(path,state)
        control_case,control_model = prepare_mass_control(root,config)
        control_native = native_job(control_case,config,103,run_requested=run_requested)
        control = review_mass_control(control_case,control_model)
        state['mass_representation_control'] = dict(directory=str(control_case),status=control['status'],
            native_job=control_native,comparison=compare_mass_representation(root))
        complete=True
        for name in ('reference_0','mapped_23'):
            case=root/name;local=case/'results_analysis/analysis_summary.json'
            current=json.loads(local.read_text(encoding='utf-8'))
            if isinstance(current.get('native_warning_review'),dict):
                current['native_warning_review']['status']='REVIEWED_INTRINSIC_SEMIDEFINITE_INERTIA_WITH_MASS_CONTROL'
            if isinstance(current.get('stiffness',{}).get('native_warning_review'),dict):
                current['stiffness']['native_warning_review']['status']='REVIEWED_INTRINSIC_SEMIDEFINITE_INERTIA_WITH_MASS_CONTROL'
                dump(case/'results_analysis/stiffness_summary.json',current['stiffness'])
            geometry_path=case/'results_analysis/generated_structure_check.json'
            if geometry_path.is_file():
                geometry=json.loads(geometry_path.read_text(encoding='utf-8'))
                geometry.update(native_status='NORMAL_END',modal_mechanism_check='PASS')
                dump(geometry_path,geometry)
            review=current.get('shape_review',{})
            reviewed=(review.get('status')=='PASS' and
                review.get('input_mtime_ns')==(case/'main_sol103.bdf').stat().st_mtime_ns and
                review.get('native_op2_mtime_ns')==(case/'main_sol103.op2').stat().st_mtime_ns)
            current['status']='COMPLETED_WITH_LOCKED_EQUIVALENT_MODEL_ASSUMPTIONS' if reviewed else 'NUMERICAL_PASS_PENDING_SHAPE_REVIEW'
            complete=complete and reviewed;dump(local,current)
            state['cases'][name].update(status=current['status'],stiffness=current.get('stiffness',{}),shape_review=review if reviewed else {'status':'PENDING'})
        state.update(solver_calls=total_solver_calls(root),status='COMPLETED_WITH_LOCKED_EQUIVALENT_MODEL_ASSUMPTIONS' if complete else 'NUMERICAL_CHECKS_COMPLETE_PENDING_SHAPE_REVIEW')
        dump(path,state)
        write_report(root)
    except Exception as error:
        state.update(status='FAILED',error=str(error),solver_calls=total_solver_calls(root));dump(path,state)
        raise
    return state
