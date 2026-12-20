"""Frozen-model elevator audit and native extra-point aerodynamic coupling."""

from __future__ import annotations

from Nastran.output_layout import copy_result, output_entry, read_result_text, unlink_result, write_result_text

import hashlib
import re
import shutil
from pathlib import Path

import numpy as np

from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_search import read_modal_eigenvalues_f06, read_f06_roots, modal_participation
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck
from Nastran.runner.runner import run_nastran


INCLUDE = re.compile(r"INCLUDE\s+['\"]([^'\"]+)['\"]", re.I)
ASE_DIAGNOSTICS = (
    'elevator_aero_definition.csv','elevator_boxes.vtk','elevator_hinge.vtk','elevator_direction.md',
    'stage_acceptance.csv','frozen_inputs.csv','stage1_open_loop_roots.csv','stage1_trim_comparison.csv',
    'stage1_root_comparison.csv',
    'elevator_downwash_audit.csv','elevator_j_set.csv','elevator_modal_alignment.csv',
    'elevator_dmi_readback.csv',
    'elevator_dynamic_coupling.csv','elevator_generalized_force.csv','elevator_matrix_index.csv',
    'elevator_structural_gaf_invariance.csv','elevator_input_reversal.csv',
    'elevator_static_dynamic_comparison.csv','elevator_downwash_summary.csv','solver_warnings.csv',
)


def prepare_ase_outputs(root):
    from Nastran.runner.runner import _clear_solver_outputs
    for name in ASE_DIAGNOSTICS:
        unlink_result(root/name, missing_ok=True)
    cases = [('stage1/sol144','main_sol144'),('stage1/sol144','main_static_downwash'),
             ('stage1/sol145','main_sol145')]
    cases += [(f'stage2/{name}','main_coupling') for name in ('baseline','positive','negative')]
    for relative,stem in cases:
        directory = root/relative
        if directory.is_dir():
            _clear_solver_outputs(directory,stem,include_previous=False)
            names = ['static_downwash.op4'] if relative=='stage1/sol144' else (
                ['basis.op4',*[f'gaf_{i:02d}.op4' for i in range(1,25)]] if relative.startswith('stage2/') else [])
            for name in names:
                path = directory/name
                if path.is_symlink() or path.resolve().parent != directory.resolve():
                    raise ValueError('ASE cleanup target leaves the managed directory.')
                unlink_result(path, missing_ok=True)


def read_deck(path):
    from pyNastran.bdf.bdf import read_bdf
    return read_bdf(str(path), xref=False, validate=False, debug=False)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def copy_deck(source, destination, manifest):
    """Copy the include tree without regenerating any frozen bulk data."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    copy_result(source, destination)
    manifest.append(dict(source=str(source), copy=str(destination), sha256=digest(source)))
    for include in INCLUDE.findall(read_result_text(source, encoding='utf-8')):
        relative = Path(include)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Frozen ASE decks require local relative INCLUDE paths.')
        copy_deck(source.parent / relative, destination.parent / relative, manifest)


def box_geometry(model):
    boxes = {}
    for cid in sorted(model.caeros):
        card = model.caeros[cid]
        if card.type != 'CAERO1':
            raise ValueError('The frozen ASE model must contain CAERO1 lifting surfaces only.')
        card.cross_reference(model)
        points, elements = card.panel_points_elements()
        for box_id, element in zip(card.box_ids.ravel(), elements):
            corners = points[element]
            # Exact quad area/normal via diagonals (handles tapered trapezoids symmetrically).
            normal = 0.5 * np.cross(corners[2]-corners[0], corners[3]-corners[1])
            area = float(np.linalg.norm(normal))
            if not area > 0:
                raise ValueError(f'Degenerate aerodynamic box {box_id}.')
            # pyNastran's panel connectivity is LE-left, LE-right, TE-right, TE-left.
            le = (corners[0]+corners[1])/2
            te = (corners[2]+corners[3])/2
            boxes[int(box_id)] = dict(caero=cid, corners=corners, area=area,
                control_point=le+.75*(te-le), normal=normal/area, chord=float(np.linalg.norm(te-le)))
    return boxes


def elevator_definition(static, dynamic, label='ELEV'):
    controls = [c for c in static.aesurf.values() if c.label == label]
    if len(controls) != 1:
        raise ValueError('Expected exactly one semantic ELEV AESURF.')
    control = controls[0]
    if control.aelist_id2 is not None:
        raise ValueError('This frozen case has one full-span elevator, not a dual-list control.')
    ids = list(static.aelists[control.aelist_id1].elements)
    old, new = box_geometry(static), box_geometry(dynamic)
    if len(ids) != len(set(ids)) or not set(ids).issubset(old):
        raise ValueError('ELEV AELIST contains duplicate or missing aerodynamic box IDs.')
    if len(old) != 1824 or len(new) != 1824 or len(ids) != 64:
        raise ValueError('Frozen box counts changed (expected 1824 total and 64 elevator).')
    rows = []
    for bid in sorted(old):
        if bid not in new or not np.array_equal(old[bid]['corners'], new[bid]['corners']):
            raise ValueError(f'CAERO geometry or numbering changed for box {bid}.')
        splines = [s for s in dynamic.splines.values() if s.box1 <= bid <= s.box2]
        if len(splines) != 1:
            raise ValueError(f'Box {bid} has {len(splines)} SPLINE owners.')
        s = splines[0]
        original = [s0 for s0 in static.splines.values() if s0.box1 <= bid <= s0.box2]
        if len(original) != 1 or original[0].raw_fields() != s.raw_fields():
            raise ValueError('SPLINE definition changed between static and dynamic models.')
        if static.sets[s.setg].ids != dynamic.sets[s.setg].ids:
            raise ValueError('SPLINE structural SET1 changed.')
        if bid in ids:
            g = new[bid]
            rows.append(dict(box_id=bid, caero_id=g['caero'], aesurf_id=control.aesurf_id,
                aelist_id=control.aelist_id1, hinge_cid=control.cid1,
                spline_id=s.eid, set_id=s.setg, set_node_count=len(dynamic.sets[s.setg].ids),
                area_m2=g['area'], control_x=g['control_point'][0],
                control_y=g['control_point'][1], control_z=g['control_point'][2], status='PASS'))
    coord = static.coords[control.cid1]
    coord.setup()
    axis = np.asarray(coord.j)
    if not np.allclose(axis, [0, 1, 0], atol=1e-10):
        raise ValueError('Unexpected elevator hinge direction.')
    pairs = {}
    for bid in ids:
        cp = new[bid]['control_point'].copy()
        cp[1] *= -1
        other = min(ids, key=lambda i: np.linalg.norm(new[i]['control_point']-cp))
        if np.linalg.norm(new[other]['control_point']-cp) > 1e-8:
            raise ValueError('Elevator boxes do not have a complete mirror pairing.')
        pairs[bid] = other
    for row in rows:
        row.update(mirror_box_id=pairs[row['box_id']], side='LEFT' if row['control_y']<0 else 'RIGHT',
                   hinge_x=coord.origin[0],hinge_y=coord.origin[1],hinge_z=coord.origin[2],
                   hinge_axis_x=axis[0],hinge_axis_y=axis[1],hinge_axis_z=axis[2])
    return dict(control=control, ids=sorted(ids), boxes=new, hinge_origin=np.asarray(coord.origin),
                hinge_axis=axis, pairs=pairs, rows=rows)


def write_elevator_vtk(path, definition):
    points = np.vstack([definition['boxes'][i]['corners'] for i in definition['ids']])
    lines = ['# vtk DataFile Version 3.0', 'Frozen ELEV aerodynamic boxes', 'ASCII',
             'DATASET POLYDATA', f'POINTS {len(points)} double']
    lines += [' '.join(f'{x:.14g}' for x in p) for p in points]
    count = len(definition['ids'])
    lines += [f'POLYGONS {count} {5*count}']
    lines += [f'4 {4*i} {4*i+1} {4*i+2} {4*i+3}' for i in range(count)]
    lines += [f'CELL_DATA {count}', 'SCALARS aerodynamic_box_id int 1', 'LOOKUP_TABLE default']
    lines += [str(i) for i in definition['ids']]
    write_result_text(path, '\n'.join(lines)+'\n', encoding='ascii')
    origin = definition['hinge_origin']
    points = [origin, origin+3*definition['hinge_axis']]
    write_result_text(path.with_name('elevator_hinge.vtk'), '\n'.join([
        '# vtk DataFile Version 3.0', 'ELEV positive hinge axis', 'ASCII', 'DATASET POLYDATA',
        'POINTS 2 double', *[' '.join(map(str,p)) for p in points], 'LINES 1 3', '2 0 1'])+'\n')


def single_point_deck(source_model, root, q):
    aero = source_model.aero
    mach, velocity = .6, 184.8393
    ratio = 2*q/(aero.rho_ref*velocity**2)
    bulk = new_bulk_model()
    bulk.add_eigrl(1, nd=50, norm='MASS')
    for name, values in [('POST',[-1]), ('LMODES',[50]), ('VREF',[1.])]:
        bulk.add_param(name, values)
    for card in source_model.mkaeros:
        if not np.allclose(card.machs, [mach]):
            raise ValueError('Frozen reduced-frequency table must be for Mach 0.6 only.')
        bulk.add_mkaero1(card.machs, card.reduced_freqs)
    bulk.add_flfact(23001, [ratio])
    bulk.add_flfact(23002, [mach])
    bulk.add_flfact(23003, [-velocity])
    flutter = bulk.add_flutter(25001, 'PK', 23001, 23002, 23003, nvalue=50, epsilon=1e-5)
    flutter.imethod = 'TCUB'
    write_bulk_include(bulk, root/'flutter_parameters.bdf', size=16)
    write_case_control_deck(root/'main_sol145.bdf',145,'MA37 ASE frozen single flight state',[],
        ['ECHO = NONE', 'NSM = 19001', 'RESVEC = NO', 'SUBCASE 1', '  METHOD = 1',
         '  FMETHOD = 25001', '  DISPLACEMENT(PLOT) = ALL', '  SVEC(PLOT) = ALL'],
        ["INCLUDE 'structure_model_modal.bdf'", "INCLUDE 'surface_beam_modal_coupling.bdf'",
         "INCLUDE 'caero_flutter_model.bdf'", "INCLUDE 'flutter_parameters.bdf'"])
    return {1: dict(mach=mach, velocity_m_s=velocity, density_ratio=ratio,
                   density_kg_m3=aero.rho_ref*ratio, dynamic_pressure_pa=q)}


def validate_result(root, stem):
    from pyNastran.op2.op2 import read_op2
    result = read_op2(str(root/(stem+'.op2')), debug=False)
    if not result.eigenvectors and not result.displacements:
        raise ValueError(f'{stem} OP2 has no structural result.')
    text = read_result_text(root/(stem+'.f06'), encoding='utf-8', errors='replace')
    errors = [s for s in text.splitlines() if 'FATAL' in s or
              ('WARNING' in s and any(w in s for w in ('SINGULAR', 'ILL-CONDITION', 'NOT CONVERG')))]
    if errors:
        raise ValueError('\n'.join(errors))
    return result, text


def validate_modes(path, baseline):
    old, new = read_modal_eigenvalues_f06(baseline), read_modal_eigenvalues_f06(path)
    if len(new) != 50 or sum(r['frequency_hz'] < .001 for r in new.values()) != 6:
        raise ValueError('Frozen 50-mode subspace or six rigid modes were not recovered.')
    for i in range(7,51):
        if not np.isclose(new[i]['frequency_hz'],old[i]['frequency_hz'],rtol=1e-5):
            raise ValueError(f'Normal-mode frequency changed for mode {i}.')
    return new


def trim_variables(text):
    pattern = r'^\s+\d+\s+(ANGLEA|ELEV|URDD3)\s+.*?(?:FIXED|FREE)\s+([-+\d.E]+)\s+'
    values = {label: float(value) for label,value in re.findall(pattern,text,re.M)}
    if set(values) != {'ANGLEA','ELEV','URDD3'}:
        raise ValueError('Missing frozen trim variables in SOL144 F06.')
    return values


def compare_open_loop_roots(current_path, baseline_path, rho):
    from scipy.optimize import linear_sum_assignment
    from Nastran.flutter_search import read_pk_modal_vectors_f06, root_classification
    sets = []
    for path in (baseline_path,current_path):
        masses = read_modal_eigenvalues_f06(path)
        roots = [r for r in read_f06_roots(path,rho) if r['subcase']==1]
        vectors = [v for v in read_pk_modal_vectors_f06(path) if v['subcase']==1]
        for row in roots:
            value = complex(row['eigenvalue_real'],row['eigenvalue_imag'])
            native = min(vectors,key=lambda v:abs(v['eigenvalue']-value))
            rb,el,weights,vector = modal_participation(native['coordinates'],
                [masses[i]['generalized_mass'] for i in sorted(masses)],
                [masses[i]['frequency_hz']<.001 for i in sorted(masses)])
            row.update(P_RB=rb,P_EL=el,vector=vector,
                       root_class=root_classification(el,abs(value.imag)>1e-6))
        if len(roots)!=50:
            raise ValueError('Frozen single-q comparison is missing roots.')
        sets.append(roots)
    old,new = sets
    mac = np.array([[abs(np.vdot(a['vector'],b['vector']))**2 for b in new] for a in old])
    cost = 1-mac
    for i,a in enumerate(old):
        for j,b in enumerate(new):
            if a['root_class'] != b['root_class']:
                cost[i,j] += 2
            if a['root_class'].startswith('RIGID'):
                x = complex(a['eigenvalue_real'],a['eigenvalue_imag'])
                y = complex(b['eigenvalue_real'],b['eigenvalue_imag'])
                cost[i,j] += abs(x-y)/max(abs(x),abs(y),1e-5)
    rows = []
    for i,j in zip(*linear_sum_assignment(cost)):
        a,b = old[i],new[j]
        elastic = a['root_class']=='ELASTIC_COMPLEX'
        relative = abs(a['frequency_hz']-b['frequency_hz'])/max(a['frequency_hz'],1.)
        dg = abs((a['nastran_damping_g'] or 0)-(b['nastran_damping_g'] or 0))
        ok = a['root_class']==b['root_class'] and (not elastic or (mac[i,j]>=.8 and relative<=1e-5 and dg<=1e-6))
        rows.append(dict(baseline_point=a['branch'],current_point=b['branch'],root_class=b['root_class'],
            baseline_real=a['eigenvalue_real'],current_real=b['eigenvalue_real'],
            baseline_P_RB=a['P_RB'],current_P_RB=b['P_RB'],complex_mac=mac[i,j],
            frequency_relative_error=relative,g_difference=dg,status='PASS' if ok else 'FAIL',
            rigid_note='Retained, not zeroed; rigid near-zero individual MAC is diagnostic only' if not elastic else ''))
    write_csv(current_path.parents[2]/'stage1_root_comparison.csv',rows)
    if any(r['status']=='FAIL' for r in rows):
        raise ValueError('Frozen open-loop root classification or elastic trajectory changed.')
    return rows


def verify_frozen(manifest):
    for item in manifest:
        if digest(item['source']) != item['sha256'] or (item['copy'] and digest(item['copy']) != item['sha256']):
            raise ValueError(f'Frozen input changed: {item["source"]}')


@output_entry
def run_elevator_coupling(config, *, run_requested):
    settings = config.ase_elevator
    base = config.config_path.parent
    static_path = (base/settings['sol144_deck']).resolve()
    dynamic_path = (base/settings['sol145_deck']).resolve()
    root = config.output_dir_path
    root.mkdir(parents=True, exist_ok=True)
    prepare_ase_outputs(root)
    checks, manifest = [], []
    def check(name, status, detail=''):
        checks.append(dict(check=name, status=status, detail=detail))
        write_csv(root/'stage_acceptance.csv',checks)
    try:
        static, dynamic = read_deck(static_path), read_deck(dynamic_path)
        definition = elevator_definition(static, dynamic, settings.get('control_label','ELEV'))
        write_csv(root/'elevator_aero_definition.csv', definition['rows'])
        write_elevator_vtk(root/'elevator_boxes.vtk',definition)
        write_result_text(root/'elevator_direction.md', 
            '# Elevator direction\n\nOne full-span ELEV, paired about y=0 for diagnostics only.\n'
            'Positive delta is a right-hand rotation about global +Y. The trailing edge moves '
            'toward global -Z. Angles are radians. The existing NACA reference axes are '
            '(-X,+Y,-Z); NACA CZ and global FZ have opposite signs, while MY has the same sign.\n'
            'Dynamic reference is undeformed, nominal delta=0; no trimmed deformation is used.\n',
            encoding='ascii')
        check('elevator_definition','PASS','64 unchanged boxes; complete SPLINE and mirror pairing')
        stage1 = root/'stage1'
        copy_deck(static_path,stage1/'sol144'/'main_sol144.bdf',manifest)
        copy_deck(dynamic_path,stage1/'sol145'/'main_sol145.bdf',manifest)
        # Only the single-point main deck and flutter parameters are intentionally replaced.
        for item in manifest:
            if (item['copy'].endswith('stage1\\sol145\\main_sol145.bdf')
                    or item['copy'].endswith('stage1\\sol145\\flutter_parameters.bdf')):
                item['generated_target'] = item['copy']
                item['copy'] = ''
        points = single_point_deck(dynamic,stage1/'sol145',config.q_inf)
        write_csv(root/'frozen_inputs.csv',manifest)
        if not run_requested:
            check('stage1_solver','NOT_RUN')
            check('stage2_solver','NOT_RUN','Requires successful real stage1 solves')
            return dict(output_dir=str(root), stage1='NOT_RUN', stage2='NOT_RUN')
        for sol in (144,145):
            directory = stage1/f'sol{sol}'
            run_nastran(directory,config,bdf_filename=f'main_sol{sol}.bdf')
            validate_result(directory,f'main_sol{sol}')
            check(f'stage1_sol{sol}_solver','PASS')
        old_trim = trim_variables(read_result_text(static_path.with_suffix('.f06'), errors='replace'))
        new_trim = trim_variables(read_result_text(stage1/'sol144'/'main_sol144.f06', errors='replace'))
        if any(not np.isclose(old_trim[k],new_trim[k],rtol=1e-6,atol=1e-8) for k in old_trim):
            raise ValueError('Stage1 trim differs from the frozen SOL144 baseline.')
        write_csv(root/'stage1_trim_comparison.csv',[dict(variable=k,baseline=old_trim[k],
                  current=new_trim[k],status='PASS') for k in old_trim])
        masses = validate_modes(stage1/'sol145'/'main_sol145.f06',dynamic_path.with_suffix('.f06'))
        from Nastran.flutter_search import read_pk_modal_vectors_f06, root_classification
        roots = read_f06_roots(stage1/'sol145'/'main_sol145.f06',dynamic.aero.rho_ref,points=points)
        vectors = read_pk_modal_vectors_f06(stage1/'sol145'/'main_sol145.f06')
        if len(roots) != 50:
            raise ValueError('The single-point SOL145 did not return all 50 roots.')
        for row in roots:
            candidates = [v for v in vectors if v['subcase']==row['subcase']]
            eigenvalue = complex(row['eigenvalue_real'],row['eigenvalue_imag'])
            v = min(candidates,key=lambda v:abs(v['eigenvalue']-eigenvalue))
            values = [masses[i] for i in sorted(masses)]
            rb, el, weights, coefficients = modal_participation(v['coordinates'],
                [v['generalized_mass'] for v in values], [v['frequency_hz'] < .001 for v in values])
            row.update(P_RB=rb, P_EL=el, elastic_fraction=el,
                       root_class=root_classification(el,abs(eigenvalue.imag)>1e-6))
        write_csv(root/'stage1_open_loop_roots.csv',[{k:v for k,v in r.items()
                  if k not in {'coefficients','modal_weights'}} for r in roots])
        compare_open_loop_roots(stage1/'sol145'/'main_sol145.f06',dynamic_path.with_suffix('.f06'),dynamic.aero.rho_ref)
        check('stage1_root_comparison','PASS','Elastic roots matched; rigid real roots retained and classified')
        verify_frozen(manifest)
        check('stage1_gate','PASS','Real SOL144 and single-q SOL145; 50 modes with six rigid modes')
        return run_dynamic_stage(config, dynamic, definition, manifest, check)
    except Exception as error:
        check('pipeline','FAIL',str(error))
        raise


def run_dynamic_stage(config, dynamic, definition, manifest, check):
    root = config.output_dir_path/'stage2'
    k_values = sorted({float(k) for c in dynamic.mkaeros for k in c.reduced_freqs})
    downwash = elevator_downwash(definition, dynamic.aero.cref)
    write_csv(config.output_dir_path/'elevator_downwash_audit.csv', downwash['rows'])
    from pyNastran.op4.op4 import read_op4
    static_path = export_static_downwash(config)
    static = read_op4(str(static_path),precision='double')
    controls = static['UXVBRL'].data
    columns = np.flatnonzero(controls[-1,:])
    if len(columns) != 1 or controls[-1,columns[0]] != 1:
        raise ValueError('Native static ELEV control-column mapping is ambiguous.')
    native_d1 = static['WJVBRL'].data[:,columns[0]:columns[0]+1]
    if not np.allclose(native_d1,downwash['d1'],rtol=0,atol=1e-10):
        raise ValueError('Geometric D1JE disagrees with the existing AESURF native ADG downwash.')
    check('native_static_downwash','PASS','Existing AESURF ADG column confirms j-row addresses and sign')
    for name, sign in [('baseline',0), ('positive',1), ('negative',-1)]:
        directory = root/name
        directory.mkdir(parents=True, exist_ok=True)
        for filename in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf',
                         'caero_flutter_model.bdf','flutter_parameters.bdf'):
            copy_result(config.output_dir_path/'stage1'/'sol145'/filename,directory/filename)
        write_matrix_deck(directory,dynamic,downwash,k_values,sign)
        for filename in ['basis.op4', *[f'gaf_{i+1:02d}.op4' for i in range(len(k_values))]]:
            unlink_result(directory/filename, missing_ok=True)
        run_nastran(directory,config,bdf_filename='main_coupling.bdf')
        if name == 'baseline':
            order = native_aero_dofs(directory/'main_coupling.f06','J')
            if [bid for row,bid,component in order] != downwash['ids']:
                raise ValueError('Native j-set order differs from the proposed DMI row map.')
            write_csv(config.output_dir_path/'elevator_j_set.csv',
                [dict(j_row=row,box_id=bid,component=component) for row,bid,component in order])
        check(f'stage2_{name}_solver','PASS')
    # Matrix acceptance is separate from the ordinary flutter OP2 gate.
    return validate_coupling(config,definition,k_values,downwash,manifest,check)


def elevator_downwash(definition, reference_chord):
    ids = sorted(definition['boxes'])
    d1, d2 = np.zeros((len(ids),1)), np.zeros((len(ids),1))
    rows = []
    for j, bid in enumerate(ids):
        g = definition['boxes'][bid]
        # Aerodynamic positive normal is chord cross span (opposite VTK connectivity).
        normal = -g['normal']
        if bid in definition['ids']:
            displacement = np.cross(definition['hinge_axis'],g['control_point']-definition['hinge_origin'])
            slope = np.cross(definition['hinge_axis'],np.array([1.,0.,0.]))
            # MSC's downwash convention is opposite the surface-normal motion.
            d1[j,0] = -normal @ slope
            d2[j,0] = -normal @ displacement / (.5*reference_chord)
        rows.append(dict(j_row=j+1,box_id=bid,d1je=d1[j,0],d2je=d2[j,0],
                         directly_controlled=bid in definition['ids']))
    for j,bid in enumerate(ids):
        if bid in definition['ids']:
            mirror = ids.index(definition['pairs'][bid])
            if not np.allclose([d1[j,0],d2[j,0]], [d1[mirror,0],d2[mirror,0]],rtol=0,atol=1e-8):
                raise ValueError('Asymmetric elevator downwash.')
    return dict(d1=d1,d2=d2,ids=ids,rows=rows)


def write_matrix_deck(root, dynamic, downwash, k_values, sign):
    lines = []
    if sign:
        ids = set(dynamic.nodes) | set(dynamic.spoints) | set(dynamic.epoints)
        eid = 29000001
        if eid in ids:
            raise ValueError('EPOINT ID conflicts with the frozen structure.')
        bulk = new_bulk_model()
        bulk.add_epoint(eid)
        for name, matrix in [('D1JE',downwash['d1']),('D2JE',downwash['d2'])]:
            # The installed DMI writer packs sparse rows from row 1. Supply the full
            # column so solver row addresses cannot silently shift to the first boxes.
            bulk.add_dmi(name,2,2,2,len(matrix),1,[1]*len(matrix),
                         list(range(1,len(matrix)+1)),(sign*matrix[:,0]).tolist())
        write_bulk_include(bulk,root/'elevator_downwash.bdf',size=16,is_double=True)
        lines.append("INCLUDE 'elevator_downwash.bdf'")
    declarations = ["ASSIGN OUTPUT4='basis.op4',UNIT=90,FORM=FORMATTED"]
    declarations += [f"ASSIGN OUTPUT4='gaf_{i+1:02d}.op4',UNIT={101+i},FORM=FORMATTED"
                     for i in range(len(k_values))]
    alters = ['COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'SDR1.*QHH'",
              'TYPE PARM,,I,N,ASEUNIT $', 'ASEUNIT=100+CNTR $',
              'OUTPUT4 QHH,QKH,,,//0/ASEUNIT/0//17 $',
              "MESSAGE //'ASE GAF'/CNTR/MACHNO/KBAR $",
              "SDR1 ,,QHH,,,,,,,,,,,/,QHHA,/CNTR/'STATICS' $",
              "ALTER 'sys108 = getsys'",
              'OUTPUT4 PHDH,MHH,GDKI,GPIK,//0/90/0//17 $',
              'IF (NOUE>-1) THEN $',
              "UPARTN USETD,PHDH/EPHI,,,/'D'/'E'//1 $",
              'OUTPUT4 EPHI,D1JE,D2JE,,//0/90/0//17 $', 'ENDIF $',
              "MESSAGE //'ASE AMP EXPORT COMPLETE - NO CLOSED LOOP EIGENSOLUTION' $",
              'EXIT $', 'ENDALTER', 'DIAG 50']
    deck = write_case_control_deck(root/'main_coupling.bdf',145,'MA37 native extra-point GAF verification',
        alters, ['ECHO = NONE','NSM = 19001','RESVEC = NO','SUBCASE 1',
        '  METHOD = 1','  FMETHOD = 25001'],
        ["INCLUDE 'structure_model_modal.bdf'", "INCLUDE 'surface_beam_modal_coupling.bdf'",
         "INCLUDE 'caero_flutter_model.bdf'", "INCLUDE 'flutter_parameters.bdf'", *lines,
         'PARAM,OPGEOM,1'])
    write_result_text(deck, '\n'.join(declarations)+'\n'+read_result_text(deck),encoding='ascii')


def export_static_downwash(config):
    """Expose the existing AESURF's ADG downwash without changing the trim input."""
    root = config.output_dir_path/'stage1'/'sol144'
    text = read_result_text(root/'main_sol144.bdf')
    export = ['COMPILE PFAERO SOUIN=MSCSOU NOLIST', "ALTER 'ADG.*control'",
              'OUTPUT4 WJVBRL,UXVBRL,,,//0/91/0//17 $', 'ENDALTER']
    text = text.replace('CEND','\n'.join(export)+'\nCEND',1)
    write_result_text(root/'main_static_downwash.bdf', 
        "ASSIGN OUTPUT4='static_downwash.op4',UNIT=91,FORM=FORMATTED\n"+text)
    unlink_result(root/'static_downwash.op4', missing_ok=True)
    run_nastran(root,config,bdf_filename='main_static_downwash.bdf')
    return root/'static_downwash.op4'


def validate_coupling(config, definition, k_values, downwash, manifest, check):
    from pyNastran.op4.op4 import read_op4
    root = config.output_dir_path
    def matrices(path):
        values = read_op4(str(path),precision='double')
        return {name: v.data.toarray() if hasattr(v.data,'toarray') else v.data for name,v in values.items()}
    basis = {name: matrices(root/'stage2'/name/'basis.op4') for name in ('baseline','positive','negative')}
    p0 = basis['baseline']['PHDH']
    transforms, alignment_rows, readback_rows = {}, [], []
    for name, sign in [('positive',1),('negative',-1)]:
        b = basis[name]
        audit = validate_native_downwash(b,downwash,sign,root/'stage2'/name/'elevator_downwash.bdf')
        readback_rows += [dict(case=name,**row) for row in audit]
        ephi = b['EPHI']
        if ephi.shape != (1,51) or not np.allclose(ephi,np.eye(1,51,50),atol=1e-12):
            raise ValueError('Native e-set/modal control-column mapping is not a unit EPOINT coordinate.')
        if b['MHH'].shape != (51,51) or np.any(b['MHH'][-1,:]):
            raise ValueError('EPOINT must have no artificial generalized mass.')
        extra = np.flatnonzero(abs(b['PHDH'][:,-1])>1e-10)
        if len(extra) != 1:
            raise ValueError('EPOINT physical-to-modal mapping is ambiguous.')
        physical = np.delete(b['PHDH'][:,:50],extra,axis=0)
        if physical.shape != p0.shape:
            raise ValueError('Frozen physical normal-mode row space changed.')
        # Same physical coordinates and mass-normalized bases: solve their change of
        # coordinates, then verify mass orthogonality before comparing GAF blocks.
        transform = np.linalg.solve(p0.T@p0,p0.T@physical)
        residual = np.linalg.norm(p0@transform-physical)/np.linalg.norm(physical)
        mass_error = np.linalg.norm(transform.T@basis['baseline']['MHH']@transform-b['MHH'][:50,:50])
        m0 = basis['baseline']['MHH']
        current_mass = b['MHH'][:50,:50]
        weighted = np.linalg.cholesky(m0).T@transform@np.linalg.inv(np.linalg.cholesky(current_mass).T)
        rigid_mac = float(np.linalg.svd(weighted[:6,:6],compute_uv=False).min()**2)
        elastic_mac = float(np.linalg.svd(weighted[6:,6:],compute_uv=False).min()**2)
        if residual>1e-6 or mass_error>1e-6 or min(rigid_mac,elastic_mac)<1-1e-6:
            raise ValueError('Modal subspaces cannot be aligned without changing generalized mass.')
        transforms[name] = np.linalg.inv(transform)
        alignment_rows.append(dict(case=name,physical_subspace_residual=residual,mass_error=mass_error,
                                   rigid_subspace_mac_min=rigid_mac,elastic_subspace_mac_min=elastic_mac,
                                   e_set_id=29000001,e_modal_column=51,e_physical_row=int(extra[0])+1))
    write_csv(root/'elevator_dmi_readback.csv',readback_rows)
    write_csv(root/'elevator_modal_alignment.csv',alignment_rows)
    check('native_dmi_and_e_set','PASS','1824x1 native DMI readback and unit e-set coordinate verified')
    write_csv(root/'elevator_downwash_summary.csv',[dict(matrix=name,rows=1824,columns=1,
        nnz=int(np.count_nonzero(basis['positive'][name])),
        frobenius_norm=float(np.linalg.norm(basis['positive'][name])),
        first_nonzero_j_row=int(np.flatnonzero(basis['positive'][name][:,0])[0])+1,
        last_nonzero_j_row=int(np.flatnonzero(basis['positive'][name][:,0])[-1])+1,
        unit='per rad',status='PASS') for name in ('D1JE','D2JE')])
    summary, detailed, indexes, invariant, sign_rows = [], [], [], [], []
    first = None
    for i,k in enumerate(k_values):
        data = {name: matrices(root/'stage2'/name/f'gaf_{i+1:02d}.op4')
                for name in ('baseline','positive','negative')}
        columns = {}
        for name in ('positive','negative'):
            q = data[name]['QHH']
            if q.shape != (51,51) or not np.isfinite(q).all() or np.any(q[-1,:]):
                raise ValueError('Invalid native augmented QHH or nonzero unclosed control equation.')
            inv = transforms[name]
            block = inv.T@q[:50,:50]@inv
            error = np.linalg.norm(block-data['baseline']['QHH'])/np.linalg.norm(data['baseline']['QHH'])
            invariant.append(dict(k=k,case=name,structural_block_relative_error=error))
            if error>1e-6:
                raise ValueError('Adding elevator motion changed the original structural GAF block.')
            columns[name] = inv.T@q[:50,-1]
        column = columns['positive']
        noise_floor = max(1e-10,1e5*np.finfo(float).eps*np.linalg.norm(data['baseline']['QHH']))
        if not np.isfinite(column).all() or np.linalg.norm(column[6:])<=100*noise_floor:
            raise ValueError('Elastic elevator coupling is zero, nonfinite, or does not reverse sign.')
        reversal = np.linalg.norm(column+columns['negative'])/np.linalg.norm(column)
        sign_rows.append(dict(k=k,control_reversal_relative_error=reversal))
        if reversal>1e-8:
            raise ValueError('Elevator control force does not reverse with the input sign.')
        summary.append(dict(mach=.6,k=k,angular_frequency_rad_s=k*184.8393/(.5*8.338239),
            q_pa=config.q_inf,normalization='QHH per unit dynamic pressure; input rad',
            rigid_control_norm=float(np.linalg.norm(column[:6])),
            elastic_control_norm=float(np.linalg.norm(column[6:])),
            unit_rad_generalized_force_norm=float(config.q_inf*np.linalg.norm(column)),
            numerical_noise_floor=noise_floor,
            nnz_elastic=int(np.count_nonzero(abs(column[6:])>1e-10)),status='PASS'))
        for j,value in enumerate(column):
            detailed.append(dict(k=k,mode=j+1,subspace='RIGID' if j<6 else 'ELASTIC',
                qie_real=value.real,qie_imag=value.imag,
                force_per_rad_real=config.q_inf*value.real,force_per_rad_imag=config.q_inf*value.imag))
        indexes.append(dict(file=f'gaf_{i+1:02d}.op4',mach=.6,k=k,
                            qhh_rows=51,qhh_cols=51,structural_rows='1-50',elevator_column=51))
        if i == 0:
            first = data['positive']['QKH'][:,-1]
    write_csv(root/'elevator_dynamic_coupling.csv',summary)
    write_csv(root/'elevator_generalized_force.csv',detailed)
    write_csv(root/'elevator_matrix_index.csv',indexes)
    write_csv(root/'elevator_structural_gaf_invariance.csv',invariant)
    write_csv(root/'elevator_input_reversal.csv',sign_rows)
    validate_static_dynamic(config,definition,first,check)
    verify_frozen(manifest)
    for name in ('baseline','positive','negative'):
        directory = root/'stage2'/name
        for filename in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf','caero_flutter_model.bdf'):
            if digest(directory/filename) != digest(root/'stage1'/'sol145'/filename):
                raise ValueError('Frozen structural/aero INCLUDE changed in dynamic generation.')
        text = read_result_text(directory/'main_coupling.f04', errors='replace')
        if re.search(r'\b(?:FA1|CEAD)\s+BEGN',text):
            raise ValueError('Matrix-only stage incorrectly entered the closed-loop root solution.')
    messages = []
    paths = [root/'stage1'/'sol144'/'main_sol144.f06',root/'stage1'/'sol145'/'main_sol145.f06']
    paths += [root/'stage2'/name/'main_coupling.f06' for name in ('baseline','positive','negative')]
    for path in paths:
        for line in read_result_text(path, errors='replace').splitlines():
            if re.search(r'(?:USER|SYSTEM) (?:WARNING|FATAL) MESSAGE',line):
                messages.append(dict(file=str(path),message=line.strip()))
    write_csv(root/'solver_warnings.csv',messages,fields=['file','message'])
    check('stage2_gate','PASS','Nonzero elastic control column, native mapping, invariance and reversal verified')
    check('scope','PASS','Dynamic elevator input channel only; no actuator, sensor or feedback model')
    return dict(output_dir=str(root),stage1='PASS',stage2='PASS',boxes=1824,elevator_boxes=64,
                structural_modes=50,extra_points=1,closed_loop='NOT_BUILT')


def validate_native_downwash(native, downwash, sign, path):
    from pyNastran.bdf.bdf import read_bdf
    written = read_bdf(str(path),punch=True,xref=False,debug=False)
    rows = []
    for label,key in [('D1JE','d1'),('D2JE','d2')]:
        expected = sign*downwash[key]
        card = written.dmi[label].get_matrix()[0]
        # Audit solver readback against the actual 16-character card, not its
        # unrounded analytic value. Keep the input-format error independently bounded.
        if (card.shape != expected.shape or native[label].shape != expected.shape
                or not np.array_equal(card != 0,expected != 0)
                or not np.allclose(card,expected,rtol=1e-9,atol=1e-12)
                or not np.allclose(native[label],card,rtol=1e-14,atol=1e-15)):
            raise ValueError(f'Native {label} does not preserve its input row addresses/values.')
        rows.append(dict(matrix=label,input_format_max_absolute_error=float(np.max(abs(card-expected))),
                         native_readback_max_absolute_error=float(np.max(abs(native[label]-card))),status='PASS'))
    return rows


def native_aero_dofs(path, wanted):
    table, point, result = None, None, {}
    for line in read_result_text(Path(path), errors='replace').splitlines():
        header = re.search(r'INT GP\.\s+EXT GP\. DOF\s+(K|J)\s+SA',line)
        if header:
            if table != header[1]:
                point = None
            table = header[1]
            continue
        if table != wanted:
            continue
        match = re.search(r'\bG\s+(\d+)-',line)
        if match:
            point = int(match[1])
        if not re.match(r'^\s+\d+-',line) or point is None:
            continue
        component, row = line[39:42].strip(), line[42:48].strip()
        if component.isdigit() and row.isdigit():
            result[int(row)] = (point,int(component))
    if len(result) != (1824 if wanted=='J' else 3648):
        raise ValueError(f'Incomplete native {wanted}-set mapping.')
    return [(i,*result[i]) for i in sorted(result)]


def validate_static_dynamic(config, definition, forces, check):
    from Nastran.trim_diagnostics import control_derivatives
    root = config.output_dir_path
    static = read_deck(root/'stage1'/'sol144'/'main_sol144.bdf')
    coord = static.coords[static.aeros.rcsid]
    coord.setup()
    cg = coord.origin
    loads = np.zeros(2,dtype=complex)
    mapping = native_aero_dofs(root/'stage2'/'positive'/'main_coupling.f06','K')
    for row,bid,component in mapping:
        g = definition['boxes'][bid]
        normal, center = -g['normal'], g['corners'].mean(axis=0)
        if component == 3:
            loads[0] += forces[row-1]*normal[2]
            loads[1] += forces[row-1]*(normal@np.cross(np.array([0.,1.,0.]),center-cg))
        elif component == 5:
            loads[1] += forces[row-1]*normal[2]
        else:
            raise ValueError('Unexpected native k-set aerodynamic component.')
    text = read_result_text(root/'stage1'/'sol144'/'main_sol144.f06', errors='replace')
    derivatives = {r['coefficient']: r['rigid_unsplined_derivative_per_rad']
                   for r in control_derivatives(text) if r['control']=='ELEV'}
    expected = np.array([-derivatives['CZ']*static.aeros.sref,
                         derivatives['CMY']*static.aeros.sref*static.aeros.cref])
    error = abs((loads.real-expected)/expected)
    rows = [dict(quantity=name,static_per_q_per_rad=expected[i],dynamic_per_q_per_rad=loads[i].real,
                 dynamic_imaginary_per_q_per_rad=loads[i].imag,relative_error=error[i],
                 static_force_per_rad=config.q_inf*expected[i],
                 dynamic_force_per_rad=config.q_inf*loads[i].real,
                 status='PASS' if error[i]<=.01 and loads[i].real*expected[i]>0 else 'FAIL')
            for i,name in enumerate(('GLOBAL_FZ','CG_MY'))]
    write_csv(root/'elevator_static_dynamic_comparison.csv',rows)
    if not all(r['status']=='PASS' for r in rows):
        raise ValueError('Native dynamic elevator load does not agree with rigid static derivatives within 1%.')
    check('static_dynamic_sign_and_load','PASS','Lowest-k global FZ/MY agree with existing AESURF within 1%')
