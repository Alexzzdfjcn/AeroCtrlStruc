"""Single-state native TF pitch-rate feedback verification, not controller design."""

from __future__ import annotations

from Nastran.output_layout import copy_result, describe_task_directory, output_entry, plot_path, read_result_text, result_exists, unlink_result

import math
import re
import shutil
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.ase_actuator import (
    INCLUDES, actuator_parameters, csv_rows, read_matrices, roots_and_vectors,
    stage2_inputs, theoretical_poles, write_actuator_deck,
)
from Nastran.ase_elevator import digest, validate_modes, verify_frozen
from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_search import modal_participation, read_modal_eigenvalues_f06, root_classification
from Nastran.runner.runner import _clear_solver_outputs, _solver_output_lock, run_nastran


DIAGNOSTICS = ('stage_acceptance.csv','frozen_inputs.csv','sensor_definition.csv','sensor_tf_audit.csv',
    'frozen_block_audit.csv','modal_coordinate_orientation.csv','sensor_root_residuals.csv',
    'sensor_modal_observability.csv','sensor_geometry_audit.csv','sensor_vehicle_root_comparison.csv',
    'ase_system_roots.csv','real_root_coordinate_audit.csv','solver_warnings.csv','zero_open_loop_comparison.csv')


def feedback_parameters(settings):
    parameters = actuator_parameters(settings)
    if settings.get('sensor_measurement') != 'pitch_rate' or int(settings.get('sensor_component',0)) != 5:
        raise ValueError('This verification requires a physical global-Y pitch-rate sensor, not an angle surrogate.')
    grid = int(settings['sensor_grid_id'])
    gain, reference = float(settings['Kq']), float(settings['feedback_gain_reference'])
    if grid<=0 or not np.isfinite([gain,reference]).all() or reference<=0 or gain!=0:
        raise ValueError('The staged verification starts at Kq=0 and requires a finite positive reference gain.')
    if not settings.get('actuator_result_dir') or not settings.get('normal_modes_op2'):
        raise ValueError('Accepted stage3 results and the frozen 50-mode physical OP2 are required.')
    return parameters,grid,reference


def stage3_inputs(config):
    parameters,grid,reference = feedback_parameters(config.ase_elevator)
    source,dynamic,downwash,output,command = stage2_inputs(config)
    stage3 = (config.base_dir/config.ase_elevator['actuator_result_dir']).resolve()
    accepted = {r['check']:r['status'] for r in csv_rows(stage3/'stage_acceptance.csv')}
    if any(accepted.get(k)!='PASS' for k in ('isolated','coupled','stage3_gate')):
        raise ValueError('Stage3 isolated/coupled acceptance is missing or failed.')
    accepted_parameters = csv_rows(stage3/'actuator_parameters.csv')[0]
    if not np.isclose(config.q_inf,float(accepted_parameters['dynamic_pressure_pa']),rtol=1e-12,atol=0):
        raise ValueError('The ASE flight-state pressure differs from the accepted stage3 state.')
    if any(not np.isclose(parameters[k],float(accepted_parameters[k]),rtol=1e-12,atol=0)
           for k in ('frequency_hz','damping_ratio','dc_gain')):
        raise ValueError('Actuator parameters differ from the accepted stage3 model.')
    node = dynamic.nodes[grid]
    if node.Cd()!=0:
        raise ValueError('The selected sensor GRID must have global displacement coordinates.')
    if not any(grid in e.node_ids and e.type=='CBEAM' for e in dynamic.elements.values()):
        raise ValueError('The selected sensor is not an existing beam-supported structural GRID.')
    occupied = set(dynamic.nodes)|set(dynamic.spoints)|set(dynamic.epoints)|{output,command}
    sensor_id = command+1
    while sensor_id in occupied:
        sensor_id += 1
    sensor = dict(grid=grid,component=5,epoint=sensor_id)
    return source,stage3,dynamic,downwash,output,command,parameters,sensor,reference


def prepare_case(directory, source, dynamic, downwash, output, command, parameters, sensor, gain, *, epsilon=1e-6):
    directory.mkdir(parents=True,exist_ok=True)
    describe_task_directory(directory, '原生执行机构／纵向反馈增益算例；保留该增益下的根和模态坐标。',
        parameters={'控制增益Kq': gain, 'EPS': epsilon}, inputs=[source/'stage1/sol145'])
    _clear_solver_outputs(directory,'main_actuator',include_previous=False)
    for filename in (*[n for n in DIAGNOSTICS if n not in ('stage_acceptance.csv','frozen_inputs.csv')],
                     'sensor_mapping_audit.csv'):
        unlink_result(directory/filename, missing_ok=True)
    for filename in ['native_matrices.op4','native_pk_vectors.op4',*[f'gaf_{i:02d}.op4' for i in range(1,25)]]:
        path = directory/filename
        if path.is_symlink():
            raise ValueError('Refusing to clean a linked ASE output.')
        unlink_result(path, missing_ok=True)
    for filename in (*INCLUDES,'flutter_parameters.bdf'):
        copy_result(source/'stage1/sol145'/filename,directory/filename)
    return write_actuator_deck(directory,dynamic,downwash,output,command,parameters,
                               coupled=True,sensor=sensor,feedback_gain=gain,epsilon=epsilon)


def sensor_coefficients(native, parameters, downwash, gain):
    if native['EPHI'].shape!=(3,53) or not np.allclose(native['EPHI'],np.eye(3,53,50),atol=1e-12):
        raise ValueError('Native output/command/sensor e-set mapping is ambiguous.')
    scale = float(native['KHH'][52,52])
    if not np.isfinite(scale) or scale<=0:
        raise ValueError('Invalid native sensor equation row scaling.')
    c = -native['BHH'][52,:50]/scale
    expected = {'KHH':np.array([[1.,-parameters['dc_gain'],0.],[0.,1.,gain],[0.,0.,scale]]),
                'BHH':np.diag([parameters['b1'],0.,0.]),
                'MHH':np.diag([parameters['b2'],0.,0.])}
    rows = []
    for name,block in expected.items():
        matrix = native[name]
        if matrix.shape!=(53,53) or not np.isfinite(matrix).all():
            raise ValueError(f'Invalid native {name}.')
        bottom = np.zeros((3,53))
        bottom[:,50:] = block
        if name=='BHH':
            bottom[2,:50] = -scale*c
        error = float(np.max(abs(matrix[50:]-bottom)))
        if not np.allclose(matrix[50:],bottom,rtol=1e-9,atol=1e-12):
            raise ValueError(f'Native {name} does not implement the sensor/feedback TF equations.')
        rows.append(dict(matrix=name,maximum_coefficient_error=error,sensor_equation_scale=scale,status='PASS'))
    for name,column in downwash.items():
        target = np.column_stack([column,np.zeros((1824,2))])
        if native[name].shape!=target.shape or not np.allclose(native[name],target,rtol=1e-14,atol=1e-15):
            raise ValueError('Sensor/command downwash must be zero; elevator column must remain unchanged.')
    if np.linalg.norm(c[:6])<=1e-12 or np.linalg.norm(c[6:])<=1e-12:
        raise ValueError('Zero rigid pitch or elastic sensor channel.')
    return c,rows


def audit_frozen_blocks(directory, stage3, native, ks, *, audit_directory=None):
    old = read_matrices(stage3/'coupled/native_matrices.op4')
    signs = modal_coordinate_signs(old['GDKI'],native['GDKI'])
    transform = np.diag(signs)
    rows = []
    for name in ('MHH','BHH','KHH','GDKI'):
        a,b = old[name],native[name]
        if name!='GDKI':
            a,b = a[:50,:50],b[:50,:50]
            b = transform@b@transform
        else:
            b = b@transform
        error = float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-30))
        rows.append(dict(matrix=name,k=None,relative_error=error,status='PASS' if error<=1e-6 else 'FAIL'))
    for i,k in enumerate(ks,1):
        a = read_matrices(stage3/f'coupled/gaf_{i:02d}.op4')['QHH']
        b = read_matrices(directory/f'gaf_{i:02d}.op4')['QHH']
        orientation = np.diag(np.r_[signs,np.ones(3)])
        b = orientation@b@orientation
        expected = np.zeros((53,53),dtype=complex)
        expected[:52,:52] = a
        error = float(np.linalg.norm(b-expected)/max(np.linalg.norm(expected),1e-30))
        rows.append(dict(matrix='QHH',k=k,relative_error=error,status='PASS' if error<=1e-6 else 'FAIL'))
    destination = directory if audit_directory is None else Path(audit_directory)
    write_csv(destination/'frozen_block_audit.csv',rows)
    write_csv(destination/'modal_coordinate_orientation.csv',[dict(mode=i+1,sign_to_stage3=float(s)) for i,s in enumerate(signs)])
    if any(r['status']=='FAIL' for r in rows):
        raise ValueError('Frozen structural/GAF blocks changed after sensor addition.')
    return rows


def modal_coordinate_signs(baseline,current):
    norm = np.linalg.norm(baseline,axis=0)*np.linalg.norm(current,axis=0)
    correlation = np.sum(baseline*current,axis=0)/np.maximum(norm,1e-30)
    if min(abs(correlation))<.99999:
        raise ValueError('Normal-mode mapping requires a subspace transformation, not a simple sign alignment.')
    signs = np.where(correlation<0,-1.,1.)
    if np.linalg.norm(current*signs-baseline)/np.linalg.norm(baseline)>1e-6:
        raise ValueError('Physical modal mapping changed beyond a coordinate sign convention.')
    return signs


def native_summary_vectors(directory, rho, q):
    roots,printed = roots_and_vectors(directory/'main_actuator.f06',rho,q)
    raw = read_matrices(directory/'native_pk_vectors.op4')['KXHH']
    if raw.shape[0]!=53:
        raise ValueError(f'Unexpected native PK eigenvector dimension: {raw.shape}.')
    a = np.asarray([v['coordinates'] for v in printed]).T
    an = a/np.maximum(np.linalg.norm(a,axis=0),1e-30)
    bn = raw/np.maximum(np.linalg.norm(raw,axis=0),1e-30)
    mac = abs(an.conj().T@bn)**2
    result = []
    for i,j in zip(*linear_sum_assignment(1-mac)):
        if mac[i,j]<.9999:
            raise ValueError('Native PK vector does not match the printed modal coordinates.')
        row = dict(roots[i])
        row.update(coordinates=raw[:,j],native_column=int(j)+1,vector_origin='NATIVE_KXHH')
        result.append(row)
    if len(result)!=len(roots):
        raise ValueError('Missing native PK vectors.')
    return result,raw


def normalized_tf_residuals(row,c,parameters,gain):
    v = row['coordinates']
    pole = complex(row['eigenvalue_real'],row['eigenvalue_imag'])
    theta = c@v[:50]
    terms = np.asarray([1.,parameters['b1']*pole,parameters['b2']*pole**2])
    actor_terms = sum(abs(terms))*abs(v[50])+abs(parameters['dc_gain']*v[51])
    sensor_terms = abs(v[52])+abs(pole)*np.sum(abs(c*v[:50]))
    feedback_terms = abs(v[51])+abs(gain*v[52])
    norm = max(np.linalg.norm(v),1e-30)
    return dict(sensor_residual=abs(v[52]-pole*theta)/(math.sqrt(1.+abs(pole)**2*np.linalg.norm(c)**2)*norm),
        actuator_residual=abs(sum(terms)*v[50]-parameters['dc_gain']*v[51])
            /(math.sqrt(abs(sum(terms))**2+parameters['dc_gain']**2)*norm),
        feedback_residual=abs(v[51]+gain*v[52])/(math.sqrt(1.+gain**2)*norm),
        sensor_signal_relative_residual=abs(v[52]-pole*theta)/max(sensor_terms,1e-30),
        actuator_signal_relative_residual=abs(sum(terms)*v[50]-parameters['dc_gain']*v[51])/max(actor_terms,1e-30),
        feedback_signal_relative_residual=abs(v[51]+gain*v[52])/max(feedback_terms,1e-30),
        sensor_rotation_real=float(theta.real),sensor_rotation_imag=float(theta.imag),
        sensor_rate_real=float(v[52].real),sensor_rate_imag=float(v[52].imag))


def physical_sensor_audit(op2_path, directory, sensor, c, rows, *, log=None):
    from pyNastran.op2.op2 import read_op2
    normal = read_op2(str(op2_path),debug=False,build_dataframe=False,log=log)
    modes = next(iter(normal.eigenvectors.values()))
    if modes.data.shape[0]!=50:
        raise ValueError('Sensor audit requires the same 50 normal modes, not a truncated OP2.')
    index = np.flatnonzero(modes.node_gridtype[:,0]==sensor['grid'])
    if len(index)!=1:
        raise ValueError('Sensor GRID missing or duplicated in physical modal results.')
    expected = modes.data[:,index[0],sensor['component']-1].astype(float)
    # Individual near-zero normal modes can rotate within their rigid subspace.
    rigid_error = abs(np.linalg.norm(c[:6])-np.linalg.norm(expected[:6]))/np.linalg.norm(expected[:6])
    elastic_error = np.linalg.norm(abs(c[6:])-abs(expected[6:]))/np.linalg.norm(expected[6:])
    if max(rigid_error,elastic_error)>1e-6:
        raise ValueError(f'Sensor modal mapping differs from physical modes: {rigid_error}, {elastic_error}.')
    result = [dict(check='physical_modal_sensor_mapping',rigid_subspace_error=rigid_error,
                   elastic_relative_error=elastic_error,status='PASS')]
    return normal,modes,result


def audit_solver(directory, config, source):
    run_nastran(directory,config,bdf_filename='main_actuator.bdf')
    path = directory/'main_actuator.f06'
    text = read_result_text(path, errors='replace')
    bad = re.findall(r'(?im)^.*(?:NOT CONVERG|NO CONVERGENCE|ILL.CONDITION|SINGULAR MATRIX).*$',text)
    warnings = [dict(message=line.strip()) for line in text.splitlines()
                if re.search(r'(?:USER|SYSTEM) (?:WARNING|FATAL) MESSAGE',line)]
    write_csv(directory/'solver_warnings.csv',warnings,fields=['message'])
    if bad:
        raise ValueError('\n'.join(bad))
    validate_modes(path,source/'stage1/sol145/main_sol145.f06')
    from pyNastran.op2.op2 import read_op2
    results = read_op2(str(directory/'main_actuator.op2'),debug=False,
                      include_results=['eigenvectors'],build_dataframe=False)
    if not any(not table.is_real and table.data.shape[0]==51 and np.isfinite(table.data).all()
               for table in results.eigenvectors.values()):
        raise ValueError('Native OP2 lacks the complete finite PK summary eigenvectors.')


def public_roots(rows):
    return [{k:v for k,v in r.items() if k not in ('coordinates','matching_vector','root_subspace','aligned_root_subspace')} for r in rows]


def less_critical_roots(path):
    rows,active,header = [],False,False
    for line in read_result_text(Path(path), errors='replace').splitlines():
        if 'LESS CRITICAL REAL ROOTS' in line:
            active = False
            header = True
        elif 'KFREQ' in line and 'COMPLEX EIGENVALUE' in line and header:
            active = True
        elif 'EIGENVECTOR FROM THE' in line or 'FLUTTER SUMMARY' in line:
            active = False
        elif active:
            try:
                k,g,real,imag = [float(t.replace('D','E')) for t in line.split()]
            except (ValueError,TypeError):
                continue
            if not np.isfinite([k,g,real,imag]).all() or k!=0 or abs(imag)>1e-6:
                raise ValueError('Unexpected oscillatory root in the less-critical real-root table.')
            rows.append(dict(eigenvalue_real=real,eigenvalue_imag=imag,frequency_hz=0.,
                             nastran_damping_g=None,root_type='real',summary_origin='LESS_CRITICAL_REAL_ROOTS'))
    return rows


def zero_frequency_operator(directory,native,q,cref,velocity):
    # Extrapolate the existing low-k GAF samples to the same zero-frequency limit;
    # no new aerodynamic grid or frequency sample is generated.
    from pyNastran.bdf.bdf import read_bdf
    deck = read_bdf(str(directory/'flutter_parameters.bdf'),punch=True,xref=False,debug=False)
    ks = sorted({float(k) for item in deck.mkaeros for k in item.reduced_freqs})[:3]
    gaf = [read_matrices(directory/f'gaf_{i:02d}.op4')['QHH'] for i in range(1,4)]
    x = np.asarray(ks)**2
    weights = np.array([np.prod([-x[j]/(x[i]-x[j]) for j in range(3) if j!=i]) for i in range(3)])
    qr = sum(w*a.real for w,a in zip(weights,gaf))
    slope = sum(w*a.imag/k for w,a,k in zip(weights,gaf,ks))
    return native['KHH']-q*qr, native['BHH']-q*cref/(2*velocity)*slope, native['MHH']


def real_root_subspace(pole,operator):
    k,b,m = operator
    matrix = k+pole*b+pole**2*m
    # Eliminate the three algebraic/control coordinates using their actual TF
    # equations. This avoids an ill-scaled SVD mixing tiny control coordinates
    # into an otherwise rigid-body nullspace; it does not alter native vectors.
    extra = -np.linalg.solve(matrix[50:,50:],matrix[50:,:50])
    reduced = matrix[:50,:50]+matrix[:50,50:]@extra
    scale = 1/np.sqrt(np.maximum(abs(np.diag(k[:50,:50])),1.))
    balanced = scale[:,None]*reduced*scale[None,:]
    _,s,vh = np.linalg.svd(balanced)
    # Near-zero rigid roots form a numerically inseparable cluster. Retain its
    # full approximate nullspace, then independently check the original
    # unscaled operator residual and native-vector containment below.
    selected = s<=max(1e-10,1e-6*s[0])
    if not selected.any():
        selected[-1] = True
    structural = scale[:,None]*vh[selected].conj().T
    subspace = np.vstack([structural,extra@structural])
    subspace /= np.linalg.norm(subspace,axis=0)
    residual = np.linalg.norm(matrix@subspace)/max(np.linalg.norm(matrix)*np.linalg.norm(subspace),1e-30)
    if residual>1e-6:
        raise ValueError('Less-critical real root does not satisfy the audited native low-frequency operator.')
    return subspace,float(residual)


def complete_roots(directory,native,summary,c,parameters,gain,q,cref,velocity, *, audit_directory=None):
    operator = zero_frequency_operator(directory,native,q,cref,velocity)
    audits = []
    for row in summary:
        row['summary_origin'] = 'PK_SUMMARY'
        if row['root_type']=='real':
            subspace,residual = real_root_subspace(row['eigenvalue_real'],operator)
            vector = row['coordinates']/np.linalg.norm(row['coordinates'])
            basis = np.linalg.svd(subspace,full_matrices=False)[0][:,:subspace.shape[1]]
            mac = float(np.linalg.norm(basis.conj().T@vector)**2)
            audits.append(dict(branch=row['branch'],origin='NATIVE_KXHH_CROSSCHECK',
                eigenvalue_real=row['eigenvalue_real'],operator_residual=residual,subspace_mac=mac,
                nullspace_dimension=subspace.shape[1],status='PASS' if mac>=.99 else 'FAIL'))
            row['root_subspace'] = subspace
            row['coordinate_identity'] = 'SUBSPACE' if subspace.shape[1]>1 else 'SINGLE_ROOT'
    if any(r['status']=='FAIL' for r in audits):
        raise ValueError('Native real-root eigenvectors do not validate the zero-frequency reconstruction.')
    result = list(summary)
    for i,item in enumerate(less_critical_roots(directory/'main_actuator.f06'),1):
        subspace,residual = real_root_subspace(item['eigenvalue_real'],operator)
        row = dict(summary[0])
        row.update(item,branch=f'LESS_{i}',coordinates=subspace[:,0],root_subspace=subspace,
                   native_column=None,vector_origin='RECONSTRUCTED_NATIVE_ZERO_FREQUENCY_OPERATOR',
                   coordinate_identity='SUBSPACE' if subspace.shape[1]>1 else 'SINGLE_ROOT')
        result.append(row)
        audits.append(dict(branch=row['branch'],origin=row['vector_origin'],eigenvalue_real=row['eigenvalue_real'],
            operator_residual=residual,subspace_mac=None,nullspace_dimension=subspace.shape[1],status='PASS'))
    count = sum(2 if r['root_type']=='oscillatory' else 1 for r in result)
    if count!=102:
        raise ValueError(f'Expected 100 vehicle and two actuator finite roots; recovered {count}.')
    destination = directory if audit_directory is None else Path(audit_directory)
    write_csv(destination/'real_root_coordinate_audit.csv',audits)
    modal = read_modal_eigenvalues_f06(directory/'main_actuator.f06')
    masses = [modal[i]['generalized_mass'] for i in sorted(modal)]
    rigid = [modal[i]['frequency_hz']<.001 for i in sorted(modal)]
    for row in result:
        rb,el,_,vector = modal_participation(row['coordinates'][:50],masses,rigid)
        row.update(P_RB=rb,P_EL=el,root_class=root_classification(el,row['root_type']=='oscillatory'),
            matching_vector=vector,Kq_s=gain,feedback_parameter_status='VERIFICATION_ONLY',
            control_output_abs=float(abs(row['coordinates'][50])),
            command_abs=float(abs(row['coordinates'][51])),sensor_rate_abs=float(abs(row['coordinates'][52])),
            finite_root_count=count,**normalized_tf_residuals(row,c,parameters,gain))
    write_csv(destination/'ase_system_roots.csv',public_roots(result))
    return result


@output_entry
def run_feedback(config, *, run_requested):
    root = config.output_dir_path.resolve()
    root.mkdir(parents=True,exist_ok=True)
    checks = []
    def check(name,status,detail=''):
        checks.append(dict(check=name,status=status,detail=detail))
        write_csv(root/'stage_acceptance.csv',checks)
        print(f'ASE feedback {name}: {status} {detail}',flush=True)
    try:
        source,stage3,dynamic,downwash,output,command,parameters,sensor,reference = stage3_inputs(config)
        if root!=source/'stage4':
            raise ValueError('Feedback output_dir must be the independent stage4 directory below accepted coupling results.')
        for name in DIAGNOSTICS:
            unlink_result(root/name, missing_ok=True)
        normal_path = (config.base_dir/config.ase_elevator['normal_modes_op2']).resolve()
        files = [stage3/'stage_acceptance.csv',stage3/'actuator_parameters.csv',stage3/'coupled/main_actuator.f06',normal_path]
        files += [stage3/'coupled/native_matrices.op4',*[stage3/f'coupled/gaf_{i:02d}.op4' for i in range(1,25)]]
        files += [source/'stage1/sol145'/n for n in INCLUDES]
        manifest = [dict(source=str(p),copy='',sha256=digest(p)) for p in files]
        write_csv(root/'frozen_inputs.csv',manifest)
        check('stage3_precondition','PASS','Accepted stage3 and frozen models verified')
        ks = prepare_case(root,source,dynamic,downwash,output,command,parameters,sensor,0.,epsilon=1e-8)
        write_csv(root/'sensor_definition.csv',[dict(sensor,measurement='LOCAL_PITCH_RATE',units='rad/s',
            surrogate=False,positive_axis='GLOBAL +Y',position_xyz=dynamic.nodes[sensor['grid']].get_position().tolist(),
            physical_mass_added_kg=0.,output_epoint=output,command_epoint=command)])
        if not run_requested:
            check('stage4_gate','NOT_RUN')
            return dict(stage4='NOT_RUN',stage5='NOT_RUN',output_dir=str(root))
        audit_solver(root,config,source)
        native = read_matrices(root/'native_matrices.op4')
        c,tf_rows = sensor_coefficients(native,parameters,downwash,0.)
        write_csv(root/'sensor_tf_audit.csv',tf_rows)
        write_csv(root/'frozen_block_audit.csv',audit_frozen_blocks(root,stage3,native,ks))
        rows,raw = native_summary_vectors(root,dynamic.aero.rho_ref,config.q_inf)
        print(f'Native sensor coefficients norms RB={np.linalg.norm(c[:6])}, EL={np.linalg.norm(c[6:])}; PK vectors={raw.shape}',flush=True)
        residuals = []
        for row in rows:
            values = normalized_tf_residuals(row,c,parameters,0.)
            residuals.append(dict(branch=row['branch'],**values))
        write_csv(root/'sensor_root_residuals.csv',residuals)
        physical_sensor_audit(normal_path,root,sensor,c,rows)
        if any(max(r['sensor_residual'],r['actuator_residual'],r['feedback_residual'])>1e-6 for r in residuals):
            raise ValueError('Native sensor/actuator TF root residual exceeds 1e-6.')
        # Complete-root and observability gates are deliberately required before feedback.
        validate_sensor_stage(config,root,source,stage3,dynamic,native,c,rows,parameters,sensor,raw)
        check('stage4_gate','PASS','Physical pitch-rate TF, observability and original roots verified')
        result = run_gain_cases(config,root,source,stage3,dynamic,downwash,output,command,
                                parameters,sensor,reference,c,ks,manifest)
        check('stage5_gate',result['status'],result['detail'])
        return dict(stage4='PASS',stage5=result['status'],output_dir=str(root))
    except Exception as error:
        check('stage4_or_stage5_gate','FAIL',str(error))
        raise


def observability_audit(modes,dynamic,sensor,c):
    from scipy.spatial import cKDTree
    ids = modes.node_gridtype[:,0]
    lookup = {int(n):i for i,n in enumerate(ids)}
    beam_ids = sorted({n for e in dynamic.elements.values() if e.type=='CBEAM' for n in e.node_ids
                       if n in lookup})
    beam_ids = beam_ids[::max(1,len(beam_ids)//2000)]
    xyz = np.asarray([dynamic.nodes[n].get_position() for n in beam_ids])
    data = modes.data[:,[lookup[n] for n in beam_ids],:].astype(float)
    offset = xyz-xyz.mean(axis=0)
    design = np.zeros((len(xyz),3,6))
    design[:,:,:3] = np.eye(3)
    for j in range(3):
        design[:,:,j+3] = np.cross(np.eye(3)[j],offset)
    fit,_,rank,_ = np.linalg.lstsq(design.reshape(-1,6),data[:6,:,:3].reshape(6,-1).T,rcond=None)
    residual = np.linalg.norm(design.reshape(-1,6)@fit-data[:6,:,:3].reshape(6,-1).T,axis=0)
    residual /= np.linalg.norm(data[:6,:,:3].reshape(6,-1),axis=1)
    if rank!=6 or np.linalg.matrix_rank(fit)!=6 or max(residual)>1e-5:
        raise ValueError('Six physical rigid-body modes do not span pure independent rigid motion.')
    pitch_weights = np.linalg.lstsq(fit,np.array([0.,0.,0.,0.,1.,0.]),rcond=None)[0]
    sensor_index = lookup[sensor['grid']]
    pitch_response = float(modes.data[:6,sensor_index,4]@pitch_weights)
    if abs(abs(pitch_response)-1)>1e-3:
        raise ValueError('The sensor does not measure unit analytic global-Y rigid pitch rotation.')
    mirror = xyz*np.array([1.,-1.,1.])
    distance,pairs = cKDTree(xyz).query(mirror)
    valid = distance<1e-3
    if valid.sum()<20:
        raise ValueError('Insufficient physical mirror pairs for elastic observability audit.')
    reflected = data[:,pairs[valid],:]*np.array([1.,-1.,1.,-1.,1.,-1.])
    actual = data[:,valid,:]
    # Scale rotations by a common length only for a geometric parity test,
    # not for a modal mass or kinetic-energy approximation.
    metric = np.array([1.,1.,1.,dynamic.aero.cref,dynamic.aero.cref,dynamic.aero.cref])
    a,b = (actual*metric).reshape(50,-1),(reflected*metric).reshape(50,-1)
    parity = np.sum(a*b,axis=1)/np.maximum(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1),1e-30)
    symmetric = [j for j in range(6,50) if parity[j]>=.8][:6]
    if len(symmetric)<6 or not any(abs(c[j])>1e-6*np.linalg.norm(c) for j in symmetric):
        raise ValueError('No resolvable sensor coupling to the first six audited symmetric elastic modes.')
    result = [dict(mode=j+1,frequency_hz=float(modes.mode_cycles[j]),C_j=float(c[j]),
        units='rad/modal_coordinate',mirror_parity=float(parity[j]),
        first_six_symmetric_elastic=j in symmetric,rigid_translation_fit_residual=float(residual[j]) if j<6 else None,
        sensor_observable=abs(c[j])>1e-6*np.linalg.norm(c)) for j in range(50)]
    return result,dict(analytic_pitch_response=pitch_response,mirror_pairs=int(valid.sum()),
        rigid_motion_rank=rank,maximum_rigid_translation_residual=float(max(residual)),status='PASS')


def classify_and_weight(rows,path,parameters,signs=None):
    modal = read_modal_eigenvalues_f06(path)
    masses = [modal[i]['generalized_mass'] for i in sorted(modal)]
    rigid = [modal[i]['frequency_hz']<.001 for i in sorted(modal)]
    theory = theoretical_poles(parameters)[0]
    actor = min(rows,key=lambda r:abs(complex(r['eigenvalue_real'],r['eigenvalue_imag'])-theory))
    if abs(complex(actor['eigenvalue_real'],actor['eigenvalue_imag'])-theory)/abs(theory)>.01:
        raise ValueError('Actuator branch is missing or displaced beyond this small-gain verification range.')
    if abs(actor['coordinates'][50])<=1e-9*np.linalg.norm(actor['coordinates']):
        raise ValueError('Candidate actuator pole has no resolvable actuator output coordinate.')
    for r in rows:
        rb,el,_,vector = modal_participation(r['coordinates'][:50],masses,rigid)
        r.update(P_RB=rb,P_EL=el,matching_vector=vector if signs is None else vector*signs,
                 root_class='ACTUATOR' if r is actor else root_classification(el,r['root_type']=='oscillatory'))
        if r.get('root_subspace') is not None:
            space = np.sqrt(masses)[:,None]*r['root_subspace'][:50]
            r['aligned_root_subspace'] = space if signs is None else signs[:,None]*space
    return rows


def baseline_roots(stage3,c,parameters,q,cref,velocity):
    directory = stage3/'coupled'
    rows,vectors = roots_and_vectors(directory/'main_actuator.f06',.52517,q)
    for row,vector in zip(rows,vectors):
        row['coordinates'] = vector['coordinates']
        row['vector_origin'] = 'PRINTED_NATIVE_PK'
    native = read_matrices(directory/'native_matrices.op4')
    operator = zero_frequency_operator(directory,native,q,cref,velocity)
    for i,row in enumerate(less_critical_roots(directory/'main_actuator.f06'),1):
        subspace,_ = real_root_subspace(row['eigenvalue_real'],operator)
        row.update(branch=f'LESS_{i}',coordinates=subspace[:,0],root_subspace=subspace,
                   vector_origin='RECONSTRUCTED_NATIVE_ZERO_FREQUENCY_OPERATOR')
        rows.append(row)
    return classify_and_weight(rows,directory/'main_actuator.f06',parameters)


def root_mac(a,b):
    if a.get('aligned_root_subspace') is not None and b.get('aligned_root_subspace') is not None:
        if a['aligned_root_subspace'].shape[1]!=b['aligned_root_subspace'].shape[1]:
            return 0.
        u = np.linalg.svd(a['aligned_root_subspace'],full_matrices=False)[0][:,:a['aligned_root_subspace'].shape[1]]
        v = np.linalg.svd(b['aligned_root_subspace'],full_matrices=False)[0][:,:b['aligned_root_subspace'].shape[1]]
        return float(min(np.linalg.svd(u.conj().T@v,compute_uv=False))**2)
    return float(abs(np.vdot(a['matching_vector'],b['matching_vector']))**2)


def match_roots(old,new,*,zero_gain):
    if len(old)!=len(new):
        raise ValueError('Finite-root multiplicity changed; this branch matching cannot silently discard roots.')
    cost = np.empty((len(old),len(new)))
    for i,a in enumerate(old):
        x = complex(a['eigenvalue_real'],a['eigenvalue_imag'])
        for j,b in enumerate(new):
            y = complex(b['eigenvalue_real'],b['eigenvalue_imag'])
            incompatible = (a['root_type']!=b['root_type']) or ((a['root_class']=='ACTUATOR')!=(b['root_class']=='ACTUATOR'))
            cost[i,j] = 10*incompatible+1-root_mac(a,b)+abs(x-y)/max(abs(x),abs(y),1e-6)
    results = []
    for i,j in zip(*linear_sum_assignment(cost)):
        a,b = old[i],new[j]
        b['baseline_branch'] = a.get('baseline_branch',a['branch'])
        x,y = [complex(r['eigenvalue_real'],r['eigenvalue_imag']) for r in (a,b)]
        mac = root_mac(a,b)
        df = abs(a['frequency_hz']-b['frequency_hz'])/max(abs(a['frequency_hz']),1e-30)
        dg = abs((a.get('nastran_damping_g') or 0)-(b.get('nastran_damping_g') or 0))
        gtol = max(1e-6,.001*max(abs(a.get('nastran_damping_g') or 0),abs(b.get('nastran_damping_g') or 0)))
        ok = a['root_type']==b['root_type'] and mac>=(.99 if zero_gain else .8)
        if zero_gain:
            ok &= a['root_class']==b['root_class']
            if a['root_class']=='ELASTIC_COMPLEX':
                ok &= df<=.001 and dg<=gtol
            elif a['root_class'].startswith('RIGID'):
                ok &= abs(x-y)<=max(1e-9,.001*abs(x))
            elif a['root_class']=='ACTUATOR':
                ok &= abs(x-y)<=.001*abs(x)
        results.append(dict(baseline_branch=b['baseline_branch'],previous_branch=a['branch'],current_branch=b['branch'],
            previous_class=a['root_class'],current_class=b['root_class'],complex_mac=mac,
            matching_identity='SUBSPACE' if a.get('root_subspace') is not None else 'SINGLE_ROOT',
            eigenvalue_difference=abs(x-y),lambda_R_difference=y.real-x.real,lambda_I_difference=y.imag-x.imag,
            frequency_relative_error=df,g_difference=dg,Kq_s=b.get('Kq_s',0.),
            status='PASS' if ok else 'FAIL'))
    return results


def validate_sensor_stage(config,root,source,stage3,dynamic,native,c,rows,parameters,sensor,raw):
    path = (config.base_dir/config.ase_elevator['normal_modes_op2']).resolve()
    _,modes,mapping = physical_sensor_audit(path,root,sensor,c,rows)
    observability,geometry = observability_audit(modes,dynamic,sensor,c)
    write_csv(root/'sensor_modal_observability.csv',observability)
    write_csv(root/'sensor_geometry_audit.csv',[geometry,*mapping])
    full = complete_roots(root,native,rows,c,parameters,0.,config.q_inf,dynamic.aero.cref,184.8393)
    signs = modal_coordinate_signs(read_matrices(stage3/'coupled/native_matrices.op4')['GDKI'],native['GDKI'])
    classify_and_weight(full,root/'main_actuator.f06',parameters,signs)
    baseline = baseline_roots(stage3,c,parameters,config.q_inf,dynamic.aero.cref,184.8393)
    compared = match_roots(baseline,full,zero_gain=True)
    write_csv(root/'sensor_vehicle_root_comparison.csv',compared)
    write_csv(root/'ase_system_roots.csv',public_roots(full))
    if any(r['status']=='FAIL' for r in compared):
        raise ValueError('Sensor-only model changed an original vehicle/actuator root or subspace.')
    if any(max(r[k] for k in ('sensor_residual','actuator_residual','feedback_residual'))>1e-6 for r in full):
        raise ValueError('Complete real/complex root TF residual exceeds 1e-6.')
    return full


def gain_scan_summary(cases,reference):
    zero = {r['baseline_branch']:r for r in cases[0.]}
    result = []
    for branch,base in zero.items():
        group = {gain:next(r for r in rows if r['baseline_branch']==branch) for gain,rows in cases.items()}
        x0 = complex(base['eigenvalue_real'],base['eigenvalue_imag'])
        xp,xm = [complex(group[g]['eigenvalue_real'],group[g]['eigenvalue_imag']) for g in (reference,-reference)]
        uncertainty = max(1e-9,1e-6*abs(x0))
        migrated = max(abs(xp-x0),abs(xm-x0))>10*uncertainty
        sign_resolved = abs(xp-xm)>10*uncertainty
        observable = max(r.get('sensor_rate_abs',0.)/max(np.linalg.norm(r['coordinates']),1e-30) for r in group.values())>1e-10
        result.append(dict(baseline_branch=branch,baseline_class=base['root_class'],
            lambda0_real=x0.real,lambda_positive_real=xp.real,lambda_negative_real=xm.real,
            positive_shift_real=xp.real-x0.real,negative_shift_real=xm.real-x0.real,
            eigenvalue_sign_difference=abs(xp-xm),numerical_uncertainty=uncertainty,
            observable=observable,migration_resolved=migrated,feedback_sign_resolved=sign_resolved,
            root_identity=base.get('coordinate_identity','SINGLE_ROOT')))
    return result


def open_loop_zero_audit(source,current,q):
    path = source/'stage1/sol145/main_sol145.f06'
    old,vectors = roots_and_vectors(path,.52517,q)
    modal = read_modal_eigenvalues_f06(path)
    masses = [modal[i]['generalized_mass'] for i in sorted(modal)]
    rigid = [modal[i]['frequency_hz']<.001 for i in sorted(modal)]
    for row,vector in zip(old,vectors):
        rb,el,_,weighted = modal_participation(vector['coordinates'],masses,rigid)
        row.update(P_RB=rb,P_EL=el,matching_vector=weighted,
                   root_class=root_classification(el,row['root_type']=='oscillatory'))
    vehicle = [dict(r) for r in current if r['summary_origin']=='PK_SUMMARY' and r['root_class']!='ACTUATOR']
    results = [dict(origin='PK_SUMMARY',**r) for r in match_roots(old,vehicle,zero_gain=True)]
    extra_old = less_critical_roots(path)
    extra_new = [r for r in current if r['summary_origin']=='LESS_CRITICAL_REAL_ROOTS']
    if len(extra_old)!=len(extra_new):
        raise ValueError('Zero-gain model lost an original less-critical real root.')
    cost = np.array([[abs(a['eigenvalue_real']-b['eigenvalue_real']) for b in extra_new] for a in extra_old])
    for i,j in zip(*linear_sum_assignment(cost)):
        error = cost[i,j]
        results.append(dict(origin='LESS_CRITICAL_REAL_ROOTS',baseline_branch=f'LESS_{i+1}',
            current_branch=extra_new[j]['branch'],eigenvalue_difference=error,
            matching_identity='EIGENVALUE_ONLY; current vectors separately audited',
            status='PASS' if error<=max(1e-9,.001*abs(extra_old[i]['eigenvalue_real'])) else 'FAIL'))
    if any(r['status']=='FAIL' for r in results):
        raise ValueError('Zero-gain roots differ from the original open-loop SOL145 model.')
    return results


def run_gain_cases(config,root,source,*args):
    stage5 = source/'stage5'
    stage5.mkdir(exist_ok=True)
    with _solver_output_lock(stage5,'model_build'):
        try:
            return _run_gain_cases(config,root,source,*args)
        except Exception as error:
            path = stage5/'stage_acceptance.csv'
            rows = csv_rows(path) if result_exists(path) else []
            write_csv(path,[*rows,dict(check='closed_loop_chain',status='FAIL',detail=str(error))])
            raise


def _run_gain_cases(config,root,source,stage3,dynamic,downwash,output,command,parameters,sensor,reference,c,ks,manifest):
    stage5 = source/'stage5'
    stage5.mkdir(exist_ok=True)
    # Scale only the algebraic sensor equation row, not its coordinate, gain,
    # physical units or any vehicle coefficient. Native PK vector recovery
    # otherwise loses accuracy against the high-frequency modal stiffnesses.
    sensor = dict(sensor,equation_scale=1000.)
    for name in ('stage_acceptance.csv','ase_gain_branch_tracking.csv','ase_system_roots.csv',
                 'feedback_sign_audit.csv','ase_root_locus.png','feedback_parameters.csv','ase_system_stability.csv'):
        unlink_result(stage5/name, missing_ok=True)
    write_csv(stage5/'feedback_parameters.csv',[dict(Kq_reference_s=reference,
        parameter_status='VERIFICATION_ONLY',sensor_equation_scale=sensor['equation_scale'],
        sensor_coordinate_units='rad/s',physical_feedback_equation='delta_command + Kq*q_sensor = 0',
        normalized_sensor_equation='q_sensor - s*theta_Y = 0',pk_epsilon=1e-9)])
    rows4,_ = native_summary_vectors(root,dynamic.aero.rho_ref,config.q_inf)
    base = complete_roots(root,read_matrices(root/'native_matrices.op4'),rows4,c,parameters,0.,
                          config.q_inf,dynamic.aero.cref,184.8393)
    baseline_mapping = read_matrices(stage3/'coupled/native_matrices.op4')['GDKI']
    mapping4 = read_matrices(root/'native_matrices.op4')['GDKI']
    signs4 = modal_coordinate_signs(baseline_mapping,mapping4)
    classify_and_weight(base,root/'main_actuator.f06',parameters,signs4)
    for r in base:
        r['baseline_branch'] = r['branch']
    comparisons,cases = [],{}
    for gain,name in [(0.,'zero'),(.5*reference,'positive_half'),(reference,'positive_full'),
                       (-.5*reference,'negative_half'),(-reference,'negative_full')]:
        directory = stage5/name
        previous = base if gain==0 else cases[0.] if abs(gain)==.5*reference else cases[.5*gain]
        prepare_case(directory,source,dynamic,downwash,output,command,parameters,sensor,gain,epsilon=1e-9)
        audit_solver(directory,config,source)
        native = read_matrices(directory/'native_matrices.op4')
        actual,tf = sensor_coefficients(native,parameters,downwash,gain)
        signs = modal_coordinate_signs(baseline_mapping,native['GDKI'])
        mapping_error = np.linalg.norm(actual*signs-c*signs4)/np.linalg.norm(c)
        write_csv(directory/'sensor_mapping_audit.csv',[dict(relative_error=mapping_error,
            status='PASS' if mapping_error<=1e-6 else 'FAIL')])
        if mapping_error>1e-6:
            raise ValueError('Gain scan changed the physical sensor mapping.')
        write_csv(directory/'sensor_tf_audit.csv',tf)
        write_csv(directory/'frozen_block_audit.csv',audit_frozen_blocks(directory,stage3,native,ks))
        rows,_ = native_summary_vectors(directory,dynamic.aero.rho_ref,config.q_inf)
        full = complete_roots(directory,native,rows,actual,parameters,gain,config.q_inf,dynamic.aero.cref,184.8393)
        classify_and_weight(full,directory/'main_actuator.f06',parameters,signs)
        matched = match_roots(previous,full,zero_gain=gain==0)
        comparisons += [dict(case=name,**r) for r in matched]
        write_csv(stage5/'ase_gain_branch_tracking.csv',comparisons)
        if any(r['status']=='FAIL' for r in matched):
            raise ValueError(f'Unresolved root/subspace matching at Kq={gain} s.')
        if any(max(r[k] for k in ('sensor_residual','actuator_residual','feedback_residual'))>1e-6 for r in full):
            raise ValueError(f'Native TF root residual failed at Kq={gain} s.')
        if gain==0:
            write_csv(directory/'zero_open_loop_comparison.csv',open_loop_zero_audit(source,full,config.q_inf))
        cases[gain] = full
        write_csv(directory/'ase_system_roots.csv',public_roots(full))
        write_csv(stage5/'ase_system_roots.csv',[dict(case=n,**r) for n,g in
            [('zero',0.),('positive_half',.5*reference),('positive_full',reference),
             ('negative_half',-.5*reference),('negative_full',-reference)] if g in cases for r in public_roots(cases[g])])
        write_csv(stage5/'stage_acceptance.csv',[dict(check=n,status='PASS') for n in
            ['zero','positive_half','positive_full','negative_half','negative_full'][:len(cases)]])
        print(f'ASE gain {gain:+g} s: PASS, all finite roots retained',flush=True)
    summary = gain_scan_summary(cases,reference)
    write_csv(stage5/'feedback_sign_audit.csv',summary)
    if not any(r['observable'] and r['migration_resolved'] and r['feedback_sign_resolved']
               and r['baseline_class']!='ACTUATOR' for r in summary):
        raise ValueError('Positive and negative gains have no resolved observable vehicle-root migration.')
    plot_gain_roots(stage5,cases)
    write_csv(stage5/'ase_system_stability.csv',system_stability(cases))
    write_csv(stage5/'stage_acceptance.csv',[dict(check=n,status='PASS') for n in
        ['zero','positive_half','positive_full','negative_half','negative_full','closed_loop_chain']])
    return dict(status='PASS',detail='Physical local pitch-rate loop verified; stability reported separately')


def plot_gain_roots(directory,cases):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure,axes = plt.subplots(1,3,figsize=(15,5))
    gains = sorted(cases)
    for branch in {r['baseline_branch'] for r in cases[0.]}:
        roots = [next(r for r in cases[g] if r['baseline_branch']==branch) for g in gains]
        x,y = [[r[k] for r in roots] for k in ('eigenvalue_real','eigenvalue_imag')]
        for axis in axes[:2]:
            if any(r.get('coordinate_identity')=='SUBSPACE' for r in roots):
                axis.scatter(x,y,s=8)
            else:
                axis.plot(x,y,'.-',linewidth=.7)
    axes[1].set_xlim(-.2,.02)
    axes[1].set_ylim(-.01,1.)
    for axis,title in zip(axes[:2],['All representative roots','Low-frequency roots; clusters unordered']):
        axis.set(title=title,xlabel='Growth rate [1/s]',ylabel='Imaginary part [rad/s]')
        axis.grid(True)
    summary = gain_scan_summary(cases,max(gains))
    candidates = [r for r in summary if r['observable'] and r['migration_resolved']
                  and r['baseline_class']!='ACTUATOR' and r['root_identity']!='SUBSPACE']
    if candidates:
        branch = max(candidates,key=lambda r:r['eigenvalue_sign_difference'])['baseline_branch']
        values = [next(r['eigenvalue_real'] for r in cases[g] if r['baseline_branch']==branch) for g in gains]
        axes[2].plot(np.array(gains)*1000,values,'o-')
        axes[2].set(title=f'Observable branch {branch}',xlabel='Feedback gain Kq [ms]',ylabel='Growth rate [1/s]')
        axes[2].ticklabel_format(axis='y',style='plain',useOffset=False)
        axes[2].grid(True)
    figure.tight_layout()
    figure.savefig(plot_path(directory/'ase_root_locus.png'),dpi=160)
    plt.close(figure)


def system_stability(cases):
    rows = []
    for gain,roots in sorted(cases.items()):
        growing = [r for r in roots if r['eigenvalue_real']>0]
        count = sum(2 if r['root_type']=='oscillatory' else 1 for r in roots)
        rows.append(dict(Kq_s=gain,finite_root_count=count,representative_roots=len(roots),
            maximum_growth_rate_s_inverse=max(r['eigenvalue_real'] for r in roots),
            growing_rigid_real_representatives=sum(r['root_class']=='RIGID_REAL' for r in growing),
            growing_elastic_representatives=sum(r['root_class'].startswith('ELASTIC') for r in growing),
            growing_mixed_representatives=sum(r['root_class']=='MIXED_RIGID_ELASTIC' for r in growing),
            growing_actuator_representatives=sum(r['root_class']=='ACTUATOR' for r in growing),
            growing_native_values=str([(r['branch'],r['eigenvalue_real'],r['eigenvalue_imag']) for r in growing]),
            status='GROWING_ROOTS_PRESENT' if growing else 'NO_GROWING_ROOTS_IN_EXTRACTED_SET'))
    return rows
