"""Native TF actuator poles, without a sensor or vehicle-to-actuator feedback."""

from __future__ import annotations

from Nastran.output_layout import copy_result, open_result, output_entry, read_result_text, unlink_result, write_result_text

import csv
import math
import re
import shutil
from pathlib import Path

import numpy as np

from Nastran.ase_elevator import digest, read_deck, verify_frozen, validate_modes
from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_search import (
    read_f06_roots, read_pk_modal_vectors_f06, read_modal_eigenvalues_f06,
    modal_participation, root_classification,
)
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck
from Nastran.runner.runner import run_nastran, _clear_solver_outputs


TF_SET = 29010
INCLUDES = ('structure_model_modal.bdf', 'surface_beam_modal_coupling.bdf', 'caero_flutter_model.bdf')
DIAGNOSTICS = ('stage_acceptance.csv', 'frozen_inputs.csv', 'actuator_parameters.csv',
    'actuator_tf_audit.csv', 'actuator_pole_comparison.csv', 'system_roots.csv',
    'vehicle_root_comparison.csv', 'actuator_matrix_index.csv', 'solver_warnings.csv',
    'actuator_gaf_invariance.csv')


def csv_rows(path):
    with open_result(Path(path), newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def actuator_parameters(settings):
    frequency = float(settings['actuator_natural_frequency_hz'])
    damping = float(settings['actuator_damping_ratio'])
    gain = float(settings['actuator_dc_gain'])
    if not np.isfinite([frequency,damping,gain]).all() or frequency<=0 or damping<0 or gain==0:
        raise ValueError('Actuator frequency must be positive, damping nonnegative and gain finite/nonzero.')
    if settings.get('actuator_parameter_status') != 'VERIFICATION_ONLY':
        raise ValueError('This stage3 configuration must explicitly mark its parameters VERIFICATION_ONLY.')
    omega = 2*math.pi*frequency
    return dict(frequency_hz=frequency,damping_ratio=damping,dc_gain=gain,omega_rad_s=omega,
                b0=1.,b1=2*damping/omega,b2=1/omega**2,a0=-gain,status='VERIFICATION_ONLY')


def theoretical_poles(parameters):
    omega, damping = parameters['omega_rad_s'], parameters['damping_ratio']
    offset = omega*np.lib.scimath.sqrt(damping*damping-1)
    return np.array([-damping*omega+offset,-damping*omega-offset],dtype=complex)


def stage2_inputs(config):
    from pyNastran.bdf.bdf import read_bdf
    source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
    target = config.output_dir_path.resolve()
    if source==target or source.is_relative_to(target):
        raise ValueError('Stage3 output must not replace accepted stage1/stage2 results.')
    accepted = {r['check']:r['status'] for r in csv_rows(source/'stage_acceptance.csv')}
    if any(accepted.get(k)!='PASS' for k in ('stage1_gate','stage2_gate','native_dmi_and_e_set',
                                           'static_dynamic_sign_and_load')):
        raise ValueError('Stage1/stage2 are missing or not accepted; actuator generation is blocked.')
    bulk = read_bdf(str(source/'stage2/positive/elevator_downwash.bdf'),punch=True,xref=False,debug=False)
    if len(bulk.epoints)!=1:
        raise ValueError('Stage2 must define exactly one elevator output EPOINT.')
    output = next(iter(bulk.epoints))
    dynamic = read_deck(source/'stage1/sol145/main_sol145.bdf')
    downwash = {name:bulk.dmi[name].get_matrix()[0] for name in ('D1JE','D2JE')}
    for name,matrix in downwash.items():
        if matrix.shape!=(1824,1) or np.count_nonzero(matrix)!=64 or not np.isfinite(matrix).all():
            raise ValueError(f'Invalid accepted {name} control column.')
    occupied = set(dynamic.nodes)|set(dynamic.spoints)|set(dynamic.epoints)|{output}
    command = output+1
    while command in occupied:
        command += 1
    return source,dynamic,downwash,output,command


def prepare_outputs(root):
    for filename in DIAGNOSTICS:
        unlink_result(root/filename, missing_ok=True)
    for name in ('isolated','coupled'):
        directory = root/name
        directory.mkdir(parents=True,exist_ok=True)
        _clear_solver_outputs(directory,'main_actuator',include_previous=False)
        for filename in ['native_matrices.op4',*[f'gaf_{i:02d}.op4' for i in range(1,25)]]:
            path = directory/filename
            if path.resolve().parent != directory.resolve():
                raise ValueError('Stage3 cleanup target leaves its managed directory.')
            unlink_result(path, missing_ok=True)


def write_actuator_deck(root, dynamic, downwash, output, command, parameters, *, coupled,
                        sensor=None, feedback_gain=0., epsilon=1e-6):
    bulk = new_bulk_model()
    points = [output,command] + ([sensor['epoint']] if sensor else [])
    bulk.add_epoint(points)
    bulk.add_tf(TF_SET,output,0,parameters['b0'],parameters['b1'],parameters['b2'],
                [command],[0],[[parameters['a0'],0.,0.]])
    # The command is external. Its diagonal algebraic TF closes the homogeneous
    # pole problem, without SPC on an EPOINT or an invented command dynamics.
    if sensor:
        sensor_scale = float(sensor.get('equation_scale',1.))
        if not np.isfinite(sensor_scale) or sensor_scale<=0:
            raise ValueError('Sensor TF row scaling must be finite and positive.')
        bulk.add_tf(TF_SET,command,0,1.,0.,0.,[sensor['epoint']],[0],[[feedback_gain,0.,0.]])
        bulk.add_tf(TF_SET,sensor['epoint'],0,sensor_scale,0.,0.,
                    [sensor['grid']],[sensor['component']],[[0.,-sensor_scale,0.]])
    else:
        bulk.add_tf(TF_SET,command,0,1.,0.,0.,[],[],[])
    for name, column in downwash.items():
        matrix = np.column_stack([column[:,0] if coupled else np.zeros(1824),
                                  *[np.zeros(1824) for _ in points[1:]]])
        bulk.add_dmi(name,2,2,2,1824,len(points),np.repeat(np.arange(1,len(points)+1),1824).tolist(),
                     np.tile(np.arange(1,1825),len(points)).tolist(),matrix.T.ravel().tolist())
    write_bulk_include(bulk,root/'actuator_model.bdf',size=16,is_double=True)
    from pyNastran.bdf.bdf import read_bdf
    flutter = read_bdf(str(root/'flutter_parameters.bdf'),punch=True,xref=False,debug=False)
    for card in flutter.flutters.values():
        # pyNastran coerces PK interpolation to L on read; retain the accepted MSC setting.
        card.imethod = 'TCUB'
        card.nvalue = 50+len(points)
        card.epsilon = epsilon
    write_bulk_include(flutter,root/'flutter_parameters.bdf',size=16,is_double=True)
    k_values = sorted({float(k) for c in dynamic.mkaeros for k in c.reduced_freqs})
    declarations = ["ASSIGN OUTPUT4='native_matrices.op4',UNIT=90,FORM=FORMATTED"]
    if sensor:
        declarations.append("ASSIGN OUTPUT4='native_pk_vectors.op4',UNIT=91,FORM=FORMATTED")
    declarations += [f"ASSIGN OUTPUT4='gaf_{i+1:02d}.op4',UNIT={101+i},FORM=FORMATTED"
                     for i in range(len(k_values))]
    alters = ['COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'SDR1.*QHH'",
        'TYPE PARM,,I,N,ASEUNIT $','ASEUNIT=100+CNTR $','OUTPUT4 QHH,,,,//0/ASEUNIT/0//17 $',
        "ALTER 'sys108 = getsys'",
        "UPARTN USETD,PHDH/EPHI,,,/'D'/'E'//1 $",
        'OUTPUT4 MHH,BHH,KHH,EPHI,//0/90/0//17 $',
        'OUTPUT4 D1JE,D2JE,GDKI,,//0/90/0//17 $']
    if sensor:
        alters += ["ALTER 'EQUIVX.*KXHH'", 'OUTPUT4 KXHH,,,,//0/91/0//17 $', 'TABPT BXHH// $']
    alters += ['ENDALTER','DIAG 50']
    title = f'MA37 VERIFICATION_ONLY local pitch-rate Kq={feedback_gain:g} s' if sensor else 'MA37 VERIFICATION_ONLY actuator poles'
    path = write_case_control_deck(root/'main_actuator.bdf',145,title,
        alters,['ECHO = NONE','NSM = 19001','RESVEC = NO',f'TFL = {TF_SET}','SUBCASE 1',
        '  METHOD = 1','  FMETHOD = 25001','  DISPLACEMENT(PLOT) = ALL','  SVEC(PLOT) = ALL'],
        [*[f"INCLUDE '{name}'" for name in INCLUDES],"INCLUDE 'flutter_parameters.bdf'",
         "INCLUDE 'actuator_model.bdf'",'PARAM,OPGEOM,1'])
    write_result_text(path, '\n'.join(declarations)+'\n'+read_result_text(path),encoding='ascii')
    return k_values


def read_matrices(path, names=None):
    from pyNastran.op4.op4 import read_op4
    return {k:v.data.toarray() if hasattr(v.data,'toarray') else v.data
            for k,v in read_op4(str(path),matrix_names=names,precision='double').items()}


def audit_native_tf(native, parameters, downwash, *, coupled):
    ephi = native['EPHI']
    if ephi.shape!=(2,52) or not np.allclose(ephi,np.eye(2,52,50),rtol=0,atol=1e-12):
        raise ValueError('Native e-set/output/command modal mapping is not the expected unit mapping.')
    expected = {'KHH':np.array([[parameters['b0'],parameters['a0']],[0.,1.]]),
                'BHH':np.array([[parameters['b1'],0.],[0.,0.]]),
                'MHH':np.array([[parameters['b2'],0.],[0.,0.]])}
    rows = []
    for name,matrix in expected.items():
        values = native[name]
        if values.shape!=(52,52) or not np.isfinite(values).all():
            raise ValueError(f'Invalid native {name} dimensions/values.')
        error = float(np.max(abs(values[50:,50:]-matrix)))
        if not np.allclose(values[50:,50:],matrix,rtol=1e-9,atol=1e-12) or np.any(values[50:,:50]):
            raise ValueError(f'Native {name} does not implement the one-way TF polynomial.')
        rows.append(dict(matrix=name,rows=52,columns=52,maximum_coefficient_error=error,status='PASS'))
    for name,column in downwash.items():
        expected_column = column if coupled else np.zeros_like(column)
        if (native[name].shape!=(1824,2) or np.any(native[name][:,1])
                or not np.allclose(native[name][:,:1],expected_column,rtol=1e-14,atol=1e-15)):
            raise ValueError(f'Native {name} changed the accepted elevator or command downwash.')
    gain = -native['KHH'][50,51]/native['KHH'][50,50]
    if not np.isclose(gain,parameters['dc_gain'],rtol=1e-9,atol=1e-12):
        raise ValueError('Native actuator DC coefficient ratio differs from configured gain.')
    rows.append(dict(matrix='DC_GAIN',rows=1,columns=1,
                     maximum_coefficient_error=abs(gain-parameters['dc_gain']),status='PASS'))
    return rows


def audit_gaf(directory, source, native, k_values, *, coupled):
    baseline = read_matrices(source/'basis.op4', ['MHH','GDKI'])
    rows, indexes = [], []
    for name in ('MHH','GDKI'):
        old = baseline[name][:50,:50] if name=='MHH' else baseline[name]
        new = native[name][:50,:50] if name=='MHH' else native[name]
        error = float(np.linalg.norm(new-old)/max(np.linalg.norm(old),1e-30))
        rows.append(dict(matrix=name,k=None,relative_error=error,status='PASS' if error<=1e-6 else 'FAIL'))
    for name, matrix in native.items():
        extra = name in {'D1JE','D2JE'}
        indexes.append(dict(file='native_matrices.op4',matrix=name,rows=matrix.shape[0],
                            columns=matrix.shape[1],k=None,column_set='e' if extra else 'h',
                            structural_columns=None if extra else '1-50',
                            output_column=1 if extra else (51 if matrix.shape[1]>50 else None),
                            command_column=2 if extra else (52 if matrix.shape[1]>51 else None)))
    for i,k in enumerate(k_values,1):
        filename = f'gaf_{i:02d}.op4'
        old = read_matrices(source/filename,['QHH'])['QHH']
        new = read_matrices(directory/filename,['QHH'])['QHH']
        if old.shape!=(51,51) or new.shape!=(52,52):
            raise ValueError('Native actuator QHH dimensions differ from the accepted modal/e-set mapping.')
        expected = np.zeros((52,52),dtype=complex)
        expected[:50,:50] = old[:50,:50]
        if coupled:
            expected[:50,50] = old[:50,50]
        error = float(np.linalg.norm(new-expected)/max(np.linalg.norm(expected),1e-30))
        rows.append(dict(matrix='QHH',k=k,relative_error=error,status='PASS' if error<=1e-6 else 'FAIL'))
        indexes.append(dict(file=filename,matrix='QHH',rows=52,columns=52,k=k,
                            column_set='h',structural_columns='1-50',output_column=51,command_column=52))
    return rows,indexes


def identify_actuator(roots, vectors, parameters):
    theory = theoretical_poles(parameters)
    candidates, output_rows = [], []
    for row, vector in zip(roots,vectors):
        c = vector['coordinates']
        if c.shape!=(52,):
            raise ValueError('Expected 50 structural and two extra-point PK coordinates.')
        if abs(c[50])<1e-9*max(np.linalg.norm(c),1e-30):
            continue
        value = complex(row['eigenvalue_real'],row['eigenvalue_imag'])
        terms = [parameters['b0'],parameters['b1']*value,parameters['b2']*value**2]
        residual = abs(sum(terms)*c[50]+parameters['a0']*c[51])/(sum(abs(x) for x in terms)*abs(c[50])
                       +abs(parameters['a0']*c[51]))
        expected = min(theory,key=lambda x:abs(x-value))
        relative = abs(value-expected)/max(abs(expected),1e-30)
        component_ok = all(abs(x-y)<=max(1e-3,1e-3*abs(y))
                           for x,y in [(value.real,expected.real),(value.imag,expected.imag)])
        command_ratio = abs(c[51])/max(abs(c[50]),1e-30)
        ok = relative<=1e-3 and component_ok and residual<=1e-6 and command_ratio<=1e-8
        item = dict(point=row['branch'],theoretical_real=expected.real,theoretical_imag=expected.imag,
            native_real=value.real,native_imag=value.imag,relative_error=relative,
            tf_residual=residual,command_output_ratio=command_ratio,origin='NATIVE_PK',
            status='PASS' if ok else 'FAIL')
        output_rows.append(item)
        candidates.append(row['branch'])
    required = 1 if parameters['damping_ratio']<1 else 2
    if len(candidates)!=required or any(r['status']!='PASS' for r in output_rows):
        raise ValueError('Actuator pole identity, TF residual or theoretical pole comparison failed.')
    if required==1:
        other = dict(output_rows[0])
        other.update(theoretical_imag=-other['theoretical_imag'],native_imag=-other['native_imag'],
                     origin='CONJUGATE_RECONSTRUCTED')
        output_rows.append(other)
    return set(candidates),output_rows


def roots_and_vectors(path, rho_ref, q):
    point = dict(mach=.6,velocity_m_s=184.8393,density_kg_m3=2*q/184.8393**2,dynamic_pressure_pa=q)
    roots = read_f06_roots(path,rho_ref,points={1:point})
    native = read_pk_modal_vectors_f06(path)
    vectors = [min(native,key=lambda v:abs(v['eigenvalue']-complex(r['eigenvalue_real'],r['eigenvalue_imag'])))
               for r in roots]
    return roots,vectors


def vehicle_comparison(baseline_path, current_path, rho_ref, q, actuator_points):
    from scipy.optimize import linear_sum_assignment
    masses = read_modal_eigenvalues_f06(baseline_path)
    mass = [masses[i]['generalized_mass'] for i in sorted(masses)]
    rigid = [masses[i]['frequency_hz']<.001 for i in sorted(masses)]
    sets = []
    for path in (baseline_path,current_path):
        roots,vectors = roots_and_vectors(path,rho_ref,q)
        group = []
        for row,vector in zip(roots,vectors):
            if path==current_path and row['branch'] in actuator_points:
                continue
            rb,el,weights,c = modal_participation(vector['coordinates'][:50],mass,rigid)
            row.update(P_RB=rb,P_EL=el,root_class=root_classification(el,abs(row['eigenvalue_imag'])>1e-6),vector=c)
            group.append(row)
        if len(group)!=50:
            raise ValueError('The original 50 vehicle branches were not retained.')
        sets.append(group)
    old,new = sets
    mac = np.array([[abs(np.vdot(a['vector'],b['vector']))**2 for b in new] for a in old])
    cost = 1-mac
    for i,a in enumerate(old):
        for j,b in enumerate(new):
            if a['root_class']!=b['root_class']:
                cost[i,j] += 2
            if a['root_class'].startswith('RIGID'):
                x,y = complex(a['eigenvalue_real'],a['eigenvalue_imag']),complex(b['eigenvalue_real'],b['eigenvalue_imag'])
                cost[i,j] += abs(x-y)/max(abs(x),abs(y),1e-5)
    results = []
    for i,j in zip(*linear_sum_assignment(cost)):
        a,b = old[i],new[j]
        elastic = a['root_class']=='ELASTIC_COMPLEX'
        df = abs(a['frequency_hz']-b['frequency_hz'])/max(abs(a['frequency_hz']),1e-30)
        dg = abs((a['nastran_damping_g'] or 0)-(b['nastran_damping_g'] or 0))
        tolerance = max(1e-6,.001*max(abs(a['nastran_damping_g'] or 0),abs(b['nastran_damping_g'] or 0)))
        ok = a['root_class']==b['root_class'] and (not elastic or (mac[i,j]>=.99 and df<=.001 and dg<=tolerance))
        results.append(dict(baseline_point=a['branch'],current_point=b['branch'],root_class=b['root_class'],
            complex_mac=mac[i,j],frequency_relative_error=df,g_difference=dg,
            baseline_real=a['eigenvalue_real'],current_real=b['eigenvalue_real'],P_RB=b['P_RB'],P_EL=b['P_EL'],
            status='PASS' if ok else 'FAIL'))
    return results,new


@output_entry
def run_actuator(config, *, run_requested):
    root = config.output_dir_path
    root.mkdir(parents=True,exist_ok=True)
    prepare_outputs(root)
    checks, manifest, audits, poles, all_roots, comparisons, warnings = [], [], [], [], [], [], []
    gaf_audits, matrix_indexes = [], []
    def check(name,status,detail=''):
        checks.append(dict(check=name,status=status,detail=detail))
        write_csv(root/'stage_acceptance.csv',checks)
        print(f'Actuator {name}: {status} {detail}',flush=True)
    try:
        parameters = actuator_parameters(config.ase_elevator)
        source,dynamic,downwash,output,command = stage2_inputs(config)
        write_csv(root/'actuator_parameters.csv',[dict(parameters,output_epoint=output,command_epoint=command,
            mach=.6,dynamic_pressure_pa=config.q_inf,physical_mass_added_kg=0.)])
        files = [source/'stage1/sol145'/name for name in (*INCLUDES,'flutter_parameters.bdf','main_sol145.f06')]
        files += [source/'stage2/positive/elevator_downwash.bdf',source/'stage_acceptance.csv']
        files += [source/'stage2/positive/basis.op4',
                  *[source/f'stage2/positive/gaf_{i:02d}.op4' for i in range(1,25)]]
        manifest = [dict(source=str(p),copy='',sha256=digest(p)) for p in files]
        write_csv(root/'frozen_inputs.csv',manifest)
        check('stage2_precondition','PASS','Accepted dynamic channel and frozen inputs verified')
        for name in ('isolated','coupled'):
            directory = root/name
            for filename in (*INCLUDES,'flutter_parameters.bdf'):
                copy_result(source/'stage1/sol145'/filename,directory/filename)
            ks = write_actuator_deck(directory,dynamic,downwash,output,command,parameters,coupled=name=='coupled')
            expected_k = abs(theoretical_poles(parameters)[0].imag)*dynamic.aero.cref/2/184.8393
            if expected_k and not min(ks)<=expected_k<=max(ks):
                raise ValueError('Existing MKAERO table does not cover the actuator pole.')
            if not run_requested:
                check(name,'NOT_RUN')
                continue
            run_nastran(directory,config,bdf_filename='main_actuator.bdf')
            path = directory/'main_actuator.f06'
            text = read_result_text(path, errors='replace')
            bad = re.findall(r'(?im)^.*(?:NOT CONVERG|NO CONVERGENCE|ILL.CONDITION|SINGULAR MATRIX).*$',text)
            if bad:
                raise ValueError('\n'.join(bad))
            for line in text.splitlines():
                if re.search(r'(?:USER|SYSTEM) (?:WARNING|FATAL) MESSAGE',line):
                    warnings.append(dict(case=name,message=line.strip()))
            validate_modes(path,source/'stage1/sol145/main_sol145.f06')
            native = read_matrices(directory/'native_matrices.op4')
            audits += [dict(case=name,**r) for r in audit_native_tf(native,parameters,downwash,coupled=name=='coupled')]
            write_csv(root/'actuator_tf_audit.csv',audits)
            gaf_rows,index_rows = audit_gaf(directory,source/'stage2/positive',native,ks,coupled=name=='coupled')
            gaf_audits += [dict(case=name,**r) for r in gaf_rows]
            matrix_indexes += [dict(case=name,**r) for r in index_rows]
            write_csv(root/'actuator_gaf_invariance.csv',gaf_audits)
            write_csv(root/'actuator_matrix_index.csv',matrix_indexes)
            if any(r['status']=='FAIL' for r in gaf_rows):
                raise ValueError('The original modal/aerodynamic blocks or accepted control column changed.')
            roots,vectors = roots_and_vectors(path,dynamic.aero.rho_ref,config.q_inf)
            actor,rows = identify_actuator(roots,vectors,parameters)
            poles += [dict(case=name,**r) for r in rows]
            write_csv(root/'actuator_pole_comparison.csv',poles)
            compared,vehicle = vehicle_comparison(source/'stage1/sol145/main_sol145.f06',path,
                                                   dynamic.aero.rho_ref,config.q_inf,actor)
            comparisons += [dict(case=name,**r) for r in compared]
            write_csv(root/'vehicle_root_comparison.csv',comparisons)
            if any(r['status']=='FAIL' for r in compared):
                raise ValueError('Vehicle branch identity/frequency/damping changed after one-way actuator addition.')
            for r in roots:
                values = next((v for v in vehicle if v['branch']==r['branch']),None)
                if values:
                    r.update({k:values[k] for k in ('P_RB','P_EL','root_class')})
                else:
                    r.update(P_RB=None,P_EL=None,root_class='ACTUATOR')
                all_roots.append(dict(case=name,**{k:v for k,v in r.items() if k!='vector'}))
            write_csv(root/'system_roots.csv',all_roots)
            for filename in INCLUDES:
                if digest(directory/filename)!=digest(source/'stage1/sol145'/filename):
                    raise ValueError('Frozen structure/aerodynamics changed during actuator generation.')
            check(name,'PASS','Native TF coefficients, actuator poles and original vehicle branches verified')
        write_csv(root/'solver_warnings.csv',warnings,fields=['case','message'])
        if run_requested:
            check('stage3_gate','PASS','VERIFICATION_ONLY one-way actuator; no feedback or actuator load model')
        else:
            check('stage3_gate','NOT_RUN')
        return dict(output_dir=str(root),stage3='PASS' if run_requested else 'NOT_RUN',
                    parameter_status='VERIFICATION_ONLY',closed_loop='NOT_BUILT')
    except Exception as error:
        check('stage3_gate','FAIL',str(error))
        raise
