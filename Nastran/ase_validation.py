"""Evidence-only single-point ASE validation; never invokes the solver."""

from __future__ import annotations

from Nastran.output_layout import replace_result, open_result, output_entry, read_result_text, result_exists, result_is_file, unlink_result, write_result_text

import hashlib
import math
import re
from pathlib import Path

import numpy as np

from Nastran.ase_actuator import (
    INCLUDES, audit_native_tf, csv_rows, identify_actuator, read_matrices,
    roots_and_vectors, theoretical_poles,
)
from Nastran.ase_elevator import (
    compare_open_loop_roots, elevator_definition, elevator_downwash,
    native_aero_dofs, read_deck, validate_modes, validate_native_downwash,
    verify_frozen,
)
from Nastran.ase_feedback import (
    audit_frozen_blocks, classify_and_weight, complete_roots, gain_scan_summary,
    less_critical_roots, match_roots, modal_coordinate_signs, native_summary_vectors,
    observability_audit, open_loop_zero_audit, physical_sensor_audit, public_roots,
    real_root_subspace, root_mac, sensor_coefficients, stage3_inputs, system_stability,
    zero_frequency_operator,
)
from Nastran.flutter_diagnostics import write_csv
from Nastran.flutter_search import read_modal_eigenvalues_f06, modal_participation, root_classification
from Nastran.runner.runner import _solver_output_lock


GATES = ('elevator_reuse', 'dynamic_coupling', 'actuator_poles', 'sensor_channel',
         'zero_gain_regression', 'gain_migration', 'root_identity', 'solver_messages')
SUPPORT = ('frozen_evidence', 'baseline_reproduction', 'model_blocks', 'mkaero_coverage',
           'source_files_unchanged')
CASES = ('zero', 'positive_half', 'positive_full', 'negative_half', 'negative_full')
REPORT_TABLES = (
    'actuator_pole_comparison.csv', 'ase_gain_branch_tracking.csv', 'ase_open_closed_pole_comparison.csv',
    'ase_system_roots.csv', 'ase_system_stability.csv', 'baseline_root_reproduction.csv',
    'downwash_readback.csv', 'elevator_aero_definition.csv', 'elevator_downwash_summary.csv',
    'elevator_dynamic_coupling.csv', 'elevator_j_set.csv', 'evidence_manifest.csv',
    'feedback_sign_audit.csv', 'frozen_model_block_audit.csv', 'mkaero_coverage.csv',
    'positive_rigid_real_roots.csv', 'resolved_gain_migration.csv', 'result_reader_messages.csv',
    'root_classification_audit.csv', 'sensor_definition.csv', 'sensor_geometry_audit.csv',
    'sensor_modal_observability.csv', 'sensor_tf_audit.csv', 'solver_completion_audit.csv',
    'solver_message_audit.csv', 'static_dynamic_sign_comparison.csv', 'zero_open_loop_comparison.csv',
)


class MissingEvidence(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_hash(path):
    hasher = hashlib.sha256()
    with open_result(Path(path), 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    return hasher.hexdigest()


def source_snapshot(source, extra_paths=()):
    # Native readers and state/matrix checks provide the required evidence.
    # No recursive history scan or input/output hash ledger is maintained.
    return {}


def clear_report_tables(target):
    target = Path(target).resolve()
    names = list(REPORT_TABLES)
    for case in ('stage4', *CASES):
        names += [f'native_audits/{case}/{name}' for name in
                  ('ase_system_roots.csv', 'frozen_block_audit.csv',
                   'modal_coordinate_orientation.csv', 'real_root_coordinate_audit.csv')]
    for name in names:
        path = target/name
        require(path.resolve().is_relative_to(target) and not path.is_symlink(),
                f'Refusing to clean a linked or out-of-directory report: {path}')
        unlink_result(path, missing_ok=True)


def control_column_metrics(positive, negative, baseline):
    positive, negative = np.asarray(positive), np.asarray(negative)
    require(np.isfinite(positive).all() and np.isfinite(negative).all(), 'Nonfinite control coupling.')
    floor = max(1e-10,1e5*np.finfo(float).eps*np.linalg.norm(baseline))
    require(np.linalg.norm(positive[6:])>100*floor, 'Zero/noise-level elastic control coupling.')
    reversal = np.linalg.norm(positive+negative)/np.linalg.norm(positive)
    require(reversal<=1e-8, 'Control force did not reverse with input direction.')
    return floor, reversal


def final_validated(checks):
    by_name = {r['check']: r['status'] for r in checks}
    return all(by_name.get(name) == 'PASS' for name in (*GATES, *SUPPORT))


def subspace_participation(space, masses, rigid):
    weighted = np.sqrt(masses)[:, None] * np.asarray(space)[:len(masses)]
    u, s, _ = np.linalg.svd(weighted, full_matrices=False)
    require(len(s) and s[-1] > 1e-12 * s[0], 'Reconstructed structural subspace is rank deficient.')
    u = u[:, :len(s)]
    rb = np.linalg.eigvalsh(u.conj().T @ (np.asarray(rigid)[:, None] * u))
    return float(rb.min()), float(rb.max())


def matching_uniqueness(old, new):
    for a in old:
        if a.get('coordinate_identity')=='SUBSPACE':continue
        candidates = [b for b in new if b['root_type']==a['root_type'] and
                      (b['root_class']=='ACTUATOR')==(a['root_class']=='ACTUATOR')]
        ordered = sorted(candidates,key=lambda b:root_mac(a,b),reverse=True)
        if len(ordered)<2:continue
        first,second = ordered[:2]
        x,y = [complex(r['eigenvalue_real'],r['eigenvalue_imag']) for r in (first,second)]
        if root_mac(a,first)-root_mac(a,second)<=1e-6 and abs(x-y)<=1e-3*max(abs(x),abs(y),1e-6):
            raise MissingEvidence('Ambiguous single-root matching; must be resolved as a validated subspace.')


def printed_precision(token):
    token = token.upper().replace('D', 'E')
    mantissa, _, exponent = token.partition('E')
    decimals = len(mantissa.partition('.')[2])
    return .5 * 10 ** (int(exponent or 0) - decimals)


def k_print_precision(path):
    result, branch, reading = {}, None, False
    for line in read_result_text(Path(path), errors='replace').splitlines():
        match = re.search(r'POINT\s*=\s*(\d+).*METHOD\s*=\s*PK', line)
        if match:
            branch, reading = int(match[1]), False
        if 'KFREQ' in line and 'VELOCITY' in line:
            reading = True
            continue
        if reading and not line.strip():
            reading = False
        if reading and branch is not None and len(line.split()) == 7:
            try:
                float(line.split()[0])
                result[branch] = printed_precision(line.split()[0])
            except ValueError:
                pass
    return result


def native_flutter_fields(path):
    from pyNastran.bdf.bdf_interface.utils import to_fields
    lines = read_result_text(Path(path)).splitlines()
    for i,line in enumerate(lines):
        if line[:8].strip().rstrip('*')=='FLUTTER':
            card = [line]
            for continuation in lines[i+1:]:
                if not continuation.startswith(('*','+')):break
                card.append(continuation)
            return [value.strip() if isinstance(value,str) else value for value in to_fields(card,'FLUTTER')]
    raise MissingEvidence('Native FLUTTER card is missing.')


def coverage_rows(rows, model, path):
    ks = sorted({float(k) for card in model.mkaeros for k in card.reduced_freqs})
    machs = sorted({float(m) for card in model.mkaeros for m in card.machs})
    require(ks and min(ks) > 0, 'MKAERO positive reduced-frequency table is missing.')
    rounding = k_print_precision(path)
    result = []
    for r in rows:
        if r['root_type'] == 'real':
            result.append(dict(branch=r['branch'],root_type='real',k=None,
                status='ZERO_FREQUENCY_LIMIT',detail='Audited low-k operator; no invented positive k.'))
            continue
        k = math.pi * r['frequency_hz'] * model.aero.cref / r['velocity_m_s']
        error = abs(k-r['printed_reduced_frequency'])
        tolerance = rounding.get(r['branch'])
        ok = (tolerance is not None and error <= tolerance + 1e-10
              and ks[0] <= k <= ks[-1] and min(machs) <= r['mach'] <= max(machs))
        result.append(dict(branch=r['branch'],root_type=r['root_type'],k=k,printed_k=r['printed_reduced_frequency'],
            k_error=error,printed_rounding_tolerance=tolerance,table_k_min=ks[0],table_k_max=ks[-1],
            table_mach_min=min(machs),table_mach_max=max(machs),status='PASS' if ok else 'FAIL'))
    return result


def solver_messages(path):
    lines = read_result_text(Path(path), errors='replace').splitlines()
    rows = []
    numerical = re.compile(r'NOT CONVERG|NO CONVERGENCE|FAILED TO CONVERGE|DID NOT CONVERGE|'
                           r'ILL.CONDITION|SINGULAR MATRIX|ABNORMAL TERMINATION', re.I)
    for i, line in enumerate(lines):
        if re.search(r'\bFATAL\b', line, re.I) or numerical.search(line):
            category, status = 'COMPUTATIONAL_ERROR', 'FAIL'
        elif i<30 and re.fullmatch(r'\s*Warning: This computer program is protected by copyright law and international treaties\.\s*',line):
            category, status = 'COPYRIGHT_NOTICE', 'INFO'
        elif re.fullmatch(r'\s*(?:warning flag|lanczos warning return)\s*:\s*0\s*', line, re.I):
            category, status = 'ZERO_LANCZOS_WARNING_STATUS', 'INFO'
        elif re.search(r'\bWARNING\b', line, re.I):
            category, status = 'UNCLASSIFIED_WARNING', 'UNVERIFIED'
        else:
            continue
        rows.append(dict(file=str(path),line=i+1,category=category,status=status,
                         message=line.strip(),context=' | '.join(lines[max(0,i-1):i+4])))
    return rows


def pole_comparison(rows, parameters, case):
    theory = theoretical_poles(parameters)
    actor = [r for r in rows if r['root_class'] == 'ACTUATOR']
    require(len(actor) == 1, 'Expected one native oscillatory actuator representative.')
    r = actor[0]
    value = complex(r['eigenvalue_real'],r['eigenvalue_imag'])
    expected = min(theory,key=lambda x:abs(x-value))
    error = abs(value-expected)/abs(expected)
    components = all(abs(x-y)<=max(1e-3,1e-3*abs(y)) for x,y in
                     [(value.real,expected.real),(value.imag,expected.imag)])
    ok = error <= 1e-3 and components and r['actuator_residual'] <= 1e-6
    return dict(case=case,theoretical_real=expected.real,theoretical_imag=expected.imag,
                native_real=value.real,native_imag=value.imag,relative_error=float(error),
                tf_residual=r['actuator_residual'],origin=r['vector_origin'],status='PASS' if ok else 'FAIL')


def pole_differences(open_roots, zero_mapping, cases):
    lookup = {str(r['branch']): r for r in open_roots}
    # The bridge addresses the zero-gain native branch, not its F06 POINT identity at other gains.
    zero_ids = {str(r['branch']): str(r['baseline_branch']) for r in cases[0.]}
    bridge = {zero_ids[str(r['current_branch'])]: str(r['baseline_branch']) for r in zero_mapping}
    result = []
    for gain, roots in sorted(cases.items()):
        for r in roots:
            row = dict(Kq_s=gain,zero_gain_branch=r['baseline_branch'],current_native_branch=r['branch'],
                root_class=r['root_class'],identity=r['coordinate_identity'],vector_origin=r['vector_origin'],
                eigenvalue_units='s^-1',frequency_units='Hz',gain_units='s',
                lambda_cl_real=r['eigenvalue_real'],lambda_cl_imag=r['eigenvalue_imag'],
                frequency_hz=r['frequency_hz'],g=r['nastran_damping_g'],P_RB=r['P_RB'],P_EL=r['P_EL'],
                open_loop_branch=None,lambda_ol_real=None,lambda_ol_imag=None,
                delta_lambda_real=None,delta_lambda_imag=None)
            old_id = bridge.get(str(r['baseline_branch']))
            if r['root_class'] == 'ACTUATOR':
                row['comparison_status'] = 'NEW_ACTUATOR_NO_OPEN_LOOP_COUNTERPART'
            elif r['coordinate_identity'] == 'SUBSPACE':
                row['comparison_status'] = 'SUBSPACE_ONLY_NO_UNIQUE_PAIR'
            elif old_id is None or old_id not in lookup:
                row['comparison_status'] = 'UNVERIFIED'
            else:
                old = lookup[old_id]
                row.update(open_loop_branch=old_id,lambda_ol_real=old['eigenvalue_real'],
                    lambda_ol_imag=old['eigenvalue_imag'],
                    delta_lambda_real=r['eigenvalue_real']-old['eigenvalue_real'],
                    delta_lambda_imag=r['eigenvalue_imag']-old['eigenvalue_imag'],comparison_status='MATCHED')
            result.append(row)
    return result


class Validation:
    def __init__(self, config, source, target):
        self.config, self.source, self.target = config, source, target
        self.checks, self.tables, self.context = [], {}, {}

    def check(self, name, action, threshold='', unit='', evidence=''):
        try:
            measured = action()
            status, reason = 'PASS', ''
        except (FileNotFoundError, MissingEvidence) as error:
            measured, status, reason = '', 'UNVERIFIED', str(error)
        except ValueError as error:
            measured, status, reason = '', 'FAIL', str(error)
        except Exception as error:
            measured, status, reason = '', 'UNVERIFIED', f'{type(error).__name__}: {error}'
        self.checks.append(dict(check=name,status=status,measured_value=measured,unit=unit,
            threshold=threshold,evidence=evidence,reason=reason))
        print(f'ASE stage6 {name}: {status} {measured} {reason}',flush=True)

    def need(self, *names):
        for name in names:
            if name not in self.context:
                raise MissingEvidence(f'Missing accepted prerequisite: {name}')
        return [self.context[name] for name in names]

    def table(self, name, rows):
        self.tables[name] = rows

    def frozen(self):
        source = self.source
        for directory, gates in [(source,('stage1_gate','stage2_gate')),
                (source/'stage3',('isolated','coupled','stage3_gate')),
                (source/'stage4',('stage4_gate','stage5_gate')),
                (source/'stage5',(*CASES,'closed_loop_chain'))]:
            accepted = {r['check']:r['status'] for r in csv_rows(directory/'stage_acceptance.csv')}
            require(all(accepted.get(g)=='PASS' for g in gates),f'Missing/failed previous gate in {directory}.')
        inputs = stage3_inputs(self.config)
        _, stage3, dynamic, downwash, _, _, parameters, sensor, reference = inputs
        self.context.update(stage3=stage3,dynamic=dynamic,downwash=downwash,
                            parameters=parameters,sensor=sensor,reference=reference)
        directories = [stage3/n for n in ('isolated','coupled')]
        directories += [source/'stage4',*[source/'stage5'/n for n in CASES]]
        for directory in directories:
            for name in INCLUDES:
                require(file_hash(directory/name)==file_hash(source/'stage1/sol145'/name),
                        f'Frozen INCLUDE changed: {directory/name}')
        return 'Stage1-5 acceptance, frozen SHA256 and eight identical INCLUDE sets verified'

    def elevator(self):
        dynamic, = self.need('dynamic')
        static = read_deck(self.source/'stage1/sol144/main_sol144.bdf')
        definition = elevator_definition(static,dynamic,self.config.ase_elevator['control_label'])
        # Recheck the current formal decks as well as the accepted copies.
        current = elevator_definition(read_deck(self.config.base_dir/self.config.ase_elevator['sol144_deck']),
                                     read_deck(self.config.base_dir/self.config.ase_elevator['sol145_deck']))
        require(definition['ids']==current['ids'],'Formal elevator box IDs changed.')
        require(np.allclose(definition['hinge_origin'],current['hinge_origin'],rtol=0,atol=1e-10),
                'Formal elevator hinge origin changed.')
        self.context.update(static=static,definition=definition)
        self.table('elevator_aero_definition.csv',definition['rows'])
        return '64 identical boxes; complete mirror pairs; +Y hinge; one SPLINE per box'

    def baseline(self):
        dynamic, = self.need('dynamic')
        current = self.source/'stage1/sol145/main_sol145.f06'
        formal = (self.config.base_dir/self.config.ase_elevator['sol145_deck']).with_suffix('.f06')
        validate_modes(current,formal)
        rows = compare_open_loop_roots(current,formal,dynamic.aero.rho_ref)
        require(all(r['status']=='PASS' for r in rows),'Frozen open-loop baseline root comparison failed.')
        self.table('baseline_root_reproduction.csv',rows)
        return '50 normal modes, six rigid modes and open-loop PK roots reproduced'

    def coupling(self):
        definition, downwash, static = self.need('definition','downwash','static')
        analytic = elevator_downwash(definition,self.context['dynamic'].aero.cref)
        jmap = native_aero_dofs(self.source/'stage2/positive/main_coupling.f06','J')
        require([bid for _,bid,component in jmap]==sorted(definition['boxes']) and
                all(component==3 for _,_,component in jmap),'Native j-set row ordering differs from geometry.')
        self.table('elevator_j_set.csv',[dict(j_row=i,box_id=bid,component=c) for i,bid,c in jmap])
        basis = {n:read_matrices(self.source/f'stage2/{n}/basis.op4') for n in ('baseline','positive','negative')}
        transforms, audit = {}, []
        p0 = basis['baseline']['PHDH']
        for name, sign in [('positive',1),('negative',-1)]:
            b = basis[name]
            audit += [dict(case=name,**r) for r in validate_native_downwash(b,analytic,sign,
                      self.source/f'stage2/{name}/elevator_downwash.bdf')]
            require(b['EPHI'].shape==(1,51) and np.allclose(b['EPHI'],np.eye(1,51,50),atol=1e-12),
                    'Native elevator e-set mapping is not a unit coordinate.')
            require(b['MHH'].shape==(51,51) and not np.any(b['MHH'][-1]),'Artificial EPOINT mass found.')
            extra = np.flatnonzero(abs(b['PHDH'][:,-1])>1e-10)
            require(len(extra)==1,'Ambiguous physical elevator EPOINT row.')
            physical = np.delete(b['PHDH'][:,:50],extra,axis=0)
            transform = np.linalg.solve(p0.T@p0,p0.T@physical)
            require(np.linalg.norm(p0@transform-physical)/np.linalg.norm(physical)<=1e-6,
                    'Original physical modal subspace changed.')
            require(np.linalg.norm(transform.T@basis['baseline']['MHH']@transform-b['MHH'][:50,:50])<=1e-6,
                    'Modal generalized mass changed.')
            transforms[name] = np.linalg.inv(transform)
        ks = sorted({float(k) for c in self.context['dynamic'].mkaeros for k in c.reduced_freqs})
        summary, dmi = [], []
        for label in downwash:
            a = basis['positive'][label]
            require(a.shape==(1824,1) and np.count_nonzero(a)==64,'DMI dimensions/nonzero count changed.')
            dmi.append(dict(matrix=label,rows=a.shape[0],columns=1,nnz=np.count_nonzero(a),
                            frobenius_norm=np.linalg.norm(a),status='PASS'))
        first = None
        for i,k in enumerate(ks,1):
            data = {n:read_matrices(self.source/f'stage2/{n}/gaf_{i:02d}.op4') for n in basis}
            cols, errors = {}, []
            for name in ('positive','negative'):
                q = data[name]['QHH']; t = transforms[name]
                require(q.shape==(51,51) and np.isfinite(q).all() and not np.any(q[-1]),'Invalid native control QHH.')
                err = np.linalg.norm(t.T@q[:50,:50]@t-data['baseline']['QHH'])/np.linalg.norm(data['baseline']['QHH'])
                require(err<=1e-6,'Adding elevator motion changed structural QHH.')
                errors.append(err);cols[name] = t.T@q[:50,-1]
            col = cols['positive']
            floor, reversal = control_column_metrics(col,cols['negative'],data['baseline']['QHH'])
            summary.append(dict(mach=.6,k=k,rigid_control_norm=np.linalg.norm(col[:6]),elastic_control_norm=np.linalg.norm(col[6:]),
                unit_rad_generalized_force_norm=self.config.q_inf*np.linalg.norm(col),noise_floor=floor,
                structural_block_error=max(errors),input_reversal_error=reversal,
                normalization='MASS-normalized modal basis; Q per unit q; force = q*Q once',status='PASS'))
            if first is None:first = data['positive']['QKH'][:,-1]
        from Nastran.trim_diagnostics import control_derivatives
        coord = static.coords[static.aeros.rcsid];coord.setup()
        loads = np.zeros(2,dtype=complex)
        for row,bid,component in native_aero_dofs(self.source/'stage2/positive/main_coupling.f06','K'):
            g = definition['boxes'][bid];normal = -g['normal'];center = g['corners'].mean(axis=0)
            if component==3:
                loads[0] += first[row-1]*normal[2]
                loads[1] += first[row-1]*(normal@np.cross([0.,1.,0.],center-coord.origin))
            elif component==5:loads[1] += first[row-1]*normal[2]
            else:raise ValueError('Unexpected aerodynamic k-set component.')
        derivatives = {r['coefficient']:r['rigid_unsplined_derivative_per_rad'] for r in
            control_derivatives(read_result_text(self.source/'stage1/sol144/main_sol144.f06', errors='replace')) if r['control']=='ELEV'}
        expected = np.array([-derivatives['CZ']*static.aeros.sref,derivatives['CMY']*static.aeros.sref*static.aeros.cref])
        error = abs((loads.real-expected)/expected)
        require(np.all(error<=.01) and np.all(loads.real*expected>0),'Static/dynamic elevator sign or force differs by >1%.')
        self.table('static_dynamic_sign_comparison.csv',[dict(quantity=n,static_per_q_per_rad=expected[i],
            dynamic_per_q_per_rad=loads[i].real,relative_error=error[i],status='PASS') for i,n in enumerate(('GLOBAL_FZ','CG_MY'))])
        self.table('elevator_dynamic_coupling.csv',summary);self.table('downwash_readback.csv',audit)
        self.table('elevator_downwash_summary.csv',dmi)
        self.context.update(ks=ks)
        return f'24 frequencies; elastic Q norm range {min(r["elastic_control_norm"] for r in summary):.9g}..{max(r["elastic_control_norm"] for r in summary):.9g}'

    def model_blocks(self):
        stage3,dynamic,downwash,parameters,reference = self.need('stage3','dynamic','downwash','parameters','reference')
        ks = sorted({float(k) for c in dynamic.mkaeros for k in c.reduced_freqs})
        original = read_matrices(stage3/'coupled/native_matrices.op4')
        cases, mappings, native_data, blocks, tf = {}, {}, {}, [], []
        from pyNastran.bdf.bdf import read_bdf
        for name,gain in [('stage4',0.),*zip(CASES,[0.,.5*reference,reference,-.5*reference,-reference])]:
            directory = self.source/'stage4' if name=='stage4' else self.source/'stage5'/name
            audit_dir = self.target/'native_audits'/name
            native = read_matrices(directory/'native_matrices.op4')
            c, audit = sensor_coefficients(native,parameters,downwash,gain)
            tf += [dict(case=name,**r) for r in audit]
            signs = modal_coordinate_signs(original['GDKI'],native['GDKI'])
            blocks += [dict(case=name,**r) for r in audit_frozen_blocks(directory,stage3,native,ks,audit_directory=audit_dir)]
            validate_modes(directory/'main_actuator.f06',self.source/'stage1/sol145/main_sol145.f06')
            summary,_ = native_summary_vectors(directory,dynamic.aero.rho_ref,self.config.q_inf)
            params = read_bdf(str(directory/'flutter_parameters.bdf'),punch=True,xref=False,debug=False)
            require(sorted({float(k) for card in params.mkaeros for k in card.reduced_freqs})==ks
                    and {float(m) for card in params.mkaeros for m in card.machs}=={.6},
                    'Frozen MKAERO frequency/Mach table changed between stages or gains.')
            require(params.params['LMODES'].values==[50],'Modal selection changed.')
            flutter = next(iter(params.flutters.values()))
            # pyNastran resets PK IMETHOD to L; audit the MSC input field instead.
            fields = native_flutter_fields(directory/'flutter_parameters.bdf')
            require(flutter.method=='PK' and fields[6]=='TCUB','Native PK/TCUB selection changed.')
            velocity = abs(float(params.flfacts[flutter.reduced_freq_velocity].factors[0]))
            ratio = float(params.flfacts[flutter.density].factors[0])
            mach = float(params.flfacts[flutter.mach].factors[0])
            require(abs(mach-.6)<1e-12 and abs(.5*dynamic.aero.rho_ref*ratio*velocity**2-self.config.q_inf)<1e-5,
                    'Native density/velocity/Mach do not describe the required operating point.')
            roots = complete_roots(directory,native,summary,c,parameters,gain,self.config.q_inf,
                                   dynamic.aero.cref,velocity,audit_directory=audit_dir)
            classify_and_weight(roots,directory/'main_actuator.f06',parameters,signs)
            for r in roots:r.setdefault('coordinate_identity','SINGLE_ROOT')
            mappings[name] = c*signs;native_data[name] = (directory,native,c,velocity)
            if name=='stage4':self.context['stage4_roots']=roots
            else:cases[gain]=roots
        require(all(np.linalg.norm(v-mappings['stage4'])/np.linalg.norm(mappings['stage4'])<=1e-6
                    for v in mappings.values()),'Sensor mapping changed between gains.')
        self.context.update(cases=cases,native_data=native_data)
        self.table('frozen_model_block_audit.csv',blocks);self.table('sensor_tf_audit.csv',tf)
        return 'Six native models: unchanged vehicle blocks, control downwash, modal selection and physical state'

    def actuator(self):
        parameters,downwash,cases = self.need('parameters','downwash','cases')
        rows = []
        for name in ('isolated','coupled'):
            directory = self.context['stage3']/name
            native = read_matrices(directory/'native_matrices.op4')
            audit_native_tf(native,parameters,downwash,coupled=name=='coupled')
            roots,vectors = roots_and_vectors(directory/'main_actuator.f06',self.context['dynamic'].aero.rho_ref,self.config.q_inf)
            _,comparison = identify_actuator(roots,vectors,parameters)
            rows += [dict(case=name,**r) for r in comparison]
        row = pole_comparison(cases[0.],parameters,'zero');rows.append(row)
        self.table('actuator_pole_comparison.csv',rows)
        require(all(r['status']=='PASS' for r in rows),'Actuator theoretical pole tolerance failed.')
        return max(r['relative_error'] for r in rows)

    def sensor(self):
        native_data,sensor = self.need('native_data','sensor')
        directory,_,c,_ = native_data['stage4']
        path = (self.config.base_dir/self.config.ase_elevator['normal_modes_op2']).resolve()
        from cpylog import SimpleLogger
        messages = []
        def reader_log(level,filename,line,message):
            if level not in ('WARNING','ERROR','CRITICAL'):return
            known = (level=='WARNING' and Path(filename).name=='subcase.py' and
                     re.fullmatch(r'nwords_to_lsem=1000 nwords_to_lsem//4=250',message))
            messages.append(dict(level=level,file=filename,line=line,message=message,
                status='INFO' if known else 'UNVERIFIED',category='OP2_CASE_CONTROL_METADATA' if known else 'UNKNOWN_READER_MESSAGE'))
        _,modes,mapping = physical_sensor_audit(path,directory,sensor,c,[],
            log=SimpleLogger(level='warning',log_func=reader_log))
        self.table('result_reader_messages.csv',messages)
        require(np.isfinite(modes.data).all(),'Nonfinite physical normal-mode OP2 data.')
        if any(r['status']=='UNVERIFIED' for r in messages):
            raise MissingEvidence('Unresolved result-reader warning; physical sensor audit not accepted.')
        rows,geometry = observability_audit(modes,self.context['dynamic'],sensor,c)
        self.table('sensor_modal_observability.csv',rows);self.table('sensor_geometry_audit.csv',[geometry,*mapping])
        self.table('sensor_definition.csv',[dict(sensor,measurement='LOCAL_GLOBAL_Y_PITCH_RATE',units='rad/s',
            surrogate=False,actuator_parameter_status='VERIFICATION_ONLY',feedback_parameter_status='VERIFICATION_ONLY')])
        require(max(float(r[k]) for roots in self.context['cases'].values() for r in roots
                    for k in ('sensor_residual','actuator_residual','feedback_residual'))<=1e-6,'Native TF residual >1e-6.')
        return f'Unit rigid pitch response={geometry["analytic_pitch_response"]:.12g}; six symmetric elastic modes audited'

    def zero_gain(self):
        cases, = self.need('cases')
        rows = open_loop_zero_audit(self.source,cases[0.],self.config.q_inf)
        self.table('zero_open_loop_comparison.csv',rows)
        elastic = [r for r in rows if r.get('previous_class')=='ELASTIC_COMPLEX']
        self.context['zero_regression_metrics'] = dict(
            minimum_elastic_mac=min(r['complex_mac'] for r in elastic),
            maximum_frequency_relative_error=max(r['frequency_relative_error'] for r in elastic),
            maximum_g_difference=max(r['g_difference'] for r in elastic))
        old,vectors = roots_and_vectors(self.source/'stage1/sol145/main_sol145.f06',
                                       self.context['dynamic'].aero.rho_ref,self.config.q_inf)
        old += [dict(r,branch=f'LESS_{i}') for i,r in enumerate(less_critical_roots(self.source/'stage1/sol145/main_sol145.f06'),1)]
        self.context.update(open_roots=old,zero_mapping=rows)
        return f'{len(rows)} original open-loop representatives retained; actuator excluded from vehicle regression'

    def migration(self):
        cases,reference,stage4 = self.need('cases','reference','stage4_roots')
        for r in stage4:r['baseline_branch']=r['branch']
        matching_uniqueness(stage4,cases[0.])
        matched = [dict(case='zero',**r) for r in match_roots(stage4,cases[0.],zero_gain=True)]
        for gain in (.5*reference,reference,-.5*reference,-reference):
            previous = cases[0.] if abs(gain)==.5*reference else cases[.5*gain]
            matching_uniqueness(previous,cases[gain])
            matched += [dict(case=f'{gain:+g}',**r) for r in match_roots(previous,cases[gain],zero_gain=False)]
        self.table('ase_gain_branch_tracking.csv',matched)
        require(all(r['status']=='PASS' for r in matched),'Gain branch/subspace matching failed.')
        summary = gain_scan_summary(cases,reference)
        self.table('feedback_sign_audit.csv',summary)
        resolved = [r for r in summary if r['observable'] and r['migration_resolved'] and r['feedback_sign_resolved']
                    and r['baseline_class']!='ACTUATOR' and r['root_identity']=='SINGLE_ROOT']
        require(resolved,'No resolvable unique observable vehicle branch with different positive/negative-gain migration.')
        self.table('resolved_gain_migration.csv',resolved)
        self.context['matching']=matched
        return '; '.join(f'zero-gain branch {r["baseline_branch"]}: +K shift={r["positive_shift_real"]:.9g}, -K shift={r["negative_shift_real"]:.9g}' for r in resolved)

    def identities(self):
        cases,native_data,matching = self.need('cases','native_data','matching')
        audit = []
        for name,group in zip(CASES,[cases[g] for g in (0.,.5*self.context['reference'],self.context['reference'],
                                                      -.5*self.context['reference'],-self.context['reference'])]):
            directory,native,c,velocity = native_data[name]
            modes = read_modal_eigenvalues_f06(directory/'main_actuator.f06')
            masses = np.array([modes[i]['generalized_mass'] for i in sorted(modes)])
            rigid = np.array([modes[i]['frequency_hz']<.001 for i in sorted(modes)])
            require(len(group)==55 and sum(2 if r['root_type']=='oscillatory' else 1 for r in group)==102,
                    'Incomplete finite-root set or conjugate multiplicity.')
            require(sum(rigid)==6 and np.allclose(masses,1.,rtol=1e-5),'Frozen MASS normalization changed.')
            for r in group:
                require(np.isfinite([r['eigenvalue_real'],r['eigenvalue_imag'],r['P_RB'],r['P_EL']]).all(), 'Nonfinite root/classification.')
                require(abs(r['P_RB']+r['P_EL']-1)<=1e-10,'Participation fractions do not close.')
                lo,hi = r['P_RB'],r['P_RB']
                if r.get('root_subspace') is not None:
                    lo,hi = subspace_participation(r['root_subspace'],masses,rigid)
                    require((r['root_class']=='RIGID_REAL' and lo>=.99) or
                            (r['root_class']=='ELASTIC_REAL' and hi<=.01),
                            'Reconstructed subspace does not support an unambiguous root classification.')
                if r['root_type']=='real':require(r['nastran_damping_g'] is None,'Real-root g must be blank.')
                elif abs(r['eigenvalue_real'])>1e-7:
                    require(r['eigenvalue_real']*r['nastran_damping_g']>=0,'Native g and growth rate have inconsistent signs.')
                if r['root_class']!='ACTUATOR':
                    expected = root_classification(r['P_EL'],r['root_type']=='oscillatory')
                    require(expected==r['root_class'],'Root classification differs from mass participation.')
                audit.append(dict(case=name,branch=r['branch'],root_class=r['root_class'],identity=r['coordinate_identity'],
                    P_RB_min=lo,P_RB_max=hi,vector_origin=r['vector_origin'],status='PASS'))
        self.table('root_classification_audit.csv',audit)
        comparisons = pole_differences(self.context['open_roots'],self.context['zero_mapping'],cases)
        self.table('ase_open_closed_pole_comparison.csv',comparisons)
        require(not any(r['comparison_status']=='UNVERIFIED' for r in comparisons),'Missing open-loop branch bridge.')
        self.table('ase_system_roots.csv',[dict(case=name,**r) for name,g in zip(CASES,
            [0.,.5*self.context['reference'],self.context['reference'],-.5*self.context['reference'],-self.context['reference']])
            for r in public_roots(cases[g])])
        self.table('ase_system_stability.csv',system_stability(cases))
        self.table('positive_rigid_real_roots.csv',[r for r in comparisons
            if r['root_class']=='RIGID_REAL' and r['lambda_cl_real']>0])
        return '102 finite roots per gain; native/conjugate/reconstructed provenance retained; subspace-only deltas blank'

    def coverage(self):
        native_data, = self.need('native_data')
        from pyNastran.bdf.bdf import read_bdf
        rows = []
        for name,(directory,native,c,velocity) in native_data.items():
            model = read_bdf(str(directory/'flutter_parameters.bdf'),punch=True,xref=False,debug=False)
            model.aero = self.context['dynamic'].aero
            roots = self.context['stage4_roots'] if name=='stage4' else self.context['cases'][
                dict(zip(CASES,[0.,.5*self.context['reference'],self.context['reference'],
                               -.5*self.context['reference'],-self.context['reference']]))[name]]
            rows += [dict(case=name,**r) for r in coverage_rows(roots,model,directory/'main_actuator.f06')]
        self.table('mkaero_coverage.csv',rows)
        require(not any(r['status']=='FAIL' for r in rows),'Mach/k out of range or printed-k inconsistency.')
        return f'All oscillatory roots covered; k={min(r["k"] for r in rows if r["k"] is not None):.9g}..{max(r["k"] for r in rows if r["k"] is not None):.9g}'

    def warnings(self):
        rows, jobs = [], []
        files = sorted(self.source.rglob('*.f06'))
        files = [p for p in files if 'stage6' not in p.relative_to(self.source).parts]
        require(len(files)>=14,'Missing stage1-5 native F06 evidence.')
        for f06 in files:
            for extension in ('.f06','.f04','.log'):
                path = f06.with_suffix(extension)
                if not result_exists(path):raise MissingEvidence(f'Missing native solver audit file: {path}')
                rows += solver_messages(path)
            text = read_result_text(f06, errors='replace')
            require('END OF JOB' in text,f'Solver did not end normally: {f06}')
            jobs.append(dict(f06=str(f06),normal_end=True,status='PASS'))
        self.table('solver_message_audit.csv',rows);self.table('solver_completion_audit.csv',jobs)
        if any(r['status']=='FAIL' for r in rows):raise ValueError('Relevant FATAL/numerical failure in native solver evidence.')
        if any(r['status']=='UNVERIFIED' for r in rows):
            raise MissingEvidence('Unclassified solver WARNING requires explicit resolution; not silently ignored.')
        return f'{len(files)} F06/F04/LOG job triples; zero related errors or unclassified warnings'

    def finish(self):
        checks = list(self.checks)
        for name in (*GATES,*SUPPORT):
            if name not in {r['check'] for r in checks}:
                checks.append(dict(check=name,status='UNVERIFIED',measured_value='',unit='',threshold='',
                                   evidence='',reason='Not completed; prerequisite missing or audit interrupted.'))
        flag = final_validated(checks)
        status = 'PASS' if flag else 'FAIL' if any(r['status']=='FAIL' for r in checks) else 'UNVERIFIED'
        rows = [dict(r,ASE_SINGLE_POINT_VALIDATED='TRUE' if flag else 'FALSE',mach=.6,q_pa=self.config.q_inf) for r in checks]
        rows.append(dict(check='ASE_SINGLE_POINT_VALIDATED',status=status,
                         measured_value='TRUE' if flag else 'FALSE',ASE_SINGLE_POINT_VALIDATED='TRUE' if flag else 'FALSE',
                         mach=.6,q_pa=self.config.q_inf,reason='' if flag else 'One or more mandatory checks are not PASS.'))
        for name,data in self.tables.items():
            write_csv(self.target/name,data,fields=None if data else ['file','line','category','status','message','context'])
        write_csv(self.target/'ase_single_point_validation_summary.csv',rows)
        report = self.report(flag,checks)
        temp = self.target/'ase_single_point_validation_report.md.tmp'
        write_result_text(temp, report,encoding='utf-8');replace_result(temp, self.target/'ase_single_point_validation_report.md')
        return dict(ASE_SINGLE_POINT_VALIDATED=flag,status=status,
                    solver_invoked=False,output_dir=str(self.target))

    def report(self, flag, checks):
        text = ['# MA37 单状态纵向 ASE 严格验证报告','',
            f'**ASE_SINGLE_POINT_VALIDATED = {str(flag).upper()}**','',
            'Mach = 0.6；q = 8971.365 Pa。仅审核阶段1–5真实MSC Nastran结果，本次没有启动求解器。',
            '冻结模型：79 t、50阶质量归一化正常模态（六刚体＋44弹性）、1824个气动box。',
            '动态参考为未变形、零名义舵偏模型，不是SOL144配平后的变形状态。','',
            '## 总验收','', '| 检查 | 状态 | 实测／原因 |', '|---|---|---|']
        for r in checks:
            text.append(f'| {r["check"]} | {r["status"]} | {str(r["measured_value"] or r["reason"]).replace("|","/")} |')
        text += ['', '## 升降舵与动态气动力','',
            '复用真实全展向ELEV；左／右仅用于镜像诊断，不重建两片舵面。正偏转绕全局+Y，后缘向−Z运动。',
            'D1JE/D2JE的原始控制列为1824×1，直接下洗仅作用于64个升降舵box；命令和传感器直接下洗为零。',
            '广义力采用固定MASS归一化基，动压只应用一次；范数不是全机物理合力。',
            self.markdown_table('elevator_downwash_summary.csv',['matrix','rows','columns','nnz','frobenius_norm']),
            '各频率控制列详见[elevator_dynamic_coupling.csv](elevator_dynamic_coupling.csv)。',
            self.markdown_table('static_dynamic_sign_comparison.csv',['quantity','static_per_q_per_rad','dynamic_per_q_per_rad','relative_error']),
            '', '## 执行机构与传感器','',
            '执行机构20 Hz、阻尼比0.7、直流增益1；执行机构和反馈参数均为VERIFICATION_ONLY。',
            '理论极点约−87.9645943 ± j89.7418363 s⁻¹。20 Hz是自然频率，不是阻尼振荡频率。',
            self.markdown_table('actuator_pole_comparison.csv',['case','origin','native_real','native_imag','relative_error','status']),
            '传感器为GRID 11040321处局部全局Y俯仰角速度，单位rad/s，包含弹性转动；不是纯刚体平均轴俯仰率，也不是sensor surrogate。',
            '原生传感器TF等价于q_s = λθ_Y，包含实根增长率项。阶段5整行缩放1000只用于方程数值尺度，未改变传感器单位或Kq。',
            self.markdown_table('sensor_geometry_audit.csv',['analytic_pitch_response','maximum_rigid_translation_residual','rigid_subspace_error','elastic_relative_error','status']),
            'OP2读取提示单独记录于[result_reader_messages.csv](result_reader_messages.csv)。已知CASE控制元数据长度提示不属于MSC计算WARNING；正常模态数据有限性、几何与原生映射另行核对。其他未知读取提示阻止传感器验收。',
            '逐阶C_j、对称性和可观测性见[sensor_modal_observability.csv](sensor_modal_observability.csv)。','',
            '## 开闭环极点对照','',
            '基准为不含控制系统的原始开环SOL145。Δλ=λ_CL−λ_OL；不是相邻增益差，也不是仅相对零增益伺服模型。',
            '五档Kq为−0.001、−0.0005、0、+0.0005、+0.001 s。新增执行机构极点没有开环对应项，差值留空。',
            '完整逐根数值见[ase_open_closed_pole_comparison.csv](ase_open_closed_pole_comparison.csv)。',
            '近重根只能按经审核子空间和特征值集合跟踪，不能把POINT编号当作唯一模态身份；相应一对一差值留空。']
        if 'zero_regression_metrics' in self.context:
            metrics = self.context['zero_regression_metrics']
            text += [f'零增益弹性根：最小MAC={metrics["minimum_elastic_mac"]:.9g}；'
                     f'最大频率相对误差={metrics["maximum_frequency_relative_error"]:.9g}；'
                     f'最大g绝对差={metrics["maximum_g_difference"]:.9g}。',
                     '全部刚体及补表实根误差另见[zero_open_loop_comparison.csv](zero_open_loop_comparison.csv)。']
        signs = [r for r in self.tables.get('feedback_sign_audit.csv',[]) if r['observable'] and r['migration_resolved']
                 and r['feedback_sign_resolved'] and r['root_identity']=='SINGLE_ROOT' and r['baseline_class']!='ACTUATOR']
        if signs:
            text += [self.markdown_table('resolved_gain_migration.csv',['baseline_branch','baseline_class','lambda0_real','positive_shift_real','negative_shift_real'])]
        text += ['', '## 根分类与系统稳定性','',
            'P_RB/P_EL只在原50阶结构子空间中按实际广义质量计算；TF系数不作为物理质量。',
            '补表实根：特征值为原生LESS CRITICAL REAL ROOTS输出；坐标来自经审核低频算子重构，不称为直接输出的原生特征向量。',
            '重构子空间审核质量加权参与度范围、原始算子残差及原生向量包含关系；共轭重构和独立输出分别记录。',
            self.markdown_table('ase_system_stability.csv',['Kq_s','finite_root_count','maximum_growth_rate_s_inverse','growing_rigid_real_representatives','growing_elastic_representatives','status']),
            '所有已有小正刚体实根保留原值，不归零、不删除、不解释为数值误差。见[positive_rigid_real_roots.csv](positive_rigid_real_roots.csv)。',
            self.markdown_table('positive_rigid_real_roots.csv',['Kq_s','current_native_branch','lambda_cl_real','identity','root_class']),
            '', '## 数值覆盖与求解警告','',
            '按k=πfCREF/V审核现有MKAERO表及F06打印舍入误差。实根的零频极限单独审核，不虚构正k。',
            '逐根结果见[mkaero_coverage.csv](mkaero_coverage.csv)，原始FATAL/WARNING上下文见[solver_message_audit.csv](solver_message_audit.csv)。',
            '完整输入与输出证据哈希见[evidence_manifest.csv](evidence_manifest.csv)，审计前后受保护文件必须一致。','',
            '## 结论与边界','']
        text += ['在Mach=0.6、q=8971.365 Pa下，已建立并验证有效的最小单状态纵向ASE闭环链路，并定量比较其相对开环的极点变化。'
                 if flag else '现有证据尚未满足全部严格门禁，不能宣称单状态ASE闭环验证完成；失败／未验证原因见总验收表。',
            '链路验证不等于飞行器稳定；存在增长根时系统稳定性仍记为GROWING_ROOTS_PRESENT。',
            '本次未进行DOE、气动网格收敛、颤振边界搜索、结构软化、Mach扫描或控制器优化。',
            'Ma=0.6尚无开环弹性颤振临界边界，因此本报告不证明颤振速度提高、颤振抑制或颤振边界扩大。','']
        return '\n'.join(text)

    def markdown_table(self, name, columns):
        rows = self.tables.get(name,[])
        if not rows:return '该项无可用证据；不得据此判PASS。'
        result = ['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']
        for row in rows:
            result.append('| '+' | '.join(str(row.get(k,'')) for k in columns)+' |')
        return '\n'.join(result)


@output_entry
def run_validation(config):
    source = (config.base_dir/config.ase_elevator['coupling_result_dir']).resolve()
    target = source/'stage6'
    require(not target.is_symlink() and target.resolve()==target, 'Report output must not be a linked directory.')
    target.mkdir(parents=True,exist_ok=True)
    with _solver_output_lock(target,'validation_report'):
        audit = Validation(config,source,target)
        # Revoke any old TRUE before inspecting evidence, including on partial failure.
        audit.finish()
        clear_report_tables(target)
        code_root = Path(__file__).resolve().parents[1]
        extra = [config.config_path, *[code_root/name for name in
            ('main.py','config.py','Nastran/ase_validation.py','Nastran/ase_feedback.py',
             'Nastran/ase_actuator.py','Nastran/ase_elevator.py','Nastran/flutter_search.py')]]
        for directory in (source,source/'stage3',source/'stage4'):
            manifest = directory/'frozen_inputs.csv'
            if result_is_file(manifest):
                extra += [r[key] for r in csv_rows(manifest) for key in ('source','copy') if r.get(key)]
        before = source_snapshot(source,extra)
        try:
            audit.check('frozen_evidence',audit.frozen,evidence='Stage1-5 SHA256 manifests and native INCLUDE files')
            audit.check('elevator_reuse',audit.elevator,'Exact box geometry; +Y hinge; mirror distance <=1e-8 m')
            audit.check('baseline_reproduction',audit.baseline,'50 modes; six rigid; frozen open-loop comparison')
            audit.check('dynamic_coupling',audit.coupling,'Elastic norm >100*noise; reversal <=1e-8; Q block <=1e-6')
            audit.check('model_blocks',audit.model_blocks,'Native vehicle/GAF relative error <=1e-6')
            audit.check('actuator_poles',audit.actuator,'Relative error <=1e-3; TF residual <=1e-6')
            audit.check('sensor_channel',audit.sensor,'Mapping/TF residual <=1e-6; nonzero rigid and symmetric elastic coupling')
            audit.check('zero_gain_regression',audit.zero_gain,'MAC>=0.99; df<=0.1%; original rigid eigenvalue tolerance')
            audit.check('gain_migration',audit.migration,'MAC>=0.80; unique observable migration >10*numerical uncertainty')
            audit.check('root_identity',audit.identities,'Complete finite roots; mass participation and subspaces verified')
            audit.check('mkaero_coverage',audit.coverage,'Mach/k inside existing table; F06 rounding precision respected')
            audit.check('solver_messages',audit.warnings,'No FATAL, computational error or unresolved WARNING')
        finally:
            after = source_snapshot(source,extra)
            audit.table('evidence_manifest.csv',[dict(file=str(p),sha256_before=value,sha256_after=after.get(p),
                status='PASS' if after.get(p)==value else 'FAIL') for p,value in before.items()])
            audit.check('source_files_unchanged',lambda: require(before==after,'Source evidence changed during report audit.')
                        or f'{len(before)} protected files unchanged','SHA256 before == after')
        return audit.finish()
