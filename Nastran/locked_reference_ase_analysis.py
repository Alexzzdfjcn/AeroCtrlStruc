"""Read/align locked0 native matrices and fit a bounded two-input Roger model."""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import minimize
from scipy.io import savemat

from Nastran.locked_reference_ase import BASE, MODE_IDS, T_BODY, dump, publish
from Nastran.wide_mach_native import read_matrices
from Nastran.structure_native import _op2
from Nastran.roger_rfa import frequency_weights


def rel(actual, reference):
    return float(np.linalg.norm(actual-reference)/max(np.linalg.norm(reference), 1e-30))


def source_d_basis(model, table):
    """Explicit sorted GRID/component d-set, checked against native PHDH below."""
    if model.spcs or model.mpcs or model.spoints or model.epoints:
        raise ValueError('This source has additional eliminated/scalar DOFs.')
    if any(r.type != 'RBE3' or r.Gmi for r in model.rigid_elements.values()):
        raise ValueError('Source d-set requires an unsupported dependency definition.')
    dependent = {(r.refgrid, int(c)) for r in model.rigid_elements.values() for c in str(r.refc)}
    lookup = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if int(kind) == 1}
    dofs = [(n, c) for n in sorted(model.nodes) for c in range(1, 7) if (n, c) not in dependent]
    modal = np.asarray(table.data[:16], float)
    phi = np.array([modal[:, lookup[n], c-1] for n, c in dofs])
    return phi, dofs, lookup


def basis_alignment(source_phi, native_phi):
    if source_phi.shape != native_phi.shape:
        raise ValueError('Explicit d-set/native PHDH row count differs: '+str((source_phi.shape, native_phi.shape)))
    ids = np.linspace(0, len(source_phi)-1, min(6000, len(source_phi)), dtype=int)
    train, test = ids[::2], ids[1::2]
    transform = np.linalg.lstsq(source_phi[train], native_phi[train], rcond=1e-12)[0]
    checks = dict(training_residual=rel(source_phi[train]@transform, native_phi[train]),
                  heldout_residual=rel(source_phi[test]@transform, native_phi[test]),
                  mass_orthogonality=rel(transform.T@transform, np.eye(16)),
                  condition=float(np.linalg.cond(transform)))
    if max(checks[k] for k in ('training_residual', 'heldout_residual', 'mass_orthogonality')) > 1e-3:
        raise ValueError('Physical/native basis alignment failed: '+str(checks))
    return transform, checks


def physical_transform(model, source_phi, dofs, cg):
    rigid = np.zeros((len(dofs), 6))
    for i, (n, c) in enumerate(dofs):
        r = model.nodes[n].xyz-np.asarray(cg)
        skew = np.array([[0., -r[2], r[1]], [r[2], 0., -r[0]], [-r[1], r[0], 0.]])
        if c <= 3:
            rigid[i, c-1] = 1.; rigid[i, 3:] = -skew[c-1]
        else:
            rigid[i, c-1] = 1.
    rr = np.linalg.lstsq(source_phi[:, :6], rigid, rcond=1e-12)[0]
    error = rel(source_phi[:, :6]@rr, rigid)
    if error > 1e-5:
        raise ValueError('Physical CG rigid-motion reconstruction failed: '+str(error))
    h = np.zeros((16, 16)); h[:6, :6] = rr
    for j, mode in enumerate(MODE_IDS):
        h[mode-1, 6+j] = 1.
    return h, error


def inspect_control_sources():
    from project_io.cbaero_fem_reader import read_native_msh
    directory=BASE.parent/'ModelDesign/Aerodynamic_calculation'
    baseline=read_native_msh(directory/'MAX37B_DOE_BGparam/MAX37B_DOE_BGparam_0/MAX37B_DOE_BGparam_0.msh')
    rows=[]
    for name, region, degrees in [('De_p15',4,15.),('De_m15',4,-15.),('Da_p10',6,10.),('Da_p10',10,-10.)]:
        file=directory/'MAX37B_DOE_BGparam_Delta/MAX37B_DOE_BGparam_0'/name/('MAX37B_DOE_BGparam_0_'+name+'.msh')
        sample=read_native_msh(file)
        if not np.array_equal(baseline.connectivity,sample.connectivity) or not np.array_equal(baseline.region_ids,sample.region_ids):
            raise ValueError('Control geometry source topology changed.')
        ids=np.unique(baseline.connectivity[baseline.region_ids==region])-1
        x,y=baseline.xyz[ids],sample.xyz[ids];xc,yc=x-x.mean(0),y-y.mean(0)
        u,_,vh=np.linalg.svd(xc.T@yc);rotation=vh.T@u.T
        if np.linalg.det(rotation)<0:
            vh[-1]*=-1;rotation=vh.T@u.T
        theta=np.arccos(np.clip((np.trace(rotation)-1)/2,-1.,1.))
        axis=np.array([rotation[2,1]-rotation[1,2],rotation[0,2]-rotation[2,0],rotation[1,0]-rotation[0,1]])/(2*np.sin(theta))
        shift=y.mean(0)-rotation@x.mean(0)
        residual=float(np.max(np.linalg.norm(x@rotation.T+shift-y,axis=1)))
        if np.sign(axis[1])!=np.sign(degrees) or abs(axis[1])<.99:
            raise ValueError('Control sign differs from the declared workbook input.')
        rows.append(dict(case=name,region=region,input_parameter_deg=degrees,rotation_angle_deg=float(np.rad2deg(theta)),
                         fitted_axis_basic=axis.tolist(),maximum_rigid_fit_error_m=residual,
                         interpretation='CAERO_LINEAR_RIGID_CONTROL_APPROXIMATION' if region==4 else 'SOURCE_RIGID_ROTATION_SIGN_CONFIRMED'))
    return dict(status='SIGN_CONFIRMED_WITH_ELEVATOR_GEOMETRY_APPROXIMATION',rows=rows)


def native_data(output, options, state):
    from pyNastran.bdf.bdf import read_bdf
    os.environ.setdefault('USERNAME', 'PC')
    case = output/'pk_reference'; control = output/'control_export'
    basis = read_matrices(case/'native_basis.op4')
    cb = read_matrices(control/'native_basis.op4')
    if basis['MHH'].shape != (16, 16) or cb['MHH'].shape != (18, 18):
        raise ValueError('Expected sixteen structural coordinates and two kinematic inputs.')
    if rel(basis['MHH'], np.eye(16)) > 1e-5:
        raise ValueError('Native basis is not MASS normalized.')
    ephi = cb['EPHI']
    if ephi.shape != (2, 18) or np.linalg.norm(ephi[:, :16]) > 1e-12 or np.linalg.matrix_rank(ephi[:, 16:]) != 2:
        raise ValueError('Ambiguous EPOINT/control mapping.')
    erows = np.flatnonzero(np.any(abs(cb['PHDH'][:, 16:]) > 1e-10, axis=1))
    if len(erows) != 2:
        raise ValueError('Ambiguous EPOINT rows in PHDH.')
    cphi = np.delete(cb['PHDH'][:, :16], erows, axis=0)
    if cphi.shape != basis['PHDH'].shape:
        raise ValueError('Control export changed physical d-set.')
    native_to_control = np.linalg.lstsq(basis['PHDH'][::50], cphi[::50], rcond=1e-12)[0]
    control_inverse = np.linalg.inv(native_to_control)
    control_basis_error = rel(basis['PHDH']@native_to_control, cphi)
    if control_basis_error > 1e-3:
        raise ValueError('Control/native basis alignment failed.')
    source = Path(state['source_case'])
    model = read_bdf(source/'main_sol103.bdf', xref=False, debug=False)
    op2 = _op2(source/'main_sol103.op2', ['eigenvectors'])
    table, = list(op2.eigenvectors.values())
    source_eigenvalues=np.asarray(table.eigns[:16],float)
    eigenvalue_error=float(np.max(np.abs(np.diag(basis['KHH'])[6:]/source_eigenvalues[6:]-1)))
    if eigenvalue_error>1e-5:
        raise ValueError('SOL145/source elastic eigenvalues differ: '+str(eigenvalue_error))
    source_phi, dofs, _ = source_d_basis(model, table)
    source_from_native, alignment = basis_alignment(source_phi, basis['PHDH'])
    inv = np.linalg.inv(source_from_native)
    h, rigid_error = physical_transform(model, source_phi, dofs, state['mass_properties']['cg_m'])
    # source_from_native is source coordinates = T * native coordinates.
    native_from_physical = inv@h
    mass = native_from_physical.T@basis['MHH']@native_from_physical
    stiffness = native_from_physical.T@basis['KHH']@native_from_physical
    body6 = block_diag(T_BODY, T_BODY)
    h_body = block_diag(body6, np.eye(10))
    native_from_physical = native_from_physical@h_body
    mass = h_body.T@mass@h_body; stiffness = h_body.T@stiffness@h_body
    expected_mass = block_diag(np.eye(3)*state['mass_properties']['mass_kg'],
                               T_BODY@np.array(state['mass_properties']['inertia_cg_kg_m2'])@T_BODY, np.eye(10))
    mass_scale = np.diag(1./np.sqrt(np.diag(expected_mass)))
    mass_error = rel(mass_scale@mass@mass_scale, mass_scale@expected_mass@mass_scale)
    if mass_error > 1e-5:
        raise ValueError('Physical CG/generalized mass does not match the common aircraft.')
    ks = np.asarray(options['k_values'])
    for directory in (case, control):
        text = (directory/'main_sol145.f06').read_text(errors='replace')
        trace = re.findall(r'LOCKED GAF\s*(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)', text)
        if len(trace) != len(ks):
            raise ValueError('Incomplete native Mach/k matrix index.')
        for expected_index, (counter, mach, k) in enumerate(trace):
            if (int(counter) != expected_index+1 or abs(float(mach)-4.) > 1e-7
                    or abs(float(k)-ks[expected_index]) > 6e-7*ks[expected_index]):
                raise ValueError('Native matrix counter/Mach/k differs from input.')
    from Nastran.locked_morph_results import review_reference_mass_warnings
    warnings = {str(directory.name): review_reference_mass_warnings(directory, model, {'status':'PASS'}, stem='main_sol145') for directory in (case, control)}
    q, qdelta, control_errors = [], [], []
    for i, k in enumerate(ks, 1):
        qb = read_matrices(case/f'gaf_{i:03d}.op4')['QHH']
        qc = read_matrices(control/f'gaf_{i:03d}.op4')['QHH']
        if qb.shape != (16, 16) or qc.shape != (18, 18):
            raise ValueError('Native GAF dimensions differ at frequency '+str(k))
        if not np.isfinite(qb).all() or not np.isfinite(qc).all():
            raise ValueError('Nonfinite native GAF at frequency '+str(k))
        qcb = control_inverse.T@qc[:16, :16]@control_inverse
        error = rel(qcb, qb); control_errors.append(error)
        if error > 1e-6:
            raise ValueError('Adding prescribed controls changed structural GAF: '+str(error))
        q.append(native_from_physical.T@qb@native_from_physical)
        col = control_inverse.T@qc[:16, 16:]@np.linalg.inv(ephi[:, 16:])
        qdelta.append(native_from_physical.T@col)
    q, qdelta = np.asarray(q), np.asarray(qdelta)
    # Fit in native MASS coordinates for meaningful block scaling and conditioning.
    raw = np.array([read_matrices(case/f'gaf_{i:03d}.op4')['QHH'] for i in range(1, len(ks)+1)])
    raw_control = np.array([control_inverse.T@read_matrices(control/f'gaf_{i:03d}.op4')['QHH'][:16, 16:]@np.linalg.inv(ephi[:, 16:]) for i in range(1, len(ks)+1)])
    info = dict(status='PASS', elastic_eigenvalue_max_relative_error=eigenvalue_error, basis_alignment=alignment, physical_rigid_motion_residual=rigid_error,
                physical_mass_relative_error=mass_error,
                control_basis_relative_error=control_basis_error, control_structural_block_max_error=max(control_errors),
                d_set_rows=len(dofs), epoint_count=2, native_warning_review=warnings)
    return dict(k=ks, Qhh=q, Qhdelta=qdelta, raw_Q=np.concatenate((raw, raw_control), axis=2),
                native_mass=basis['MHH'], native_stiffness=basis['KHH'], mass=mass, stiffness=stiffness,
                native_from_physical=native_from_physical), info


def roger_basis(k, beta):
    p = 1j*np.asarray(k)
    return np.column_stack([np.ones(len(k)), p, p*p, *[p/(p+b) for b in beta]])


def fit_roger(k, samples, train, count, static=None, derivative=None,
              frequency_balance=False, optimize_roots=True):
    """Shared stable real denominator roots; linear real numerator coefficients."""
    weights = frequency_weights(k, 'log_interval')[train]
    weights = np.sqrt(weights/weights.sum())
    values = samples[train]
    constrained = static is not None
    if constrained:
        remainder = values-static[None,:,:]-1j*k[train,None,None]*derivative[None,:,:]
    else:
        remainder = values
    blocks = [(slice(0, 6), slice(0, 6)), (slice(0, 6), slice(6, 16)),
              (slice(6, 16), slice(0, 6)), (slice(6, 16), slice(6, 16)),
              (slice(0, 6), slice(16, 18)), (slice(6, 16), slice(16, 18))]
    datasets = []
    for rows, cols in blocks:
        part = values[:, rows, cols]
        original_parts = (part.real, part.imag)
        parts = (remainder[:,rows,cols].real, remainder[:,rows,cols].imag)
        if frequency_balance:
            magnitudes=[np.linalg.norm(p.reshape(len(train),-1),axis=1) for p in original_parts]
            factors=np.column_stack([weights/np.maximum(m,max(m.max()*1e-6,1e-30)) for m in magnitudes])
        else:
            scales = [max(np.linalg.norm(p*weights[:, None, None]), np.linalg.norm(part)*1e-12, 1e-30) for p in original_parts]
            factors = np.column_stack([weights/s for s in scales])
        y = np.vstack([(parts[j]*factors[:, j, None, None]).reshape(len(train), -1) for j in range(2)])
        datasets.append((rows, cols, factors, y, y@y.T))
    def design(beta, factors):
        if constrained:
            p=1j*k[train]
            b=np.column_stack([p*p,*[p/(p+root)-p/root for root in beta]])
        else:
            b = roger_basis(k[train], beta)
        return np.vstack((b.real*factors[:, 0, None], b.imag*factors[:, 1, None]))
    def objective(log_beta):
        total = 0.
        for rows, cols, factors, target, covariance in datasets:
            b = design(np.exp(log_beta), factors)
            u, singular, vh = np.linalg.svd(b, full_matrices=False)
            if singular[-1] <= singular[0]*1e-12:
                return 1e6
            total += max(0., float(np.trace(covariance)-np.trace(u.T@covariance@u)))
        return total
    initial = np.geomspace(.005, 5., count)
    result = (minimize(objective, np.log(initial), method='L-BFGS-B', bounds=[(np.log(1e-5), np.log(100.))]*count,
                       options=dict(maxiter=100, maxfun=1500, ftol=1e-12)) if optimize_roots else None)
    beta = np.sort(np.exp(result.x)) if result is not None else initial
    coeff = np.zeros((3+count, 16, 18)); conditions=[]
    for rows, cols, factors, target, covariance in datasets:
        b = design(beta, factors)
        value = np.linalg.lstsq(b, target, rcond=1e-12)[0]
        if constrained:
            fitted=value.reshape((1+count,)+values[:, rows, cols].shape[1:])
            coeff[0,rows,cols]=static[rows,cols]
            coeff[1,rows,cols]=derivative[rows,cols]-np.sum(fitted[1:]/beta[:,None,None],axis=0)
            coeff[2:,rows,cols]=fitted
        else:
            coeff[:, rows, cols] = value.reshape((3+count,)+values[:, rows, cols].shape[1:])
        conditions.append(float(np.linalg.cond(b)))
    return beta, coeff, dict(optimizer_success=bool(result.success) if result is not None else None,
        objective=float(result.fun) if result is not None else objective(np.log(beta)),
        design_condition=max(conditions),evaluations=int(result.nfev) if result is not None else 1,
        denominator_source='OPTIMIZED_STABLE_REAL' if optimize_roots else 'FIXED_GEOMETRIC_0.005_TO_5',
        frequency_balance=frequency_balance)


def fit_errors(k, samples, coeff, beta, indices):
    approximation = np.einsum('kl,lij->kij', roger_basis(k[indices], beta), coeff)
    rows = []
    for label, ri, ci in [('RR', slice(0,6), slice(0,6)), ('RE', slice(0,6), slice(6,16)),
                           ('ER', slice(6,16), slice(0,6)), ('EE', slice(6,16), slice(6,16)),
                           ('RC', slice(0,6), slice(16,18)), ('EC', slice(6,16), slice(16,18))]:
        actual = samples[indices, ri, ci]; predicted = approximation[:, ri, ci]
        for part in ('real', 'imag'):
            reference = getattr(actual, part); error = getattr(predicted-actual, part)
            scale = max(np.linalg.norm(reference), np.linalg.norm(actual)*1e-12, 1e-30)
            rms = float(np.linalg.norm(error)/scale)
            per_point = np.linalg.norm(error.reshape(len(indices), -1), axis=1)
            denominator = np.maximum(np.linalg.norm(reference.reshape(len(indices), -1), axis=1), scale/np.sqrt(len(indices))*1e-3)
            rows.append(dict(block=label, part=part, rms=rms, maximum_point=float(np.max(per_point/denominator))))
    return rows


def process(config_path):
    opts = json.loads(Path(config_path).read_text(encoding='utf-8')); output=BASE/opts['output_dir']; analysis=output/'results_analysis'
    state=json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
    if any(state.get('cases', {}).get(c, {}).get('status') != 'NORMAL_END_PENDING_MATRIX_CHECKS' for c in ('pk_reference','control_export')):
        raise ValueError('Native cases not complete; do not fit partial data.')
    try:
        source_controls=inspect_control_sources()
        dump(analysis/'control_source_geometry_check.json',source_controls)
        state['control_sign_status']=source_controls['status']
        data, info = native_data(output, opts, state)
        np.savez_compressed(analysis/'native_generalized_aerodynamics.npz', **data)
        savemat(analysis/'native_generalized_aerodynamics.mat', data, do_compression=True)
        state['matrix_checks']=info;state['status']='NATIVE_MATRICES_CHECKED_RFA_PENDING'
        publish(output,state)
        excluded=set(opts['holdout_indices_zero_based']+opts['blind_indices_zero_based'])
        train=np.array([i for i in range(len(data['k'])) if i not in excluded]);validation=np.array(opts['holdout_indices_zero_based'])
        candidates=[];eligible=[]
        for count in opts['roger_lag_counts']:
            beta, coeff, details=fit_roger(data['k'],data['raw_Q'],train,count)
            errors=fit_errors(data['k'],data['raw_Q'],coeff,beta,validation)
            passed=all(r['rms']<=opts['frequency_rms_tolerance'] and r['maximum_point']<=opts['frequency_point_tolerance'] for r in errors)
            record=dict(lag_count=count,validation_pass=passed,errors=errors,**details);candidates.append(record)
            if passed:eligible.append((count,beta,coeff))
        dump(analysis/'rfa_frequency_validation.json',candidates)
        if not eligible:
            state.update(status='RFA_VALIDATION_FAILED',rfa_status='FAIL',ase_validated=False)
            publish(output,state)
            return state
        count,beta,coeff=min(eligible,key=lambda c:c[0])
        blind=fit_errors(data['k'],data['raw_Q'],coeff,beta,np.array(opts['blind_indices_zero_based']))
        blind_pass=all(r['rms']<=opts['frequency_rms_tolerance'] and r['maximum_point']<=opts['frequency_point_tolerance'] for r in blind)
        dump(analysis/'rfa_blind_validation.json',blind)
        state.update(status='RFA_FREQUENCY_PASS_REALIZATION_PENDING' if blind_pass else 'RFA_BLIND_FAILED',
                     rfa_status='FREQUENCY_PASS' if blind_pass else 'BLIND_FAIL',selected_lag_count=count,ase_validated=False)
        np.savez_compressed(analysis/'roger_selected.npz',beta=beta,coefficients=coeff)
        publish(output,state)
        return state
    except Exception as exc:
        state.update(status='MATRIX_OR_RFA_FAILED',failure_reason=str(exc),ase_validated=False)
        publish(output,state)
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default=str(BASE/'project_config_locked_reference_ase.json'))
    args=parser.parse_args();print(json.dumps(process(args.config),ensure_ascii=False,indent=2))
