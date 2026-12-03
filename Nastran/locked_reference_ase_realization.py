"""Explicit Roger realization and independent, comparable native PK checks."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, eig
from scipy.optimize import linear_sum_assignment
from scipy.io import savemat

from Nastran.locked_reference_ase import BASE, dump, publish
from Nastran.locked_reference_ase_analysis import roger_basis, rel
from Nastran.flutter_search import read_pk_modal_vectors_f06


def roger_realization(mass, stiffness, damping, coefficients, beta, q, tau):
    """States [xi, xi_dot, z_1,...]; input [delta,delta_dot,delta_ddot]."""
    n = mass.shape[0]; nc = coefficients.shape[2]-n; nl = len(beta)
    a0, a1, a2 = coefficients[:3]; aj = coefficients[3:]
    effective = mass-q*tau*tau*a2[:, :n]
    scale = np.diag(1/np.sqrt(np.diag(mass)))
    condition = float(np.linalg.cond(scale@effective@scale))
    if not np.isfinite(condition) or condition > 1e8:
        raise ValueError('Effective generalized mass is singular/ill-conditioned.')
    nx = n*(2+nl); a = np.zeros((nx,nx)); b = np.zeros((nx,3*nc))
    a[:n,n:2*n] = np.eye(n)
    force = np.zeros((n,nx))
    force[:,:n] = q*a0[:,:n]-stiffness
    force[:,n:2*n] = q*tau*a1[:,:n]-damping
    for j in range(nl):
        zs = slice((2+j)*n,(3+j)*n)
        force[:,zs] = q*np.eye(n)
        a[zs,zs] = -beta[j]/tau*np.eye(n)
        a[zs,n:2*n] = aj[j,:,:n]
        b[zs,nc:2*nc] = aj[j,:,n:]
    control = q*np.hstack((a0[:,n:],tau*a1[:,n:],tau*tau*a2[:,n:]))
    a[n:2*n] = np.linalg.solve(effective,force)
    b[n:2*n] = np.linalg.solve(effective,control)
    residual = max(rel(effective@a[n:2*n],force),rel(effective@b[n:2*n],control))
    if residual > 1e-10:
        raise ValueError('Explicit acceleration elimination failed.')
    return a,b,dict(effective_mass_scaled_condition=condition,linear_solve_relative_residual=residual)


def physical_coefficients(raw, h):
    right = block_diag(h,np.eye(raw.shape[2]-h.shape[0]))
    return np.array([h.T@part@right for part in raw])


def frequency_recovery(a,b,mass,stiffness,damping,coefficients,beta,k,q,tau):
    n = mass.shape[0]; nc = coefficients.shape[2]-n; errors=[]
    # The full second-order resolvent is singular at rigid gauge/zero-frequency
    # limits. Recover the aerodynamic operator there without inverting it.
    for ki in k:
        p=1j*ki; s=p/tau
        lag=np.sum([coefficients[3+j]*p/(p+root) for j,root in enumerate(beta)],axis=0)
        recovered=coefficients[0]+s*tau*coefficients[1]+s*s*tau*tau*coefficients[2]+lag
        direct=np.einsum('l,lij->ij',roger_basis([ki],beta)[0],coefficients)
        errors.append(rel(recovered,direct))
        if ki>=.001:
            lhs=s*s*mass+s*damping+stiffness-q*direct[:,:n]
            expected=np.linalg.solve(lhs,q*direct[:,n:])
            harmonic=np.vstack((np.eye(nc),s*np.eye(nc),s*s*np.eye(nc)))
            actual=np.linalg.solve(s*np.eye(len(a))-a,b@harmonic)[:n]
            errors.append(rel(actual,expected))
    return max(errors)


def pk_comparison(a,case,opts):
    values,vectors=eig(a); candidates=np.flatnonzero(values.imag>.05)
    native=read_pk_modal_vectors_f06(case/'main_sol145.f06')
    native=[r for r in native if r['eigenvalue'].imag>.05]
    if len(native)!=12:
        raise ValueError('Expected twelve comparable native oscillatory representatives.')
    mac=np.zeros((len(native),len(candidates))); cost=np.zeros_like(mac)
    for i,row in enumerate(native):
        v=row['coordinates']
        if v.shape!=(16,):raise ValueError('Unexpected native PK coordinate count.')
        for jj,j in enumerate(candidates):
            u=vectors[:16,j]
            mac[i,jj]=abs(np.vdot(v,u))**2/(np.vdot(v,v).real*np.vdot(u,u).real)
            cost[i,jj]=abs(values[j].imag/row['eigenvalue'].imag-1)+1-mac[i,jj]
    ri,ci=linear_sum_assignment(cost); rows=[]
    for i,jj in zip(ri,ci):
        reference=native[i]['eigenvalue']; actual=values[candidates[jj]]
        freq_error=abs(actual.imag/reference.imag-1)
        zref=-reference.real/abs(reference);zactual=-actual.real/abs(actual)
        sigma_error=abs(actual.real-reference.real)
        sigma_limit=max(opts['pk_growth_absolute_tolerance_per_s'],opts['pk_growth_relative_tolerance']*abs(reference.real))
        passed=(freq_error<=opts['pk_frequency_relative_tolerance'] and abs(zactual-zref)<=opts['pk_damping_ratio_absolute_tolerance']
                and sigma_error<=sigma_limit and mac[i,jj]>=opts['pk_modal_mac_minimum']
                and np.sign(actual.real)==np.sign(reference.real))
        rows.append(dict(native_ordinal=native[i]['native_vector_ordinal'],native_sigma_per_s=reference.real,
            native_omega_rad_s=reference.imag,rfa_sigma_per_s=float(actual.real),rfa_omega_rad_s=float(actual.imag),
            frequency_relative_error=float(freq_error),damping_ratio_absolute_error=float(abs(zactual-zref)),
            growth_absolute_error_per_s=float(sigma_error),modal_mac=float(mac[i,jj]),passed=bool(passed)))
    return rows,values


def process(config_path):
    opts=json.loads(Path(config_path).read_text(encoding='utf-8'));output=BASE/opts['output_dir'];analysis=output/'results_analysis'
    state=json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
    if state.get('rfa_status')!='FREQUENCY_PASS':
        raise ValueError('RFA independent frequency checks have not passed.')
    data=np.load(analysis/'native_generalized_aerodynamics.npz');fit=np.load(analysis/'roger_selected.npz')
    coeff,beta=fit['coefficients'],fit['beta'];mass=data['native_mass'];stiffness=data['native_stiffness']
    damping=np.diag(np.r_[np.zeros(6),2*opts['structural_damping_ratio']*np.sqrt(np.diag(stiffness)[6:])])
    q=state['point']['dynamic_pressure_pa'];tau=8.3382/(2*state['point']['velocity_m_s'])
    a,b,checks=roger_realization(mass,stiffness,damping,coeff,beta,q,tau)
    error=frequency_recovery(a,b,mass,stiffness,damping,coeff,beta,data['k'],q,tau)
    if error>opts['realization_frequency_tolerance']:
        raise ValueError('Realization/frequency recovery failed: '+str(error))
    rows,poles=pk_comparison(a,output/state.get('final_native_pk_case','pk_reference'),opts)
    checks.update(frequency_recovery_max_relative_error=error,comparable_pk_oscillatory_roots=len(rows),
        pk_comparison_pass=all(r['passed'] for r in rows),near_zero_real_rigid_roots='UNRESOLVED_NOT_USED_FOR_STABILITY')
    dump(analysis/'rfa_native_pk_comparison.json',rows)
    passed=checks['pk_comparison_pass'];state['realization_checks']=checks
    state.update(status='RFA_REALIZATION_PK_PASS_HYBRID_PENDING' if passed else 'RFA_PK_COMPARISON_FAILED',
        rfa_status='REALIZATION_PK_PASS' if passed else 'PK_COMPARISON_FAIL',ase_validated=False)
    # Store the checked pure-ZONA51 realization, even on a clearly marked root
    # comparison failure; it is not the mixed nonlinear flight-control model.
    packet=dict(A=a,B=b,physical_coefficients=physical_coefficients(coeff,data['native_from_physical']),beta=beta,
        physical_mass=data['mass'],physical_stiffness=data['stiffness'],tau=tau,qbar=q,poles=poles,
        input_order='delta_e,delta_a,delta_e_dot,delta_a_dot,delta_e_ddot,delta_a_ddot',
        state_order='native_xi16,native_velocity16,aerodynamic_force_lags16_per_root',
        validation_pass=passed)
    savemat(analysis/'roger_realization.mat',packet,do_compression=True)
    publish(output,state);return state


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',default=str(BASE/'project_config_locked_reference_ase.json'))
    args=parser.parse_args();print(json.dumps(process(args.config),ensure_ascii=False,indent=2))
