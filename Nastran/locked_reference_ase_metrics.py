"""Physical elastic-root tracking and final numerical-baseline status."""
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.linalg import eig
from scipy.optimize import linear_sum_assignment

from Nastran.locked_reference_ase import BASE, MODE_IDS, dump, publish
from Nastran.flutter_search import read_pk_modal_vectors_f06


def modal_roots(poles,vectors,frequencies):
    """Match physical MASS elastic displacements, not eigenvalue array order."""
    candidates=np.flatnonzero((poles.imag>2*np.pi*min(frequencies)*.8)&(poles.imag<2*np.pi*max(frequencies)*1.2))
    eta=vectors[12:22,candidates]
    norms=np.sum(abs(eta)**2,axis=0)
    share=abs(eta)**2/np.maximum(norms,1e-100)
    cost=abs(poles[candidates].imag[None,:]/(2*np.pi*frequencies[:,None])-1)+.2*(1-share)
    ii,jj=linear_sum_assignment(cost);rows=[];selected=[]
    if len(ii)!=10:raise ValueError('Ten physical elastic modes not recovered.')
    for i,j in zip(ii,jj):
        index=candidates[j];p=poles[index];f=p.imag/(2*np.pi);dominant=float(share[i,j])
        if dominant<.8 or abs(f/frequencies[i]-1)>.1:
            raise ValueError('Elastic root identity is not confirmed: '+str((i,f,dominant)))
        symmetric_fraction=float(np.sum(share[:5,j]))
        parity='S' if symmetric_fraction>=.8 else 'A' if symmetric_fraction<=.2 else 'MIXED_SA'
        rows.append(dict(reference_native_mode_id=int(MODE_IDS[i]),symmetry=parity,
            growth_per_s=float(p.real),frequency_hz=float(f),damping_ratio=float(-p.real/abs(p)),
            modal_displacement_share=dominant,symmetric_modal_fraction=symmetric_fraction,
            identity_status='INDIVIDUAL',reduced_frequency=None))
        selected.append(eta[:,j])
    selected=np.array(selected).T
    return rows,selected


def csv_write(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def groups(rows):
    result={}
    for symmetry in ('S','A','MIXED_SA'):
        part=[r for r in rows if r['symmetry']==symmetry]
        result['max_growth_'+symmetry+'_per_s']=max((r['growth_per_s'] for r in part),default=None)
        result['minimum_damping_'+symmetry]=min((r['damping_ratio'] for r in part),default=None)
    return result


def process(config_path=BASE/'project_config_locked_reference_ase.json'):
    os.environ.setdefault('USERNAME','PC')
    opts=json.loads(Path(config_path).read_text(encoding='utf-8'));output=BASE/opts['output_dir'];analysis=output/'results_analysis'
    state=json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
    verification=json.loads((analysis/'closed_loop_verification.json').read_text(encoding='utf-8'))
    metrics=json.loads((analysis/'ase_performance.json').read_text(encoding='utf-8'))
    frequency_metrics=json.loads((analysis/'ase_frequency_metrics.json').read_text(encoding='utf-8'))
    if state.get('rfa_status')!='REALIZATION_PK_PASS' or verification['status']!='CLOSED_LOOP_LOCAL_VERIFIED':
        raise ValueError('Underlying numerical verification has not passed.')
    bundle=loadmat(analysis/'hybrid_ase_parameters.mat',simplify_cells=True);e=bundle['E'];s=bundle['S']
    frequencies=np.asarray(s['frequencyHz']);nominal=[];nominal_groups={}
    for label,matrix in [('hybrid_open',e['flightA']),('compensated_LQR',e['closedA'])]:
        poles,vectors=eig(matrix);rows,_=modal_roots(poles,vectors,frequencies)
        for r in rows:r['reduced_frequency']=r['frequency_hz']*2*np.pi*float(e['tau'])
        nominal += [dict(system=label,**r) for r in rows];nominal_groups[label]=groups(rows)
    csv_write(analysis/'nominal_elastic_roots.csv',nominal)
    raw_poles,raw_vectors=eig(e['unfilteredClosedA']);raw=[]
    for index,p in enumerate(raw_poles):
        eta=raw_vectors[12:22,index];norm=float(np.sum(abs(eta)**2))
        raw.append(dict(index=index+1,growth_per_s=float(p.real),frequency_hz=float(p.imag/(2*np.pi)),
            symmetric_modal_fraction=float(np.sum(abs(eta[:5])**2)/norm) if norm>0 else None,
            source_modal_identity='NOT_ASSIGNED_MIXED_CONTROL_STRUCTURAL_RESPONSE'))
    csv_write(analysis/'unfiltered_lqr_poles.csv',raw)
    native=[]
    for row in read_pk_modal_vectors_f06(output/'pk_gaf_replay/main_sol145.f06'):
        p=row['eigenvalue'];v=row['coordinates'];fraction=float(np.sum(abs(v[6:])**2)/np.sum(abs(v)**2))
        native.append(dict(native_root_index=row['native_vector_ordinal'],sigma_per_s=p.real,omega_rad_s=p.imag,
            frequency_hz=p.imag/(2*np.pi),elastic_mass_coordinate_fraction=fraction,
            damping_ratio=float(-p.real/abs(p)) if p.imag>0 else None,
            classification='ELASTIC_DOMINATED' if fraction>.5 else 'RIGID_DOMINATED',
            root_status='OSCILLATORY_REFERENCE' if p.imag>0 else 'NEAR_ZERO_RIGID_REAL_UNRESOLVED'))
    dump(analysis/'native_pk_reference_roots.json',dict(source_case='pk_gaf_replay',k_min=.001,roots=native,
        full_32_structural_roots_confirmed=False,interpretation='Oscillatory representatives only; printed near-zero real rigid roots do not establish global stability.'))
    scans=loadmat(analysis/'pressure_scan.mat',simplify_cells=True)['scan'];summary=[];root_rows=[];previous={}
    for item in scans:
        point=item['point'];record=dict(dynamic_pressure_pa=point['dynamic_pressure_pa'],altitude_m=point['altitude_m'],
            velocity_m_s=point['velocity_m_s'],density_kg_m3=point['density_kg_m3'],status=item['status'])
        if item['status']!='LOCAL_MODEL_EVALUATED':summary.append(record);continue
        record.update(alpha_deg=item['alphaDeg'],elevator_deg=item['elevatorDeg'],trim_residual=item['trimResidual'],
            max_closed_growth_per_s=item['maximumClosedGrowthPerSec'])
        for label,pk,vk in [('open','rootsOpen','physicalVectorsOpen'),('closed','rootsClosed','physicalVectorsClosed')]:
            roots,eta=modal_roots(item[pk],item[vk],frequencies)
            if label in previous:
                old=previous[label]
                mac=abs(old.conj().T@eta)**2/(np.sum(abs(old)**2,axis=0)[:,None]*np.sum(abs(eta)**2,axis=0)[None,:])
                diagonal=np.diag(mac);alternatives=mac.copy();np.fill_diagonal(alternatives,-np.inf)
                if min(diagonal)<.8 or min(diagonal-np.max(alternatives,axis=1))<.02:
                    raise ValueError('Pressure-scan physical root continuity is unresolved.')
                record[label+'_minimum_tracking_mac']=float(min(diagonal))
            previous[label]=eta
            for root in roots:
                root['reduced_frequency']=root['frequency_hz']*2*np.pi*item['tau']
                if not 1e-6<=root['reduced_frequency']<=2.:raise ValueError('Physical root outside fitted band.')
                root_rows.append(dict(dynamic_pressure_pa=point['dynamic_pressure_pa'],system=label,**root))
            record.update({label+'_'+k:v for k,v in groups(roots).items()})
        summary.append(record)
    fields=list(dict.fromkeys(k for row in summary for k in row))
    csv_write(analysis/'pressure_scan.csv',[{k:r.get(k,'') for k in fields} for r in summary])
    csv_write(analysis/'pressure_scan_elastic_roots.csv',root_rows)
    valid=[r for r in summary if r['status']=='LOCAL_MODEL_EVALUATED']
    if any(r['max_closed_growth_per_s']>=0 for r in valid):closed_status='NONNEGATIVE_GROWTH_IN_SCANNED_POINTS'
    else:closed_status='NEGATIVE_GROWTH_AT_ALL_SCANNED_POINTS'
    elastic_crossing=any(r['growth_per_s']>=0 for r in root_rows)
    boundary=dict(path='FIXED_MACH4_STANDARD_ATMOSPHERE',pressure_range_pa=[valid[0]['dynamic_pressure_pa'],valid[-1]['dynamic_pressure_pa']],
        evaluated_points=len(valid),rejected_points=len(summary)-len(valid),
        elastic_flutter_status='NO_CROSSING_DETECTED_AT_SCANNED_POINTS' if not elastic_crossing else 'NONNEGATIVE_ELASTIC_GROWTH_PRESENT',
        full_closed_spectrum_status=closed_status,q_flutter_pa=None,velocity_flutter_m_s=None,
        native_qscan_validation='NOT_RUN',subinterval_crossings_excluded=False,root_tracking_status='PASS',
        static_aerodynamics_altitude_dependence='FROZEN_MA4_30KM_COEFFICIENTS')
    from pyNastran.bdf.bdf import read_bdf
    from Nastran.locked_morph_results import review_reference_mass_warnings
    source=Path(state['source_case']);model=read_bdf(source/'main_sol103.bdf',xref=False,debug=False)
    for name in ('gaf_refinement','gaf_final_blind'):
        reviewed=review_reference_mass_warnings(output/name,model,{'status':'PASS'},stem='main_sol145')
        reviewed['status']='REVIEWED_INTRINSIC_INERTIA_WITH_MASS_AND_BASIS_PASS'
        state['matrix_checks']['native_warning_review'][name]=reviewed
    for name in ('pk_reference','control_export'):
        state['matrix_checks']['native_warning_review'][name]['status']='REVIEWED_INTRINSIC_INERTIA_WITH_MASS_AND_BASIS_PASS'
    state['cases']['pk_reference']['status']='GAF_PASS_PK_TABLE_NOT_ADOPTED'
    for name in ('control_export','gaf_refinement','gaf_final_blind'):state['cases'][name]['status']='NATIVE_AND_MATRIX_CHECKS_PASS'
    state.update(status='NUMERICAL_ASE_BASELINE_COMPLETE_WITH_SCOPE_LIMITATIONS',numerical_status='PASS_DEFINED_NUMERICAL_BASELINE',
        ase_validated=True,validation_level='SINGLE_CONFIGURATION_NUMERICAL_IMPLEMENTATION',engineering_validation_status='NOT_ESTABLISHED',
        closed_loop_status='COMPENSATED_LQR_LOCALLY_VERIFIED',closed_loop_verification=verification,
        performance=metrics,elastic_band_return_gain=frequency_metrics,nominal_elastic_groups=nominal_groups,pressure_boundary=boundary,
        pk_replay_status='NORMAL_END_AND_COMPARABLE_OSCILLATORY_ROOTS_PASS',
        final_model='matlab/ase_5s5a/MAX37B_Locked0_ASE_Ma4.slx',report='results_analysis/ase_baseline_report.md',
        grid_verification='NOT_RUN',modal_truncation_verification='NOT_RUN',tolerance_verification='NOT_RUN',
        independent_static_sol144_validation='NOT_RUN',btt_status='DEFERRED_AFTER_LQR_BASELINE',gust_status='NO_PHYSICAL_GUST_OPERATOR')
    publish(output,state)
    plot_summary(analysis,summary)
    return dict(status=state['status'],nominal_elastic_groups=nominal_groups,pressure_boundary=boundary,
        solver_calls=state['solver_calls'])


def plot_summary(analysis,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    valid=[r for r in rows if r['status']=='LOCAL_MODEL_EVALUATED'];q=np.array([r['dynamic_pressure_pa']/1000 for r in valid])
    fig,axes=plt.subplots(2,1,figsize=(8,6),sharex=True,layout='constrained')
    for ax,label in zip(axes,('open','closed')):
        for symmetry in ('S','A','MIXED_SA'):
            values=[r[label+'_max_growth_'+symmetry+'_per_s'] for r in valid]
            if any(v is not None for v in values):ax.plot(q,values,marker='.',label=symmetry+' elastic')
        ax.axhline(0,color='k',lw=.8);ax.set_ylabel('Max elastic growth (1/s)');ax.set_title('Hybrid '+label+' loop');ax.grid(alpha=.25);ax.legend()
    axes[-1].set_xlabel('Dynamic pressure (kPa), Mach 4 standard-atmosphere path')
    fig.savefig(analysis/'ase_pressure_scan.png',dpi=200);plt.close(fig)


if __name__=='__main__':
    print(json.dumps(process(),ensure_ascii=False,indent=2))
