"""Bounded soft-structure experiments and physically tracked PK zero crossings."""

from __future__ import annotations

from Nastran.output_layout import open_result, output_entry, read_result_text, result_exists

import copy
import csv
import hashlib
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.flutter_diagnostics import (write_csv, crossing_candidates, complex_mac,
                                         summaries, plot_flutter)


def validate_soft_settings(config):
    scales=config.flutter_soft_verification.get('modulus_scales',[1.,.7,.5,.3])
    if list(scales)!=[1.,.7,.5,.3]:
        raise ValueError('The soft verification uses modulus_scales [1.0, 0.7, 0.5, 0.3].')
    if config.flutter.get('machs')!=[.6]:
        raise ValueError('The soft verification requires Mach 0.6.')
    if config.flutter.get('search_strategy')!='adaptive_dynamic_pressure':
        raise ValueError('The soft verification requires adaptive dynamic pressure.')


def scaled_material(material, scale):
    if not math.isfinite(scale) or not 0<scale<=1:
        raise ValueError('Modulus scale must be in (0, 1].')
    result=copy.deepcopy(material)
    result.youngs_modulus*=scale
    if result.shear_modulus is not None:
        result.shear_modulus*=scale
    return result


def _read_csv(path):
    with open_result(Path(path), encoding='utf-8',newline='') as file:
        return list(csv.DictReader(file))


def _nonmaterial_digest(path):
    lines=[]
    material=False
    for line in read_result_text(Path(path), encoding='utf-8').splitlines():
        if line.startswith('MAT1'):
            material=True
        elif material and line.startswith(('*','+')):
            continue
        else:
            material=False
            lines.append(line)
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()


def structure_invariants(result, material=None):
    files=result.generated_files
    mass=_read_csv(files['modal_mass_properties_csv'])
    aero=_read_csv(files['flutter_model_summary_csv'])[0]
    if material is not None:
        from io import StringIO
        from pyNastran.bdf.bdf import read_bdf
        cards=[]
        collecting=False
        for line in read_result_text(files['structure_model_modal'], encoding='utf-8').splitlines():
            if line.startswith('MAT1'):
                collecting=True
                cards.append(line)
            elif collecting and line.startswith(('*','+')):
                cards.append(line)
            else:
                collecting=False
        model=read_bdf(StringIO('\n'.join(cards)+'\n'),punch=True,xref=False,debug=False)
        if len(model.materials)!=1:
            raise ValueError('Soft verification expects the baseline single MAT1 material.')
        card=next(iter(model.materials.values()))
        expected_g=(material.shear_modulus if material.shear_modulus is not None else
                    material.youngs_modulus/(2*(1+material.poisson_ratio)))
        if not np.allclose([card.e,card.g,card.nu,card.rho],
                           [material.youngs_modulus,expected_g,material.poisson_ratio,material.density],rtol=1e-8):
            raise ValueError('Written MAT1 differs from the intended E/G scaling or fixed density/Poisson ratio.')
    return dict(nonmaterial_structure=_nonmaterial_digest(files['structure_model_modal']),
                connections=hashlib.sha256(files['surface_beam_modal_coupling'].read_bytes()).hexdigest(),
                mass_distribution=hashlib.sha256(str(mass).encode()).hexdigest(),
                geometry_and_spline=aero['geometry_and_spline_sha256'],
                aero_deck=hashlib.sha256(files['caero_flutter_model'].read_bytes()).hexdigest(),
                total_mass_kg=next(r['total_mass_kg'] for r in mass if r['component']=='TOTAL'))


@output_entry
def run_soft_verification(config, run_case, *, run_requested):
    validate_soft_settings(config)
    from Nastran.analysis_sequence import prepare_latest_diagnostics
    root=config.output_dir_path
    scales=config.flutter_soft_verification.get('modulus_scales',[1.,.7,.5,.3])
    summary_path=config.diagnostics_dir_path/'soft_flutter_verification.csv'
    invariants_path=config.diagnostics_dir_path/'soft_structure_invariants.csv'
    summary,checks=[],[]
    baseline_invariants=baseline_frequencies=None
    result=None
    if run_requested:
        from Nastran.runner.runner import _clear_solver_outputs
        for scale in scales:
            directory=root/f'sE_{scale:.2f}'.replace('.','_')
            if directory.resolve().parent!=root.resolve():
                raise ValueError('Unsafe soft verification output directory.')
            if not result_exists(directory):
                continue
            for name in ('main_sol103','main_sol145'):
                _clear_solver_outputs(directory,name,include_previous=False)
    for scale in scales:
        variant=copy.deepcopy(config)
        variant.analysis_solution='sol103_then_sol145'
        variant.output_dir=str(root/f'sE_{scale:.2f}'.replace('.','_'))
        variant.material_properties=scaled_material(config.material_properties,scale)
        variant.flutter=copy.deepcopy(config.flutter)
        variant.flutter.update(verify_elastic_branch=True,
                              pressure_extension_factors=[2.,2.5,3.,4.,5.] if scale==.3 else [2.,2.5])
        variant.sol103_reference_first_elastic_hz=(float(baseline_frequencies[6])*math.sqrt(scale)
                                                   if baseline_frequencies is not None else
                                                   config.sol103_reference_first_elastic_hz)
        # Every elastic frequency is checked against the uniform-material scaling below.
        prepare_latest_diagnostics(variant)
        row=dict(modulus_scale=scale,youngs_modulus_pa=variant.material_properties.youngs_modulus,
                 output_dir=str(variant.output_dir_path),status='RUNNING',q_f_pa='',f_f_hz='',mode_f='',
                 q_lower_pa='',q_upper_pa='',error='',purpose='PROGRAM_VERIFICATION_ONLY')
        summary.append(row)
        write_csv(summary_path,summary)
        print(f'Soft verification: s_E={scale:g}, E={variant.material_properties.youngs_modulus:g} Pa',flush=True)
        try:
            result=run_case(variant,run_sol144=run_requested)
            invariant=structure_invariants(result,variant.material_properties)
            if baseline_invariants is None:
                baseline_invariants=invariant
            for key,value in invariant.items():
                status='PASS' if value==baseline_invariants[key] else 'FAIL'
                checks.append(dict(modulus_scale=scale,check=key,status=status,value=value))
                if status=='FAIL':
                    raise ValueError(f'Softening changed the fixed model invariant: {key}.')
            if run_requested:
                frequencies=np.array([float(r['frequency_hz']) for r in _read_csv(result.generated_files['modal_summary_csv'])])
                if baseline_frequencies is None:
                    baseline_frequencies=frequencies
                count=min(len(frequencies),len(baseline_frequencies))
                error=float(np.max(abs(frequencies[6:count]/(baseline_frequencies[6:count]*math.sqrt(scale))-1)))
                checks.append(dict(modulus_scale=scale,check='sqrt_E_frequency_scaling',
                                   status='PASS' if error<=.01 else 'FAIL',value=error))
                if error>.01:
                    raise ValueError('Elastic frequencies do not follow sqrt(s_E) within 1%.')
                flutter=_read_csv(result.generated_files['flutter_summary_csv'])[0]
                row.update(status=flutter['status'],q_f_pa=flutter.get('dynamic_pressure_pa',''),
                           f_f_hz=flutter.get('frequency_hz',''),mode_f=flutter.get('mode_f',''),
                           q_lower_pa=flutter.get('q_lower_pa',''),q_upper_pa=flutter.get('q_upper_pa',''),
                           first_elastic_hz=frequencies[6])
            else:
                row['status']='GENERATED_NOT_RUN'
            write_csv(invariants_path,checks)
            write_csv(summary_path,summary)
            if row['status']=='VERIFIED_ELASTIC_FLUTTER':
                break
        except Exception as error:
            row.update(status='FAIL',error=str(error))
            write_csv(invariants_path,checks)
            write_csv(summary_path,summary)
            raise
    result.generated_files['soft_flutter_verification_csv']=summary_path
    result.generated_files['soft_structure_invariants_csv']=invariants_path
    return result


def vector_request_speeds(rows):
    """POINT labels are only hints for requesting physical vectors, not identities."""
    speeds=set()
    for candidate in crossing_candidates(rows):
        if candidate['frequency_hz']>1:
            speeds.update((candidate['lower_velocity_m_s'],candidate['upper_velocity_m_s']))
    by_speed={v:[r for r in rows if r['velocity_m_s']==v and r['frequency_hz']>1]
              for v in sorted({r['velocity_m_s'] for r in rows})}
    values=list(by_speed)
    if any(r['eigenvalue_real']>1e-7 for r in by_speed[values[0]]):
        speeds.add(values[0])
    for a,b in zip(values,values[1:]):
        if sum(r['eigenvalue_real']>0 for r in by_speed[b])>sum(r['eigenvalue_real']>0 for r in by_speed[a]):
            speeds.update((a,b))
    return sorted(speeds)


def merge_velocities(old, new):
    values=list(old)
    for value in new:
        if not any(abs(value-v)<=max(.001,1e-5*v) for v in values):
            values.append(value)
    return sorted(values)


def root_snapshots(dynamic_path, modal_path, rows, speeds, skin_ids):
    from cpylog import SimpleLogger
    from pyNastran.op2.op2 import read_op2
    options=dict(debug=False,build_dataframe=False,include_results=['eigenvectors'],
                 log=SimpleLogger(level='warning'))
    modal=read_op2(str(modal_path),**options)
    dynamic=read_op2(str(dynamic_path),**options)
    basis=next(v for v in modal.eigenvectors.values() if not np.iscomplexobj(v.data))
    vectors=[v for v in dynamic.eigenvectors.values() if np.iscomplexobj(v.data)]
    if not vectors:
        raise ValueError('Requested critical roots have no physical complex eigenvectors in OP2.')
    bid={int(n):i for i,n in enumerate(basis.node_gridtype[:,0])}
    common=sorted(set(skin_ids)&bid.keys())
    # A fixed subset limits branch matching memory; modal projection uses the same subset.
    if len(common)>2000:
        common=[common[i] for i in np.linspace(0,len(common)-1,2000,dtype=int)]
    matrix=basis.data[:,[bid[n] for n in common],:3].reshape(len(basis.data),-1).T
    inverse=np.linalg.pinv(matrix,rcond=1e-10)
    entries=[]
    for vector in vectors:
        ids={int(n):i for i,n in enumerate(vector.node_gridtype[:,0])}
        if not set(common).issubset(ids):
            raise ValueError('Complex root vectors omit structural skin nodes.')
        indices=[ids[n] for n in common]
        for i,(real,imag) in enumerate(zip(vector.eigrs,vector.eigis)):
            if abs(imag)>2*np.pi:
                entries.append((complex(real,abs(imag)),vector.data[i,indices,:3].reshape(-1)))
    selected=[r for r in rows if r['frequency_hz']>1 and any(abs(r['velocity_m_s']-v)<.001 for v in speeds)]
    if len(entries)<len(selected):
        raise ValueError('Incomplete physical eigenvectors for requested critical speeds.')
    targets=np.array([complex(r['eigenvalue_real'],abs(r['eigenvalue_imag'])) for r in selected])
    values=np.array([v[0] for v in entries])
    costs=abs(targets[:,None]-values[None,:])
    assigned=linear_sum_assignment(costs)
    snapshots=[]
    for row_index,entry_index in zip(*assigned):
        row=selected[row_index]
        shape=entries[entry_index][1]
        error=costs[row_index,entry_index]
        if error>max(.001,.001*abs(row['eigenvalue_imag'])):
            raise ValueError('F06 root cannot be associated with its physical OP2 eigenvector.')
        coefficients=inverse@shape
        weights=abs(coefficients)**2
        if weights.sum()<=0 or np.linalg.norm(shape)==0:
            raise ValueError('Critical physical eigenvector has zero modal projection.')
        fractions=weights/weights.sum()
        order=np.argsort(fractions[6:])[::-1]+6
        snapshots.append(dict(row,shape=shape,elastic_fraction=float(fractions[6:].sum()),
                              modal_fractions=fractions,modal_modes=np.asarray(basis.modes),
                              dominant_mode=int(basis.modes[order[0]]),
                              second_mode=int(basis.modes[order[1]]),
                              projection_residual=float(np.linalg.norm(matrix@coefficients-shape)/np.linalg.norm(shape))))
    return snapshots


def matched_brackets(snapshots, density, anchor=None):
    snapshots=[r for r in snapshots if r['frequency_hz']>1 and abs(r['eigenvalue_imag'])>2*np.pi
               and r['nastran_damping_g'] is not None]
    result=[]
    speeds=sorted({r['velocity_m_s'] for r in snapshots})
    for low,high in zip(speeds,speeds[1:]):
        a=[r for r in snapshots if r['velocity_m_s']==low]
        b=[r for r in snapshots if r['velocity_m_s']==high]
        mac=np.array([[complex_mac(x['shape'],y['shape']) for y in b] for x in a])
        for i,j in zip(*linear_sum_assignment(1-mac)):
            x,y=a[i],b[j]
            if x['eigenvalue_real']>=-1e-8 or y['eigenvalue_real']<=0:
                continue
            if min(x['elastic_fraction'],y['elastic_fraction'])<.5:
                continue
            if anchor is not None and max(complex_mac(anchor,x['shape']),complex_mac(anchor,y['shape']))<.8:
                continue
            if mac[i,j]<.8:
                raise ValueError('Sign-changing root has ambiguous physical branch continuity (complex MAC < 0.8).')
            if not (x['nastran_damping_g']<0<y['nastran_damping_g']):
                raise ValueError('PK growth-rate crossing disagrees with Nastran damping signs.')
            if max(x['projection_residual'],y['projection_residual'])>.1:
                raise ValueError('Critical root cannot be represented reliably in its SOL103 modal basis.')
            q_low=.5*density*low*low
            q_high=.5*density*high*high
            fraction=-x['eigenvalue_real']/(y['eigenvalue_real']-x['eigenvalue_real'])
            q=q_low+fraction*(q_high-q_low)
            result.append(dict(q_lower_pa=q_low,q_upper_pa=q_high,dynamic_pressure_pa=q,
                               velocity_m_s=math.sqrt(2*q/density),
                               frequency_hz=x['frequency_hz']+fraction*(y['frequency_hz']-x['frequency_hz']),
                               lower=x,upper=y,complex_mac=float(mac[i,j]),
                               mode_f=x['dominant_mode'],second_mode_f=x['second_mode'],
                               branch=x['branch'],upper_branch=y['branch'],anchor=y['shape']))
    return sorted(result,key=lambda r:r['dynamic_pressure_pa'])


def verified_branch_search(config, settings, result, mesh, solve, modal_basis, velocities, k_values, chord):
    from Nastran.flutter import velocity_at_dynamic_pressure, reduced_frequencies
    files=result.generated_files
    rho=settings.density
    qop=settings.operating_dynamic_pressure_pa or config.q_inf
    skin_ids={node.structural_nid for node in mesh.nodes}
    history,checks,search=[],[],[]
    rows=[]
    snapshots=[]
    active_count=settings.mode_counts[0]

    def evaluate(count,k,epsilon,stage,anchor=None,requested=()):
        nonlocal rows,snapshots
        rows=solve([.6],count,velocities,k,epsilon,stage,requested)
        wanted=sorted(set(vector_request_speeds(rows))|set(requested))
        if wanted:
            if any(not any(abs(v-r)<.001 for r in requested) for v in wanted):
                rows=solve([.6],count,velocities,k,epsilon,stage+'_vectors',wanted)
            snapshots=root_snapshots(result.nastran_runs['sol145'].output_files['op2'],
                                      result.nastran_runs['sol103'].output_files['op2'],rows,wanted,skin_ids)
        else:
            snapshots=[]
        brackets=matched_brackets(snapshots,rho,anchor) if snapshots else []
        candidate=brackets[0] if brackets else None
        search.append(dict(stage=stage,q_min_pa=.5*rho*min(velocities)**2,
                           q_max_pa=.5*rho*max(velocities)**2,velocity_points=len(velocities),
                           status='TRACKED_ELASTIC_CROSSING' if candidate else 'NO_TRACKED_ELASTIC_CROSSING'))
        files['flutter_search_history_csv']=write_csv(config.diagnostics_dir_path/'flutter_search_history.csv',search)
        return candidate

    def refine(candidate,count,k,epsilon,stage):
        anchor=candidate['anchor']
        for iteration in range(8):
            history.append(dict(stage=stage,iteration=iteration,mode_count=count,
                q_lower_pa=candidate['q_lower_pa'],q_upper_pa=candidate['q_upper_pa'],
                q_f_pa=candidate['dynamic_pressure_pa'],f_f_hz=candidate['frequency_hz'],
                lower_growth_s_inv=candidate['lower']['eigenvalue_real'],
                upper_growth_s_inv=candidate['upper']['eigenvalue_real'],
                lower_g=candidate['lower']['nastran_damping_g'],upper_g=candidate['upper']['nastran_damping_g'],
                complex_mac=candidate['complex_mac'],lower_point=candidate['branch'],upper_point=candidate['upper_branch']))
            files['critical_bracket_history_csv']=write_csv(config.diagnostics_dir_path/'critical_bracket_history.csv',history)
            if candidate['q_upper_pa']-candidate['q_lower_pa']<=settings.relative_q_bracket_tolerance*qop:
                return candidate
            pressures=np.linspace(candidate['q_lower_pa'],candidate['q_upper_pa'],5)
            requested=[velocity_at_dynamic_pressure(q,rho) for q in pressures]
            velocities[:]=merge_velocities(velocities,requested)
            candidate=evaluate(count,k,epsilon,f'{stage}_{iteration+1}',anchor,requested)
            if candidate is None:
                raise ValueError('The confirmed elastic branch was lost during dynamic-pressure refinement.')
        raise ValueError('Critical dynamic-pressure bracket did not reach the requested width.')

    def compare(old,new,name,count,limit):
        if new is None:
            raise ValueError(f'The elastic crossing disappeared during {name}.')
        dq=abs(new['dynamic_pressure_pa']/old['dynamic_pressure_pa']-1)
        df=abs(new['frequency_hz']/old['frequency_hz']-1)
        mac=complex_mac(old['anchor'],new['anchor'])
        passed=dq<=limit and (df<=.03 if name=='modal_truncation' else True) and mac>=.8
        checks.append(dict(check=name,mode_count=count,q_change_ratio=dq,frequency_change_ratio=df,
                           complex_mac=mac,status='PASS' if passed else 'FAIL'))
        return passed

    candidate=evaluate(active_count,k_values,settings.epsilon,'soft_initial')
    low_elastic=lambda: any(r['elastic_fraction']>=.5 and r['eigenvalue_real']>1e-7
                           and abs(r['velocity_m_s']-min(velocities))<.001 for r in snapshots)
    if low_elastic():
        for factor in (.25,.125):
            velocities[:]=merge_velocities(velocities,[velocity_at_dynamic_pressure(qop*factor,rho)])
            frequencies=_read_csv(files['modal_summary_csv'])
            k_values=reduced_frequencies(max(float(r['frequency_hz']) for r in frequencies),chord,
                                         min(velocities),settings.reduced_frequency_count)
            candidate=evaluate(active_count,k_values,settings.epsilon,f'soft_lower_{factor:g}q')
            if candidate is not None or not low_elastic():
                break
    if candidate is None and not low_elastic():
        for factor in settings.pressure_extension_factors:
            velocities[:]=merge_velocities(velocities,[velocity_at_dynamic_pressure(qop*factor,rho)])
            candidate=evaluate(active_count,k_values,settings.epsilon,f'soft_expand_{factor:g}q')
            if candidate is not None:
                break
    if candidate is not None:
        candidate=refine(candidate,active_count,k_values,settings.epsilon,'soft_q_refinement')
        comparable=False
        for count in settings.mode_counts[1:]:
            maximum=modal_basis(count)
            k_values=reduced_frequencies(maximum,chord,min(velocities),settings.reduced_frequency_count)
            old=evaluate(active_count,k_values,settings.epsilon,f'soft_basis_{active_count}_same_k',candidate['anchor'])
            old=refine(old,active_count,k_values,settings.epsilon,'soft_previous_basis_refinement') if old else None
            new=evaluate(count,k_values,settings.epsilon,f'soft_basis_{count}',candidate['anchor'])
            if new is not None:
                new=refine(new,count,k_values,settings.epsilon,'soft_basis_refinement')
            if old is None:
                raise ValueError('Confirmed branch disappeared after aligning the modal-comparison k table.')
            comparable=compare(old,new,'modal_truncation',count,.03)
            candidate=new
            active_count=count
            if comparable:
                break
        if not comparable:
            raise ValueError('Critical branch did not pass modal truncation verification.')
        dense_k=sorted(set(k_values+[(a+b)/2 for a,b in zip(k_values,k_values[1:])]))
        for name,k,epsilon in [('k_verification',dense_k,settings.epsilon),
                               ('tolerance_verification',dense_k,settings.verification_epsilon)]:
            old=candidate
            new=evaluate(active_count,k,epsilon,'soft_'+name,old['anchor'])
            if new is not None:
                new=refine(new,active_count,k,epsilon,'soft_'+name+'_refinement')
            if not compare(old,new,name,active_count,.01):
                raise ValueError(f'Critical dynamic pressure failed {name}.')
            candidate=new
        final={k:v for k,v in candidate.items() if k not in {'lower','upper','anchor'}}
        lower=candidate['lower']
        second_index=int(np.where(lower['modal_modes']==candidate['second_mode_f'])[0][0])
        mode_label=(f"{candidate['mode_f']} + {candidate['second_mode_f']}"
                    if lower['modal_fractions'][second_index]>=.1 else str(candidate['mode_f']))
        final.update(mach=.6,status='VERIFIED_ELASTIC_FLUTTER',
                     lower_growth_s_inv=candidate['lower']['eigenvalue_real'],
                     upper_growth_s_inv=candidate['upper']['eigenvalue_real'],
                     modal_basis_count=active_count,mode_f=mode_label,
                     aero_mesh_convergence='NOT_EVALUATED',purpose='PROGRAM_VERIFICATION_ONLY')
        tracking=[]
        for side in ('lower','upper'):
            snap=candidate[side]
            order=np.argsort(snap['modal_fractions'])[::-1]
            for index in order[:4]:
                tracking.append(dict(side=side,q_pa=snap['dynamic_pressure_pa'],point=snap['branch'],
                    sol103_mode=int(snap['modal_modes'][index]),participation_fraction=float(snap['modal_fractions'][index]),
                    elastic_fraction=snap['elastic_fraction'],projection_residual=snap['projection_residual'],
                    bracket_complex_mac=candidate['complex_mac'],status='PASS'))
    else:
        # No positive test is claimed when a bounded softening experiment has no crossing.
        final=summaries(rows,rho)[0]
        final.update(status='UNSTABLE_BELOW_SEARCH_LOWER_BOUND' if low_elastic() else 'POSITIVE_PATH_NOT_TRIGGERED',
                     velocity_m_s='',dynamic_pressure_pa='',frequency_hz='',branch='',bracket_width_m_s='',
                     q_min_tested_pa=.5*rho*min(velocities)**2,q_max_tested_pa=.5*rho*max(velocities)**2,
                     purpose='PROGRAM_VERIFICATION_ONLY')
        tracking=[dict(status='NOT_APPLICABLE',reason='No bracketed elastic zero crossing')]
    files['flutter_summary_csv']=write_csv(config.diagnostics_dir_path/'flutter_summary.csv',[final])
    files['flutter_mode_tracking_csv']=write_csv(config.diagnostics_dir_path/'flutter_mode_tracking.csv',tracking)
    files['flutter_verification_csv']=write_csv(config.diagnostics_dir_path/'flutter_verification.csv',checks,
                                               ['check','mode_count','q_change_ratio','frequency_change_ratio','complex_mac','status'])
    files.update(plot_flutter(rows,config.diagnostics_dir_path))
