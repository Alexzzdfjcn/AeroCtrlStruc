"""Independent fixed-grid SOL145 workflow sharing the accepted modal structure."""

from __future__ import annotations

from Nastran.output_layout import open_result, result_exists

import copy
import csv
import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck
from Nastran.flutter_diagnostics import (write_csv, read_flutter_points, crossing_candidates,
                                         numerical_checks, summaries, plot_flutter, track_critical_modes)


@dataclass
class FlutterSettings:
    machs: list[float] = field(default_factory=lambda:[.4,.6,.8])
    density: float = .52517
    velocity_start: float = 80.
    velocity_end: float = 600.
    velocity_step: float = 20.
    mode_counts: list[int] = field(default_factory=lambda:[30,50,70])
    aero_refinement_level: int = 1
    epsilon: float = 1e-4
    verification_epsilon: float = 1e-5
    reduced_frequency_count: int = 24
    search_strategy: str = 'uniform_velocity'
    operating_dynamic_pressure_pa: float | None = None
    relative_q_bracket_tolerance: float = .005
    verify_elastic_branch: bool = False
    pressure_extension_factors: list[float] = field(default_factory=lambda:[2.,2.5])
    pressure_parameterization: str = 'fixed_density_velocity'
    sound_speed_m_s: float = 308.0655
    required_dynamic_pressure_factor: float = 1.5
    benchmark_summary: str = 'output/MA37_flutter_benchmark/diagnostics/benchmark_acceptance.csv'
    doe_machs: list[float] = field(default_factory=list)
    pk_interpolation: str = 'L'
    aero_method_by_mach: dict[str, str] = field(default_factory=dict)
    mesh_convergence_manifest: str = ''

    @classmethod
    def from_dict(cls, values):
        settings = cls(**values)
        if settings.pk_interpolation not in {'L', 'TCUB'}:
            raise ValueError('Unsupported PK interpolation method.')
        from Nastran.flutter_responses import aero_method
        for mach in settings.aero_method_by_mach:
            aero_method(settings, float(mach))
        if settings.pressure_parameterization not in {'fixed_density_velocity', 'fixed_mach_density_ratio'}:
            raise ValueError('Unsupported flutter pressure_parameterization.')
        if (not math.isfinite(settings.sound_speed_m_s) or settings.sound_speed_m_s <= 0
                or not math.isfinite(settings.required_dynamic_pressure_factor)
                or not 1 <= settings.required_dynamic_pressure_factor <= 2.5):
            raise ValueError('Invalid sound speed or required dynamic-pressure factor.')
        if any(not math.isfinite(m) or not 0 < m < 1 for m in settings.doe_machs):
            raise ValueError('DOE Mach numbers must be subsonic.')
        for name in ('density','velocity_start','velocity_end','velocity_step','epsilon','verification_epsilon'):
            value=float(getattr(settings,name))
            if not math.isfinite(value) or value<=0:
                raise ValueError(f'flutter.{name} must be finite and positive.')
            setattr(settings,name,value)
        if settings.velocity_end<=settings.velocity_start:
            raise ValueError('flutter velocity range is invalid.')
        if not settings.machs or len(set(settings.machs))!=len(settings.machs) or any(
                not math.isfinite(m) or not 0<m<1 for m in settings.machs):
            raise ValueError('Flutter Mach numbers must be unique subsonic values.')
        if not settings.mode_counts or sorted(set(settings.mode_counts))!=settings.mode_counts or any(
                int(n)!=n or n<=6 for n in settings.mode_counts):
            raise ValueError('Flutter mode_counts must increase and include six rigid modes plus elastic modes.')
        if settings.aero_refinement_level not in (0,1) or settings.reduced_frequency_count<8:
            raise ValueError('Invalid fixed aero refinement or reduced-frequency count.')
        if settings.search_strategy not in ('uniform_velocity','adaptive_dynamic_pressure'):
            raise ValueError('Unsupported flutter search_strategy.')
        if settings.operating_dynamic_pressure_pa is not None:
            q=float(settings.operating_dynamic_pressure_pa)
            if not math.isfinite(q) or q<=0:
                raise ValueError('flutter.operating_dynamic_pressure_pa must be positive.')
            settings.operating_dynamic_pressure_pa=q
        if (not math.isfinite(settings.relative_q_bracket_tolerance)
                or not 0<settings.relative_q_bracket_tolerance<.05):
            raise ValueError('flutter.relative_q_bracket_tolerance must be in (0, 0.05).')
        if (not settings.pressure_extension_factors or
                sorted(set(settings.pressure_extension_factors))!=settings.pressure_extension_factors or
                any(not math.isfinite(v) or v<=1.5 for v in settings.pressure_extension_factors)):
            raise ValueError('flutter pressure_extension_factors must increase above 1.5.')
        if settings.verify_elastic_branch and (settings.machs!=[.6] or settings.search_strategy!='adaptive_dynamic_pressure'):
            raise ValueError('Verified soft search requires Mach 0.6 and adaptive dynamic pressure.')
        return settings

    def velocities(self):
        values=np.arange(self.velocity_start,self.velocity_end+self.velocity_step/2,self.velocity_step)
        return sorted(set([float(v) for v in values if v<=self.velocity_end]+[self.velocity_end]))


def reduced_frequencies(max_frequency, chord, minimum_velocity, count=24):
    upper=max(1.,1.2*np.pi*max_frequency*chord/minimum_velocity)
    return np.geomspace(.001,upper,count).tolist()


def refine_velocity_grid(velocities, intervals):
    additions=[]
    for interval in intervals:
        lower,upper=interval['lower_velocity_m_s'],interval['upper_velocity_m_s']
        divisions=2**max(1,int(math.ceil(math.log2(max(1.,upper-lower)))))
        additions.extend(np.linspace(lower,upper,divisions+1).tolist())
    return sorted(set(velocities+additions))


def velocity_at_dynamic_pressure(q, density):
    return math.sqrt(2*q/density)


def initial_dynamic_pressure_speeds(q_operating, density):
    return [velocity_at_dynamic_pressure(q_operating*factor,density)
            for factor in (.5,1.,1.5)]


def refine_dynamic_pressure_grid(velocities, intervals, density):
    additions=[]
    for interval in intervals:
        low=.5*density*interval['lower_velocity_m_s']**2
        high=.5*density*interval['upper_velocity_m_s']**2
        additions.extend(velocity_at_dynamic_pressure(q,density)
                         for q in np.linspace(low,high,5)[1:-1])
    return sorted(set(velocities+additions))


def dynamic_pressure_bracket_width(interval, density):
    return .5*density*(interval['upper_velocity_m_s']**2-interval['lower_velocity_m_s']**2)


def next_dynamic_pressure_factor(rows, density, current_factor):
    if not any(r['status']=='NO_CROSSING_IN_RANGE' for r in summaries(rows,density)):
        return None
    return 2. if current_factor==1.5 else 2.5 if current_factor==2. else None


def write_flutter_deck(config, settings, root, machs, mode_count, velocities, frequencies, epsilon,
                       *, eigenvector_velocities=()):
    root=Path(root)
    model=new_bulk_model()
    model.add_eigrl(config.eigrl_id,nd=mode_count,norm='MASS')
    model.add_param('POST',[-1])
    model.add_param('LMODES',[mode_count])
    model.add_param('VREF',[1.])
    model.add_flfact(21001,[1.])
    selected=[-v if any(abs(v-e)<=max(.001,1e-5*v) for e in eigenvector_velocities) else v for v in velocities]
    model.add_flfact(21002,selected)
    for start in range(0,len(frequencies),8):
        model.add_mkaero1(machs,list(frequencies[start:start+8]))
    cases=['ECHO = NONE','RESVEC = NO']
    if (config.active_mass_case and config.fuselage_structure_refinement_enabled
            and config.fuselage_frame_mass_distribution=='distributed_element_nsm'):
        cases.append(f'NSM = {config.modal_nsm_set_id}')
    for index,mach in enumerate(machs,1):
        from Nastran.flutter_responses import require_aero_method
        require_aero_method(settings,mach)
        model.add_flfact(21100+index,[mach])
        card=model.add_flutter(22000+index,'PK',21001,21100+index,21002,
                               imethod=settings.pk_interpolation,nvalue=mode_count,epsilon=epsilon)
        card.imethod=settings.pk_interpolation
        cases.extend([f'SUBCASE {index}',f'  LABEL = MACH {mach:g}',
                      f'  METHOD = {config.eigrl_id}',f'  FMETHOD = {22000+index}',
                      '  DISPLACEMENT(PLOT) = ALL','  SVEC(PLOT) = ALL'])
        if eigenvector_velocities:
            cases.append('  SDISPLACEMENT(PLOT) = ALL')
    write_bulk_include(model,root/'flutter_parameters.bdf',size=16)
    return write_case_control_deck(root/'main_sol145.bdf',145,
        f'{config.resolved_case_name} fixed-grid open-loop flutter',[],cases,
        ["INCLUDE 'structure_model_modal.bdf'","INCLUDE 'surface_beam_modal_coupling.bdf'",
         "INCLUDE 'caero_flutter_model.bdf'","INCLUDE 'flutter_parameters.bdf'"])


def run_flutter_analysis(config, build_structure, *, run_requested=False):
    settings=FlutterSettings.from_dict(config.flutter)
    base=copy.deepcopy(config)
    base.analysis_solution='sol103'
    base.sol145_enabled=False
    base.sol103_enabled=True
    base.sol144_enabled=base.sol101_enabled=False
    base.sol103_num_modes=50 if config.analysis_solution in {
        'sol145_rigid_elastic_validation', 'sol145_aero_mesh_convergence'} else settings.mode_counts[0]
    sequential=config.analysis_solution=='sol103_then_sol145'
    if run_requested:
        from Nastran.runner.runner import _clear_solver_outputs
        _clear_solver_outputs(config.output_dir_path,'main_sol145',include_previous=False)
    result=build_structure(base,run_sol144=run_requested and sequential)
    return _run_flutter_model(config,result,base,settings,run_requested=run_requested,sequential=sequential)


def _run_flutter_model(config, result, base, settings, *, run_requested, sequential):
    from Nastran.caero_model import build_caero_model, write_caero_aerodynamic_model, write_caero_diagnostics
    from Nastran.caero_convergence import nested_refinement, coupling_signature
    from Nastran.analysis_sequence import SolverStages
    from Nastran.runner import run_nastran

    files=result.generated_files
    mesh=result.structural_mesh or result.prepared_mesh
    with open_result(files['modal_mass_properties_csv'], encoding='utf-8',newline='') as file:
        mass=next(row for row in csv.DictReader(file) if row['component']=='TOTAL')
    config.reference_point=tuple(float(mass[f'cg_{axis}_m']) for axis in ('x','y','z'))
    if float(mass['total_mass_kg'])<=0 or not np.isfinite(config.reference_point).all():
        raise ValueError('The structural mass report has an invalid total mass or CG.')
    if result.equivalent_beam_model is not None:
        result.equivalent_beam_model.center_of_gravity_xyz=config.reference_point
    caero=build_caero_model(mesh,config,result.equivalent_beam_model)
    if settings.aero_refinement_level:
        caero=nested_refinement(caero,config)
    files['caero_flutter_model']=write_caero_aerodynamic_model(
        caero,mesh,config,config.output_dir_path/'caero_flutter_model.bdf',dynamic_density=settings.density)
    files.update(write_caero_diagnostics(caero,config.diagnostics_dir_path))
    hashes={name:hashlib.sha256((config.output_dir_path/name).read_bytes()).hexdigest()
            for name in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf','caero_flutter_model.bdf')}
    files['flutter_model_summary_csv']=write_csv(config.diagnostics_dir_path/'flutter_model_summary.csv',
        [dict(box_count=sum(len(p.box_ids) for p in caero.patches),zone_count=len({p.component_name for p in caero.patches}),
              geometry_and_spline_sha256=coupling_signature(caero),**hashes,
              aero_mesh_convergence='NOT_EVALUATED',structural_damping=0.)])
    chord=caero.aeros_reference_values[0]
    if config.analysis_solution == 'sol145_rigid_elastic_validation':
        from Nastran.flutter_rigid_elastic import run_rigid_elastic_validation
        return run_rigid_elastic_validation(config,result,base,settings,mesh,caero,hashes,
                                            run_requested=run_requested)
    if config.analysis_solution == 'sol145_aero_mesh_convergence':
        from Nastran.flutter_mesh_convergence import run_mesh_convergence
        return run_mesh_convergence(config,result,base,settings,mesh,caero,hashes,
                                    run_requested=run_requested)
    if settings.pressure_parameterization == 'fixed_mach_density_ratio':
        from Nastran.flutter_density import run_density_analysis
        return run_density_analysis(config, result, base, settings, mesh, caero, hashes,
                                    run_requested=run_requested, sequential=sequential)
    max_frequency=200.
    if run_requested and sequential:
        with open_result(files['modal_summary_csv'], encoding='utf-8',newline='') as file:
            max_frequency=max(float(r['frequency_hz']) for r in csv.DictReader(file))
    adaptive=settings.search_strategy=='adaptive_dynamic_pressure'
    q_operating=settings.operating_dynamic_pressure_pa or float(config.q_inf)
    if adaptive and (not math.isfinite(q_operating) or q_operating<=0):
        raise ValueError('Adaptive flutter search requires a positive operating dynamic pressure.')
    velocities=(initial_dynamic_pressure_speeds(q_operating,settings.density)
                if adaptive else settings.velocities())
    k_values=reduced_frequencies(max_frequency,chord,min(velocities),settings.reduced_frequency_count)
    files['main_sol145']=write_flutter_deck(config,settings,config.output_dir_path,settings.machs,
                                             settings.mode_counts[0],velocities,k_values,settings.epsilon)
    files['flutter_parameters']=config.output_dir_path/'flutter_parameters.bdf'
    if not run_requested:
        return result

    stages=SolverStages(config,run_nastran)
    if sequential and result_exists(stages.path):
        with open_result(stages.path, encoding='utf-8',newline='') as file:
            stages.rows=list(csv.DictReader(file))
    checks_history,warning_history,verification,search_history=[],[],[],[]
    def modal_basis(count):
        from Nastran.case_control import write_main_sol103
        from Nastran.modal_diagnostics import write_modal_result_csvs
        variant=copy.deepcopy(base)
        variant.sol103_num_modes=count
        write_main_sol103(variant,files['main_sol103'],'structure_model_modal.bdf',
                          'surface_beam_modal_coupling.bdf','structure_constraints.bdf')
        run=stages.run(103,stage=f'sol103_basis_{count}')
        result.nastran_runs['sol103']=run
        summary,components=write_modal_result_csvs(run.output_files['op2'],mesh,
                                                   result.equivalent_beam_model,variant,
                                                   config.diagnostics_dir_path)
        files['modal_summary_csv']=summary
        files['modal_component_displacement_csv']=components
        with open_result(files['modal_summary_csv'], encoding='utf-8',newline='') as file:
            return max(float(r['frequency_hz']) for r in csv.DictReader(file))
    def solve(machs,count,speeds,k,epsilon,stage,eigenvectors=()):
        write_flutter_deck(config,settings,config.output_dir_path,machs,count,speeds,k,epsilon,
                           eigenvector_velocities=eigenvectors)
        print(f'SOL145 {stage}: Mach={machs}, modes={count}, speeds={len(speeds)}, k={len(k)}',flush=True)
        run=stages.run(145,stage=stage)
        rows=read_flutter_points(run.output_files['f06'],settings.density,machs,speeds)
        checks,warnings=numerical_checks(run.output_files['f06'],rows,speeds,count)
        checks_history.extend(dict(stage=stage,**r) for r in checks)
        warning_history.extend(dict(stage=stage,**r) for r in warnings)
        files['flutter_points_csv']=write_csv(config.diagnostics_dir_path/'flutter_points.csv',rows)
        files['flutter_numerical_checks_csv']=write_csv(config.diagnostics_dir_path/'flutter_numerical_checks.csv',checks_history)
        files['flutter_warning_summary_csv']=write_csv(config.diagnostics_dir_path/'flutter_warning_summary.csv',warning_history,
                                                      ['stage','header','context','classification'])
        if any(r['status']=='FAIL' for r in checks):
            raise ValueError('SOL145 has unresolved numerical warnings or missing elastic roots; inspect flutter diagnostics.')
        for name,digest in hashes.items():
            if hashlib.sha256((config.output_dir_path/name).read_bytes()).hexdigest()!=digest:
                raise ValueError('Flutter changed an accepted structural include.')
        result.nastran_run=run
        result.nastran_runs['sol145']=run
        return rows

    if settings.verify_elastic_branch:
        from Nastran.flutter_verification import verified_branch_search
        verified_branch_search(config,settings,result,mesh,solve,modal_basis,velocities,k_values,chord)
        files['analysis_pipeline_summary_csv']=stages.path
        return result

    if not adaptive:
        solve([.6] if .6 in settings.machs else settings.machs[:1],settings.mode_counts[0],
              velocities,k_values,settings.epsilon,'sol145_smoke')
    first_stage='sol145_adaptive_initial_30' if adaptive else 'sol145_sweep_30'
    rows=solve(settings.machs,settings.mode_counts[0],velocities,k_values,settings.epsilon,first_stage)
    if adaptive:
        def record_search(stage,values):
            for item in summaries(values,settings.density):
                search_history.append(dict(stage=stage,mach=item['mach'],
                    q_operating_pa=q_operating,
                    q_min_tested_pa=.5*settings.density*min(velocities)**2,
                    q_max_tested_pa=.5*settings.density*max(velocities)**2,
                    tested_pressure_ratio=.5*settings.density*max(velocities)**2/q_operating,
                    velocity_points=len(velocities),status=item['status'],
                    crossing_dynamic_pressure_pa=item['dynamic_pressure_pa']))
            files['flutter_search_history_csv']=write_csv(
                config.diagnostics_dir_path/'flutter_search_history.csv',search_history)
        record_search(first_stage,rows)
        current_factor=1.5
        while (next_factor:=next_dynamic_pressure_factor(rows,settings.density,current_factor)) is not None:
            current_factor=next_factor
            velocities.append(velocity_at_dynamic_pressure(q_operating*current_factor,settings.density))
            rows=solve(settings.machs,settings.mode_counts[0],velocities,k_values,settings.epsilon,
                       f'sol145_adaptive_expand_{current_factor:g}q')
            record_search(f'sol145_adaptive_expand_{current_factor:g}q',rows)
    previous=summaries(rows,settings.density)
    chosen_count=settings.mode_counts[0]
    for count in settings.mode_counts[1:]:
        max_frequency=modal_basis(count)
        k_values=reduced_frequencies(max_frequency,chord,min(velocities),settings.reduced_frequency_count)
        # Modal comparisons use exactly the same k table for both bases.
        previous=summaries(solve(settings.machs,chosen_count,velocities,k_values,settings.epsilon,
                                  f'sol145_basis_{chosen_count}_same_k'),settings.density)
        candidate=solve(settings.machs,count,velocities,k_values,settings.epsilon,f'sol145_sweep_{count}')
        current=summaries(candidate,settings.density)
        comparable=True
        for old,new in zip(previous,current):
            if old['velocity_m_s'] and new['velocity_m_s']:
                dv=abs(new['velocity_m_s']/old['velocity_m_s']-1)
                df=abs(new['frequency_hz']/old['frequency_hz']-1)
                status='PASS' if max(dv,df)<=.03 else 'FAIL'
            else:
                dv=df=''
                status='NOT_APPLICABLE' if old['status']==new['status']=='NO_CROSSING_IN_RANGE' else 'FAIL'
            verification.append(dict(check='modal_truncation',mach=new['mach'],mode_count=count,
                                     velocity_change_ratio=dv,frequency_change_ratio=df,status=status))
            comparable &= status in {'PASS','NOT_APPLICABLE'}
        rows,previous,chosen_count=candidate,current,count
        if comparable:
            break

    candidates=[r for r in crossing_candidates(rows) if r['kind']=='oscillatory_instability']
    for iteration in range(6):
        velocity_status={r['mach']:r['status'] for r in verification if r['check']=='velocity_refinement'}
        failed_machs={mach for mach,status in velocity_status.items() if status=='FAIL'} if iteration else set()
        intervals=[r for r in candidates if
                   ((dynamic_pressure_bracket_width(r,settings.density)>
                     settings.relative_q_bracket_tolerance*q_operating) if adaptive else
                    (r['upper_velocity_m_s']-r['lower_velocity_m_s']>1.))
                   or r['mach'] in failed_machs]
        if not intervals:
            break
        before=summaries(rows,settings.density)
        velocities=(refine_dynamic_pressure_grid(velocities,intervals,settings.density)
                    if adaptive else refine_velocity_grid(velocities,intervals))
        rows=solve(settings.machs,chosen_count,velocities,k_values,settings.epsilon,f'sol145_velocity_refinement_{iteration+1}')
        if adaptive:
            record_search(f'sol145_velocity_refinement_{iteration+1}',rows)
        candidates=[r for r in crossing_candidates(rows) if r['kind']=='oscillatory_instability']
        for old,new in zip(before,summaries(rows,settings.density)):
            if old['velocity_m_s'] and new['velocity_m_s']:
                change=abs(new['velocity_m_s']/old['velocity_m_s']-1)
                verification.append(dict(check='velocity_refinement',mach=new['mach'],mode_count=chosen_count,
                                         velocity_change_ratio=change,frequency_change_ratio='',
                                         status='PASS' if change<=.01 else 'FAIL'))

    before=summaries(rows,settings.density)
    if candidates:
        dense_k=sorted(set(k_values+[(a+b)/2 for a,b in zip(k_values,k_values[1:])]))
        for stage,k,epsilon in [('sol145_k_verification',dense_k,settings.epsilon),
                                ('sol145_tolerance_verification',dense_k,settings.verification_epsilon)]:
            rows=solve(settings.machs,chosen_count,velocities,k,epsilon,stage)
            current=summaries(rows,settings.density)
            for old,new in zip(before,current):
                change=abs(new['velocity_m_s']/old['velocity_m_s']-1) if old['velocity_m_s'] and new['velocity_m_s'] else None
                verification.append(dict(check=stage,mach=new['mach'],mode_count=chosen_count,
                                         velocity_change_ratio=change,frequency_change_ratio='',
                                         status='PASS' if change is not None and change<=.01 else
                                         ('NOT_APPLICABLE' if old['status']==new['status']=='NO_CROSSING_IN_RANGE' else 'FAIL')))
            before=current
        for iteration in range(6):
            intervals=[r for r in crossing_candidates(rows) if r['kind']=='oscillatory_instability'
                       and ((dynamic_pressure_bracket_width(r,settings.density)>
                             settings.relative_q_bracket_tolerance*q_operating) if adaptive else
                            (r['upper_velocity_m_s']-r['lower_velocity_m_s']>1.))]
            if not intervals:
                break
            velocities=(refine_dynamic_pressure_grid(velocities,intervals,settings.density)
                        if adaptive else refine_velocity_grid(velocities,intervals))
            rows=solve(settings.machs,chosen_count,velocities,dense_k,settings.verification_epsilon,
                       f'sol145_final_bracket_refinement_{iteration+1}')
            if adaptive:
                record_search(f'sol145_final_bracket_refinement_{iteration+1}',rows)
            current=summaries(rows,settings.density)
            for old,new in zip(before,current):
                if old['velocity_m_s'] and new['velocity_m_s']:
                    change=abs(new['velocity_m_s']/old['velocity_m_s']-1)
                    verification.append(dict(check='velocity_refinement',mach=new['mach'],mode_count=chosen_count,
                                             velocity_change_ratio=change,frequency_change_ratio='',
                                             status='PASS' if change<=.01 else 'FAIL'))
            before=current
        final_candidates=[r for r in crossing_candidates(rows) if r['kind']=='oscillatory_instability']
        vector_speeds=sorted({v for r in final_candidates for v in (r['lower_velocity_m_s'],r['upper_velocity_m_s'])})
        rows=solve(settings.machs,chosen_count,velocities,dense_k,settings.verification_epsilon,
                   'sol145_critical_vectors',vector_speeds)
        tracking=track_critical_modes(result.nastran_run.output_files['op2'],
                                      result.nastran_runs['sol103'].output_files['op2'],rows,settings.machs,
                                      {node.structural_nid for node in mesh.nodes})
    else:
        tracking=[dict(status='NOT_APPLICABLE',reason='No oscillatory zero crossing in the scanned range')]
        verification.extend(dict(check=check,mach=mach,mode_count=chosen_count,
                                 velocity_change_ratio='',frequency_change_ratio='',status='NOT_APPLICABLE')
                            for mach in settings.machs for check in ('velocity_refinement','k_verification','tolerance_verification'))
    files['flutter_mode_tracking_csv']=write_csv(config.diagnostics_dir_path/'flutter_mode_tracking.csv',tracking)
    verification.extend(dict(check='critical_bracket_width',mach=r['mach'],mode_count=chosen_count,
                             velocity_change_ratio='',frequency_change_ratio='',
                             bracket_width_pa=dynamic_pressure_bracket_width(r,settings.density) if adaptive else '',
                             status='PASS' if (dynamic_pressure_bracket_width(r,settings.density)<=
                                               settings.relative_q_bracket_tolerance*q_operating if adaptive else
                                               r['upper_velocity_m_s']-r['lower_velocity_m_s']<=1.) else 'FAIL')
                        for r in crossing_candidates(rows) if r['kind']=='oscillatory_instability')
    files['flutter_verification_csv']=write_csv(config.diagnostics_dir_path/'flutter_verification.csv',verification)
    final_summary=summaries(rows,settings.density,tracking)
    if adaptive:
        q_min=.5*settings.density*min(velocities)**2
        q_max=.5*settings.density*max(velocities)**2
        for item in final_summary:
            item.update(q_operating_pa=q_operating,q_min_tested_pa=q_min,q_max_tested_pa=q_max,
                        q_max_to_operating_ratio=q_max/q_operating,
                        critical_to_operating_ratio=(item['dynamic_pressure_pa']/q_operating
                                                     if item['dynamic_pressure_pa'] else ''))
            if item['status']=='NO_CROSSING_IN_RANGE' and q_max>=2.5*q_operating*(1-1e-10):
                item['status']='NO_CROSSING_UP_TO_2_5_QOP'
    files['flutter_summary_csv']=write_csv(config.diagnostics_dir_path/'flutter_summary.csv',final_summary)
    files.update(plot_flutter(rows,config.diagnostics_dir_path))
    files['analysis_pipeline_summary_csv']=stages.path
    latest={}
    for row in verification:
        latest[(row['check'],row['mach'])]=row['status']
    if any(value=='FAIL' for value in latest.values()) or any(r['status']=='FAIL' for r in tracking):
        raise ValueError('Flutter numerical verification or critical branch tracking failed; latest results retained.')
    return result
