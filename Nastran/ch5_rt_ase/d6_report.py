"""D6 evidence tables, native-versus-surrogate comparisons and publication figures."""
from collections import Counter
from pathlib import Path
import numpy as np
from . import d4_morph_doe as d4
from .d4_morph_doe import contained,read_json,write_json,locked_hardware,MACHS,mach_tag
from .modal_basis import write_csv


def _read(path,default=None):
    value=read_json(path) if Path(path).is_file() else None
    return value if value is not None else ({} if default is None else default)


def _finite(value):
    return isinstance(value,(int,float)) and np.isfinite(value)


def _number(value,default=np.nan):
    return float(value) if _finite(value) else default


def _extreme(values,which=max):
    values=[float(v) for v in (values or []) if _finite(v)]
    return which(values) if values else np.nan


def _key(row):
    return (row.get('shape_name',row.get('case_name')),float(row['mach']),row.get('controller',row.get('label')),float(row['zeta_s']))


def jsd_component(row,objective,k):
    if _finite(row.get('J_S_D_component')):return float(row['J_S_D_component'])
    maneuver=(row.get('maneuver') or {}).get('tip_rms_m');gust=row.get('gust') or {}
    moment=_extreme(gust.get('wrbm_rms_Nm'));tip=_extreme(gust.get('tip_rms_m'))
    if not all(_finite(v) for v in (maneuver,moment,tip)):return None
    return float(objective['omega_m']*maneuver/objective['w_ref_m'][k]+objective['omega_g']*(
        objective['gamma_M']*moment/objective['M_ref_Nm'][k]+objective['gamma_w']*tip/objective['w_ref_m'][k]))


def native_rows(root):
    plan=_read(root/'results_analysis/d5_backsub_plan.json')
    expected={(shape['shape_name'],float(mach),controller,zeta) for shape in plan.get('shapes') or [] for mach in shape['machs']
        for controller,zeta in [('C1',0.),('C2',0.),('C3',0.),('C4',0.),('C4',.01)]}
    official=_read(root/'results_analysis/D5_backsub_evaluation_sub7.json');rows={}
    def accept(row):
        if not isinstance(row,dict) or not _finite(row.get('mach')) or not _finite(row.get('zeta_s')):return
        if row.get('evaluation_status')!='BLOCKED_NATIVE_MODEL' and _key(row) in expected:rows[_key(row)]=row
    for row in official.get('records') or []:accept(row)
    for shape in plan.get('shapes') or []:
        for mach in shape['machs']:
            for path in sorted((root/shape['shape_name']/f'ase_sub7_Ma{mach_tag(mach)}').glob('*.json')):accept(read_json(path))
    return sorted(rows.values(),key=_key)


def model_evidence(root):
    plan=_read(root/'results_analysis/d5_backsub_plan.json');rows=[]
    for shape in (plan.get('shapes') or []):
        case=root/shape['shape_name'];modal=_read(case/'results_analysis/modal_baseline_summary.json')
        static=_read(case/'results_analysis/native_static_checks.json')
        for mach in shape['machs']:
            leaf=(f'gaf_sub7_Ma' if mach<=4 else 'piston_Ma')+mach_tag(mach);folder=case/leaf
            rfa=_read(folder/'rfa_final_validation.json');pk=_read(folder/('RFA_native_PK_validation.json' if mach<=4 else 'piston_PK_validation.json'))
            errors=rfa.get('final_blind') or {};mac=[];frequency_error=[];damping_error=[]
            for r in pk.get('rows',[]):
                for convention in ('MS-PK','MS-p'):
                    row=r.get(convention) or {}
                    if _finite(row.get('MAC')):mac.append(row['MAC'])
                    if _finite(row.get('frequency_relative_error')):frequency_error.append(row['frequency_relative_error'])
                    if _finite(row.get('damping_absolute_error')):damping_error.append(row['damping_absolute_error'])
            rows.append(dict(shape_name=shape['shape_name'],mach=mach,basis=modal.get('basis_status','NOT_RUN'),
                wrbm=(modal.get('wrbm') or {}).get('status','NOT_RUN'),static=static.get('status','NOT_RUN'),
                rfa=rfa.get('status','NOT_RUN'),pk=pk.get('status','NOT_RUN'),minimum_PK_MAC=min(mac) if mac else None,
                maximum_PK_frequency_relative_error=max(frequency_error) if frequency_error else None,
                maximum_PK_damping_absolute_error=max(damping_error) if damping_error else None,
                maximum_frequency_recovery_error=max((r.get('frequency_recovery_error',0) for r in (rfa.get('realization') or {}).values()),default=None),
                **{f'blind_{block}_RMS':(errors.get(block) or {}).get('rms_relative') for block in ('hh','hdelta','hg')},
                packet_available=(folder/'validated_hybrid_packet.mat').is_file()))
    return rows


def _native_table(rows):
    table=[]
    for r in rows:
        gust=r.get('gust') or {};discrete=r.get('discrete_gust') or {};q=r.get('flight_quality') or {}
        table.append(dict(shape_name=r['shape_name'],mach=r['mach'],controller=r.get('controller',r.get('label')),zeta_s=r['zeta_s'],
            feasible=bool(r.get('feasible')),evaluation_status=r.get('evaluation_status'),sigma_max_per_s=r.get('sigma_max'),failed_gates=';'.join(r.get('failed_gates') or []),
            K_A_mach=r.get('K_A_mach'),J_C=r.get('J_C'),J_S_D_component=r.get('J_S_D_component'),GLA_percent=r.get('GLA_percent'),
            min_GM_dB=_extreme(r.get('GM_dB'),min),min_PM_deg=_extreme(r.get('PM_deg'),min),
            max_L_peak_el_dB=_extreme([r.get('L_peak_el_dB')]+list(r.get('L_peak_el_channels_dB') or [])),
            min_qF_ratio=_extreme((r.get('pressure') or {}).get('qF_lower_ratio'),min),
            minimum_elastic_zeta=_extreme((r.get('modal_closed') or {}).get('zeta'),min),
            minimum_closed_tracking_MAC=_extreme((r.get('modal_closed') or {}).get('mac'),min),
            minimum_open_tracking_MAC=_extreme((r.get('modal_open') or {}).get('mac'),min),
            WRBM_RMS_Nm=_extreme(gust.get('wrbm_rms_Nm')),tip_RMS_m=_extreme(gust.get('tip_rms_m')),
            stress_ratio_p995=gust.get('stress_ratio_p995',gust.get('stress_ratio')),stress_ratio_max=gust.get('stress_ratio_max'),
            discrete_WRBM_peak_Nm=discrete.get('wrbm_peak_Nm'),discrete_tip_peak_m=discrete.get('tip_peak_m'),
            discrete_no_saturation=discrete.get('no_saturation'),pitch_t90_s=q.get('pitch_t90_s'),roll_t90_s=q.get('roll_t90_s'),
            pitch_hold_error_pct=q.get('pitch_hold_error_pct'),roll_hold_error_pct=q.get('roll_hold_error_pct'),
            roll_end_error_pct=q.get('roll_end_error_pct'),pitch_dr_peak_deg=q.get('pitch_dr_peak_deg'),r1_pass=q.get('r1_pass'),
            **{name:r.get(name) for name in ('margin_GM_dB','margin_PM_deg','margin_Lpk_dB','margin_qF','margin_damping',
                'margin_stress','margin_trim_de','margin_r1_quality','margin_min_p1')}))
    return table


def mode_diagnostics(rows):
    table=[]
    for r in rows:
        closed=r.get('modal_closed') or {};opened=r.get('modal_open') or {}
        for i in range(len(closed.get('zeta') or [])):
            item=dict(shape_name=r['shape_name'],mach=r['mach'],controller=r.get('controller',r.get('label')),zeta_s=r['zeta_s'],mode_index=i+1)
            ids=r.get('mode_ids') or [];item['native_mode_id']=ids[i] if i<len(ids) else None
            for label,modal in [('open',opened),('closed',closed)]:
                pole=modal.get('pole') or {}
                for field,values in [('growth_per_s',pole.get('real')),('angular_frequency_rad_s',pole.get('imag')),('zeta',modal.get('zeta')),('tracking_MAC',modal.get('mac'))]:
                    item[label+'_'+field]=values[i] if values and i<len(values) else None
            threshold=r.get('damping_threshold') or [];item['damping_threshold']=threshold[i] if i<len(threshold) else None
            table.append(item)
    return table


def _blind_summary(validation):
    from .d4_surrogate_coopt import METRICS
    rows=[]
    for key,model in (validation.get('models') or {}).items():
        predicted=np.asarray(model.get('blind_prediction',[]),float);truth=np.asarray(model.get('blind_truth',[]),float)
        if predicted.shape!=truth.shape or predicted.ndim!=2:continue
        for j,name in enumerate(METRICS):
            mask=np.isfinite(predicted[:,j]) & np.isfinite(truth[:,j])
            if mask.any():
                delta=predicted[mask,j]-truth[mask,j]
                rows.append(dict(model=key,controller=model['controller'],zeta_s=model['zeta_s'],mach=model['mach'],metric=name,
                    count=int(mask.sum()),RMS=float(np.sqrt(np.mean(delta**2))),max_absolute=float(abs(delta).max())))
    return rows


def run_report(config):
    from .d4_surrogate_coopt import flatten_evaluation,METRICS,predict_metrics,normalize,grid_points,model_key
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=d4.root_path();out=root/'results_analysis';out.mkdir(parents=True,exist_ok=True)
    doe=flatten_evaluation(_read(out/'D4_doe_evaluation_sub4.json'));native=native_rows(root)
    validation=_read(out/'D4_surrogate_validation.json');domain=_read(out/'D4_usable_domain_and_coopt.json')
    plan=_read(out/'d5_backsub_plan.json');evidence=model_evidence(root);table=_native_table(native)
    expected=sum(len(s['machs'])*5 for s in (plan.get('shapes') or []))
    model_pass=sum(all(r[k]=='PASS' for k in ('basis','wrbm','static','rfa','pk')) and r['packet_available'] for r in evidence)
    complete=bool(expected) and len(native)==expected and model_pass==len(evidence)
    status='D5_NATIVE_COMPLETE' if complete else 'D5_PARTIAL' if native else 'PRE_D5'
    summary=dict(status=status,doe_evaluation_count=len(doe),d5_evaluation_count=len(native),d5_expected_evaluation_count=expected,
        d5_model_pass_count=model_pass,d5_expected_model_count=len(evidence),d5_feasible_count=sum(bool(r.get('feasible')) for r in native),
        blind_status=validation.get('status','NOT_RUN'),strict_all5_surrogate_feasible=(domain.get('cooptimization') or {}).get('strict_all5_feasible'),
        hardware=locked_hardware(),figures=[])
    for name,rows in [('D5_native_metrics.csv',table),('D5_model_validation.csv',evidence),('D5_mode_diagnostics.csv',mode_diagnostics(native)),('D4_blind_metric_errors.csv',_blind_summary(validation))]:
        if rows:write_csv(contained(out/name),rows)
    summary['controller_counts']=[]
    for controller,zeta in [('C1',0.),('C2',0.),('C3',0.),('C4',0.),('C4',.01)]:
        group=[r for r in native if r.get('controller',r.get('label'))==controller and r['zeta_s']==zeta]
        summary['controller_counts'].append(dict(controller=controller,zeta_s=zeta,evaluated=len(group),
            feasible=sum(bool(r.get('feasible')) for r in group),stable=sum(_finite(r.get('sigma_max')) and r['sigma_max']<0 for r in group)))
    failures=Counter(g for r in native for g in (r.get('failed_gates') or []))
    summary['failed_gate_counts']=dict(failures)
    stress=[r for r in table if r['controller']=='C4' and r['zeta_s']==0]
    summary['stress_diagnostics']={name:_extreme([r.get(name) for r in stress]) for name in ('stress_ratio_p995','stress_ratio_max')}
    archive_path=out/'D4_surrogate_models.npz';predictions={}
    if native and archive_path.is_file():
        with np.load(archive_path) as archive:
            for r in native:
                key=model_key(r.get('controller',r.get('label')),r['zeta_s'],r['mach']);settings=(validation.get('models') or {}).get(key)
                if settings is not None:
                    predictions[_key(r)]=predict_metrics(archive[key+'_x'],archive[key+'_y'],settings,normalize([r['x_m']]))[0]
    residuals=[];classification=[]
    for r in native:
        predicted=predictions.get(_key(r))
        if predicted is None:continue
        margin=predicted[METRICS.index('margin_min_p1')]
        classification.append(dict(shape_name=r['shape_name'],controller=r.get('controller',r.get('label')),mach=r['mach'],zeta_s=r['zeta_s'],
            surrogate_min_margin=float(margin),surrogate_margin_feasible=bool(margin>=0),native_min_margin=r.get('margin_min_p1'),
            native_margin_feasible=bool(r.get('margin_min_p1')>=0) if _finite(r.get('margin_min_p1')) else None,
            native_full_p1_feasible=bool(r.get('feasible')),failed_gates=';'.join(r.get('failed_gates') or [])))
        for j,name in enumerate(METRICS):
            if _finite(r.get(name)) and np.isfinite(predicted[j]):
                residuals.append(dict(shape_name=r['shape_name'],controller=r.get('controller',r.get('label')),mach=r['mach'],zeta_s=r['zeta_s'],
                    metric=name,prediction=float(predicted[j]),native=float(r[name]),signed_error=float(r[name]-predicted[j]),absolute_error=float(abs(r[name]-predicted[j]))))
    if residuals:write_csv(contained(out/'D5_prediction_native_errors.csv'),residuals)
    if classification:write_csv(contained(out/'D5_feasibility_comparison.csv'),classification)
    strategy=[];weights=np.asarray(config['objective']['w_k'])
    for label in ('PF_D_star','PM_D_star'):
        for controller,zeta in [('C1',0.),('C2',0.),('C3',0.),('C4',0.),('C4',.01)]:
            selected=[]
            for mach in MACHS:
                name=label if label=='PF_D_star' else 'PM_D_star_Ma'+mach_tag(mach)
                selected += [r for r in native if _key(r)==(name,mach,controller,zeta)]
            record=dict(strategy=label,controller=controller,zeta_s=zeta,completed_machs=len(selected),
                feasible_mach_count=sum(bool(r.get('feasible')) for r in selected),strict_all5_feasible=len(selected)==5 and all(r.get('feasible') for r in selected))
            for field,target in [('K_A_mach','K_A'),('J_C','J_C'),('J_S_D_component','J_S_D')]:
                values=[r.get(field) for r in selected]
                record[target]=float(weights@np.array(values)) if len(selected)==5 and all(_finite(v) for v in values) else None
            strategy.append(record)
    summary['strategies']=strategy
    adopted={r['strategy']:r for r in strategy if r['controller']=='C4' and r['zeta_s']==0 and r['completed_machs']==5}
    comparison={}
    if len(adopted)==2:
        fixed=adopted['PF_D_star'];morph=adopted['PM_D_star']
        for name in ('K_A','J_C','J_S_D'):
            if _finite(fixed.get(name)) and _finite(morph.get(name)) and fixed[name]!=0:
                comparison[name+'_relative_change_percent']=100*(morph[name]/fixed[name]-1)
    summary['same_hardware_PM_vs_PF']=comparison
    if strategy:write_csv(contained(out/'D6_strategy_comparison.csv'),strategy)
    baselines=[]
    sroot=d4.ROOT/'output/MA37B_RT_Ch5_ASE/m2_pilot_and_inheritance/results_analysis'
    for r in _read(sroot/'D1_D2_C1_C4_evaluation_status.json',[]):
        if isinstance(r,dict) and r.get('label')=='C4' and r.get('zeta_s')==0:
            baselines.append(dict(source='M2_S_star',shape_name=r.get('case_name'),mach=r['mach'],J_C=r.get('J_C'),
                J_S_D_component=jsd_component(r,config['objective'],MACHS.index(float(r['mach']))),GLA_percent=r.get('GLA_percent'),feasible=r.get('feasible'),
                control_budget=r.get('shared_search_budget'),
                min_PM_deg=_extreme(r.get('PM_deg'),min),L_peak_el_dB=r.get('L_peak_el_dB')))
    droot=d4.ROOT/'output/MA37B_RT_Ch5_ASE/m3_hardware_screening/D3_04/results_analysis'
    d3_summary=_read(droot/'D3_candidate_sub7.json')
    for r in d3_summary.get('records',[]):
        if isinstance(r,dict) and r.get('label')=='C4' and r.get('zeta_s')==0:
            baselines.append(dict(source='M3_D3_04',shape_name='M00_ref',mach=r['mach'],J_C=r.get('J_C'),
                J_S_D_component=r.get('J_S_D_component'),GLA_percent=r.get('GLA_percent'),feasible=r.get('feasible'),
                control_budget=d3_summary.get('budget'),min_PM_deg=_extreme(r.get('PM_deg'),min),L_peak_el_dB=r.get('L_peak_el_dB')))
    for r in native:
        if r.get('controller',r.get('label'))=='C4' and r['zeta_s']==0:
            baselines.append(dict(source='D5_native',shape_name=r['shape_name'],mach=r['mach'],J_C=r.get('J_C'),control_budget=(r.get('tuning') or {}).get('budget'),
                J_S_D_component=r.get('J_S_D_component'),GLA_percent=r.get('GLA_percent'),feasible=r.get('feasible'),
                min_PM_deg=_extreme(r.get('PM_deg'),min),L_peak_el_dB=r.get('L_peak_el_dB')))
    if baselines:write_csv(contained(out/'D6_native_comparison.csv'),baselines)
    baseline_aggregate=[]
    for source in ('M2_S_star','M3_D3_04'):
        group=[r for r in baselines if r['source']==source]
        names=sorted({r['shape_name'].split('_Ma')[0] for r in group})
        for name in names:
            records=[next((r for r in group if r['shape_name'].split('_Ma')[0]==name and r['mach']==m),{}) for m in MACHS]
            item=dict(source=source,strategy=name,completed_machs=sum(bool(r) for r in records),feasible_mach_count=sum(bool(r.get('feasible')) for r in records))
            for field in ('J_C','J_S_D_component'):
                values=[r.get(field) for r in records];item[field]=float(weights@np.asarray(values)) if all(_finite(v) for v in values) else None
            baseline_aggregate.append(item)
    summary['baseline_aggregate']=baseline_aggregate

    zero_checks=[];reference_truth=_read(droot.parent/'hardware_mass_properties.json')
    for shape in plan.get('shapes') or []:
        if shape.get('x_m')!=[0.,0.,0.] or not reference_truth:continue
        truth=_read(root/shape['shape_name']/'hardware_mass_properties.json')
        if not truth:continue
        inertia=np.asarray(truth['I_total_frd_kg_m2']);reference_inertia=np.asarray(reference_truth['I_total_frd_kg_m2'])
        check=dict(shape_name=shape['shape_name'],reference='M3_D3_04',mass_difference_kg=truth['total_mass_kg']-reference_truth['total_mass_kg'],
            cg_difference_norm_m=float(np.linalg.norm(np.array(truth['cg_total_basic_m'])-reference_truth['cg_total_basic_m'])),
            inertia_Frobenius_relative_difference=float(np.linalg.norm(inertia-reference_inertia)/np.linalg.norm(reference_inertia)),
            Ixx_relative_difference=float(inertia[0,0]/reference_inertia[0,0]-1),reference_uses_nsm=reference_truth['uses_nsm'],mapped_uses_nsm=truth['uses_nsm'])
        zero_checks.append(check)
    summary['zero_morph_reference_checks']=zero_checks

    def save(fig,name):
        fig.tight_layout(pad=1.5);fig.savefig(contained(out/name),dpi=300);plt.close(fig);summary['figures'].append(name)
    colors=plt.get_cmap('tab10');mach_color={m:colors(i) for i,m in enumerate(MACHS)}
    if validation.get('models'):
        fig,axes=plt.subplots(2,2,figsize=(10,8))
        labels={'K_A_mach':r'$K_{A,k}$','J_C':r'$J_C$','J_S_D_component':r'$J_{S,k}^D$','GLA_percent':r'$\mathrm{GLA}\ [\%]$'}
        for ax,metric in zip(axes.ravel(),('K_A_mach','J_C','J_S_D_component','GLA_percent')):
            j=METRICS.index(metric);all_values=[]
            for mach in MACHS:
                m=validation['models'].get(model_key('C4',0.,mach))
                if not m:continue
                p=np.asarray(m['blind_prediction'],float)[:,j];t=np.asarray(m['blind_truth'],float)[:,j]
                mask=np.isfinite(p)&np.isfinite(t);ax.scatter(t[mask],p[mask],label=f'Ma={mach:g}',color=mach_color[mach],s=30)
                all_values.extend(t[mask]);all_values.extend(p[mask])
            if all_values:
                lo,hi=min(all_values),max(all_values);pad=max(.01,(hi-lo)*.08);ax.plot([lo-pad,hi+pad],[lo-pad,hi+pad],'k--',lw=1)
            ax.set(xlabel='Independent holdout: '+labels[metric],ylabel='Prediction: '+labels[metric]);ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=8);save(fig,'D6_01_blind_validation.png')
    if domain.get('domains'):
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for key,r in domain['domains'].items():axes[0].plot(MACHS,100*np.array(r['per_mach']),'o-',label=key)
        axes[0].set(xlabel='Mach',ylabel='Predicted volume fraction [%]',ylim=(-2,102));axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
        for controller in ('C1','C2','C3','C4'):
            values=[sum(r.get('controller')==controller and r.get('zeta_s')==0 and r.get('mach')==m and r.get('feasible',False) for r in doe) for m in MACHS]
            axes[1].plot(MACHS,values,'o-',label=controller)
        axes[1].set(xlabel='Mach',ylabel='DOE full-P1 feasible count',ylim=(-.5,24.5));axes[1].legend(fontsize=8);axes[1].grid(alpha=.2)
        save(fig,'D6_02_usable_domain.png')
    if domain.get('cooptimization') and archive_path.is_file():
        grid,_=grid_points();objectives=[]
        with np.load(archive_path) as archive:
            for mach in MACHS:
                key=model_key('C4',0.,mach);settings=validation['models'][key]
                objectives.append(predict_metrics(archive[key+'_x'],archive[key+'_y'],settings,normalize(grid))[:,[0,2,1]])
        objective=np.einsum('knj,k->nj',np.array(objectives),weights);selection=domain['cooptimization'];front=selection['fixed_pareto_indices']
        fig=plt.figure(figsize=(9,6));ax=fig.add_subplot(111,projection='3d');ax.scatter(*objective[front].T,s=13,alpha=.4,label='Fixed morph: surrogate Pareto')
        for label,marker in [('PF_D_star','o'),('PM_D_star','*')]:
            native_item=next((r for r in strategy if r['strategy']==label and r['controller']=='C4' and r['zeta_s']==0),None)
            if native_item and all(_finite(native_item.get(k)) for k in ('K_A','J_C','J_S_D')):
                ax.scatter(native_item['K_A'],native_item['J_C'],native_item['J_S_D'],s=100,marker=marker,label=label+' native')
        ax.set(xlabel=r'$K_A$',ylabel=r'$J_C$',zlabel=r'$J_S^D$');ax.legend(fontsize=8,loc='upper left');save(fig,'D6_03_objective_comparison.png')
    c4=[r for r in native if r.get('controller',r.get('label'))=='C4']
    def series(label,zeta,field,sub=None,reduce=None):
        result=[]
        for mach in MACHS:
            name=label if label=='PF_D_star' else 'PM_D_star_Ma'+mach_tag(mach)
            row=next((r for r in c4 if _key(r)==(name,mach,'C4',zeta)),{})
            value=(row.get(sub) or {}).get(field) if sub else row.get(field)
            result.append(_extreme(value,reduce) if reduce else _number(value))
        return result
    if c4:
        fig,axes=plt.subplots(2,3,figsize=(14,8))
        definitions=[('PM_deg',None,min,45,'Minimum PM [deg]'),('L_peak_el_dB',None,None,-6,r'MIMO $L_{\mathrm{peak,el}}$ [dB]'),
                     ('qF_lower_ratio','pressure',min,1.44,r'Lower bound $q_F/q_{\mathrm{nom}}$'),('stress_ratio','gust',None,1,r'Stress ratio ($p_{99.5}$)'),('mac','modal_closed',min,.8,'Minimum structural-mode MAC'),
                     ('margin_damping',None,None,0,'Damping margin')]
        for ax,(field,sub,reduce,limit,ylabel) in zip(axes.ravel(),definitions):
            for label,marker in [('PF_D_star','o'),('PM_D_star','s')]:
                for zeta,style in [(0.,'-'),(.01,'--')]:ax.plot(MACHS,series(label,zeta,field,sub,reduce),marker+style,label=rf'{label}, $\zeta_s={zeta:g}$')
            ax.axhline(limit,color='k',ls=':',lw=1);ax.set(xlabel='Mach',ylabel=ylabel);ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=7);save(fig,'D6_04_native_constraints.png')
        fig,axes=plt.subplots(2,2,figsize=(11,8))
        for label,marker in [('PF_D_star','o'),('PM_D_star','s')]:
            for zeta,style in [(0.,'-'),(.01,'--')]:
                text=rf'{label}, $\zeta_s={zeta:g}$'
                axes[0,0].plot(MACHS,series(label,zeta,'GLA_percent'),marker+style,label=text)
                axes[0,1].plot(MACHS,np.array(series(label,zeta,'wrbm_rms_Nm','gust',max))/1000,marker+style,label=text)
                axes[1,0].plot(MACHS,np.array(series(label,zeta,'tip_rms_m','gust',max))*1000,marker+style,label=text)
                axes[1,1].plot(MACHS,np.array(series(label,zeta,'wrbm_peak_Nm','discrete_gust'))/1000,marker+style,label=text)
        for ax,ylabel in zip(axes.ravel(),('GLA [%]',r'Dryden WRBM RMS [$\mathrm{kN\cdot m}$]','Dryden wingtip RMS [mm]',r'1-cosine WRBM peak [$\mathrm{kN\cdot m}$]')):
            ax.set(xlabel='Mach',ylabel=ylabel);ax.grid(alpha=.2)
        axes[0,0].legend(fontsize=7);save(fig,'D6_05_gust_response.png')
        fig,axes=plt.subplots(2,2,figsize=(11,8))
        for ax,(field,ylabel) in zip(axes.ravel(),[('pitch_t90_s',r'Pitch $t_{90}$ [s]'),('roll_t90_s',r'Roll $t_{90}$ [s]'),('roll_hold_error_pct','Roll hold error [%]'),('roll_end_error_pct','Roll end error [%]')]):
            for label,marker in [('PF_D_star','o'),('PM_D_star','s')]:
                for zeta,style in [(0.,'-'),(.01,'--')]:ax.plot(MACHS,series(label,zeta,field,'flight_quality'),marker+style,label=rf'{label}, $\zeta_s={zeta:g}$')
            ax.set(xlabel='Mach',ylabel=ylabel);ax.grid(alpha=.2)
        axes[0,0].axhline(3,color='k',ls=':',lw=1)
        axes[0,1].scatter([12],[4.5],marker='_',color='k',s=180,linewidths=2,zorder=5,label=r'$\mathrm{Ma}=12$ limit ($4.5\ \mathrm{s}$)')
        axes[0,1].annotate(r'$\mathrm{Ma}=12$ limit (4.5 s)',xy=(12,4.5),xytext=(-112,-3),textcoords='offset points',fontsize=8,arrowprops=dict(arrowstyle='->',color='k',lw=.8))
        axes[1,0].plot(MACHS,[3,3,3,3,1.5],'k:',lw=1);axes[1,1].plot(MACHS,[3,3,3,3,1.5],'k:',lw=1)
        axes[0,0].legend(fontsize=7);save(fig,'D6_06_btt_quality.png')
    lines=['# 第五章 D4–D6：锁定硬件后的可用域重构与原生回代','',
        r'锁定 D3_04 后，同硬件、同预算的定向滤波在 D4 代理上恢复了低三马赫的部分可用域，高两马赫的预测可用域仍为空。D5 原生回代进一步识别出固定策略的近重根模态身份问题，以及高马赫回差、机动品质与防饱和约束，形成从稀疏筛查到完整回代的约束分解。', '',
        r'共享硬件保持 $x_s^{D*}=[1.0543,0.5186,1.0091,1.5]$、$x_w^{D*}=8.457\ \mathrm{m}$；D4–D5 同硬件比较沿用冻结的 $J_S^D$ 归一化参考、64 候选控制预算及原有 P1 门禁。','']
    domains=domain.get('domains') or {};base=domains.get('C4_z00')
    if base:
        numbers=', '.join(f'{100*v:.2f}%' for v in base['per_mach'])
        lines += [r'三通道定向滤波在低三马赫恢复有限可用域，高马赫仍有回差、模态身份及机动品质门禁未闭合。零结构阻尼下，五工况的代理体积分数依次为 '+numbers+'。', '',
            r'五工况共同交集为空，因此固定策略采用最大可行工况数与最坏裕度邻域内的三目标膝点。该候选保持 `strict_all5_feasible = false`，逐工况策略也不把性能改善写成全包线可行。','']
    for item in strategy:
        if item['controller']=='C4' and item['zeta_s']==0 and item['completed_machs']==5:
            metrics='、'.join(f'${symbol}={item[k]:.6f}$' for k,symbol in [('K_A','K_A'),('J_C','J_C'),('J_S_D','J_S^D')] if _finite(item.get(k)))
            lines += [f'`{item["strategy"]}` 原生五工况汇总：{metrics}；严格可行工况 {item["feasible_mach_count"]}/5。','']
    if len(comparison)==3:
        lines += [f"同硬件原生五工况比较中，逐工况策略相对固定策略的 $K_A$ 变化为 ${comparison['K_A_relative_change_percent']:+.2f}\\%$，$J_S^D$ 变化为 ${comparison['J_S_D_relative_change_percent']:+.2f}\\%$，$J_C$ 变化为 ${comparison['J_C_relative_change_percent']:+.2f}\\%$。该结果体现气动效率、结构响应与机动跟踪之间的实际权衡；严格可行工况数与全五马赫加权性能分别评价。",'']
    for baseline in baseline_aggregate:
        if baseline['source']=='M3_D3_04' and all(_finite(baseline.get(k)) for k in ('J_C','J_S_D_component')):
            lines += [f"M3 的 `D3_04` 非变构原生基准为 $J_C={baseline['J_C']:.6f}$、$J_S^D={baseline['J_S_D_component']:.6f}$，严格可行工况 {baseline['feasible_mach_count']}/5；M2 三个交接策略与该基准的逐点数值保存在 `D6_native_comparison.csv`，跨阶段联合差异单独登记。",'']
    for group in summary['controller_counts']:
        if group['controller']=='C4':lines += [f"$C_4$ 结构阻尼 {100*group['zeta_s']:g}%：已评价 {group['evaluated']} 个构型—马赫组合，闭环线性稳定 {group['stable']} 个，完整 P1 通过 {group['feasible']} 个。",'']
    for check in zero_checks:
        lines += [f"零变构对照 `{check['shape_name']}` 与 M3 `D3_04` 的质量、质心差登记于 `analysis_summary.json`；惯量张量 Frobenius 相对差为 {100*check['inertia_Frobenius_relative_difference']:.4f}%，纵轴惯量相对差为 {100*check['Ixx_relative_difference']:.4f}%。M3 原始材料分布与 D5 连续映射的 NSM 分布存在差别，该对照偏差单列为回代口径差。",'']
    zero=[r for r in table if r['controller']=='C4' and r['zeta_s']==0]
    if zero:
        lines += ['零结构阻尼的原生 $C_4$ 汇总如下；GLA 相对 M2 冻结的开环 WRBM 基准计算。数值有限但门禁失败的组合仍保持不可行。','',
            r'| 算例 | $\mathrm{Ma}$ | $\min\mathrm{PM}$ / deg | $L_{\mathrm{peak,el}}$ / dB | $J_C$ | $J_{S,k}^{D}$ | GLA / % | 失败门禁 |',
            '| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |']
        for r in zero:
            values=[f"{r[k]:.4f}" if _finite(r.get(k)) else '缺测' for k in ('min_PM_deg','max_L_peak_el_dB','J_C','J_S_D_component','GLA_percent')]
            lines.append('| `'+r['shape_name']+'` | '+str(r['mach'])+' | '+' | '.join(values)+' | '+(r['failed_gates'] or '通过')+' |')
        lines.append('')
        low_mac=[r for r in zero if _finite(r['minimum_closed_tracking_MAC']) and r['minimum_closed_tracking_MAC']<.8]
        if low_mac:
            details='；'.join(rf"`{r['shape_name']}`（$\mathrm{{Ma}}={r['mach']:g}$）最小 $\mathrm{{MAC}}={r['minimum_closed_tracking_MAC']:.4f}$" for r in low_mac)
            lines += ['原生回代还揭示结构基底单模态身份门禁：'+details+'。近重根的混合会降低单基底 MAC，逐模态根、阻尼与 MAC 见 `D5_mode_diagnostics.csv`；该检查独立于 RFA 对原生 PK 的根匹配，保持原门禁判定。','']
    blind=_blind_summary(validation)
    if blind:
        lines += [r'20 个训练外形的留一校验仅用于选取代理超参数；M03、M31、M36、M60 为一次性双盲检验。D4 的训练与盲检均采用 sub4 快速线性 BTT 层级，D5 采用 sub7 完整非线性 BTT 与六梯度阵风回代。因此 D5 预测—原生差值同时包含网格和评价层级变化，独立于同层双盲误差，两者分别登记。','']
        c4_blind=[r for r in blind if r['controller']=='C4' and r['zeta_s']==0]
        facts=[]
        for name,symbol in [('K_A_mach','K_A'),('J_C','J_C'),('J_S_D_component','J_{S,k}^D')]:
            values=[r['RMS'] for r in c4_blind if r['metric']==name]
            if values:facts.append(rf'${symbol}$ 的五工况双盲 RMS 范围为 $[{min(values):.5f},\,{max(values):.5f}]$')
        if facts:lines += ['；'.join(facts)+'。边界判断仍以原生 P1 回代为准。','']
    lines += [r'跨阶段基准采用 M2 的原生归档与 M3 的 D3_04 完整回代。M2 控制预算为 48，M3/D5 为 64；跨阶段变化同时包含硬件、刚性气动参考源与控制整定规则差异，联合变化单独列示。同硬件 D3_04 与 D5 固定／逐工况策略保持统一预算。M2 的工况目标分量按冻结定义从原始响应重新计算，其五工况和等于原归档全局目标。','',
        r'机理上，前端 IMU 的弹性反馈使未滤波继承控制律及纯权重重整定出现溢出；低通与定向陷波压制窄带弹性回差，同时引入低频相位滞后。高马赫弱气动阻尼与热软化使该相位—响应速度权衡更突出，原生 BTT 的上升时间、保持与回零误差给出直接证据。','',
        r'应力门禁沿用既定 $p_{99.5}$ 口径，同时保留局部最大应力比；可用域为已声明网格和代理上的预测体积分数，$C_1$ 的刚体参考域使用非约束弹性裕度；原始完整 P1 标记可因无弹性根而保留 `modal_tracking` 失败，二者分别列示。动压列采用扫描稳定下界，取 4 表示在当前扫描范围内尚未出现临界根；原生根、谱拟合、连续阵风与非线性回代按各自门禁验收。','']
    stresses=summary['stress_diagnostics']
    if all(_finite(v) for v in stresses.values()):
        lines += [f"零阻尼 $C_4$ 的最大分位应力比为 {stresses['stress_ratio_p995']:.4f}，局部最大应力比为 {stresses['stress_ratio_max']:.4f}。既定 P1 使用前者；局部峰值另保留于原生指标表，作为后续局部连接与应力集中复核输入。",'']
    lines += [f'计算覆盖：D4 共 {len(doe)} 条评价；D5 原生模型闭合 {model_pass}/{len(evidence)} 组，门禁评价 {len(native)}/{expected} 条，其中全套门禁通过 {summary["d5_feasible_count"]} 条。模型校验与物理可行性分别登记。','']
    if not complete:lines += ['D5 尚未全部收口，当前汇总保留缺测状态；已有结果不用于推定未完成工况。','']
    captions=dict(zip(['D6_01_blind_validation.png','D6_02_usable_domain.png','D6_03_objective_comparison.png','D6_04_native_constraints.png','D6_05_gust_response.png','D6_06_btt_quality.png'],
        ['四个独立外形的双盲预测与原始评价','代理可用域与DOE完整P1计数','固定外形前沿与原生固定/逐工况目标','原生控制与模态身份约束','连续和离散阵风响应','非线性BTT机动品质']))
    lines += [f'![{captions[name]}]({name})'+chr(10) for name in summary['figures']]
    (out/'m4_d4_d6_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    previous=_read(out/'analysis_summary.json')
    for key in ('local_checks','local_preparation'):
        if key in previous:summary[key]=previous[key]
    if (out/'d5_local_checks.json').is_file():summary['local_checks']=read_json(out/'d5_local_checks.json')
    write_json(out/'analysis_summary.json',summary)
    descriptions={
        'D4_doe_evaluation_sub4.json':'DOE原始控制评价；MAT文件为同源完整结构。',
        'D4_surrogate_validation.json':'20训练/4双盲的封存误差及模型选择。',
        'D4_surrogate_models.npz':'训练点、响应及实际拟合列。',
        'D4_usable_domain_and_coopt.json':'预测可用域、固定/逐工况Pareto及膝点。',
        'd5_backsub_plan.json':'8个连续构型及15个构型—马赫组合。',
        'D5_backsub_evaluation_sub7.json':'MATLAB正式D5评价；MAT文件含同源完整结构。',
        'D5_native_metrics.csv':'原始门禁、有符号裕度、机动、阵风、动压与双应力口径。',
        'D5_model_validation.csv':'模态、WRBM、静载、RFA与PK状态及定量误差。',
        'D5_mode_diagnostics.csv':'逐模态开闭环根、阻尼、结构基底MAC和阈值。',
        'D4_blind_metric_errors.csv':'同层一次性双盲误差。',
        'D5_prediction_native_errors.csv':'D4预测与D5原生值的有符号/绝对差值。',
        'D5_feasibility_comparison.csv':'代理裕度、原生裕度与完整P1标记分别比较。',
        'D6_strategy_comparison.csv':'固定/逐工况五马赫加权目标与严格可行工况数。',
        'D6_native_comparison.csv':'M2、M3和D5原生基准比较。',
        'm4_d4_d6_report.md':'实际研究结论、定量依据和图件。',
        'analysis_summary.json':'完成数量、模型验收、物理可行性和当前自测。',
        'd5_native_model_checks.json':'十五组盲检、原生PK、双阻尼热刚度与阵风参考点独立核验。',
        'd5_local_checks.json':'本轮Python/MATLAB测试及静态检查结果。'}
    descriptions.update({name:'300-DPI学术图件。' for name in summary['figures']})
    notes=[name+'：'+text for name,text in descriptions.items() if (out/name).is_file()]
    (out/'文件说明.txt').write_text(chr(10).join(notes)+chr(10),encoding='utf-8')
    task=['采用父任务：M4 D4–D6；D5原生回代；共享D3_04。',
        '硬件：x_s=[1.0543,0.5186,1.0091,1.5]，x_w=8.457 m；sub7；28频率；Budget=64。',
        '验收：静载WRBM<5%；RFA分块RMS<=1%、逐点<=5%、回收误差<1e-6；PK沿用原门禁与MAC>=0.99。',
        '本次状态：'+status+'；报告：results_analysis/m4_d4_d6_report.md。',
        '来源M3 selected_d3_hardware.json -> 本任务共享硬件，只读；M1/M2/M3未参与新求解。',
        '来源本任务D4响应/封存代理/可用域 -> D5计划和D6比较，只读；盲检不重调。',
        '来源已准备的D5自身结构与SOL103/SOL101 -> 自身模态/应力，复用已通过原生验收。',
        '顺序：缺失GAF求解与回收 -> 自身物理投影 -> PKS/RFA闭合 -> C1–C4评价 -> D6汇总。',
        'results_analysis：正式表、JSON/MAT、六张300-DPI图、报告与汇总状态。']
    for shape in plan.get('shapes') or []:
        task.append(shape['shape_name']+'：x_m='+str(shape.get('x_m'))+'；machs='+str(shape['machs'])+'；自身原生结构/气动/PK及ase_sub7评价。')
    other=sorted(p.name for p in root.iterdir() if p.is_dir() and p.name!='results_analysis' and p.name not in {s['shape_name'] for s in plan.get('shapes') or []})
    if other:task.append('其他已有目录 '+','.join(other)+'：本次未参与新求解，保留已有DOE输入/结果供只读对照。')
    (root/'任务说明.txt').write_text(chr(10).join(task)+chr(10),encoding='utf-8')
    return summary
