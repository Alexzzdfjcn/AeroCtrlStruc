"""Training-only RBF selection, sealed shape holdout and D4--D6 morphing co-optimization."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

from .config import CONFIG,load_config,require
from .pilot_runner import configure_scratch
from .d4_morph_doe import (TRAIN,HOLDOUT,MACHS,ROOT,root_path,contained,read_json,write_json,plan,locked_hardware)

METRICS=('K_A_mach','J_S_D_component','J_C','GLA_percent','margin_GM_dB','margin_PM_deg',
         'margin_Lpk_dB','margin_qF','margin_damping','margin_stress','margin_trim_de','margin_r1_quality','margin_min_p1')
HYPERS=(('thin_plate_spline',1,0.),('thin_plate_spline',1,1e-6),('thin_plate_spline',1,.001),
        ('cubic',1,0.),('cubic',1,1e-6),('linear',0,0.),('linear',0,.001))


def normalize(x):
    return (np.asarray(x,dtype=float)-[0,0,1250])/[40,15,1250]


def model_key(controller,zeta,mach):
    return f'{controller}_z{int(round(zeta*100)):02d}_Ma{str(float(mach)).replace(".","p")}'


def select_rbf(x,y):
    """This function accepts only training arrays; no blind observations are reachable."""
    x=np.asarray(x);y=np.asarray(y);scale=np.maximum(np.std(y,axis=0),1e-9)
    scores=[]
    for kernel,degree,smoothing in HYPERS:
        residual=[]
        for i in range(len(x)):
            mask=np.arange(len(x))!=i
            try:prediction=RBFInterpolator(x[mask],y[mask],kernel=kernel,degree=degree,smoothing=smoothing)(x[i:i+1])[0]
            except np.linalg.LinAlgError:prediction=np.full(y.shape[1],np.inf)
            residual.append((prediction-y[i])/scale)
        scores.append(float(np.sqrt(np.mean(np.square(residual)))))
    at=int(np.argmin(scores));require(np.isfinite(scores[at]),'All training-only LOOCV candidates failed.')
    kernel,degree,smoothing=HYPERS[at]
    return dict(kernel=kernel,degree=degree,smoothing=smoothing,loocv_normalized_RMS=scores[at],loocv_scores=scores)


def interpolator(x,y,settings):
    return RBFInterpolator(x,y,kernel=settings['kernel'],degree=settings['degree'],smoothing=settings['smoothing'])


def predict_metrics(x,y,settings,points):
    columns=[METRICS.index(name) for name in settings.get('fitted_metrics',METRICS)]
    prediction=np.full((len(points),len(METRICS)),np.nan)
    prediction[:,columns]=interpolator(x,y[:,columns],settings)(points)
    return prediction


def flatten_evaluation(data):
    rows=data.get('records') or []
    if isinstance(rows,dict):rows=[rows]
    return [r for r in rows if isinstance(r,dict)]


def fit_surrogate(config):
    out=root_path()/'results_analysis';source=out/'D4_doe_evaluation_sub4.json'
    rows=flatten_evaluation(read_json(source));shapes={r['shape_name']:r for r in plan(config)}
    model_file=out/'D4_surrogate_models.npz';validation=out/'D4_surrogate_validation.json'
    previous=read_json(validation) if validation.is_file() else {}
    if validation.is_file() and read_json(validation).get('final_blind_evaluations')==1:
        require(model_file.is_file(),'Sealed validation has no model archive.')
        frozen=read_json(validation);saved=np.load(model_file)
        for key,settings in frozen['models'].items():
            subset={r['shape_name']:r for r in rows if (r['controller'],float(r['zeta_s']),float(r['mach']))==
                (settings['controller'],settings['zeta_s'],settings['mach'])}
            selected=[s for s in shapes.values() if s['morph_id'] in TRAIN]
            current=np.array([[subset.get(s['shape_name'],{}).get(m,np.nan) for m in METRICS] for s in selected],float)
            require(np.array_equal(current,saved[key+'_training_y'] if key+'_training_y' in saved else saved[key+'_y'],equal_nan=True),'Training data changed after sealed blind evaluation; preserve the accepted model and resolve the source explicitly.')
        return frozen
    groups=sorted({(r['controller'],float(r['zeta_s']),float(r['mach'])) for r in rows})
    archive={};models={};blocked=[]
    for controller,zeta,mach in groups:
        subset=[r for r in rows if (r['controller'],float(r['zeta_s']),float(r['mach']))==(controller,zeta,mach)]
        keyed={r['shape_name']:r for r in subset}
        require(len(keyed)==len(subset),'Repeated shape/controller/Mach evaluation.')
        train=[r for r in shapes.values() if r['morph_id'] in TRAIN]
        blind=[r for r in shapes.values() if r['morph_id'] in HOLDOUT]
        def values(selected):
            return np.array([[keyed.get(s['shape_name'],{}).get(m) if keyed.get(s['shape_name'],{}).get(m) is not None else np.nan for m in METRICS] for s in selected],float)
        yt=values(train)
        key=model_key(controller,zeta,mach)
        columns=np.flatnonzero(np.isfinite(yt).all(axis=0))
        required=METRICS if controller=='C4' else ('K_A_mach','margin_trim_de','margin_min_p1')
        if not all(METRICS.index(name) in columns for name in required):
            blocked.append(dict(key=key,reason='INCOMPLETE_REQUIRED_TRAINING_METRICS'));continue
        fitted=[METRICS[j] for j in columns]
        training=yt.copy();yt[:,[j for j in range(len(METRICS)) if j not in columns]]=np.nan
        xt=normalize([s['x_m'] for s in train])
        old=previous.get('models',{}).get(key)
        if old:
            with np.load(model_file) as saved:require(np.array_equal(saved[key+'_training_y'] if key+'_training_y' in saved else saved[key+'_y'],training,equal_nan=True),'Training data changed after selection.')
            require(old.get('fitted_metrics',list(METRICS))==fitted,'Fitted metric set changed after selection.')
            settings={name:old[name] for name in ('kernel','degree','smoothing','loocv_normalized_RMS','loocv_scores')}
            if old['blind_complete']:
                models[key]=old;archive[key+'_x']=xt;archive[key+'_y']=yt;archive[key+'_training_y']=training;continue
        else:settings=select_rbf(xt,yt[:,columns])
        settings['fitted_metrics']=fitted
        # Read the four blind responses only after hyperparameters are fixed.
        xb=normalize([s['x_m'] for s in blind]);yb=values(blind)
        complete_blind=bool(np.isfinite(yb[:,columns]).all())
        prediction=predict_metrics(xt,yt,settings,xb) if complete_blind else np.full_like(yb,np.nan)
        valid=np.isfinite(yb)&np.isfinite(prediction);error=np.where(valid,prediction-yb,np.nan)
        metrics={}
        for j,name in enumerate(METRICS):
            mask=valid[:,j]
            metrics[name]=dict(evaluated_count=int(mask.sum()),RMS=float(np.sqrt(np.mean(error[mask,j]**2))) if mask.any() else None,
                max_absolute=float(np.max(abs(error[mask,j]))) if mask.any() else None)
        models[key]=dict(**settings,controller=controller,zeta_s=zeta,mach=mach,blind_metrics=metrics,
            blind_prediction=prediction,blind_truth=yb,blind_complete=complete_blind)
        archive[key+'_x']=xt;archive[key+'_y']=yt;archive[key+'_training_y']=training
    require(bool(models),'No complete 20-shape training model; native DOE evaluation is required.')
    np.savez_compressed(contained(model_file),**archive)
    complete=all(m['blind_complete'] for m in models.values()) and not blocked
    result=dict(status='BLIND_EVALUATED' if complete else 'TRAINING_SELECTED_PENDING_BLIND',
        training_morph_ids=TRAIN,blind_morph_ids=HOLDOUT,final_blind_evaluations=int(complete),selection='20-shape LOOCV only',
        metrics=METRICS,models=models,blocked_models=blocked,source=str(source),native_validation_status='D5_REQUIRED')
    write_json(validation,result);return result


def grid_points(n=41):
    require(n>=2,'Grid must have at least two nodes per axis.')
    axes=[np.linspace(lo,hi,n) for lo,hi in ((-40,40),(-15,15),(0,2500))]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1).reshape(-1,3)
    w=np.ones(n);w[[0,-1]]=.5
    weights=np.einsum('i,j,k->ijk',w,w,w).ravel()/(n-1)**3
    return grid,weights


def usable_domains(predictions,weights):
    result={}
    for controller,zeta in sorted({(v['controller'],v['zeta_s']) for v in predictions.values()}):
        keys=[model_key(controller,zeta,m) for m in MACHS]
        if not all(k in predictions for k in keys):continue
        mask=np.column_stack([predictions[k]['values'][:,METRICS.index('margin_min_p1')]>=0 for k in keys])
        fractions=weights@mask
        result[f'{controller}_z{int(zeta*100):02d}']=dict(per_mach=fractions,common=float(weights@np.all(mask,axis=1)),
            per_mach_grid_counts=mask.sum(axis=0),common_grid_count=int(np.all(mask,axis=1).sum()))
    for name,row in result.items():
        rigid=result.get('C1_z00')
        if rigid:row['contraction_vs_rigid']=np.asarray(rigid['per_mach'])-row['per_mach']
        base=result.get(name.replace('C4','C3'))
        if name.startswith('C4') and base:row['recovery_C3_to_C4']=row['per_mach']-np.asarray(base['per_mach'])
    return result


def pareto_indices(objectives):
    """Exact three-objective minimization by sorted sweep and prefix-min tree."""
    a=np.asarray(objectives);valid=np.flatnonzero(np.isfinite(a).all(axis=1))
    if not len(valid):return valid
    order=valid[np.lexsort((valid,a[valid,2],a[valid,1],a[valid,0]))]
    _,ranks=np.unique(a[:,1],return_inverse=True);tree=np.full(int(ranks.max())+2,np.inf);keep=[]
    for i in order:
        rank=int(ranks[i])+1;at=rank;best=np.inf
        while at>0:best=min(best,tree[at]);at-=at & -at
        if best<=a[i,2]:continue
        keep.append(i);at=rank
        while at<len(tree):tree[at]=min(tree[at],a[i,2]);at+=at & -at
    return np.array(keep,int)


def knee(objectives):
    obj=np.asarray(objectives);lo=obj.min(axis=0);width=np.maximum(np.ptp(obj,axis=0),1e-12)
    return int(np.argmin(np.sum(((obj-lo)/width)**2,axis=1)))


def additive_knee(obj,fronts,weights):
    """Exact five-way additive knee by 2+3 nearest-sum search, without Cartesian fronts."""
    ideal=sum(weights[k]*obj[fronts[k],k].min(axis=0) for k in range(5))
    upper=sum(weights[k]*obj[fronts[k],k].max(axis=0) for k in range(5))
    width=np.maximum(upper-ideal,1e-12)
    terms=[weights[k]*(obj[fronts[k],k]-obj[fronts[k],k].min(axis=0))/width for k in range(5)]
    order=sorted(range(5),key=lambda k:len(fronts[k]));a,b=order[:2];rest=order[2:]
    pair=(terms[a][:,None,:]+terms[b][None,:,:]).reshape(-1,3)
    tree=cKDTree(pair);target=np.zeros(3)
    dimensions=tuple(len(fronts[k]) for k in rest);total=int(np.prod(dimensions));best=np.inf;chosen=None
    for start in range(0,total,20000):
        indices=np.array(np.unravel_index(np.arange(start,min(total,start+20000)),dimensions)).T
        partial=sum(terms[k][indices[:,j]] for j,k in enumerate(rest))
        distance,nearest=tree.query(target-partial,k=1)
        at=int(np.argmin(distance))
        if distance[at]<best:
            best=float(distance[at]);chosen=np.zeros(5,int)
            ia,ib=np.unravel_index(int(nearest[at]),(len(fronts[a]),len(fronts[b])))
            chosen[a]=fronts[a][ia];chosen[b]=fronts[b][ib]
            for j,k in enumerate(rest):chosen[k]=fronts[k][indices[at,j]]
    aggregate=sum(weights[k]*obj[chosen[k],k] for k in range(5))
    return chosen,dict(objectives=aggregate,normalized_utopia_distance=best,ideal=ideal,upper_box=upper,
        exact=True,pair_count=len(pair),triple_count=total,method='Exact 2+3 nearest additive sum; aggregate objective-box normalization')


def optimize(grid,predictions,weights_mach):
    values=np.stack([predictions[model_key('C4',0.,m)]['values'] for m in MACHS],axis=1)
    obj=values[:,:,[0,2,1]].copy();obj[:,:,0]*=-1
    margins=values[:,:,METRICS.index('margin_min_p1')];valid=np.isfinite(obj).all(axis=(1,2)) & np.isfinite(margins).all(axis=1)
    require(valid.any(),'No finite five-Mach C4 prediction.')
    count=(margins>=0).sum(axis=1);strict=valid & (count==5)
    pool=np.flatnonzero(strict if strict.any() else valid & (count==count[valid].max()))
    if not strict.any():
        worst=np.min(margins[pool],axis=1);pool=pool[worst>=worst.max()-.10]
    aggregate=np.einsum('nkj,k->nj',obj,weights_mach)
    pf=pool[pareto_indices(aggregate[pool])];fixed=int(pf[knee(aggregate[pf])])
    fronts=[];per_strict=[]
    for k in range(5):
        allowed=valid & (margins[:,k]>=0);per_strict.append(bool(allowed.any()))
        candidates=np.flatnonzero(allowed if allowed.any() else valid & (margins[:,k]==margins[valid,k].max()))
        fronts.append(candidates[pareto_indices(obj[candidates,k])])
    pm,additive=additive_knee(obj,fronts,weights_mach)
    def entry(name,index,machs):
        return dict(shape_name=name,x_m=grid[index].tolist(),machs=list(machs),split='d5',surrogate_only=True)
    shapes=[entry('PF_D_star',fixed,MACHS)]+[entry('PM_D_star_Ma'+str(m).replace('.','p'),int(i),[m]) for m,i in zip(MACHS,pm)]
    boundary=[]
    for number,columns in ((1,[0,1,2]),(2,[3,4])):
        score=np.min(margins[:,columns],axis=1);index=int(np.flatnonzero(valid)[np.argmin(abs(score[valid]))])
        shapes.append(entry(f'BND_{number:02d}',index,[MACHS[k] for k in columns]));boundary.append(index)
    return dict(strict_all5_feasible=bool(strict.any()),fixed_feasible_mach_count=int(count[fixed]),
        fixed_worst_margin=float(margins[fixed].min()),PF_D_star=shapes[0],PM_D_star=shapes[1:6],
        per_mach_strict_feasible=per_strict,fixed_pareto_indices=pf,per_mach_pareto_indices=fronts,
        additive_knee=additive,additive_knee_grid_indices=pm,shapes=shapes,boundary_grid_indices=boundary)


def coopt(config):
    out=root_path()/'results_analysis';validation=read_json(out/'D4_surrogate_validation.json')
    require(validation.get('status')=='BLIND_EVALUATED','Four-shape blind evaluation must be complete before co-optimization.')
    data=np.load(out/'D4_surrogate_models.npz');grid,weights=grid_points();predictions={}
    for key,settings in validation['models'].items():
        predictions[key]=dict(controller=settings['controller'],zeta_s=settings['zeta_s'],mach=settings['mach'],
            values=predict_metrics(data[key+'_x'],data[key+'_y'],settings,normalize(grid)))
    require(all(model_key('C4',0.,m) in predictions for m in MACHS),'Five C4 zero-damping surrogate models required.')
    domains=usable_domains(predictions,weights);selection=optimize(grid,predictions,np.asarray(config['objective']['w_k']))
    result=dict(status='SURROGATE_CANDIDATES_PENDING_D5',grid_shape=[41,41,41],grid_count=len(grid),
        volume_rule='Tensor trapezoidal nodal quadrature on full rectangular morph box; exact weighted mask sums',
        domains=domains,cooptimization=selection,blind_status=validation['status'],hardware=locked_hardware())
    write_json(out/'D4_usable_domain_and_coopt.json',result)
    write_json(out/'d5_backsub_plan.json',dict(hardware_candidate='D3_04',strict_all5_feasible=selection['strict_all5_feasible'],shapes=selection['shapes']))
    return result


def report(config):
    from .d6_report import run_report
    return run_report(config)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--stage',required=True,choices=['fit-surrogate','coopt','report'])
    args=parser.parse_args(argv);config=load_config(args.config);configure_scratch(config);locked_hardware()
    result={'fit-surrogate':fit_surrogate,'coopt':coopt,'report':report}[args.stage](config)
    print(result['status']);return 0


if __name__=='__main__':raise SystemExit(main())
