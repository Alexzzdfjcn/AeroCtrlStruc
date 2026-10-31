"""Section motion and native-energy comparisons, without modal MAC."""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.beam_plate_geometry import require
from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.skin_bending_model import REFERENCE_MODES, local_indicator


def section_groups(model,roles):
    nodes=defaultdict(set);stations=defaultdict(set)
    for eid,e in model.elements.items():
        role,owners=roles[eid]
        if role=='skin_shell':
            for comp in owners:nodes[comp].update(e.node_ids)
        if 'rib_panel' in role or role in ('internal_fuselage_frame','internal_fuselage_secondary_frame'):
            axis=0 if 'fuselage_frame' in role else 1
            p=np.array([model.nodes[n].xyz for n in e.node_ids])
            if np.ptp(p[:,axis])<1e-5:
                for comp in owners:stations[comp].add(round(float(p[:,axis].mean()),5))
    groups=[]
    for comp,ns in sorted(nodes.items()):
        ids=np.array(sorted(ns));points=np.array([model.nodes[n].xyz for n in ids]);axis=0 if comp=='fuselage' else 1
        lo,hi=points[:,axis].min(),points[:,axis].max()
        cuts=sorted(v for v in stations[comp] if lo-.15<=v<=hi+.15)
        if not cuts:cuts=np.linspace(lo,hi,5)
        for cut in cuts:
            distance=abs(points[:,axis]-cut);take=np.flatnonzero(distance<=.15)
            if len(take)<6:take=np.argsort(distance)[:min(12,len(ids))]
            chosen=points[take];origin=chosen.mean(0);design,scale=rigid_patch_matrix(chosen,origin)
            require(np.linalg.matrix_rank(design)==6,'A diagnostic section cannot resolve its rigid motions.')
            groups.append(dict(component=comp,station_m=float(cut),axis=axis,nodes=ids[take],
                origin=origin,scale=scale,operator=np.linalg.pinv(design)))
    require(all(any(g['component']==c for g in groups) for c in ('fuselage','l_wing','r_wing','l_tail','r_tail')),
            'Missing physical sections for modal comparison.')
    return groups,sorted(set().union(*nodes.values()))


def section_signatures(model,table,groups,skin_nodes):
    indices={int(n):i for i,(n,_) in enumerate(table.node_gridtype)}
    u=np.asarray(table.data[:,:,:3],dtype=float)
    xyz=np.array([model.nodes[n].xyz for n in skin_nodes]);origin=xyz.mean(0)
    design,scale=rigid_patch_matrix(xyz,origin)
    overall=(np.linalg.pinv(design)@u[:,[indices[n] for n in skin_nodes]].reshape(len(u),-1).T).T
    omega=overall[:,3:]/scale;features=[];records=[]
    for group in groups:
        ids=[indices[int(n)] for n in group['nodes']]
        motion=(group['operator']@u[:,ids].reshape(len(u),-1).T).T
        motion[:,:3]-=overall[:,:3]+np.cross(omega,group['origin']-origin)
        motion[:,3:]-=omega*group['scale']
        features.append(motion)
        for i,mode in enumerate(table.modes):
            records.append(dict(mode=int(mode),component=group['component'],station_m=group['station_m'],
                tx=float(motion[i,0]),ty=float(motion[i,1]),tz=float(motion[i,2]),
                rx=float(motion[i,3]/group['scale']),ry=float(motion[i,4]/group['scale']),rz=float(motion[i,5]/group['scale'])))
    return np.concatenate(features,axis=1),records


def compare_reference_modes(baseline,base_vectors,rows,vectors):
    refs=[next(r for r in baseline if r['mode']==m) for m in REFERENCE_MODES]
    elastic=[r for r in rows if r['classification']=='ELASTIC']
    base_index={r['mode']:i for i,r in enumerate(baseline)};index={r['mode']:i for i,r in enumerate(rows)}
    a=np.array([base_vectors[base_index[r['mode']]] for r in refs]);b=np.array([vectors[index[r['mode']]] for r in elastic])
    coefficients=(a@b.T)/np.maximum(np.sum(b*b,axis=1),1e-30)[None,:]
    error=np.linalg.norm(a[:,None,:]-coefficients[:,:,None]*b[None,:,:],axis=2)/np.maximum(np.linalg.norm(a,axis=1),1e-30)[:,None]
    def energy(row):return {(r['component'],r['role']):r['fraction'] for r in row['component_energy']}
    distance=np.zeros_like(error)
    for i,ref in enumerate(refs):
        ea=energy(ref)
        for j,new in enumerate(elastic):
            eb=energy(new);distance[i,j]=.5*sum(abs(ea.get(k,0)-eb.get(k,0)) for k in ea.keys()|eb.keys())
    # Physical section-curve residual is primary; native energy breaks ties.
    assigned=dict(zip(*linear_sum_assignment(error+1e-6*distance)))
    result=[]
    for i,ref in enumerate(refs):
        j=assigned[i];new=elastic[j];alternative=float(np.min(np.delete(error[i],j)))
        confirmed=error[i,j]<=.10 and distance[i,j]<=.20 and alternative-error[i,j]>=.05
        delta=(new['frequency_hz']/ref['frequency_hz']-1) if confirmed else None
        result.append(dict(reference_mode=ref['mode'],reference_frequency_hz=ref['frequency_hz'],candidate_mode=new['mode'],
            candidate_frequency_hz=new['frequency_hz'],section_curve_relative_residual=float(error[i,j]),
            section_scale=float(coefficients[i,j]),alternative_section_residual=alternative,
            component_energy_total_variation=float(distance[i,j]),
            identity_status='CONFIRMED' if confirmed else 'MATCH_UNCONFIRMED',frequency_change_fraction=delta,
            target_limit=.01,target_status='PASS' if confirmed and abs(delta)<=.01 else 'NOT_MET' if confirmed else 'NOT_EVALUATED'))
    return result


def band_counts(rows):
    elastic=[r for r in rows if r['classification']=='ELASTIC'];band=31.40379
    coverage=max(r['frequency_hz'] for r in elastic)>=band*(1-1e-7)
    local=[r for r in elastic if r['frequency_hz']<=band*(1+1e-7) and local_indicator(r)]
    locations=defaultdict(int)
    for row in local:
        for c in row['peak_components']:locations[c]+=1
    return dict(band_upper_hz=band,band_coverage='COMPLETE' if coverage else 'INCOMPLETE_WITHIN_50_MODES',
        local_modes_in_band=len(local),local_modes_in_all_50=sum(local_indicator(r) for r in elastic),
        local_modes_by_peak_component=dict(locations),local_mode_ids=[r['mode'] for r in local],
        indicator_definition='active_GRID_fraction_below_0.01_AND_native_skin_energy_fraction_at_least_0.90')


def plot_reference_curves(directory,base,base_vectors,groups,states,case_data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    components=[g['component'] for g in groups];labels=[]
    for comp in dict.fromkeys(components):
        ids=[i for i,c in enumerate(components) if c==comp];labels.append((np.mean(ids),comp,ids[0],ids[-1]))
    for mode in REFERENCE_MODES:
        row=next(r for r in base if r['mode']==mode);i=next(i for i,r in enumerate(base) if r['mode']==mode)
        reference=base_vectors[i].reshape(-1,6);scale=max(float(abs(reference).max()),1e-30)
        figure,axes=plt.subplots(3,2,figsize=(14,9),layout='constrained')
        for j,ax in enumerate(axes.flat):
            ax.plot(reference[:,j]/scale,label=f'基准 M{mode}',color='black',linewidth=1.2)
            for name,(rows,vectors) in case_data.items():
                match=next(r for r in states[name]['reference_comparison'] if r['reference_mode']==mode)
                k=next(k for k,r in enumerate(rows) if r['mode']==match['candidate_mode'])
                value=vectors[k].reshape(-1,6)*match['section_scale']/scale
                ax.plot(value[:,j],label=f'{name} M{match["candidate_mode"]}',linewidth=.9,
                    linestyle='--' if match['identity_status']!='CONFIRMED' else '-')
            for _,_,a,b in labels:ax.axvline(b+.5,color='#cccccc',linewidth=.5)
            ax.set_title(('Tx','Ty','Tz','R×Rx','R×Ry','R×Rz')[j]);ax.grid(alpha=.2)
            ax.set_xticks([p[0] for p in labels],[p[1] for p in labels],rotation=35,fontsize=7)
        axes.flat[0].legend(fontsize=8)
        figure.suptitle(f'基准MODE {mode}，{row["frequency_hz"]:.7g} Hz：截面运动曲线\n'
            '已扣除拟合整体刚体运动；统一尺度与符号，虚线表示身份未确认；非实际振动幅值')
        figure.savefig(directory/f'reference_mode_{mode}.png',dpi=140);plt.close(figure)
