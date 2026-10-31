"""Physical skin-bay selection and first-fifteen local-motion diagnostics."""

from collections import defaultdict
from collections import Counter

import numpy as np

from Nastran.beam_plate_geometry import require
from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.skin_bending_model import WINGS, skin_bays


def all_surface_bays(model, roles, layout):
    groups, metadata, unclassified = skin_bays(model,roles,layout)
    components = defaultdict(list)
    for eid, (role, owners) in roles.items():
        if role=='skin_shell' and not set(owners)&WINGS:
            require(len(owners)==1,'Ambiguous skin ownership.')
            components[owners[0]].append(eid)
    for component, ids in components.items():
        if component=='fuselage':
            cap=[eid for eid in ids if np.max(abs(np.array([model.nodes[n].xyz[0] for n in model.elements[eid].node_ids])-28.299999))<1e-5]
            groups['tail_closure']=cap
            metadata['tail_closure']=dict(component=component,surface='end_closure')
            frames=defaultdict(set)
            for eid,e in model.elements.items():
                if roles[eid][0] in ('internal_fuselage_frame','internal_fuselage_secondary_frame'):
                    frames[round(float(np.mean([model.nodes[n].xyz[0] for n in e.node_ids])),5)].update(e.node_ids)
            stations=sorted(frames)
            centers=[]
            for x in stations:
                p=np.array([model.nodes[n].xyz[1:] for n in frames[x]])
                centers.append((p.min(0)+p.max(0))/2)
            centers=np.asarray(centers)
            for eid in set(ids)-set(cap):
                c=np.mean([model.nodes[n].xyz for n in model.elements[eid].node_ids],axis=0)
                cy=np.interp(c[0],stations,centers[:,0]);cz=np.interp(c[0],stations,centers[:,1])
                angle=float(np.arctan2(c[2]-cz,c[1]-cy)%(2*np.pi))
                sector=min(int(angle/(2*np.pi)*24),23)
                bay=int(np.clip(np.searchsorted(stations,c[0],side='right')-1,0,len(stations)-2))
                key=f'fuselage:side:{bay}:{sector}'
                groups.setdefault(key,[]).append(eid)
                metadata[key]=dict(component=component,surface='side',frame_bay=bay,sector=sector,
                    x_inner_m=float(stations[bay]),x_outer_m=float(stations[bay+1]))
            continue
        nodes = {n for eid in ids for n in model.elements[eid].node_ids}
        points = np.array([model.nodes[n].xyz for n in nodes]); ribs=[]
        for eid,e in model.elements.items():
            role, owners=roles[eid]
            if 'rib_panel' not in role or component not in owners: continue
            p=np.array([model.nodes[n].xyz for n in e.node_ids])
            if np.ptp(p[:,1])<1e-5: ribs.append(round(float(p[:,1].mean()),5))
        bounds=np.array(sorted({float(points[:,1].min()),float(points[:,1].max()),*ribs}))
        # The source creates height columns in BASIC Z, including the canted
        # tails. Interpolate the skin envelope midpoint along the span.
        samples=np.unique(np.round(points[:,1],3)); middle=[]
        for y in samples:
            z=points[abs(points[:,1]-y)<.0006,2];middle.append(float((z.min()+z.max())/2))
        for eid in ids:
            p=np.array([model.nodes[n].xyz for n in model.elements[eid].node_ids]);c=p.mean(0)
            normal=np.cross(p[1]-p[0],p[2]-p[0]);normal/=np.linalg.norm(normal)
            side='edge' if abs(normal[2])<.2 else ('upper' if c[2]>np.interp(c[1],samples,middle) else 'lower')
            bay=int(np.clip(np.searchsorted(bounds,c[1],side='right')-1,0,len(bounds)-2))
            key=f'{component}:{side}:{bay}'
            groups.setdefault(key,[]).append(eid)
            metadata[key]=dict(component=component,surface=side,span_inner_m=float(bounds[bay]),span_outer_m=float(bounds[bay+1]))
    return groups,metadata,unclassified


def choose_bays(model,roles,groups,metadata,rows,energy,initial=()):
    element_region={eid:key for key,ids in groups.items() for eid in ids}
    selected={element_region[eid] for eid in initial if eid in element_region}
    evidence=[]
    for row in rows:
        if row['classification']!='ELASTIC' or row['active_grid_fraction']>=.01:continue
        owners=set(row['peak_components'])
        values={eid:value for eid,value in energy[row['mode']].items() if owners & set(roles[eid][1])}
        total=sum(values.values());by_bay=defaultdict(float)
        for eid,value in values.items():
            if eid in element_region:by_bay[element_region[eid]]+=value
        require(total>0,'Missing native local skin energy.')
        # Mixed beam/rib energy does not disqualify a highly localized skin
        # displacement peak. Selection covers 95% of its skin energy.
        if sum(by_bay.values()) < .95*total:
            evidence.append(dict(mode=row['mode'],status='UNCLASSIFIED_SKIN_ENERGY',peak=row['peak_components']));continue
        amount=0.;chosen=[]
        for key,value in sorted(by_bay.items(),key=lambda p:(-p[1],p[0])):
            selected.add(key);chosen.append(key);amount+=value
            if amount>=.95*total:break
        evidence.append(dict(mode=row['mode'],status='LOCALIZED_SKIN_MOTION',active_grid_fraction=row['active_grid_fraction'],
                             skin_energy_coverage=amount/total,regions=chosen))
    for key in sorted(selected):
        if key.startswith('fuselage:side:'):
            prefix,sector=key.rsplit(':',1);mirror=prefix+':'+str((11-int(sector))%24)
            if mirror in groups:selected.add(mirror)
        if key.startswith(('l_','r_')):
            other=('r' if key[0]=='l' else 'l')+key[1:]
            # Some left/right source meshes have different rib partitions;
            # mirror by actual span bounds rather than by arbitrary bay index.
            target=metadata[key];component=('r' if target['component'][0]=='l' else 'l')+target['component'][1:]
            matches=[k for k,v in metadata.items() if v['component']==component and v.get('surface')==target.get('surface')
                     and abs(abs(v.get('span_inner_m',0))-abs(target.get('span_inner_m',0)))<1e-4
                     and abs(abs(v.get('span_outer_m',0))-abs(target.get('span_outer_m',0)))<1e-4]
            if other in groups and target['component'] in WINGS: matches=[other]
            if not matches and target['component'] not in WINGS:
                lo,hi=sorted((abs(target.get('span_inner_m',0)),abs(target.get('span_outer_m',0))))
                matches=[k for k,v in metadata.items() if v['component']==component and v.get('surface')==target.get('surface')
                         and abs(min(abs(v.get('span_inner_m',0)),abs(v.get('span_outer_m',0)))-lo)<1e-4
                         and abs(max(abs(v.get('span_inner_m',0)),abs(v.get('span_outer_m',0)))-hi)<1e-4]
            selected.update(matches)
    result={key:sorted(groups[key]) for key in sorted(selected)}
    return result,evidence


def first_fifteen_window(rows):
    distributed=[r for r in rows if r['classification']=='ELASTIC' and r['active_grid_fraction']>=.01]
    complete=len(distributed)>=15
    upper=distributed[14]['frequency_hz'] if complete else max(r['frequency_hz'] for r in rows)
    basis='FIFTEENTH_DISTRIBUTED_CANDIDATE' if complete else 'AVAILABLE_NATIVE_WINDOW_WITH_FEWER_THAN_15_DISTRIBUTED_CANDIDATES'
    return [r for r in rows if r['frequency_hz']<=upper],upper,basis


def local_motion_review(model,roles,rows,table,groups):
    indices={int(n):i for i,(n,kind) in enumerate(table.node_gridtype)}
    result=[]
    for row in [r for r in rows if r['classification']=='ELASTIC']:
        u=np.asarray(table.data[list(map(int,table.modes)).index(row['mode']),:,:3],float)
        peak=float(np.linalg.norm(u,axis=1).max());worst=('',0.)
        for key,eids in groups.items():
            nodes=sorted({n for eid in eids for n in model.elements[eid].node_ids})
            p=np.array([model.nodes[n].xyz for n in nodes]);v=u[[indices[n] for n in nodes]]
            matrix,_=rigid_patch_matrix(p,p.mean(0));fit=matrix@np.linalg.lstsq(matrix,v.ravel(),rcond=None)[0]
            residual=float(np.linalg.norm(v-fit.reshape(-1,3),axis=1).max()/peak)
            if residual>worst[1]:worst=key,residual
        localized=row['active_grid_fraction']<.01
        result.append(dict(elastic_order=row['elastic_order'],mode=row['mode'],frequency_hz=row['frequency_hz'],
            peak_grid=row['peak_grid'],peak_components=row['peak_components'],active_grid_fraction=row['active_grid_fraction'],
            maximum_bay_residual_fraction=worst[1],worst_bay=worst[0],
            local_motion_status='LOCALIZED_REQUIRES_REVIEW' if localized else 'DISTRIBUTED_MOTION',
            first_fifteen=row['elastic_order']<=15))
    return result


def panel_bulge_review(model,rows,table,groups,selected):
    """Separate interior normal motion from a harmonic boundary extension.

    Surface Laplace stiffness retains linear displacement fields on planar
    panels. This tests a plate interior rather than an aircraft-wide peak.
    """
    indices={int(n):i for i,(n,kind) in enumerate(table.node_gridtype)};operators=[]
    for key in selected:
        eids=groups[key];nodes=sorted({n for eid in eids for n in model.elements[eid].node_ids});index={n:i for i,n in enumerate(nodes)}
        edges=Counter(tuple(sorted((a,b))) for eid in eids for a,b in
                      zip(model.elements[eid].node_ids,model.elements[eid].node_ids[1:]+model.elements[eid].node_ids[:1]))
        boundary=sorted({n for edge,count in edges.items() if count==1 for n in edge});interior=sorted(set(nodes)-set(boundary))
        require(interior and boundary,'A bulge-review panel has no interior or boundary nodes: '+key)
        stiffness=np.zeros((len(nodes),len(nodes)))
        for eid in eids:
            ids=model.elements[eid].node_ids;p=np.array([model.nodes[n].xyz for n in ids])
            normal=np.cross(p[1]-p[0],p[2]-p[0]);twice_area=np.linalg.norm(normal);normal/=twice_area
            gradient=np.array([np.cross(normal,p[2]-p[1]),np.cross(normal,p[0]-p[2]),np.cross(normal,p[1]-p[0])])/twice_area
            ix=[index[n] for n in ids];stiffness[np.ix_(ix,ix)]+=twice_area/2*(gradient@gradient.T)
        ii=[index[n] for n in interior];bb=[index[n] for n in boundary]
        extension=-np.linalg.solve(stiffness[np.ix_(ii,ii)],stiffness[np.ix_(ii,bb)])
        p=np.array([model.nodes[n].xyz for n in nodes]);_,_,vh=np.linalg.svd(p-p.mean(0),full_matrices=False)
        rigid,_=rigid_patch_matrix(p,p.mean(0));rigid=rigid.reshape(len(nodes),3,6)
        ai=rigid[ii].reshape(-1,6);ab=rigid[bb].reshape(-1,6)
        operators.append((key,[indices[n] for n in interior],[indices[n] for n in boundary],extension,vh[-1],ai,ab,np.linalg.pinv(ab)))
    result=[]
    for row in [r for r in rows if r['classification']=='ELASTIC']:
        u=np.asarray(table.data[list(map(int,table.modes)).index(row['mode']),:,:3],float);peak=np.linalg.norm(u,axis=1).max()
        for key,ii,bb,extension,normal,ai,ab,fit in operators:
            q=fit@u[bb].ravel()
            interior=u[ii]-(ai@q).reshape(-1,3);boundary=u[bb]-(ab@q).reshape(-1,3)
            ratio=float(np.max(abs((interior-extension@boundary)@normal))/peak)
            result.append(dict(elastic_order=row['elastic_order'],mode=row['mode'],region=key,
                interior_bulge_per_global_peak=ratio,first_fifteen=row['elastic_order']<=15,
                status='PASS_TASK_10_PERCENT' if ratio<=.1 else 'VISIBLE_INTERIOR_BULGE_REQUIRES_REVIEW'))
    return result
