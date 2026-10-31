"""Fixed physical skin bays and bending-only PSHELL revisions."""

import copy
import csv
from collections import defaultdict

import numpy as np

from Nastran.beam_plate_geometry import require, interpolate
from Nastran.modal_diagnostics import _modal_energy_records
from Nastran.shell_thickness_revision import same_fields
from Nastran.structure_native import _op2


WINGS = {'l_wing','r_wing','l_m_wing','r_m_wing'}
REFERENCE_MODES = (10,11,15,17,19,21,27,28)


def local_indicator(row):
    skin=sum(v['fraction'] for v in row['component_energy'] if v['role']=='skin_shell')
    return row['active_grid_fraction'] < .01 and skin >= .9


def skin_bays(model,roles,layout):
    with layout.open(encoding='utf-8-sig') as stream:records=list(csv.DictReader(stream))
    sections=defaultdict(list);ribs=set()
    for record in records:
        if not record['station_index'].strip() or record['chain'] not in ('l_wing_l_m_wing','r_wing_r_m_wing'):continue
        row=dict(record)
        for label in ('front','rear'):
            low=model.nodes[int(row[label+'_lower_grid'])].xyz
            high=model.nodes[int(row[label+'_upper_grid'])].xyz
            row[label+'_x']=float((low[0]+high[0])/2);row[label+'_z']=float((low[2]+high[2])/2)
        sections[row['chain'][0]].append(row)
    for eid,e in model.elements.items():
        if roles[eid][0]!='internal_wing_rib_panel':continue
        p=np.array([model.nodes[n].xyz for n in e.node_ids])
        require(np.ptp(p[:,1]) < 1e-5,'A wing rib is not on the source span station.')
        ribs.add(round(abs(float(p[:,1].mean())),5))
    skins=defaultdict(list)
    for eid,e in model.elements.items():
        role,owners=roles[eid]
        if role=='skin_shell' and set(owners)&WINGS:
            require(len(owners)==1 and e.type=='CTRIA3','Ambiguous original wing skin.')
            skins[owners[0]].append(eid)
    groups=defaultdict(list);metadata={};unclassified=[]
    for component,eids in skins.items():
        points=np.array([model.nodes[n].xyz for eid in eids for n in model.elements[eid].node_ids])
        lo,hi=np.abs(points[:,1]).min(),np.abs(points[:,1]).max()
        bounds=np.array(sorted({round(float(lo),5),round(float(hi),5),*(y for y in ribs if lo<y<hi)}))
        rows=sections[component[0]]
        for eid in eids:
            p=np.array([model.nodes[n].xyz for n in model.elements[eid].node_ids]);c=p.mean(0);y=abs(c[1])
            front=interpolate(rows,'front_x',y);rear=interpolate(rows,'rear_x',y)
            require(rear-front>1e-6,'Invalid source spar order.')
            zf=interpolate(rows,'front_z',y);zr=interpolate(rows,'rear_z',y)
            mid=zf+(zr-zf)*(c[0]-front)/(rear-front)
            if abs(c[2]-mid)<1e-5:
                unclassified.append(eid);continue
            side='upper' if c[2]>mid else 'lower'
            bay=int(np.clip(np.searchsorted(bounds,y,side='right')-1,0,len(bounds)-2))
            chord='fore' if c[0]<front else 'aft' if c[0]>rear else 'box'
            key=f'{component}:{side}:{bay}:{chord}'
            groups[key].append(eid)
            metadata[key]=dict(component=component,surface=side,bay=bay,chord_region=chord,
                span_inner_m=float(bounds[bay]),span_outer_m=float(bounds[bay+1]))
    return dict(groups),metadata,unclassified


def baseline_skin_energy(path,skin_ids):
    out=_op2(path,['strain_energy.*']);energy=defaultdict(dict)
    for tables in vars(out.op2_results.strain_energy).values():
        if not isinstance(tables,dict):continue
        for table in tables.values():
            for mode,eid,value in _modal_energy_records(table):
                if eid in skin_ids:energy[mode][eid]=value
    return energy


def select_regions(model,roles,rows,energy,layout):
    groups,metadata,unclassified=skin_bays(model,roles,layout)
    cap=[]
    for eid,e in model.elements.items():
        if roles[eid]!=('skin_shell',('fuselage',)):continue
        p=np.array([model.nodes[n].xyz for n in e.node_ids])
        if np.max(abs(p[:,0]-28.299999))<1e-5:cap.append(eid)
    require(len(cap)==366,'The approved 366-element tail closure was not found.')
    element_region={eid:key for key,ids in groups.items() for eid in ids}
    selected={'tail_closure'};evidence=defaultdict(set);coverage=[]
    for row in rows:
        if row['classification']!='ELASTIC' or row['active_grid_fraction']>=.01 or not set(row['peak_components'])&WINGS:continue
        if not local_indicator(row):
            coverage.append(dict(mode=row['mode'],status='UNCONFIRMED_MIXED_ENERGY',regions=[],
                reason='Native skin energy below 90%; not used to add any skin bay.'))
            continue
        mode=row['mode'];values=energy[mode]
        total=sum(v for eid,v in values.items() if set(roles[eid][1])&WINGS)
        require(total>0,'Missing native wing skin energy for a local candidate.')
        by_bay=defaultdict(float)
        for eid,value in values.items():
            if eid in element_region:by_bay[element_region[eid]]+=value
        if sum(by_bay.values())<.95*total:
            coverage.append(dict(mode=mode,status='UNCONFIRMED_SURFACE_ENERGY',regions=[],
                reason='Classifiable wing bays do not cover 95% of this candidate skin energy.'))
            continue
        accumulated=0.;chosen=[]
        for key,value in sorted(by_bay.items(),key=lambda p:(-p[1],p[0])):
            chosen.append(key);accumulated+=value;selected.add(key);evidence[key].add(mode)
            if accumulated>=.95*total:break
        coverage.append(dict(mode=mode,status='CONFIRMED',wing_skin_energy_J=total,selected_energy_fraction=accumulated/total,regions=chosen))
    # Span bounds and chord/surface labels define physical corresponding bays;
    # no source GRID is moved to force geometric symmetry.
    for key in sorted(selected-{'tail_closure'}):
        other=('r' if key[0]=='l' else 'l')+key[1:]
        require(other in groups,'Missing physical mirror bay: '+other)
        require(all(abs(metadata[key][k]-metadata[other][k])<1e-5 for k in ('span_inner_m','span_outer_m')),
                'The source left/right rib bounds do not correspond.')
        selected.add(other);evidence[other].update(evidence[key])
    groups['tail_closure']=sorted(cap);metadata['tail_closure']=dict(component='fuselage',surface='end_closure',x_m=28.299999)
    result={key:sorted(groups[key]) for key in sorted(selected)}
    require(sum(map(len,result.values()))==len({e for ids in result.values() for e in ids}),'Selected skin bays overlap.')
    parameters=[]
    for key,ids in result.items():
        pids={model.elements[e].pid for e in ids};require(len(pids)==1,'A bay has ambiguous source properties.')
        area=0.
        for eid in ids:
            p=np.array([model.nodes[n].xyz for n in model.elements[eid].node_ids])
            area+=np.linalg.norm(np.cross(p[1]-p[0],p[2]-p[0]))/2
        parameters.append(dict(region=key,source_property=next(iter(pids)),elements=len(ids),area_m2=float(area),
            source_modes=sorted(evidence[key]),element_ids=ids,**metadata[key]))
    return result,parameters,coverage,unclassified


def bending_model(before,regions,factor):
    require(factor in (10,100,2500,5000),'Only the explicit engineering-trial factors are supported.')
    model=copy.deepcopy(before);next_pid=max(model.properties)+1;parameters=[]
    for key,ids in regions.items():
        pid=before.elements[ids[0]].pid;prop=copy.deepcopy(before.properties[pid])
        require(prop.type=='PSHELL' and prop.mid2 is not None,'Bending-only treatment requires a bending shell.')
        prop.pid=next_pid;prop.twelveIt3*=factor;model.properties[next_pid]=prop
        for eid in ids:model.elements[eid].pid=next_pid
        parameters.append(dict(region=key,source_property=pid,new_property=next_pid,
            bending_factor=factor,twelveIt3=float(prop.twelveIt3),thickness_m=float(prop.t)))
        next_pid+=1
    return model,parameters


def validate_bending_only(before,after,regions,factor):
    selected={e for ids in regions.values() for e in ids};new_props=set()
    require(not any(getattr(after,name) for name in ('spcs','mpcs','loads','suport','suport1')),
            'The free-free trial acquired a load or reference constraint.')
    for name in ('nodes','materials','coords','rigid_elements','masses'):
        a,b=getattr(before,name),getattr(after,name)
        require(a.keys()==b.keys() and all(same_fields(c.raw_fields(),b[k].raw_fields()) for k,c in a.items()),
                'Protected source cards changed: '+name)
    require(before.elements.keys()==after.elements.keys(),'Material element coverage changed.')
    for eid,e in before.elements.items():
        candidate=after.elements[eid];old=e.raw_fields();new=candidate.raw_fields()
        if eid in selected:
            require(candidate.pid not in before.properties,'Shared source skin property was modified.')
            old=list(old);old[2]=candidate.pid;new_props.add(candidate.pid)
            a=list(before.properties[e.pid].raw_fields());b=after.properties[candidate.pid].raw_fields()
            a[1]=candidate.pid;a[5]*=factor
            require(same_fields(a,b),'A selected property changed more than bending ratio.')
        require(same_fields(old,new),f'Protected material element changed: {eid}.')
    require(set(after.properties)==set(before.properties)|new_props,'Unexpected additional properties.')
    require(all(same_fields(p.raw_fields(),after.properties[pid].raw_fields()) for pid,p in before.properties.items()),
            'An original property was changed.')
    return dict(status='PASS',selected_elements=len(selected),new_properties=len(new_props),
        geometry_connections_and_membrane_properties='UNCHANGED',component_motion_matrix='IDENTICAL_TO_VALIDATED_SOURCE')


def plot_regions(model,roles,regions,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    wing=[e for e,(role,c) in roles.items() if role=='skin_shell' and set(c)&WINGS]
    polygons=[np.array([model.nodes[n].xyz[:2] for n in model.elements[e].node_ids]) for e in wing]
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained',gridspec_kw={'width_ratios':[2,2,1]})
    for side,ax in zip(('upper','lower'),axes):
        ax.add_collection(PolyCollection(polygons,facecolors='#eeeeee',edgecolors='#aaaaaa',linewidths=.15))
        ids=[e for key,values in regions.items() if ':'+side+':' in key for e in values]
        faces=[np.array([model.nodes[n].xyz[:2] for n in model.elements[e].node_ids]) for e in ids]
        ax.add_collection(PolyCollection(faces,facecolors='#3a9d68',edgecolors='#216642',linewidths=.2))
        ax.set(xlim=(5,22),ylim=(-8,8),aspect='equal',xlabel='X / m',ylabel='Y / m',title=f'主翼{side}：{len(ids)}个加刚三角形')
    cap=[np.array([model.nodes[n].xyz[1:] for n in model.elements[e].node_ids]) for e in regions['tail_closure']]
    axes[2].add_collection(PolyCollection(cap,facecolors='#e6a34c',edgecolors='#8c632e',linewidths=.25))
    axes[2].autoscale();axes[2].set(aspect='equal',xlabel='Y / m',ylabel='Z / m',title='尾端封板：366个三角形')
    fig.suptitle('固定选区：两档采用相同完整板区，仅提高PSHELL弯曲刚度；原网格不变')
    fig.savefig(path,dpi=150);plt.close(fig)
