"""Same material sections, closed-frame fixture and unit loads in both locked cases."""

import json
import numpy as np

from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.locked_morph_dual import clone_hardware, dump, read_roles
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.reference_material_mass import NSM_ID
from Nastran.structure_native import _op2
from Nastran.wingbox_root_constraints import prepare_clamp, write_structure
from Nastran.wingbox_stiffness import assembly_fixture, fit_motion, relative_motion, section_forces, table_for, write_rows
from Nastran.wingbox_stiffness_results import _sum_resultants, strain_energy, interface_freebody


def material_roles(model, pids):
    result = {}
    for eid, e in model.elements.items():
        if e.pid <= 10:
            owners = {1:'elev',2:'fuselage',3:'l_aileron',4:'l_m_wing',5:'l_tail',6:'l_wing',
                      7:'r_aileron',8:'r_m_wing',9:'r_tail',10:'r_wing'}
            result[eid] = ('skin_shell', (owners[e.pid],))
        else:
            y = np.mean([model.nodes[n].xyz[1] for n in e.node_ids])
            owner = ('l_' if y < 0 else 'r_')+('m_wing' if abs(y)>5 else 'wing')
            result[eid] = (pids[e.pid], (owner,) if e.pid in (13000009,13000010) else ('fuselage',))
    return result


def find_template(model, roles):
    template = dict(sections={})
    for side, sign, pid in [('left',-1,4),('right',1,8)]:
        skin = {n for e in model.elements.values() if e.pid == pid for n in e.node_ids}
        ytip = max(sign*model.nodes[n].xyz[1] for n in skin)
        tip = sorted(n for n in skin if abs(sign*model.nodes[n].xyz[1]-ytip)<1e-5)
        interface_y = min(sign*model.nodes[n].xyz[1] for n in skin)
        interface = sorted(n for n in skin if abs(sign*model.nodes[n].xyz[1]-interface_y)<1e-5)
        rib = {n for e in model.elements.values() if e.pid == 13000010 for n in e.node_ids
               if sign*model.nodes[n].xyz[1] > 0}
        groups = {}
        for n in rib:
            groups.setdefault(round(sign*model.nodes[n].xyz[1],4), []).append(n)
        for station, nodes in sorted(groups.items()):
            xyz = np.array([model.nodes[n].xyz for n in nodes])
            if len(nodes) >= 4 and np.ptp(xyz[:,0])>.1 and np.ptp(xyz[:,2])>.002:
                fit_motion(xyz, np.zeros_like(xyz));root = sorted(nodes);break
        else:
            raise ValueError('No complete load-bearing wing root section: '+side)
        for nodes in (tip,interface):
            xyz=np.array([model.nodes[n].xyz for n in nodes]);fit_motion(xyz,np.zeros_like(xyz))
        template['sections'][side] = dict(sign=sign,root=root,interface=interface,tip=tip)
    # Tail loads use its outermost complete material rib, avoiding a point-like geometric tip.
    for side,sign in [('left_tail',-1),('right_tail',1)]:
        groups={}
        for e in model.elements.values():
            if e.pid!=13000019:continue
            for n in e.node_ids:
                if sign*model.nodes[n].xyz[1]>0:
                    groups.setdefault(round(sign*model.nodes[n].xyz[1],4),set()).add(n)
        complete=[]
        for station,nodes in sorted(groups.items()):
            xyz=np.array([model.nodes[n].xyz for n in nodes])
            if len(nodes)>=4 and np.ptp(xyz[:,0])>.1 and np.ptp(xyz[:,2])>.002:
                fit_motion(xyz,np.zeros_like(xyz));complete.append(sorted(nodes))
        if len(complete)<3:raise ValueError('Missing complete tail material sections: '+side)
        template['sections'][side]=dict(sign=sign,root=complete[0],interface=complete[1],tip=complete[-1])
    root_center_x = np.mean([model.nodes[n].xyz[0] for key,s in template['sections'].items() if 'tail' not in key for n in s['root']])
    clamp, frame = assembly_fixture(model, roles, root_center_x)
    template.update(clamp_nodes=clamp,frame=frame)
    return template


def prepare_static(case, source, template):
    pids = read_roles(case/'results_analysis/structural_property_roles.csv')
    roles = material_roles(source,pids)
    template = find_template(source,roles) if template is None else template
    measurements = {}
    for side,s in template['sections'].items():
        stations=[]
        for name in ('root','interface','tip'):
            ids=s[name];xyz=np.array([source.nodes[n].xyz for n in ids])
            stations.append(dict(name=name,nodes=ids,xyz=xyz,center=xyz.mean(axis=0)))
        root,interface,tip=stations
        span=tip['center']-root['center'];length=np.linalg.norm(span)
        measurements[side]=dict(side=side,sign=s['sign'],root=root,tip=tip,stations=stations,
                                span_axis=span/length,length_m=length,geometric_tip_y_m=abs(tip['center'][1]))
    model=clone_hardware(source)
    model.spcs.clear();model.spcadds.clear();model.loads.clear();model.methods.clear()
    fixture=prepare_clamp(model,template['clamp_nodes'])
    model.add_param('POST',[-1]);model.add_param('GRDPNT',[0])
    directory=case/'stiffness';directory.mkdir(parents=True,exist_ok=True)
    cases=['ECHO = NONE','SPC = 1','NSM = '+str(NSM_ID),'RESVEC = NO'];loads=[]
    for side,measurement in measurements.items():
        for factor in (1.,2.):
            for kind in ('vertical','torsion'):
                sid=len(loads)+1
                force=np.array([0.,0.,1000.*factor if kind=='vertical' else 0.])
                moment=measurement['span_axis']*(1000.*factor if kind=='torsion' else 0.)
                forces=section_forces(measurement['tip']['xyz'],force,moment)
                for nid,value in zip(measurement['tip']['nodes'],forces):
                    norm=float(np.linalg.norm(value))
                    if norm>0:model.add_force(sid,nid,norm,value/norm)
                loads.append(dict(subcase=sid,side=side,kind=kind,factor=factor,nodes=measurement['tip']['nodes'],
                                  forces=forces,force=force,moment=moment))
                cases += [f'SUBCASE {sid}',f'  LABEL = {side}_{kind}_{factor:g}',f'  LOAD = {sid}',
                          '  DISPLACEMENT(PLOT) = ALL','  SPCFORCES(PLOT,PRINT) = ALL',
                          '  MPCFORCES(PLOT) = ALL','  GPFORCE(PLOT) = ALL','  FORCE(PLOT) = ALL',
                          '  ESE(PLOT,THRESH=0.) = ALL']
    paths=[directory/'main_sol101.bdf',directory/'structure.bdf']
    with preserve_identical_inputs(paths):
        write_structure(model,directory/'structure.bdf')
        write_case_control_deck(directory/'main_sol101.bdf',101,'Locked configuration stiffness: '+case.name,
                                [],cases,["INCLUDE 'structure.bdf'"])
    dump(case/'results_analysis/stiffness_definition.json',dict(reference_material_nodes=template,
        loaded_sections={side:{key:(value.tolist() if isinstance(value,np.ndarray) else value)
                         for key,value in m.items() if key not in ('root','tip','stations')} for side,m in measurements.items()},
        fixture=fixture,load_definitions='1000 N BASIC +Z; 1000 N m about actual root-to-tip span; repeat at twice the load'))
    return dict(model=model,roles=roles,loads=loads,measurements=measurements,fixture=fixture),template



def tail_interface_freebody(output,sid,model,measurement,load,variant):
    station=next(s for s in measurement['stations'] if s['name']=='interface');cut=abs(station['center'][1]);sign=measurement['sign']
    skin_pid=5 if sign<0 else 9
    tail_pids={13000018,13000019,13000022,13000028,13000029,13000030}
    material={eid for eid,e in model.elements.items() if e.pid==skin_pid or
              (e.pid in tail_pids and sign*np.mean([model.nodes[n].xyz[1] for n in e.node_ids])>0)}
    outside={eid for eid in material if np.mean([abs(model.nodes[n].xyz[1]) for n in model.elements[eid].node_ids])>cut}
    outnodes={n for eid in outside for n in model.elements[eid].node_ids}
    inside={n for eid in material-outside for n in model.elements[eid].node_ids};boundary=outnodes&inside
    gpf=table_for(output.grid_point_forces,sid);pairs=gpf.node_element[0] if gpf.node_element.ndim==3 else gpf.node_element
    force=np.zeros(3);moment=np.zeros(3);origin=station['center']
    for (nid,eid),values in zip(pairs,gpf.data[0]):
        nid,eid=int(nid),int(eid)
        if nid in boundary and eid in outside:
            force-=values[:3];moment-=values[3:]+np.cross(model.nodes[nid].xyz-origin,values[:3])
    mf,mm=_sum_resultants(model,table_for(output.mpc_forces,sid),outnodes-boundary,origin);force+=mf;moment+=mm
    expected_f=load['force'];expected_m=load['moment']+np.cross(measurement['tip']['center']-origin,expected_f)
    error=max(np.linalg.norm(force+expected_f)/max(np.linalg.norm(expected_f),1000/measurement['length_m']),
              np.linalg.norm(moment+expected_m)/max(np.linalg.norm(expected_m),1000))
    return dict(variant=variant,subcase=sid,side=load['side'],load_type=load['kind'],cut_y_m=station['center'][1],
        material_boundary_nodes=len(boundary),balance_relative=float(error),
        cut_force_N=force.tolist(),cut_moment_Nm=moment.tolist(),status='BALANCED' if error<1e-3 else 'CUT_REQUIRES_REVIEW')


def static_review(case,definition):
    directory=case/'stiffness';model=definition['model'];roles=definition['roles']
    output=_op2(directory/'main_sol101.op2',['displacements','spc_forces','mpc_forces','grid_point_forces','strain_energy.*'])
    rows,energy_rows,cuts,fields=[],[],[],{}
    for load in definition['loads']:
        sid=load['subcase'];measurement=definition['measurements'][load['side']]
        table=table_for(output.displacements,sid)
        index={int(n):i for i,(n,k) in enumerate(table.node_gridtype)}
        if not np.isfinite(table.data).all():raise ValueError('Nonfinite static displacement.')
        motion={}
        for station in measurement['stations']:
            u=np.array([table.data[0,index[n],:3] for n in station['nodes']])
            motion[station['name']]=fit_motion(station['xyz'],u)
        root,tip=measurement['root'],measurement['tip']
        rq,tq=motion['root'][0],motion['tip'][0]
        relative=relative_motion(root['center'],rq,tip['center'],tq)
        work=.5*sum(np.dot(f,table.data[0,index[n],:3]) for n,f in zip(load['nodes'],load['forces']))
        total,grouped,captured=strain_energy(output,sid,model,roles,case.name);energy_rows.extend(grouped)
        spc=table_for(output.spc_forces,sid)
        rf,rm=_sum_resultants(model,spc,origin=root['center'])
        af=load['force'];am=load['moment']+np.cross(tip['center']-root['center'],af)
        fscale=max(np.linalg.norm(af),1000.*load['factor']/measurement['length_m'])
        mscale=max(np.linalg.norm(am),1000.*load['factor'])
        force_error=np.linalg.norm(rf+af)/fscale;moment_error=np.linalg.norm(rm+am)/mscale
        energy_error=abs(total-work)/max(abs(work),1e-30)
        row=dict(case=case.name,subcase=sid,side=load['side'],kind=load['kind'],factor=load['factor'],
            tip_displacement_z_m=tq[2],tip_span_rotation_rad=float(tq[3:]@measurement['span_axis']),
            root_relative_tip_z_m=relative[2],root_relative_span_rotation_rad=float(relative[3:]@measurement['span_axis']),
            section_fit_residual_m=motion['tip'][1],half_external_work_J=work,strain_energy_J=total,
            force_balance_relative=float(force_error),moment_balance_relative=float(moment_error),
            work_energy_relative=float(energy_error),grouped_energy_fraction=captured,
            status='PASS' if work>0 and max(force_error,moment_error,energy_error,abs(captured-1))<1e-4 else 'FAIL')
        rows.append(row);fields[(load['side'],load['kind'],load['factor'])]=table.data[0].astype(float)
        if load['factor']==1:
            cuts.append(tail_interface_freebody(output,sid,model,measurement,load,case.name) if 'tail' in load['side']
                        else interface_freebody(output,sid,model,roles,measurement,load,case.name))
    for side in definition['measurements']:
        bending=next(r for r in rows if r['side']==side and r['kind']=='vertical' and r['factor']==1)
        torsion=next(r for r in rows if r['side']==side and r['kind']=='torsion' and r['factor']==1)
        cff=bending['tip_displacement_z_m']/1000;ctt=torsion['tip_span_rotation_rad']/1000
        cft=torsion['tip_displacement_z_m']/1000;ctf=bending['tip_span_rotation_rad']/1000
        reciprocal=abs(cft-ctf)/max(np.sqrt(abs(cff*ctt)),1e-30)
        for row in rows:
            if row['side']!=side:continue
            row.update(C_FF_m_per_N=cff,C_FT_per_N=cft,C_TF_per_N=ctf,C_TT_rad_per_Nm=ctt,
                       reciprocity_relative=reciprocal)
            small=fields[(side,row['kind'],1.)];large=fields[(side,row['kind'],2.)]
            linearity=np.linalg.norm(large-2*small)/max(np.linalg.norm(large),1e-30)
            row['linearity_relative']=float(linearity)
            if reciprocal>=1e-4 or cff<=0 or ctt<=0 or linearity>=1e-5:row['status']='FAIL'
    write_rows(case/'results_analysis/stiffness_summary.csv',rows)
    write_rows(case/'results_analysis/static_strain_energy_groups.csv',energy_rows)
    write_rows(case/'results_analysis/interface_load_balance.csv',cuts)
    summary=dict(status='PASS' if all(r['status']=='PASS' for r in rows) and all(r['status']=='BALANCED' for r in cuts) else 'FAIL',
        subcases=len(rows),fixture=definition['fixture'],maximum_force_balance_relative=max(r['force_balance_relative'] for r in rows),
        maximum_moment_balance_relative=max(r['moment_balance_relative'] for r in rows),
        maximum_work_energy_relative=max(r['work_energy_relative'] for r in rows),
        maximum_reciprocity_relative=max(r['reciprocity_relative'] for r in rows),
        maximum_linearity_relative=max(r['linearity_relative'] for r in rows),
        maximum_interface_balance_relative=max(r['balance_relative'] for r in cuts))
    dump(case/'results_analysis/stiffness_summary.json',summary)
    print('LOCKED_STATIC_REVIEW '+case.name+' '+json.dumps(summary),flush=True)
    return summary
