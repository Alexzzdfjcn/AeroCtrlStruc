"""Area-weighted body reference; four MPCs remove reference motions only."""

import numpy as np
from scipy.linalg import qr

from Nastran.beam_shell_connections import rigid_patch_matrix


def dependent_dofs(model):
    result=set()
    for element in model.rigid_elements.values():
        if element.type=='RBE3':
            pairs=zip(element.Gmi,element.Cmi) if element.Gmi else [(element.refgrid,element.refc)]
        elif element.type=='RBE2':
            pairs=[(n,element.cm) for n in element.Gmi]
        else:
            raise ValueError('Unsupported rigid element in trim reference: '+element.type)
        for nid,components in pairs:
            result.update((int(nid),int(c)) for c in str(components))
    for cards in model.mpcs.values():
        result.update((int(card.nodes[0]),int(card.components[0])) for card in cards)
    for cards in model.spcs.values():
        for card in cards:
            pairs=zip(card.nodes,card.components) if card.type=='SPC' else [(n,card.components) for n in card.nodes]
            for nid,components in pairs:
                result.update((int(nid),int(c)) for c in str(components))
    return result


def area_reference(model,cg,*,skin_pid=2):
    weights={}
    for element in model.elements.values():
        if element.type=='CTRIA3' and element.pid==skin_pid:
            points=np.array([model.nodes[n].xyz for n in element.node_ids])
            area=np.linalg.norm(np.cross(points[1]-points[0],points[2]-points[0]))/2.
            for nid in element.node_ids:weights[nid]=weights.get(nid,0.)+area/3.
    excluded=dependent_dofs(model)
    ids=sorted(n for n in weights if weights[n]>0. and all((n,c) not in excluded for c in (1,2,3)))
    if len(ids)<3:raise ValueError('Insufficient independent body reference nodes.')
    if any(model.nodes[n].cp!=0 or model.nodes[n].cd!=0 for n in ids):
        raise ValueError('Mean reference nodes must use BASIC coordinates and displacements.')
    points=np.array([model.nodes[n].xyz for n in ids]);weights=np.array([weights[n] for n in ids])
    design,scale=rigid_patch_matrix(points,np.asarray(cg))
    weighted=np.repeat(weights/weights.sum(),3)
    normal=design.T@(weighted[:,None]*design)
    if np.linalg.matrix_rank(normal,tol=1e-12)!=6:raise ValueError('Body reference cannot identify six rigid motions.')
    operator=np.linalg.solve(normal,design.T*weighted)
    return ids,operator,design,scale,float(weights.sum())


def reference_equations(model,cg,supports,*,skin_pid=2):
    ids,operator,design,scale,area=area_reference(model,cg,skin_pid=skin_pid)
    constraint=operator[[0,1,3,5]]
    dofs=[(nid,c) for nid in ids for c in (1,2,3)]
    allowed=[i for i,dof in enumerate(dofs) if dof not in set(supports)]
    _,_,pivots=qr(constraint[:,allowed],mode='economic',pivoting=True)
    dependent=[allowed[i] for i in pivots[:4]]
    pivot=constraint[:,dependent]
    if np.linalg.matrix_rank(pivot,tol=1e-12)!=4:raise ValueError('Mean reference dependent DOFs are singular.')
    equations=np.linalg.solve(pivot,constraint)
    equations[:,dependent]=np.eye(4)
    info=dict(method='fuselage_area_mean',node_count=len(ids),area_m2=area,constraint_rank=4,
        basis_scale_m=scale,pivot_condition=float(np.linalg.cond(pivot)),
        dependent_dofs=[dofs[i] for i in dependent],supported_dofs=list(supports))
    return ids,operator,design,equations,dependent,info


def read_equations(path,ids):
    from pyNastran.bdf.bdf import BDF
    deck=BDF(debug=False);deck.read_bdf(str(path),punch=True,xref=False)
    positions={(nid,c):3*i+c-1 for i,nid in enumerate(ids) for c in (1,2,3)}
    rows=[]
    for cards in deck.mpcs.values():
        for card in cards:
            row=np.zeros(3*len(ids))
            for nid,component,coefficient in zip(card.nodes,card.components,card.coefficients):
                row[positions[(nid,int(component))]]+=coefficient
            rows.append(row)
    return np.array(rows)


def write_mean_constraints(model,cg,config,path,supports,*,skin_pid=2):
    from pyNastran.bdf.bdf import BDF
    ids,operator,design,equations,dependent,info=reference_equations(model,cg,supports,skin_pid=skin_pid)
    deck=BDF(debug=False)
    deck.add_suport([n for n,c in supports],[str(c) for n,c in supports])
    deck.add_param('SUPDOF',[35]);deck.add_param('GRDPNT',[0])
    dofs=[(nid,c) for nid in ids for c in (1,2,3)]
    for row,dep in zip(equations,dependent):
        indices=[dep]+[i for i,value in enumerate(row) if value!=0. and i!=dep]
        deck.add_mpc(config.spc_id,[dofs[i][0] for i in indices],
            [dofs[i][1] for i in indices],[float(row[i]) for i in indices])
    deck.write_bdf(str(path),size=16)
    written=read_equations(path,ids)
    rigid=written@design
    normalized=rigid/np.maximum(np.max(abs(rigid),axis=1)[:,None],1.)
    if written.shape!=(4,3*len(ids)) or np.linalg.matrix_rank(normalized,tol=1e-10)!=4:
        raise ValueError('Written mean-reference MPCs do not have rank four.')
    error=float(np.max(abs(normalized[:,[2,4]])))
    if error>1e-10:raise ValueError('Written mean reference restrains rigid heave or pitch.')
    if not np.allclose(operator[[0,1,3,5]],operator[[0,1,3,5]][:,dependent]@written,rtol=1e-10,atol=1e-12):
        raise ValueError('Written mean-reference constraints changed the averaging space.')
    info.update(status='PASS',released_motion_error=error,written_rigid_condition=float(np.linalg.cond(normalized)))
    return info


def displacement_reference(model,cg,table,*,constraints=None,skin_pid=2):
    ids,operator,design,scale,_=area_reference(model,cg,skin_pid=skin_pid)
    positions={int(n):i for i,(n,kind) in enumerate(table.node_gridtype) if int(kind)==1}
    values=np.asarray([table.data[0,positions[n],:3] for n in ids]).ravel()
    q=operator@values
    result=dict(mean_translation_m=q[:3].tolist(),mean_rotation_rad=(q[3:]/scale).tolist())
    if constraints is not None:
        written=read_equations(constraints,ids)
        rigid=written@design
        normalized=rigid/np.maximum(np.max(abs(rigid),axis=1)[:,None],1.)
        if (written.shape!=(4,3*len(ids)) or np.linalg.matrix_rank(normalized,tol=1e-10)!=4
                or np.max(abs(normalized[:,[2,4]]))>1e-10):
            raise ValueError('Existing mean-reference constraints have the wrong rank or released motions.')
        rounding=np.abs(np.spacing(values.astype(np.float32)).astype(float))/2.
        bounds=abs(written)@rounding+1e-10
        residual=written@values
        if np.any(abs(residual)>bounds):raise ValueError('Native displacement violates the written mean reference.')
        transform=np.linalg.solve(written@written.T,written@operator[[0,1,3,5]].T).T
        motion_bounds=abs(transform)@bounds
        result.update(status='PASS',max_mpc_residual_m=float(max(abs(residual))),
            max_mpc_rounding_bound_m=float(max(bounds)),mean_roll_rounding_bound_rad=float(motion_bounds[2]/scale),
            written_rigid_condition=float(np.linalg.cond(normalized)))
    return result
