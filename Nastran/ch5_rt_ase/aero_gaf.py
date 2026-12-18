"""Physical GAF/gust geometry and SOL145 export preparation; no execution."""
from __future__ import annotations

import numpy as np
from pathlib import Path

from Nastran.ch5_rt_ase.config import require
from Nastran.flutter_speed import cache_key_scale


def aligned_rudder_downwash(points,normals,components,cref,origin,axis,d1,d2):
    """Use the same mirrored hinge line for panel edges and rudder kinematics."""
    result1,result2=np.array(d1,copy=True),np.array(d2,copy=True)
    for component,reflection,sign in (('l_rudder',np.array([1.,-1.,1.]),-1.),
                                      ('r_rudder',np.ones(3),1.)):
        rows=np.asarray(components)==component
        first=np.asarray(origin)*reflection
        direction=np.asarray(axis)*reflection*(-1. if sign<0 else 1.)
        motion=np.cross(direction,np.asarray(points)[rows]-first)
        result1[rows,2]=-sign*(np.asarray(normals)[rows]@np.cross(direction,[1.,0.,0.]))
        result2[rows,2]=-sign*np.einsum('ij,ij->i',np.asarray(normals)[rows],motion)*2/cref
    return result1,result2


def build_aligned_geometry(config,name,subdivision=3):
    """Independent CAERO mesh with paired hinge strips, preserving frozen structure."""
    from types import SimpleNamespace
    import json
    from Nastran.pynastran_adapter import read_bdf_no_xref,new_bulk_model,render_bulk_data_lines
    from Nastran.ase_elevator import box_geometry
    from Nastran.ch5_rt_ase.config import chapter4_module,output_path
    require(subdivision>=3,'Use monotonically refined levels >=3.')
    source=Path(config['source_case']).parent/name
    old=read_bdf_no_xref(source/'aero_sub3/aero.bdf',punch=True)
    cache=np.load(source/'aero_sub3/aero_geometry_cache.npz')
    labels={int(i):str(c) for i,c in zip(cache['box_ids'],cache['components'])}
    groups={}
    nodes={}
    for eid,p in old.caeros.items():
        label=labels[eid];groups.setdefault(label,[]).append(p)
        selected=[s for s in old.splines.values() if s.caero==eid]
        nodes.setdefault(label,set()).update(n for s in selected for n in old.sets[s.setg].ids)
    module=chapter4_module(config,'ch4_aero_static')
    left,la=module._frozen_rudder_hinge('l_rudder');right,ra=module._frozen_rudder_hinge('r_rudder')
    reflection=np.array([1.,-1.,1.])
    origin=(right+left*reflection)/2;axis=ra+la*reflection;axis/=np.linalg.norm(axis)
    def envelope(component,y,edge):
        entries=[]
        for side in ('l_','r_'):
            for p in groups[side+component]:
                for v,chord in ((p.p1,p.x12),(p.p4,p.x43)):
                    entries.append((abs(v[1]),v[0]+(chord if edge=='te' else 0)))
        entries.sort(); span=np.array([e[0] for e in entries]);values=np.array([e[1] for e in entries])
        # Linear continuation retains the frozen outer tip envelope at the common span limit.
        if y>span[-1]: return values[-1]+(y-span[-1])*(values[-1]-values[-3])/(span[-1]-span[-3])
        return float(np.interp(y,span,values))
    model=new_bulk_model();model.add_paero1(1)
    model.add_aeros(old.aeros.cref,old.aeros.bref,old.aeros.sref,acsid=0,rcsid=0)
    specs=[]
    for label,patches in groups.items():
        if label.endswith(('tail','rudder')):continue
        for p in patches:
            if label in ('l_wing','r_wing'):
                # The downstream aileron shares strip boundaries over its actual span.
                control=groups[label[:2]+'aileron']
                bounds=[float(v[1]) for q in control for v in (q.p1,q.p4)]
                fractions=sorted(set([0.,1.]+[(y-p.p1[1])/(p.p4[1]-p.p1[1]) for y in bounds
                                      if 0<(y-p.p1[1])/(p.p4[1]-p.p1[1])<1]))
                for lo,hi in zip(fractions[:-1],fractions[1:]):
                    aa=p.p1+lo*(p.p4-p.p1);bb=p.p1+hi*(p.p4-p.p1)
                    specs.append((label,aa,bb,p.x12+lo*(p.x43-p.x12),p.x12+hi*(p.x43-p.x12)))
            else:
                specs.append((label,np.array(p.p1),np.array(p.p4),p.x12,p.x43))
    root=min(abs(p.p1[1]) for p in groups['r_tail'])
    outer=max(abs(v[1]) for p in groups['r_rudder'] for v in (p.p1,p.p4))
    ys=[root,origin[1],outer]
    for side,sign in (('l_',-1),('r_',1)):
        def point(y,x):
            z=origin[2]+(y-origin[1])*axis[2]/axis[1]
            return np.array([x,sign*y,z])
        # A root segment without control, followed by two exact hinge-sharing trapezoids.
        le=[envelope('tail',y,'le') for y in ys]
        te=[envelope('rudder',y,'te') for y in ys]
        hinge=[origin[0]+(y-origin[1])*axis[0]/axis[1] for y in ys]
        specs.extend([(side+'tail',point(ys[0],le[0]),point(ys[1],le[1]),te[0]-le[0],te[1]-le[1]),
                      (side+'tail',point(ys[1],le[1]),point(ys[2],le[2]),hinge[1]-le[1],hinge[2]-le[2]),
                      (side+'rudder',point(ys[1],hinge[1]),point(ys[2],hinge[2]),te[1]-hinge[1],te[2]-hinge[2])])
    patches=[];next_id=21000001;box_component={}
    for index,(label,a,b,ca,cb) in enumerate(specs):
        if a[1]>b[1]:a,b,ca,cb=b,a,cb,ca
        require(min(ca,cb)>0,'Negative chord after exact hinge reconstruction.')
        span=float(abs(b[1]-a[1]));nspan=max(1,int(np.ceil(span/.72))*subdivision)
        nchord=max(1,int(np.ceil(max(ca,cb)/.9))*subdivision)
        eid=next_id;count=nspan*nchord;next_id+=count
        model.add_caero1(eid,1,1,a,ca,b,cb,nspan=nspan,nchord=nchord)
        sid=24000001+index;model.add_set1(sid,sorted(nodes[label]))
        model.add_spline1(25000001+index,eid,eid,eid+count-1,sid,dz=0.)
        patch=SimpleNamespace(eid=eid,p1=a,p4=b,x12=ca,x43=cb,component_name=label,box_ids=list(range(eid,eid+count)))
        patches.append(patch);box_component.update({i:label for i in patch.box_ids})
    directory=output_path(Path(config['m2_output_dir'])/name/f'aero_sub{subdivision}')
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'aero.bdf').write_text(''.join(render_bulk_data_lines(model,size=16,is_double=True)),encoding='ascii')
    model=read_bdf_no_xref(directory/'aero.bdf',punch=True)
    caero=SimpleNamespace(patches=patches)
    d1,d2,ids,_=module.compute_control_downwash(caero,model,float(old.aeros.cref),.75)
    e1,e2,other,_=module.compute_control_downwash(caero,model,float(old.aeros.cref),.95)
    geometry=box_geometry(model);corners=np.array([geometry[i]['corners'] for i in ids])
    areas=np.array([geometry[i]['area'] for i in ids]);normals=np.array([-geometry[i]['normal'] for i in ids])
    components=np.array([box_component[i] for i in ids])
    d1,d2=aligned_rudder_downwash(collocation_points(corners,'dlm'),normals,components,
                                  float(old.aeros.cref),origin,axis,d1,d2)
    e1,e2=aligned_rudder_downwash(collocation_points(corners,'zona51'),normals,components,
                                  float(old.aeros.cref),origin,axis,e1,e2)
    old_area=float(cache['areas'].sum());error=abs(areas.sum()/old_area-1)
    require(error<.01,f'Frozen total lifting area changed by {error:.3%}.')
    np.savez_compressed(directory/'aero_geometry_cache.npz',box_ids=ids,centers=corners.mean(axis=1),normals=normals,
       areas=areas,components=components,D1JE_dlm=d1,D2JE_dlm=d2,D1JE_z51=e1,D2JE_z51=e2)
    audit=dict(case=name,subdivision=subdivision,box_count=len(ids),area_m2=float(areas.sum()),area_relative_error=error,
       hinge_origin_right_basic_m=origin.tolist(),hinge_axis_right_basic=axis.tolist(),
       hinge_mirror_adjustment_max_m=float(max(np.linalg.norm(origin-right),np.linalg.norm(origin-left*reflection))),
       span_target_m=.72/subdivision,chord_max_target_m=.9/subdivision,
       patches=[dict(component=p.component_name,eid=p.eid,nspan=model.caeros[p.eid].nspan,nchord=model.caeros[p.eid].nchord,
                     p1=p.p1.tolist(),p4=p.p4.tolist(),x12=p.x12,x43=p.x43) for p in patches])
    (directory/'aligned_geometry_validation.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    return audit


def frequency_plan(k_elastic_min, k_elastic_max):
    """28 nonoverlapping samples; anchor real-even static extrapolation separately."""
    require(1e-4 < k_elastic_min < k_elastic_max, 'Elastic k band must exceed static anchors.')
    k = np.r_[1e-6, 1e-5, 1e-4, np.geomspace(k_elastic_min, k_elastic_max, 25)]
    roles = np.full(28, 'train', dtype='<U11')
    roles[[6, 12, 18, 24]] = 'holdout'
    roles[[9, 15, 21, 26]] = 'final_blind'
    return k, roles


def collocation_points(corners, method):
    """Native corners [LE inboard, LE outboard, TE outboard, TE inboard], SI BASIC."""
    a = np.asarray(corners, dtype=float)
    require(a.ndim == 3 and a.shape[1:] == (4, 3), 'Expected SI box corners (n,4,3).')
    require(method in ('dlm', 'zona51'), 'DLM or ZONA51 required.')
    fraction = .75 if method == 'dlm' else .95
    leading = (a[:, 0] + a[:, 1]) / 2
    trailing = (a[:, 2] + a[:, 3]) / 2
    require(np.all(trailing[:, 0] > leading[:, 0]), 'BASIC +x must point downstream along every box chord.')
    return leading + fraction * (trailing - leading)


def read_panel_geometry(config, subdivision=3):
    """Read Ch4 native CAERO boxes in the explicitly cached D1JE row order."""
    from Nastran.ase_elevator import box_geometry
    from Nastran.pynastran_adapter import read_bdf_no_xref
    require(isinstance(subdivision,int) and 3<=subdivision<=8, 'Use aligned refinement levels 3 through 8.')
    directory = Path(config['source_case']) / f'aero_sub{subdivision}'
    model = read_bdf_no_xref(directory / 'aero.bdf', punch=True)
    geometry = box_geometry(model)
    with np.load(directory / 'aero_geometry_cache.npz', allow_pickle=False) as cache:
        ids = cache['box_ids'].astype(int)
        corners = np.array([geometry[int(i)]['corners'] for i in ids])
        normals = np.array([-geometry[int(i)]['normal'] for i in ids])
        require(np.allclose(cache['normals'], normals, atol=1e-10), 'Native/cached panel normal order differs.')
        require(np.allclose(cache['centers'], corners.mean(axis=1), atol=1e-10), 'Native/cache box centers differ.')
        return dict(box_ids=ids, corners=corners, normals=normals, areas=cache['areas'].copy(),
                    components=cache['components'].copy(),
                    D1JE_dlm=cache['D1JE_dlm'].copy(), D1JE_z51=cache['D1JE_z51'].copy(),
                    D2JE_dlm=cache['D2JE_dlm'].copy(), D2JE_z51=cache['D2JE_z51'].copy(),
                    points_dlm=collocation_points(corners, 'dlm'),
                    points_zona51=collocation_points(corners, 'zona51'))


def physical_gust_column(qhj, points_basic_m, normals_basic, k, cref_m, x_ref_m=0.):
    """Unit upward gust angle: normal projection times exact convected phase.

    Multiplication by 1/V at state-space input converts this column to m/s.
    qhj must map dimensionless j-set normal wash into unit-q generalized force.
    """
    qhj, points, normals = map(np.asarray, (qhj, points_basic_m, normals_basic))
    require(cref_m > 0 and k >= 0 and qhj.ndim == 2, 'Invalid gust reference or matrix.')
    require(points.shape == normals.shape == (qhj.shape[1], 3), 'QHJ box order/geometry mismatch.')
    require(np.isfinite(qhj).all() and np.allclose(np.linalg.norm(normals, axis=1), 1), 'Invalid QHJ/normal data.')
    phase = np.exp(-1j * k * 2 * (points[:, 0] - x_ref_m) / cref_m)
    return qhj @ (normals[:, 2] * phase)[:, None]


def exact_rigid_downwash(points,normals,cg,cref_m,k):
    """Analytic FRD rigid motion on the actual native j-set collocation points."""
    from Nastran.ch5_rt_ase.config import T_FRD
    points,normals,cg=map(np.asarray,(points,normals,cg))
    result=np.zeros((len(points),6),complex)
    for j in range(3):
        result[:,j]=-1j*k*2/cref_m*(normals@T_FRD[:,j])
        velocity=np.cross(T_FRD[:,j],points-cg)
        slope=np.cross(T_FRD[:,j],[1.,0.,0.])
        result[:,3+j]=-(normals@slope)-1j*k*2/cref_m*np.einsum('ij,ij->i',normals,velocity)
    return result


def validate_gust_static(qhj_zero, points, normals, cref, q_alpha, tolerance=1e-10):
    computed = physical_gust_column(qhj_zero, points, normals, 0., cref)
    q_alpha = np.asarray(q_alpha).reshape(computed.shape)
    error = np.linalg.norm(computed - q_alpha) / max(np.linalg.norm(q_alpha), 1e-30)
    require(error < tolerance, f'Gust/rigid unit-alpha static mismatch: {error:.6g}.')
    return float(error)


def static_even_limit(k, samples):
    """Extrapolate real-even near-zero anchors; retain imaginary static diagnostic."""
    k, samples = np.asarray(k), np.asarray(samples)
    require(k.shape == (3,) and np.allclose(k, [1e-6, 1e-5, 1e-4], rtol=0, atol=1e-14), 'Need three frozen anchors.')
    scale = k[-1]**2
    fit = np.linalg.lstsq(np.c_[np.ones(3), k*k / scale], samples.real.reshape(3, -1), rcond=None)[0]
    return fit[0].reshape(samples.shape[1:])


def align_native_basis(native_phi, physical_phi, tolerance=1e-8):
    """Both bases must be supplied on the same ordered GRID and component map."""
    native_phi, physical_phi = np.asarray(native_phi), np.asarray(physical_phi)
    require(native_phi.shape[0] == physical_phi.shape[0], 'Native/physical DOF maps differ.')
    transform, _, rank, _ = np.linalg.lstsq(native_phi, physical_phi, rcond=None)
    error = np.linalg.norm(native_phi @ transform - physical_phi) / max(np.linalg.norm(physical_phi), 1e-30)
    require(rank == native_phi.shape[1] and error < tolerance, 'Physical basis is not contained in native modal subspace.')
    return transform, float(error)


def project_native_gaf(qhh, qhj, transform, n_control=3):
    """Native last three columns are verified unit EPOINT control coordinates."""
    qhh, qhj, transform = map(np.asarray, (qhh, qhj, transform))
    n, m = transform.shape
    require(qhh.shape == (n+n_control, n+n_control) and qhj.shape[1] == n+n_control,
            'Native QHH/QHJ dimensions or control ordering differ.')
    right = np.zeros((n+n_control, m+n_control))
    right[:n, :m] = transform
    right[n:, m:] = np.eye(n_control)
    return transform.T @ qhh[:n] @ right, transform.T @ qhj[:, :n].T


def sol145_export_text(mach, k, structure_include, aero_include, parameter_include, control_include):
    """Return a candidate native AMP/QHJ export deck; M2 must verify QHJ availability.

    Existing Ch4 CAERO/SPLINE/EPOINT/D1JE input files are explicit dependencies.
    Their parameters must contain 36 native modes, 3 controls and full k table.
    """
    require(mach in (.6, 1.4, 4.) and len(k) in (1,28), 'Use a single smoke point or 28-point native pilot.')
    require(all(float(x) > 0 for x in k), 'All reduced frequencies must be positive.')
    scale = cache_key_scale(k) if len(k) > 3 else 1e8
    includes = (structure_include, aero_include, parameter_include, control_include)
    require(all("'" not in str(s) and '\n' not in str(s) for s in includes), 'Invalid INCLUDE path.')
    declarations = ["ASSIGN OUTPUT4='native_basis.op4',UNIT=90,FORM=FORMATTED"]
    declarations += [f"ASSIGN OUTPUT4='gaf_{i:03d}.op4',UNIT={100+i},FORM=FORMATTED" for i in range(1,len(k)+1)]
    dmap = ['SOL 145', 'COMPILE FLUTTER SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'",
            f'IKBAR=NINT({scale:.1E}*KBAR) $', "ALTER 'SDR1.*QHH'", 'TYPE PARM,,I,N,ASEUNIT $',
            'ASEUNIT=100+CNTR $', 'OUTPUT4 QHH,QHJ,,,//0/ASEUNIT/0//17 $',
            "MESSAGE //'CH5 QHH QHJ'/CNTR/MACHNO/KBAR $", "ALTER 'sys108 = getsys'",
            'OUTPUT4 MHH,KHH,PHDH,,//0/90/0//17 $',
            "UPARTN USETD,PHDH/EPHI,,,/'D'/'E'//1 $", 'OUTPUT4 EPHI,,,,//0/90/0//17 $',
            'EXIT $', 'ENDALTER',
            'COMPILE PFAERO SOUIN=MSCSOU NOLIST', "ALTER 'IKBAR=NINT'", f'IKBAR=NINT({scale:.1E}*KBAR) $',
            'ENDALTER', 'DIAG 50', 'CEND', 'ECHO = NONE', 'RESVEC = NO', 'SUBCASE 1',
            ' METHOD = 1', ' FMETHOD = 12', ' DISPLACEMENT(PLOT) = ALL', 'BEGIN BULK']
    return '\n'.join(declarations + dmap + [f"INCLUDE '{s}'" for s in includes] + ['ENDDATA', ''])


def validate_export(qhh, qhj, box_ids, native_mode_count=36):
    require(np.asarray(qhh).shape == (native_mode_count+3, native_mode_count+3), 'Invalid QHH export.')
    require(np.asarray(qhj).shape == (len(box_ids),native_mode_count+3), 'Missing or invalid native j-by-h QHJ export.')
    require(len(set(box_ids)) == len(box_ids), 'Duplicate panel IDs.')
    require(np.isfinite(qhh).all() and np.isfinite(qhj).all(), 'Nonfinite native export.')


def prepare_deck_bundle(config, mach, k, cref_m, subdivision=3,
                        structure_include='../structure.bdf', aero_include='aero.bdf'):
    """Prepare all new SOL145/EPOINT/D1JE inputs in memory; no file writes."""
    from Nastran.pynastran_adapter import new_bulk_model, render_bulk_data_lines
    require(mach in (.6, 1.4, 4.) and cref_m > 0, 'Use a native DLM/ZONA51 condition and positive chord.')
    geometry = read_panel_geometry(config, subdivision)
    condition = next(c for c in config['conditions'] if c['mach'] == mach)
    method = 'dlm' if mach == .6 else 'z51'
    controls = new_bulk_model()
    controls.add_epoint([99000001, 99000002, 99000003])
    for name in ('D1JE', 'D2JE'):
        matrix = geometry[name + '_' + method]
        nr, nc = matrix.shape
        controls.add_dmi(name, 2, 2, 2, nr, nc,
                         [j+1 for j in range(nc) for _ in range(nr)],
                         list(range(1, nr+1))*nc, matrix.T.ravel().tolist())
    parameters = new_bulk_model()
    parameters.add_eigrl(1, nd=36, norm='MASS', shfscl=8.)
    for name, value in (('POST', -1), ('GRDPNT', 0), ('LMODES', 36), ('VREF', 1.), ('COUPMASS', 1)):
        parameters.add_param(name, [value])
    parameters.add_param('GUSTAERO',[-1])
    parameters.add_aero(condition['speed_m_s'], cref_m, condition['rho_kg_m3'], acsid=0, sym_xz=0, sym_xy=0)
    for offset in range(0, len(k), 8):
        parameters.add_mkaero1([mach], list(k[offset:offset+8]))
    parameters.add_flfact(1, [1.])
    parameters.add_flfact(2, [mach])
    parameters.add_flfact(3, [-condition['speed_m_s']])
    flutter = parameters.add_flutter(12, 'PK', 1, 2, 3, nvalue=36, epsilon=1e-5)
    flutter.imethod = 'TCUB'
    render = lambda model: ''.join(render_bulk_data_lines(model, size=16, is_double=True))
    from Nastran.ch5_rt_ase.pilot_runner import mass_case_control
    deck = sol145_export_text(mach, k, structure_include, aero_include,
                             'flutter_parameters.bdf', 'control_downwash.bdf')
    deck = deck.replace('RESVEC = NO\n','RESVEC = NO\n'+mass_case_control(config['source_case']))
    return dict(files={
        'main_sol145.bdf': deck,
        'flutter_parameters.bdf': render(parameters), 'control_downwash.bdf': render(controls)},
        box_ids=geometry['box_ids'], subdivision=subdivision, mach=mach,
        native_export_status='M2_QHJ_AVAILABILITY_AND_UNITS_MUST_BE_VERIFIED')
