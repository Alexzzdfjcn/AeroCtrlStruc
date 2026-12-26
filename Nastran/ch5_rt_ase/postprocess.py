"""Native modal cuts, physical GAF projection and M2 numerical checks."""
from __future__ import annotations

import json
import re
import io
import argparse
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from Nastran.ch5_rt_ase.config import chapter4_module,require,T_FRD,CONFIG,load_config
from Nastran.ch5_rt_ase.modal_basis import run as modal_run
from Nastran.pynastran_adapter import read_bdf_no_xref
from Nastran.structure_native import _op2


def case_config(config,name):
    root = Path(config['m2_output_dir'])
    key = ('M00_ref_on_S' if name=='M00_ref_S' else 'P_F_S_star_knee' if name=='PF_S_star'
           else 'P_M_S_star_knee')
    index = 0
    if name.startswith('PM_'):
        index = ['Ma0p6','Ma1p4','Ma4p0','Ma8p0','Ma12p0'].index(name.rsplit('_',1)[-1])
    return dict(config,source_case=str(root/name),output_dir=str(root/name/'results_analysis'),
                handoff_strategy=key,handoff_condition_index=index)


def modal_postprocess(config,name):
    return modal_run(case_config(config,name))


def native_modal_stress(config,name):
    """Retain exact native shell fiber tensors, not a scalar stress surrogate."""
    from scipy.io import savemat
    case=Path(config['m2_output_dir'])/name
    packet=loadmat(case/'results_analysis/modal_basis.mat')
    source=Path(config['source_case']).parent/name
    modal=_op2(case/'sol103/main_sol103.op2',['stress.ctria3_stress'])
    table=next(iter(modal.op2_results.stress.ctria3_stress.values()))
    indices=[list(table.modes).index(int(m)) for m in packet['mode_ids'].ravel()]
    stress=table.data[indices,:,1:4].transpose(1,2,0).astype(np.float64)
    # sqrt(H)*sigma for sigma_VM^2 = sx^2 + sy^2 - sx*sy + 3*txy^2.
    invariant=np.array([[1.,-.5,0],[0,np.sqrt(.75),0],[0,0,np.sqrt(3.)]])
    maps=np.einsum('ab,nbm->nam',invariant,stress)
    static=_op2(source/'sol101_2p5g/main_sol101.op2',['stress.ctria3_stress'])
    trims=[];ids=table.element_node
    for subcase,t in sorted(static.op2_results.stress.ctria3_stress.items()):
        require(np.array_equal(t.element_node,ids),'Modal/static stress fiber element mapping differs.')
        trims.append(np.abs(t.data[0,:,7]).astype(float)/2.5)
    result=dict(StressTensorMap_E0=maps.astype(np.float32),TrimVM_by_subcase_Pa=np.array(trims).T,
                element_node=ids,fiber_distance_m=table.data[0,:,0],reference_E_GPa=70.,
                trim_source='Native 2.5g inertia-relief shell stress divided by 2.5; same linear static load direction')
    savemat(case/'results_analysis/native_modal_stress.mat',result,do_compression=True)
    return dict(case=name,stress_points=len(ids),elastic_modes=12,static_subcases=len(trims))


_PROJECTION_BASIS_CACHE: dict[tuple, tuple] = {}


def _cached_modal_projection_basis(case: Path):
    bdf = case / 'structure.bdf'
    op2 = case / 'sol103/main_sol103.op2'
    mat = case / 'results_analysis/modal_basis.mat'
    key = (str(case.resolve()), bdf.stat().st_mtime_ns, op2.stat().st_mtime_ns, mat.stat().st_mtime_ns)
    cached = _PROJECTION_BASIS_CACHE.get(key)
    if cached is not None:
        return cached
    model = read_bdf_no_xref(bdf, punch=True)
    table = next(iter(_op2(op2, ['eigenvectors']).eigenvectors.values()))
    selected = loadmat(mat)
    require(bool(selected['native_basis_valid'].item()), 'Physical GAF projection requires an accepted mass/modal basis.')
    dependent = {(int(r.refgrid), int(j)) for r in model.rigid_elements.values() for j in str(r.refc)}
    lookup = {int(n): i for i, (n, kind) in enumerate(table.node_gridtype) if kind == 1}
    dofs = [(n, j) for n in sorted(model.nodes) for j in range(1, 7) if (n, j) not in dependent]
    raw = np.array([table.data[:, lookup[n], j - 1] for n, j in dofs], dtype=float)
    active = np.flatnonzero(~np.all(raw == 0, axis=1))
    raw = raw[active]
    dofs = [dofs[i] for i in active]
    sample = np.linspace(0, len(raw) - 1, min(12000, len(raw)), dtype=int)
    cg = selected['cg_basic_m'].ravel()
    physical = np.zeros((len(sample), 6))
    for row, idx in enumerate(sample):
        n, j = dofs[idx]
        arm = model.nodes[n].xyz - cg
        skew = np.array([[0, -arm[2], arm[1]], [arm[2], 0, -arm[0]], [-arm[1], arm[0], 0]])
        physical[row] = np.r_[T_FRD[j - 1], (-skew @ T_FRD)[j - 1]] if j <= 3 else np.r_[np.zeros(3), T_FRD[j - 4]]
    mode_ids = selected['mode_ids'].ravel().copy()
    result = (raw, sample, physical, mode_ids)
    _PROJECTION_BASIS_CACHE[key] = result
    return result


def projection(config,name,directory):
    read = chapter4_module(config,'ch4_aero_static').read_op4_numpy
    matrices = read(Path(directory)/'native_basis.op4')
    case = Path(config['m2_output_dir'])/name
    raw, sample, physical, mode_ids = _cached_modal_projection_basis(case)
    phdh = matrices['PHDH']
    erows = np.flatnonzero(np.any(abs(phdh[:,36:])>1e-10,axis=1))
    require(len(erows)==3,'Native three EPOINT map differs.')
    native = np.delete(phdh[:,:36],erows,axis=0)
    require(raw.shape==native.shape,'Native physical d-set maps differ.')
    alignment = np.linalg.lstsq(raw[sample],native[sample],rcond=1e-12)[0]
    error = np.linalg.norm(raw[sample]@alignment-native[sample])/np.linalg.norm(native[sample])
    require(error<1e-6,'SOL103/SOL145 native modal alignment failed.')
    rr = np.linalg.lstsq(native[sample,:6],physical,rcond=1e-12)[0]
    transform = np.zeros((36,18))
    transform[:6,:6] = rr
    for col,mode in enumerate(mode_ids):
        source = np.zeros(36)
        source[int(mode)-1] = 1
        transform[:,6+col] = np.linalg.solve(alignment,source)
    ephi = matrices['EPHI']
    control = np.linalg.inv(ephi[:,36:])
    m = transform.T@matrices['MHH'][:36,:36]@transform
    k = transform.T@matrices['KHH'][:36,:36]@transform
    k[:6,:] = 0
    k[:,:6] = 0
    np.savez_compressed(Path(directory)/'native_projection.npz',transform=transform,control=control,
                        M_phys=m,K_phys_E0=k,alignment_relative_error=error)
    return dict(transform=transform,control=control,M_phys=m,K_phys_E0=k,alignment_relative_error=float(error))


def physical_sample(qhh,qhj,transform,control):
    from Nastran.ch5_rt_ase.aero_gaf import project_native_gaf
    n = len(transform)
    require(qhh.shape==(n+3,n+3),'QHH native size mismatch.')
    # MSC 2024.2 exports QHJ as j-by-h in this AMP path.
    require(qhj.ndim==2 and qhj.shape[1]==n+3,'Native QHJ j-by-h layout mismatch.')
    q,panel = project_native_gaf(qhh,qhj,transform)
    q[:,18:] = q[:,18:]@control
    return q,panel


def native_samples(config,name,directory):
    from Nastran.ch5_rt_ase.aero_gaf import read_panel_geometry,physical_gust_column,static_even_limit,exact_rigid_downwash
    from Nastran.flutter_speed import written_k_values
    directory = Path(directory)
    plan = json.loads((directory/'frequency_plan.json').read_text())
    # Each native solve may rotate/sign-change its eigenspace, even with identical structure.
    p = projection(config,name,directory)
    source = Path(config['source_case']).parent/name
    if (Path(config['m2_output_dir'])/name/f'aero_sub{plan["subdivision"]}/aero_geometry_cache.npz').is_file():
        source = Path(config['m2_output_dir'])/name
    geometry = read_panel_geometry(dict(config,source_case=str(source)),plan['subdivision'])
    text = (directory/'main_sol145.f06').read_text(errors='replace')
    trace = re.findall(r'\^\^\^CH5 QHH QHJ\s+(\d+)\s+([\d.E+-]+)\s+([\d.E+-]+)',text)
    require(len(trace)==len(plan['k']),'Incomplete native Mach/k matrix trace.')
    read = chapter4_module(config,'ch4_aero_static').read_op4_numpy
    q = np.zeros((len(trace),18,22),dtype=complex)
    actual_k = np.zeros(len(trace))
    used = set()
    controls_error = []
    rigid_wash_errors=[]
    training_panels={}
    cg=loadmat(Path(config['m2_output_dir'])/name/'results_analysis/modal_basis.mat')['cg_basic_m'].ravel()
    written = np.asarray(written_k_values(plan['k']))
    for counter,ma,k_string in trace:
        wave = float(k_string)
        at = int(np.argmin(abs(written-wave)))
        require(at not in used and abs(wave/written[at]-1)<1e-6,'Native frequency identity mismatch.')
        wave = float(written[at])
        used.add(at)
        matrices = read(directory/f'gaf_{int(counter):03d}.op4')
        structural,panel = physical_sample(matrices['QHH'],matrices['QHJ'],p['transform'],p['control'])
        points = geometry['points_dlm'] if plan['mach']==.6 else geometry['points_zona51']
        exact=panel@exact_rigid_downwash(points,geometry['normals'],cg,plan['cref_m'],wave)
        rigid_wash_errors.append(float(np.linalg.norm(exact-structural[:,:6])/max(np.linalg.norm(exact),1e-30)))
        require(rigid_wash_errors[-1]<1e-6,'Native rigid and analytic j-set wash differ beyond mapping precision.')
        structural[:,:6]=exact
        gust = physical_gust_column(panel,points,geometry['normals'],wave,plan['cref_m'],config['gust']['x_ref_basic_m'])
        q[at,:,:21] = structural
        q[at,:,21:] = gust
        if plan['roles'][at]=='train':
            training_panels[at]=panel
        actual_k[at] = wave
        method = 'dlm' if plan['mach']==.6 else 'z51'
        independent = panel@(geometry['D1JE_'+method]+1j*wave*geometry['D2JE_'+method])
        controls_error.append(float(np.linalg.norm(independent-structural[:,18:])/max(np.linalg.norm(structural[:,18:]),1e-30)))
        audit_path=source/f'aero_sub{plan["subdivision"]}/aligned_geometry_validation.json'
        if audit_path.is_file():
            from Nastran.ch5_rt_ase.aero_gaf import aligned_rudder_downwash
            audit=json.loads(audit_path.read_text())
            d1,d2=aligned_rudder_downwash(points,geometry['normals'],geometry['components'],plan['cref_m'],
                audit['hinge_origin_right_basic_m'],audit['hinge_axis_right_basic'],geometry['D1JE_'+method],geometry['D2JE_'+method])
            q[at,:,18:21]=panel@(d1+1j*wave*d2)
    zero = static_even_limit(actual_k[:3],q[:3])
    derivative = np.linalg.lstsq(np.c_[np.ones(3),actual_k[:3]**2/actual_k[2]**2],
          (q[:3].imag/actual_k[:3,None,None]).reshape(3,-1),rcond=None)[0][0].reshape(18,22)
    np.savez_compressed(directory/'physical_gaf.npz',k=actual_k,Q=q,Q0=zero,derivative_zero=derivative,
                        roles=np.asarray(plan['roles']),M_phys=p['M_phys'],K_phys_E0=p['K_phys_E0'],
                        cref_m=plan['cref_m'],mach=plan['mach'],control_identity_error=max(controls_error),
                        rigid_downwash_projection_relative_error=max(rigid_wash_errors),
                        x_ref_basic_m=float(config['gust']['x_ref_basic_m']),
                        earliest_panel_x_basic_m=float(points[:,0].min()),
                        is_causal_gust_reference=bool(points[:,0].min()>=float(config['gust']['x_ref_basic_m'])))
    # Interpolate the slowly varying native kernel; retain the exact convected phase.
    from scipy.interpolate import CubicSpline
    indices=sorted(training_panels)
    kernel=CubicSpline(actual_k[indices],np.array([training_panels[i] for i in indices]))
    dense_k=np.linspace(1e-4,actual_k.max(),241)
    dense_gust=np.array([physical_gust_column(kernel(wave),points,geometry['normals'],wave,
                         plan['cref_m'],config['gust']['x_ref_basic_m']) for wave in dense_k])
    np.savez_compressed(directory/'gust_training_kernel.npz',k=dense_k,Q=dense_gust,Q0=zero[:,-1:],
                        native_training_indices=indices,source='Training QHJ only; exact panel convection phase')
    return dict(k=actual_k,Q=q,Q0=zero,roles=np.asarray(plan['roles']),M_phys=p['M_phys'],K_phys_E0=p['K_phys_E0'],
                cref_m=plan['cref_m'],mach=plan['mach'],control_identity_error=max(controls_error),derivative_zero=derivative)


def piston_samples(config,name,mach):
    from Nastran.ch5_rt_ase.aero_gaf import frequency_plan
    from Nastran.ch5_rt_ase.piston_unsteady import static_from_chapter4,unsteady_piston
    case = Path(config['m2_output_dir'])/name
    source = Path(config['source_case']).parent/name
    model = read_bdf_no_xref(case/'structure.bdf',punch=True)
    packet = loadmat(case/'results_analysis/modal_basis.mat')
    require(bool(packet['native_basis_valid'].item()),'Piston projection requires an accepted mass/modal basis.')
    lookup = {int(n):i for i,n in enumerate(packet['node_ids'].ravel())}
    skin_ids = sorted({n for e in model.elements.values() if 1<=e.pid<=12 for n in e.node_ids})
    skin_xyz = np.array([model.nodes[n].xyz for n in skin_ids])
    phi = packet['eigenvectors'][[lookup[n] for n in skin_ids],:3,:]
    with np.load(source/'aero_sub3/aero_geometry_cache.npz') as data:
        geometry = {k:data[k].copy() for k in data.files}
    aero = read_bdf_no_xref(source/'aero_sub3/aero.bdf',punch=True)
    cref = float(aero.aeros.cref)
    meta = json.loads((source.parent/'step8_meta.json').read_text(encoding='utf-8'))
    alpha = np.deg2rad(meta['configs'][name]['per_mach_surr'][str(mach)]['trim_alpha_deg'])
    static = static_from_chapter4(config,geometry['centers'],geometry['normals'],geometry['areas'],
             geometry['components'],phi,skin_xyz,packet['cg_basic_m'].ravel(),geometry['D1JE_z51'],
             mach=mach,alpha_ref_rad=alpha)
    condition = next(c for c in config['conditions'] if c['mach']==mach)
    frequency = packet['frequency_Hz'].ravel()*np.sqrt(condition['E_GPa']/70)
    k,roles = frequency_plan(max(.001,.2*np.pi*frequency.min()*cref/condition['speed_m_s']),
                             max(.2,1.5*np.pi*frequency.max()*cref/condition['speed_m_s']))
    k[3:] = np.linspace(k[3],k[-1],25)
    combined = unsteady_piston(static,geometry['centers'],geometry['normals'],geometry['areas'],k,cref,
                               config['gust']['x_ref_basic_m'])
    zero = unsteady_piston(static,geometry['centers'],geometry['normals'],geometry['areas'],[0],cref)[0].real
    error = np.linalg.norm(zero[:,:21]-static['Q_phys'])/max(np.linalg.norm(static['Q_phys']),1e-30)
    gust_error = np.linalg.norm(zero[:,-1]-zero[:,4])/max(np.linalg.norm(zero[:,4]),1e-30)
    require(error<1e-10 and gust_error<1e-10,'Analytical/static piston identity failed.')
    rr = packet['native_to_physical_rigid']
    mass = np.eye(18)
    mass[:6,:6] = rr.T@rr
    stiff = np.zeros((18,18))
    stiff[6:,6:] = np.diag((2*np.pi*packet['frequency_Hz'].ravel())**2)
    directory = case/('piston_Ma'+str(mach).replace('.','p'))
    directory.mkdir(exist_ok=True)
    np.savez_compressed(directory/'physical_gaf.npz',k=k,Q=combined,Q0=zero,roles=roles,
                        M_phys=mass,K_phys_E0=stiff,cref_m=cref,mach=mach,static_identity_error=error,
                        gust_static_identity_error=gust_error,alpha_ref_rad=alpha,
                        x_ref_basic_m=float(config['gust']['x_ref_basic_m']),
                        earliest_panel_x_basic_m=float(geometry['centers'][:,0].min()),
                        is_causal_gust_reference=bool(geometry['centers'][:,0].min()>=float(config['gust']['x_ref_basic_m'])))
    return dict(k=k,Q=combined,Q0=zero,roles=roles,M_phys=mass,K_phys_E0=stiff,cref_m=cref,mach=mach,
                static_identity_error=float(error),gust_static_identity_error=float(gust_error),alpha_ref_rad=float(alpha))


def mass_normalized_basis(mass,stiffness):
    from scipy.linalg import eigh
    values,transform=eigh(stiffness,mass)
    require(len(values)==18 and np.all(values[6:]>0),'Need six rigid and twelve positive elastic coordinates.')
    require(np.max(abs(values[:6]))<1e-8*values[6],'PK replay rigid kernel changed.')
    values[:6]=0.
    require(np.linalg.norm(transform.T@mass@transform-np.eye(18))<1e-10,'PK mass normalization failed.')
    return values,transform


def prepare_pk_replay(config,name,mach,subdivision=3,method='PK'):
    from pyNastran.op4.op4 import OP4
    from pyNastran.op2.result_objects.matrix import Matrix
    from Nastran.pynastran_adapter import new_bulk_model,render_bulk_data_lines
    case = Path(config['m2_output_dir'])/name
    data_dir = case/(f'gaf_sub{subdivision}_Ma'+str(mach).replace('.','p'))
    data = np.load(data_dir/'physical_gaf.npz')
    condition = next(c for c in config['conditions'] if c['mach']==mach)
    require(method in ('PK','PKS'),'Use native iterative PK or sweep PKS.')
    directory = case/(f'pk{"_sweep" if method=="PKS" else ""}_sub{subdivision}_Ma'+str(mach).replace('.','p'))
    directory.mkdir(exist_ok=True)
    count = 18
    values,transform=mass_normalized_basis(data['M_phys'],data['K_phys_E0']*condition['E_GPa']/70)
    np.savez_compressed(directory/'pk_coordinate_transform.npz',physical_from_native=transform)
    model = new_bulk_model()
    for n in range(1,count+1):
        model.add_grid(n,[float((n-1)%5),float((n-1)//5),0.])
        model.add_cmass2(1000+n,1.,[n,0],c1=3,c2=0)
        seed=float(values[n-1]) if n>6 else n*1e-10
        model.add_celas2(2000+n,seed,[n,0],c1=3,c2=0)
    model.add_spc1(1,'12456',list(range(1,count+1)))
    model.add_eigrl(1,nd=count,norm='MASS')
    for key,val in (('POST',-1),('LMODES',count),('VREF',1.)):
        model.add_param(key,[val])
    model.add_aero(condition['speed_m_s'],float(data['cref_m']),condition['rho_kg_m3'],acsid=0)
    model.add_paero1(1)
    model.add_caero1(100,1,1,[0.,0.,0.],3.,[0.,3.,0.],3.,nspan=1,nchord=1)
    model.add_set1(300,list(range(1,count+1)))
    model.add_spline1(200,100,100,100,300,dz=0.)
    model.add_flfact(1,[1.]);model.add_flfact(2,[mach]);model.add_flfact(3,[-condition['speed_m_s']])
    if method=='PK':
        model.add_flutter(12,method,1,2,3,nvalue=count,epsilon=1e-7).imethod='TCUB'
    else:
        model.add_flutter(12,method,1,2,3,omax=float(np.sqrt(values[-1])/(2*np.pi)*1.15),epsilon=.001).imethod='TCUB'
    # Clustered static anchors condition the k=0 extrapolation, not elastic TCUB.
    indices = np.flatnonzero((data['roles']!='final_blind') & (data['k']>1e-3))
    waves = data['k'][indices]
    (directory/'frequency_plan.json').write_text(json.dumps(dict(k=waves.tolist(),
        source_indices=indices.tolist(),roles=data['roles'][indices].tolist(),
        interpolation='Native TCUB: natural splines of Re Q and Im Q/k',
        static_anchors='Reserved for k=0 extrapolation; excluded from elastic PK interpolation'),indent=2)+'\n',encoding='utf-8')
    for start in range(0,len(waves),8):
        model.add_mkaero1([mach],waves[start:start+8].tolist())
    basis = dict(MHH=Matrix('MHH',form=2,data=np.eye(count)),
                 KHH=Matrix('KHH',form=2,data=np.diag(values)))
    gaf = {f'Q{j+1:04d}':Matrix(f'Q{j+1:04d}',form=2,data=transform.T@data['Q'][i,:,:18]@transform) for j,i in enumerate(indices)}
    for filename,matrices in (('modal_basis_replay.op4',basis),('modal_gaf_replay.op4',gaf)):
        OP4(debug=False).write_op4(directory/filename,matrices,name_order=list(matrices),precision='double',is_binary=False)
    bulk = ''.join(render_bulk_data_lines(model,size=16,is_double=True))
    lines = ["ASSIGN INPUTT4='modal_basis_replay.op4',UNIT=90,FORM=FORMATTED",
             "ASSIGN INPUTT4='modal_gaf_replay.op4',UNIT=101,FORM=FORMATTED",'SOL 145',
             'COMPILE FLUTTER SOUIN=MSCSOU NOLIST',"ALTER 'dbstatus qhhl'",'DELETE /MHH,KHH,,, $',
             'INPUTT4 /MHH,KHH,,,/2/90/-1 $','dbstatus qhhl//S,N,NOQHHL $',"ALTER 'IKBAR=NINT'",
             'IKBAR=NINT(1.0E8*KBAR) $','DELETE /QHH,QKH,,, $','INPUTT4 /QHH,,,,/1/101/0 $',
             'EQUIVX QHH/QKH/ALWAYS $',"MESSAGE //'CH5 PK REPLAY'/CNTR/MACHNO/KBAR $",'ENDALTER',
             'DIAG 50','CEND','TITLE = CH5 18 PHYSICAL COORDINATE PK MATRIX REPLAY','ECHO = NONE',
             'SPC = 1','METHOD = 1','SUBCASE 1',' FMETHOD = 12','BEGIN BULK',bulk,'ENDDATA','']
    (directory/'main_sol145.bdf').write_text('\n'.join(lines),encoding='ascii')
    return dict(relative_case=f'm2_pilot_and_inheritance/{name}/{directory.name}',deck='main_sol145.bdf',
                required=['main_sol145.op2'])


def static_scale_check(config,name):
    from Nastran.ch5_rt_ase.modal_basis import recover_gp_wrbm
    case = Path(config['m2_output_dir'])/name
    model = read_bdf_no_xref(case/'structure.bdf',punch=True)
    output = _op2(case/'static_wrbm_check/main_sol101.op2',['grid_point_forces','displacements'])
    gp = next(iter(output.grid_point_forces.values()))
    displacement = next(iter(output.displacements.values()))
    summary_path = case/'results_analysis/modal_baseline_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8'))
    fake = SimpleNamespace(modes=[1],data=gp.data,node_element=gp.node_element)
    wrbm,metadata = recover_gp_wrbm(model,fake,[1],summary['points'])
    packet = loadmat(case/'results_analysis/modal_basis.mat')
    basis = np.c_[packet['physical_rigid_basis'][:,:3,:].reshape(-1,6),packet['eigenvectors'][:,:3,:].reshape(-1,12)]
    lookup = {int(n):i for i,(n,kind) in enumerate(displacement.node_gridtype) if kind==1}
    native = displacement.data[0,[lookup[int(n)] for n in packet['node_ids'].ravel()],:3].astype(float).ravel()
    coordinates = np.linalg.lstsq(basis,native,rcond=None)[0]
    predicted = packet['wrbm_Nm']@coordinates[6:]
    ratio = predicted/wrbm[:,0]
    result = dict(status='PASS' if np.all((abs(ratio)>.5)&(abs(ratio)<2)) else 'FAIL',
        native_static_root_moment_Nm=wrbm[:,0].tolist(),modal_static_root_moment_Nm=predicted.tolist(),
        ratio=ratio.tolist(),relative_difference=(abs(predicted-wrbm[:,0])/abs(wrbm[:,0])).tolist(),
        global12_static_translation_fit_relative_error=float(np.linalg.norm(basis@coordinates-native)/np.linalg.norm(native)),
        criterion='Magnitude agreement within a factor of two for the 12-mode static truncation',
        origin_balance_max=max(max(z['origin_balance_relative_residual']) for z in metadata.values()))
    (case/'results_analysis/wrbm_static_scale_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    summary['wrbm']['static_load_scale_check'] = result['status']
    summary['wrbm']['static_validation_relative_difference'] = result['relative_difference']
    summary_path.write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    return result


def validate_physical_gaf(directory):
    """Validate a projected native data package without touching the blind fit split."""
    directory=Path(directory); data=np.load(directory/'physical_gaf.npz')
    require(data['Q'].shape==(28,18,22),'Expected 28 physical 18-by-22 samples.')
    zero=data['Q0']
    error=float(np.linalg.norm(zero[:,-1]-zero[:,4])/max(np.linalg.norm(zero[:,4]),1e-30))
    require(error<1e-10,'Near-zero native gust/alpha panel mapping does not close.')
    counts={role:int(np.sum(data['roles']==role)) for role in ('train','holdout','final_blind')}
    require(counts==dict(train=20,holdout=4,final_blind=4),'Unexpected frozen frequency split.')
    causal=bool(data['is_causal_gust_reference'].item()) if 'is_causal_gust_reference' in data else True
    result=dict(status='PASS',shape=list(data['Q'].shape),gust_static_relative_error=error,
       gust_static_tolerance=1e-10,tolerance_basis='Analytic rigid downwash on native j-set and three even static anchors',
       control_downwash_identity_error=float(data['control_identity_error']),split_counts=counts,
       x_ref_basic_m=float(data['x_ref_basic_m']) if 'x_ref_basic_m' in data else 0.,
       is_causal_gust_reference=causal,final_blind_fit_evaluations=0)
    (directory/'physical_gaf_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def aligned_smoke(config,mach,subdivision):
    from Nastran.ch5_rt_ase.aero_gaf import read_panel_geometry,exact_rigid_downwash,physical_gust_column,validate_export
    case=Path(config['m2_output_dir'])/'M00_ref_S'
    directory=case/f'aligned_smoke_sub{subdivision}_Ma{str(mach).replace(".","p")}'
    plan=json.loads((directory/'frequency_plan.json').read_text());cref=plan['cref_m']
    p=projection(config,'M00_ref_S',directory)
    geometry=read_panel_geometry(dict(config,source_case=str(case)),subdivision)
    read=chapter4_module(config,'ch4_aero_static').read_op4_numpy
    matrices=read(directory/'gaf_001.op4');validate_export(matrices['QHH'],matrices['QHJ'],geometry['box_ids'])
    q,panel=physical_sample(matrices['QHH'],matrices['QHJ'],p['transform'],p['control'])
    points=geometry['points_dlm' if mach==.6 else 'points_zona51']
    cg=loadmat(case/'results_analysis/modal_basis.mat')['cg_basic_m'].ravel()
    exact=panel@exact_rigid_downwash(points,geometry['normals'],cg,cref,1e-6)
    rigid_error=float(np.linalg.norm(exact-q[:,:6])/np.linalg.norm(exact))
    q[:,:6]=exact
    gust=physical_gust_column(panel,points,geometry['normals'],1e-6,cref,config['gust']['x_ref_basic_m'])
    components={}
    for label in sorted(set(geometry['components'])):
        rows=geometry['components']==label
        local=panel[:,rows]*geometry['normals'][rows,2]
        components[str(label)]=dict(max_abs_column=float(abs(local).max()),
            generalized_static_force=local.sum(axis=1).real.tolist())
    np.savez_compressed(directory/'smoke_physical.npz',Q=np.c_[q,gust],QHJ=panel)
    result=dict(status='PASS' if rigid_error<1e-6 else 'FAIL',mach=mach,subdivision=subdivision,
        box_count=len(geometry['box_ids']),rigid_projection_error=rigid_error,components=components,
        rigid_cross_Mz_theta=float(q[5,4].real),rigid_cross_My_psi=float(q[4,5].real))
    (directory/'smoke_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def validate_smoke(config):
    from Nastran.ch5_rt_ase.aero_gaf import read_panel_geometry,validate_export,validate_gust_static
    directory=Path(config['m2_output_dir'])/'M00_ref_S/export_smoke'
    p=projection(config,'M00_ref_S',directory)
    read=chapter4_module(config,'ch4_aero_static').read_op4_numpy
    matrices=read(directory/'gaf_001.op4'); geometry=read_panel_geometry(config)
    validate_export(matrices['QHH'],matrices['QHJ'],geometry['box_ids'])
    q,panel=physical_sample(matrices['QHH'],matrices['QHJ'],p['transform'],p['control'])
    error=validate_gust_static(panel.real,geometry['points_dlm'],geometry['normals'],
             float(read_bdf_no_xref(Path(config['source_case'])/'aero_sub3/aero.bdf',punch=True).aeros.cref),
             q[:,4].real,tolerance=1e-8)
    predicted=panel@(geometry['D1JE_dlm']+1j*1e-6*geometry['D2JE_dlm'])
    control_error=float(np.linalg.norm(predicted-q[:,18:])/np.linalg.norm(q[:,18:]))
    require(control_error<1e-8,'Native EPOINT/downwash identity failed.')
    result=dict(status='PASS',native_layout='QHJ[j,h]',QHH_shape=list(matrices['QHH'].shape),
        QHJ_shape=list(matrices['QHJ'].shape),projected_shape=list(q.shape),
        static_unit_alpha_relative_error=error,static_identity_tolerance=1e-8,
        tolerance_reason='Native near-zero panel limit and physical rigid subspace mapping precision',
        physical_basis_alignment_error=p['alignment_relative_error'],control_downwash_relative_error=control_error)
    (directory/'smoke_validation.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    return result


def main(argv=None):
    from Nastran.ch5_rt_ase.pilot_runner import CASES,configure_scratch
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--case',choices=CASES,action='append',dest='cases')
    parser.add_argument('--subdivision',type=int,choices=[3,4,5,6,7,8],default=None)
    parser.add_argument('--mach',type=float,choices=[.6,1.4,4.],action='append',dest='machs')
    parser.add_argument('--stage',choices=['modal','gaf','piston','static','smoke'],required=True)
    args=parser.parse_args(argv); c=load_config(args.config); configure_scratch(c)
    root=Path(c['m2_output_dir']); results=[]
    if args.stage=='smoke':
        result=[aligned_smoke(c,m,args.subdivision or c['aero']['subdivision']) for m in (args.machs or [.6,1.4])]
        print(json.dumps(result,indent=2)); return 0 if all(r['status']=='PASS' for r in result) else 2
    for name in (args.cases or CASES):
        if args.stage=='modal':
            s=modal_postprocess(c,name)
            results.append(dict(case=name,status=s['basis_status']))
        elif args.stage=='gaf':
            for folder in sorted((root/name).glob('gaf_sub*_Ma*')):
                if args.subdivision is not None and not folder.name.startswith('gaf_sub'+str(args.subdivision)+'_'):continue
                if args.machs and float(folder.name.split('Ma')[-1].replace('p','.')) not in args.machs:continue
                native_samples(c,name,folder)
                results.append(dict(case=name,condition=folder.name,**validate_physical_gaf(folder)))
        elif args.stage=='static':
            results.append(dict(case=name,**static_scale_check(c,name)))
        else:
            machs=[8.,12.] if name in CASES[:2] else ([8.] if name.endswith('Ma8p0') else [12.] if name.endswith('Ma12p0') else [])
            for mach in machs:
                s=piston_samples(c,name,mach)
                results.append(dict(case=name,mach=mach,status='PASS',static_identity_error=s['static_identity_error'],
                                    gust_static_identity_error=s['gust_static_identity_error']))
    print(json.dumps(results,indent=2))
    return 0 if results and all(r['status']=='PASS' for r in results) else 2


if __name__=='__main__':
    raise SystemExit(main())
