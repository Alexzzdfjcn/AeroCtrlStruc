"""Reconstruct, fit and qualify this task's native single-point ASE model."""

import math

import numpy as np
from scipy.io import savemat
from scipy.optimize import linear_sum_assignment

from Nastran import ase_ma4_1g_state as state
from Nastran import ase_ma4_1g_pole_repair as repair
from Nastran import ase_single_point_resolution as reconstruction
from Nastran import ase_time_scaled_analysis as qualification
from Nastran import current_flutter as native
from Nastran import wide_mach_native as export
from Nastran.ase_validation import printed_precision
from Nastran.current_structure_ase import SCALE
from Nastran.current_structure_flight import flight_state
from Nastran.flutter_search import read_f06_roots,read_pk_modal_vectors_f06,root_classification
from Nastran.flutter_speed import read_native_basis
from Nastran.rfa_conversion import realization_closure
from Nastran.roger_rfa import realize
from Nastran.structure_native import native_mass_properties_f06


IMU_GRID=11031272


def relative(actual,expected):
    return float(np.linalg.norm(np.asarray(actual)-expected)/max(np.linalg.norm(expected),1e-30))


def native_roots(directory,point,mass,*,scale=SCALE):
    path=directory/'main_sol145.f06';points={1:point};rho=point['density_kg_m3']
    rows=read_f06_roots(path,rho,points=points)
    vectors=[v for v in read_pk_modal_vectors_f06(path) if v['subcase']==1]
    native.require(len(rows)==len(vectors)==50,'Expected 50 current native PK summary vectors.')
    costs=np.array([[abs(complex(r['eigenvalue_real'],abs(r['eigenvalue_imag']))-v['eigenvalue'])
                    for v in vectors] for r in rows])
    roots=[]
    for i,j in zip(*linear_sum_assignment(costs)):
        original=rows[i];root=qualification.to_si(original,scale)
        pole=complex(original['eigenvalue_real'],abs(original['eigenvalue_imag']))
        native.require(costs[i,j]<=max(.001,.001*abs(pole)),'Native PK root/vector association failed.')
        coordinate=vectors[j]['coordinates'];weighted=np.sqrt(np.diag(mass))*coordinate
        weighted/=np.linalg.norm(weighted);rb=float(np.sum(abs(weighted[:6])**2))
        root.update(coordinates=coordinate,matching_vector=weighted,P_RB=rb,P_EL=1-rb,
            root_class=root_classification(1-rb,root['root_type']=='oscillatory'),
            summary_origin='FLUTTER_SUMMARY',vector_origin='NATIVE_F06_CURRENT_PK_BASIS',
            print_uncertainty_real_per_s=(abs(pole.real-vectors[j]['eigenvalue'].real)
                +printed_precision(vectors[j]['eigenvalue_tokens'][0]))/scale,
            print_uncertainty_imag_per_s=(abs(pole.imag-vectors[j]['eigenvalue'].imag)
                +printed_precision(vectors[j]['eigenvalue_tokens'][1]))/scale)
        roots.append(root)
    for i,r in enumerate(native.remaining_real_roots(path,points,rho),1):
        roots.append(dict(subcase=1,branch=f'LESS_{i}',root_type='real',root_class='UNCLASSIFIED_REAL',
            eigenvalue_real=r['sigma']/scale,eigenvalue_imag=0.,frequency_hz=0.,nastran_damping_g=None,
            summary_origin='LESS_CRITICAL_REAL_ROOTS',vector_origin='NOT_REPORTED'))
    native.require(sum(2 if r['root_type']=='oscillatory' else 1 for r in roots)==100,
                   'Native summary does not account for all 100 structural poles.')
    raw=export.read_matrices(directory/'native_pk_vectors.op4')['KXHH']
    bxhh=repair.read_bxhh(path)
    native.require(raw.shape==(50,len(bxhh)) and np.iscomplexobj(raw),'Incomplete double-precision KXHH.')
    by_branch={r['branch']:r for r in roots if isinstance(r['branch'],int)}
    for j,r in enumerate(bxhh):
        root=by_branch[r['point']]
        pole=complex(r['real'],abs(r['imag']))/scale
        expected=complex(root['eigenvalue_real'],abs(root['eigenvalue_imag']))
        native.require(abs(pole-expected)<=max(1e-8,2e-5*abs(expected)),'BXHH / PK summary mismatch.')
        vector=np.sqrt(np.diag(mass))*raw[:,j];vector/=np.linalg.norm(vector)
        agreement=float(abs(np.vdot(root['matching_vector'],vector))**2)
        native.require(root['root_type']!='oscillatory' or agreement>=.9999,'KXHH / F06 coordinate mismatch.')
        rb=float(np.sum(abs(vector[:6])**2))
        root.update(coordinates=raw[:,j],matching_vector=vector,vector_origin='NATIVE_KXHH_CURRENT_PK_BASIS',
                    native_kxhh_column=j+1,f06_vector_mac=agreement,P_RB=rb,P_EL=1-rb,
                    root_class=root_classification(1-rb,root['root_type']=='oscillatory'))
    return roots


def physical_mapping(inputs,directory,mass,stiffness,analysis):
    """Use disjoint physical GRID samples; do not infer a native d-set ordering."""
    basis=inputs['basis'];train,test=reconstruction.select_grids(basis)
    x,y,z,sensor,counts=reconstruction.native_vectors(directory,train,test,np.eye(50),sensor_grid=IMU_GRID)
    phi=reconstruction.physical_basis(basis,train);holdout=reconstruction.physical_basis(basis,test)
    projected=np.linalg.pinv(phi,rcond=1e-10)@y
    transform,info=reconstruction.fit_transform(x,projected)
    info['training']=reconstruction.validate_reconstruction(phi,transform,x,y,'训练节点')
    info['holdout']=reconstruction.validate_reconstruction(holdout,transform,x,z,'留出节点')
    nodes={int(n):i for i,(n,kind) in enumerate(basis.node_gridtype) if kind==1}
    model=inputs['model'];native.require(IMU_GRID in nodes and model.nodes[IMU_GRID].cd==0,'IMU GRID/CD unavailable.')
    support=[e.eid for e in model.elements.values() if e.type=='CBEAM' and IMU_GRID in e.node_ids]
    native.require(support,'Provisional IMU is not supported by a physical beam.')
    imu=np.asarray(basis.data[:,nodes[IMU_GRID],:],dtype=float).T@transform
    sensor_error=relative(imu@x,sensor)
    native.require(sensor_error<=1e-3,'Independent IMU native-shape reconstruction failed.')
    expected=np.diag([r['eigenvalue'] for r in inputs['modes']])
    mass_error=relative(transform.T@transform,mass)
    stiffness_error=relative(transform.T@expected@transform,stiffness)
    leakage=float(np.linalg.norm(transform[6:,:6]))
    native.require(mass_error<=1e-5 and stiffness_error<=1e-5 and leakage<=1e-3,
                   'SOL103 / native PK physical matrices or rigid subspace differ.')
    info.update(status='PASS',native_vectors=counts,imu_grid=IMU_GRID,
        imu_xyz_m=model.nodes[IMU_GRID].xyz.tolist(),supporting_cbeam_ids=support,
        sensor_status='PROVISIONAL_BEAM_GRID_NOT_MEASURED_HARDWARE',sensor_reconstruction_error=sensor_error,
        mass_relative_error=mass_error,stiffness_relative_error=stiffness_error,rigid_elastic_basis_leakage=leakage)
    np.savez_compressed(analysis/'basis_and_sensor_mapping.npz',sol103_from_pk=transform,
        imu_displacement_rotation_per_pk_coordinate=imu,imu_grid=IMU_GRID)
    state.write_rows(analysis/'sensor_mapping.csv',[dict(native_mode=i+1,
        pitch_angle_rad_per_modal_coordinate=imu[4,i],basic_z_m_per_modal_coordinate=imu[2,i]) for i in range(50)])
    return imu[4],imu[2],info


def state_indices(nlag):
    rows=[dict(index=i+1,state='modal_displacement',mode=i+1,units='MASS_MODAL_COORDINATE') for i in range(50)]
    rows +=[dict(index=51+i,state='modal_velocity',mode=i+1,units='MASS_MODAL_COORDINATE/s') for i in range(50)]
    rows +=[dict(index=101+j*50+i,state='aerodynamic_force_lag',mode=i+1,lag=j+1,
                units='GENERALIZED_FORCE_PER_PA') for j in range(nlag) for i in range(50)]
    count=102+50*nlag
    rows +=[dict(index=count-1,state='elevator_angle_increment',units='rad'),
            dict(index=count,state='elevator_rate',units='rad/s')]
    return rows


def unit_diagnostics(root,k,qhh,mass,stiffness,phi,reference,flight,tau,reference_roots):
    """Read the actual equivalent-unit probes; never resubmit them here."""
    parent=root/'ase_native';pressure=flight['dynamic_pressure_pa']
    names=[('pk_reference',100.),('pk_operator_replay',100.),('pk_operator_replay_si',1.),
           ('pk_operator_replay_time10',10.)]
    if reference.name not in {n for n,_ in names}:names.append((reference.name,10.))
    expected_oscillatory=sum(r['root_type']=='oscillatory' for r in reference_roots)
    records=[]
    for name,scale in names:
        directory=parent/name
        if not (directory/'native_pk_vectors.op4').is_file():
            records.append(dict(case=name,time_unit_seconds=scale,status='NOT_RUN'));continue
        try:
            native.completed(directory,'main_sol145')
            native_phi,native_mass,native_k=read_native_basis(directory/'native_basis.op4',50)
            errors=(relative(native_phi,phi),relative(native_mass,mass),relative(native_k/scale**2,stiffness))
            point=dict(mach=4.,density_kg_m3=flight['density_kg_m3'],velocity_m_s=flight['velocity_m_s']*scale,
                       dynamic_pressure_pa=pressure*scale**2)
            roots=native_roots(directory,point,mass,scale=scale)
            low=qualification.low_frequency_force_residuals(roots,k,qhh,mass,stiffness,pressure,tau)
            real=qualification.near_zero_real_force_residuals(roots,k,qhh,mass,stiffness,pressure,tau)
            operators,operator_info=state.pk_table_comparison(dict(case=directory),k,qhh,roots,mass,stiffness,pressure,tau)
            complex_count=sum(r['root_type']=='oscillatory' for r in roots)
            passed=(max(errors)<=1e-12 and complex_count==expected_oscillatory and operator_info['status']=='PASS'
                    and all(r['status']=='PASS' for r in low) and all(r['status']=='PASS' for r in real))
            records.append(dict(case=name,time_unit_seconds=scale,native_poles=sum(
                2 if r['root_type']=='oscillatory' else 1 for r in roots),oscillatory_representatives=complex_count,
                real_representatives=len(roots)-complex_count,
                minimum_oscillatory_frequency_hz=min((r['frequency_hz'] for r in roots if r['root_type']=='oscillatory'),default=None),
                max_near_zero_real_force_residual=max((r['force_scaled_residual'] for r in real),default=0.),
                max_low_oscillatory_force_residual=max((r['force_scaled_residual'] for r in low),default=0.),
                max_physical_basis_matrix_difference=max(errors),operator_status=operator_info['status'],
                status='PASS' if passed else 'NOT_ADOPTED',
                reason='' if passed else 'ROOT_CLASSIFICATION_LOSS' if complex_count!=expected_oscillatory else 'OPERATOR_OR_FORCE_RESIDUAL'))
            if name=='pk_reference':
                state.write_rows(root/'results_analysis/original_export_root_operator_comparison.csv',operators)
        except (ValueError,OSError,KeyError) as exc:
            records.append(dict(case=name,time_unit_seconds=scale,status='UNRESOLVED',reason=str(exc)))
    state.write_rows(root/'results_analysis/numerical_time_unit_check.csv',records)
    return records


def analyze(config,root,inputs,trim,prepared):
    analysis=root/'results_analysis';directory=prepared['directory']/'pk_reference'
    result=dict(status='ANALYSIS_RUNNING',validated=False,native_status='PASS',rfa_fit_status='NOT_RUN',
                native_pole_status='NOT_RUN',sensor_status='NOT_RUN')
    try:
        phi,mass,scaled_stiffness=read_native_basis(directory/'native_basis.op4',50)
        stiffness=scaled_stiffness/SCALE**2;damping=np.zeros_like(mass)
        native.require(np.allclose(mass,np.eye(50),atol=1e-5),'Invalid native MASS normalization.')
        normal=native.read_modal_eigenvalues_f06(directory/'main_sol145.f06')
        native.require(list(normal)==list(range(1,51)) and np.allclose(np.diag(scaled_stiffness)[6:],
            [normal[i]['eigenvalue'] for i in range(7,51)],rtol=2e-6,atol=1e-6),'Native elastic modal stiffness table mismatch.')
        state.write_rows(analysis/'rigid_modal_stiffness.csv',[dict(native_mode=i+1,
            native_eigenvalue_per_s2=normal[i+1]['eigenvalue']/SCALE**2,
            native_khh_per_s2=stiffness[i,i],native_printed_frequency_hz=normal[i+1]['frequency_hz']/SCALE,
            sign_differs=bool(np.sign(normal[i+1]['eigenvalue'])!=np.sign(stiffness[i,i])),
            handling='RETAINED_NATIVE_NOT_ZEROED') for i in range(6)])
        props=native_mass_properties_f06(directory/'main_sol145.f06')
        for key in ('mass_kg','cg_m','inertia_cg_kg_m2'):
            native.require(np.allclose(props[key],inputs['native_mass'][key],rtol=2e-6,atol=2e-6),
                           'SOL145 / SOL103 native mass convention mismatch: '+key)
        ks=prepared['ks']
        index=export.matrix_index(directory,4.,ks)
        qhh=np.stack([export.read_matrices(r['native_file'])['QHH'] for r in index])
        native.require(qhh.shape==(91,50,50),'Incomplete raw current PK-basis GAF.')
        qdelta,projection,control_index,control_info=export.control_gaf(
            prepared['directory']/'control_export',4.,ks,phi,qhh,prepared['downwash'],reference_stiffness=scaled_stiffness)
        np.savez_compressed(analysis/'native_generalized_aerodynamics.npz',k=ks,Qhh=qhh,Qhdelta=qdelta,
            mass=mass,stiffness=stiffness,**projection)
        state.write_rows(analysis/'native_frequency_index.csv',index)
        reference=prepared.get('root_reference_dir',directory)
        reference_scale=prepared.get('root_reference_scale',SCALE)
        point=dict(prepared['point'],velocity_m_s=prepared['point']['velocity_m_s']*reference_scale/SCALE,
                   dynamic_pressure_pa=prepared['point']['dynamic_pressure_pa']*(reference_scale/SCALE)**2)
        if reference!=directory:
            actual_phi,actual_m,actual_k=read_native_basis(reference/'native_basis.op4',50)
            require_errors=dict(physical_basis=relative(actual_phi,phi),mass=relative(actual_m,mass),
                                stiffness=relative(actual_k/reference_scale**2,stiffness))
            native.require(all(x<=1e-12 for x in require_errors.values()),'Imported PK basis differs from the exported GAF basis.')
            result['replay_basis_check']=require_errors
        roots=native_roots(reference,point,mass,scale=reference_scale)
        state.write_rows(analysis/'native_root_inventory.csv',repair._root_rows(roots))
        state.write_rows(analysis/'native_root_participation.csv',[dict(branch=r['branch'],root_class=r['root_class'],
            eigenvalue_real_per_s=r['eigenvalue_real'],eigenvalue_imag_per_s=r['eigenvalue_imag'],
            P_RB=r.get('P_RB'),P_EL=r.get('P_EL'),vector_origin=r['vector_origin']) for r in roots])
        if reference!=directory:
            original_gyro,original_displacement,_=physical_mapping(inputs,directory,mass,stiffness,analysis)
        gyro,displacement,physical=physical_mapping(inputs,reference,mass,stiffness,analysis)
        if reference!=directory:
            sensor_check=dict(pitch=relative(gyro,original_gyro),normal=relative(displacement,original_displacement))
            native.require(all(x<=1e-3 for x in sensor_check.values()),'Replay physical sensor basis changed relative to raw GAF basis.')
            result['replay_physical_sensor_check']=sensor_check
        result.update(control_projection=control_info,physical_basis=physical,sensor_status=physical['sensor_status'])
        flight=flight_state();pressure=flight['dynamic_pressure_pa'];tau=inputs['aero'].aeros.cref/(2*flight['velocity_m_s'])
        operator,operator_info=state.pk_table_comparison(dict(case=reference),ks,qhh,roots,mass,stiffness,pressure,tau)
        state.write_rows(analysis/'native_operator_audit.csv',operator)
        result['numerical_time_unit_check']=unit_diagnostics(root,ks,qhh,mass,stiffness,phi,reference,flight,tau,roots)
        modes={int(r['mode']):r for r in inputs['modes']}
        indices,high=state.frequency_band(ks,modes,roots,tau)
        waves=ks[indices];samples=np.concatenate((qhh[indices],qdelta[indices,:,None]),axis=2)
        counts=config.current_structure_15km_ase['lag_count_candidates']
        _,candidates,roles,fits,points=state.fit_candidates(waves,samples,counts)
        state.write_rows(analysis/'rfa_frequency_roles.csv',roles)
        state.write_rows(analysis/'rfa_fit_summary.csv',fits)
        state.write_rows(analysis/'rfa_frequency_residual.csv',points)
        state.write_rows(analysis/'rfa_optimization.csv',[r for c in candidates for r in c.get('optimizer_history',[])])
        params=dict(omega_rad_s=2*math.pi*20.,damping_ratio=.7,dc_gain=1.)
        eligible=[c for c in candidates if c['coefficients'] is not None and c.get('selection_pass')]
        if not eligible:eligible=[c for c in candidates if c['coefficients'] is not None]
        for c in eligible:
            try:
                a,b,effective,info=realize(mass,damping,stiffness,c['coefficients'],c['beta'],pressure,tau,params)
                _,closure=realization_closure(a,b,effective,mass,damping,stiffness,c['coefficients'],c['beta'],
                    waves[[max(3,len(waves)//4),len(waves)//2,len(waves)-2]],pressure,tau,params)
                data=dict(A=a,B=b,mass=mass,stiffness=stiffness,k=waves,native_Q=samples,
                          dynamic_pressure_pa=pressure,tau_s=tau)
                comparisons,additional,subspace,matched,numerical=qualification.compare(roots,data,params)
                for row in comparisons+additional:row['case']='Ma4_15km'
                low=qualification.low_frequency_force_residuals(roots,ks,qhh,mass,stiffness,pressure,tau)
                real=qualification.near_zero_real_force_residuals(roots,ks,qhh,mass,stiffness,pressure,tau)
                clusters=qualification.near_repeated_subspaces(roots,comparisons,numerical)
                pole_ok=bool(matched and operator_info['status']=='PASS' and all(r['status']=='PASS' for r in low)
                    and all(r['status'] in ('PASS','PASS_WITH_FINITE_K_SENSITIVITY') for r in real)
                    and all(r['status']=='PASS' for r in clusters))
                c.update(mass_pass=info['condition_number']<=1e8 and info['linear_solve_relative_residual']<=1e-10,
                    closure_pass=all(r['status']=='PASS' for r in closure),poles_pass=pole_ok,
                    matched_count=sum(r['status']=='PASS' for r in comparisons),
                    realization=(data,effective,info,closure,comparisons,additional,subspace,numerical,low,real,clusters))
                print(f'Current ASE Roger {c["count"]}: mass={c["mass_pass"]}, closure={c["closure_pass"]}, '
                      f'pole={pole_ok}, matched={c["matched_count"]}',flush=True)
            except (ValueError,np.linalg.LinAlgError) as exc:c.update(error=str(exc),poles_pass=False)
        viable=[c for c in eligible if 'realization' in c]
        complete=[c for c in viable if c.get('selection_pass') and c['mass_pass'] and c['closure_pass'] and c['poles_pass']]
        selected=complete[0] if complete else max(viable,key=lambda c:(bool(c.get('selection_pass')),
            c['mass_pass'],c['closure_pass'],c['matched_count'],-c['count'])) if viable else None
        native.require(selected is not None,'No Roger candidate can be realized; preserve native matrices.')
        blind_ok,blind_fits,blind_points=state.blind_audit(waves,samples,selected,counts)
        fits +=[dict(lag_count=selected['count'],**r) for r in blind_fits]
        points +=[dict(lag_count=selected['count'],**r) for r in blind_points]
        state.write_rows(analysis/'rfa_fit_summary.csv',fits);state.write_rows(analysis/'rfa_frequency_residual.csv',points)
        state.write_rows(analysis/'rfa_candidates.csv',[dict(lag_count=c['count'],
            selection_pass=c.get('selection_pass',False),blind_pass=blind_ok if c is selected else 'NOT_USED',
            mass_pass=c.get('mass_pass','NOT_RUN'),closure_pass=c.get('closure_pass','NOT_RUN'),
            native_poles_pass=c.get('poles_pass','NOT_RUN'),matched_count=c.get('matched_count',0),
            worst_gate_ratio=c['worst_gate_ratio'],scaled_condition=c['info']['scaled_condition'],
            beta=';'.join(str(x) for x in c['beta']),error=c.get('error','')) for c in candidates])
        data,effective,info,closure,comparisons,additional,subspace,numerical,low,real,clusters=selected['realization']
        c,d=state.outputs(data['A'],data['B'],gyro,displacement)
        native.require(all(np.isfinite(x).all() for x in (data['A'],data['B'],c,d)),
                       'Nonfinite state-space matrix or output map.')
        passed=bool(selected.get('selection_pass') and blind_ok and selected['mass_pass']
                    and selected['closure_pass'] and selected['poles_pass'])
        finite=any(r['status']=='PASS_WITH_FINITE_K_SENSITIVITY' for r in real)
        qualification_label='FINITE_K_SENSITIVITY' if finite else 'NONE'
        data.update(C=c,D=d,damping=damping,effective_mass=effective,coefficients=selected['coefficients'],
            beta=selected['beta'],validated=np.array(passed),validation_qualification=np.asarray(qualification_label),
            trim_alpha_rad=trim['values']['ANGLEA'],trim_elevator_rad=trim['values']['ELEV'],
            physical_time_unit_seconds=1.,native_time_unit_seconds=reference_scale,
            native_gaf_time_unit_seconds=SCALE,native_reference_time_unit_seconds=reference_scale)
        stem='ase_state_space' if passed else 'ase_state_space_candidate'
        np.savez_compressed(analysis/(stem+'.npz'),**data)
        savemat(analysis/(stem+'.mat'),{key:data[key] for key in ('A','B','C','D','validated',
            'validation_qualification','trim_alpha_rad','trim_elevator_rad','dynamic_pressure_pa','tau_s')})
        if passed:
            for name in ('ase_state_space_candidate.npz','ase_state_space_candidate.mat'):
                p=analysis/name
                native.require(not p.is_symlink() and p.resolve().parent==analysis.resolve(),'Unsafe candidate ASE output path.')
                if p.is_file():p.unlink()
        for name,rows in [('realization_closure',closure),('native_pole_comparison',comparisons),
            ('additional_state_poles',additional),('native_real_subspaces',subspace),
            ('low_frequency_force_residuals',low),('near_zero_real_force_residuals',real),
            ('near_repeated_subspaces',clusters),('state_index',state_indices(selected['count']))]:
            state.write_rows(analysis/(name+'.csv'),rows)
        state.write_rows(analysis/'state_space_poles.csv',[{key:r[key] for key in ('index','eigenvalue_real',
            'eigenvalue_imag','frequency_hz','g','root_type','root_class','P_RB','P_EL')} for r in numerical])
        state.write_rows(analysis/'input_output_index.csv',[
            dict(kind='INPUT',index=1,name='elevator_command_increment',units='rad'),
            dict(kind='OUTPUT',index=1,name='provisional_IMU_pitch_rate',units='rad/s'),
            dict(kind='OUTPUT',index=2,name='provisional_IMU_BASIC_Z_acceleration',units='m/s2'),
            dict(kind='OUTPUT',index=3,name='elevator_angle_increment',units='rad'),
            dict(kind='OUTPUT',index=4,name='elevator_rate',units='rad/s')])
        result.update(status=('ASE_VALIDATED_WITH_FINITE_K_SENSITIVITY' if finite else 'ASE_VALIDATED')
            if passed else 'ASE_UNRESOLVED',validated=passed,state_count=len(data['A']),
            rfa_fit_status='PASS' if selected.get('selection_pass') and blind_ok else 'FAIL',
            effective_mass_status='PASS' if selected['mass_pass'] else 'FAIL',effective_mass=info,
            realization_closure_status='PASS' if selected['closure_pass'] else 'FAIL',
            native_pole_status=('PASS_WITH_FINITE_K_SENSITIVITY' if finite else 'PASS') if selected['poles_pass'] else 'UNRESOLVED',
            selected_lag_count=selected['count'],sample_count=len(waves),band_k_min=float(waves[0]),
            band_k_max=float(waves[-1]),required_k_max=float(high),operator_audit=operator_info,
            native_pole_count=sum(2 if r['root_type']=='oscillatory' else 1 for r in roots),
            native_representative_count=len(roots),
            matched_count=selected['matched_count'],validation_qualification=qualification_label,
            state_space_file=str(analysis/(stem+'.npz')),matlab_file=str(analysis/(stem+'.mat')),
            actuator_status='VERIFICATION_ONLY_20_HZ_ZETA_0P7_GAIN_1',
            reference_equilibrium_scope='VERTICAL_FORCE_AND_PITCH_MOMENT_ONLY',
            trim_symmetry_status=trim['symmetry_status'],
            full_flight_or_closed_loop_validation='NOT_PERFORMED',
            native_max_real_per_s=max(r['eigenvalue_real'] for r in roots),
            positive_native_roots=[dict(branch=r['branch'],root_class=r['root_class'],
                real_per_s=r['eigenvalue_real'],imag_per_s=r['eigenvalue_imag'],P_RB=r.get('P_RB'),P_EL=r.get('P_EL'))
                for r in roots if r['eigenvalue_real']>0],
            rigid_modal_stiffness_per_s2=np.diag(stiffness)[:6].tolist(),
            state_max_real_per_s=max(r['eigenvalue_real'] for r in numerical),
            open_loop_status='NOT_ASYMPTOTICALLY_STABLE' if any(r['eigenvalue_real']>0 for r in roots)
                else 'NO_POSITIVE_NATIVE_ROOT_REPORTED',
            mesh_convergence='NOT_RUN',modal_count_convergence='NOT_RUN',tolerance_convergence='NOT_RUN')
        if not passed:
            result['error']='Unresolved qualification: '+', '.join(k for k in ('rfa_fit_status',
                'effective_mass_status','realization_closure_status','native_pole_status') if result[k]!='PASS')
    except (ValueError,OSError,KeyError,np.linalg.LinAlgError) as exc:
        result.update(status='ASE_UNRESOLVED',validated=False,error=str(exc))
    if not result['validated']:
        native.require(analysis.resolve().parent==root.resolve(),'Public ASE output directory escapes this task.')
        for name in ('ase_state_space.npz','ase_state_space.mat'):
            p=analysis/name
            native.require(p.resolve().parent==analysis.resolve() and not p.is_symlink(),'Unsafe state-space output path.')
            if p.is_file():p.unlink()
    return result
