"""Joint three-control/gust Minimum-State fitting and proper state realization.

Shared rank-one residues implement NASA TP-2776's alternating linear problems.
External A2 is constrained to zero so physical velocity has a proper realization.
"""
from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.optimize import least_squares

from Nastran.ch5_rt_ase.config import require
from Nastran.minimum_state import evaluate as evaluate_hc


def gust_evaluate(model,p):
    p=np.atleast_1d(p)
    return np.array([model['Dg']+model['Cg']@np.linalg.solve(z*np.eye(len(model['Ag']))-model['Ag'],model['Bg']) for z in p])


def gust_out_of_band_audit(model,k_max,ratio_limit=2.,dg_limit=2.):
    """Verify causal gust transfer remains bounded well above the native k band."""
    k_max=float(k_max)
    require(k_max>0,'Positive k_max required for gust out-of-band audit.')
    ag,bg,cg,dg=model['Ag'],model['Bg'],model['Cg'],model['Dg']
    eigs,vecs=np.linalg.eig(ag)
    max_real=float(np.max(eigs.real))
    ks_in=np.geomspace(1e-5,k_max,400)
    ks_out=np.geomspace(1e-5,100.*k_max,1200)
    if np.linalg.cond(vecs)<1e10:
        cb=cg@vecs
        vb=np.linalg.solve(vecs,bg).ravel()
        qin=dg.T+(1./(1j*ks_in[:,None]-eigs[None,:])*vb[None,:])@cb.T
        qout=dg.T+(1./(1j*ks_out[:,None]-eigs[None,:])*vb[None,:])@cb.T
    else:
        qin=gust_evaluate(model,1j*ks_in)[:,:,0]
        qout=gust_evaluate(model,1j*ks_out)[:,:,0]
    in_max=float(np.max(np.linalg.norm(qin,axis=1)))
    out_max=float(np.max(np.linalg.norm(qout,axis=1)))
    dg_norm=float(np.linalg.norm(dg))
    scale=max(in_max,1e-30)
    out_ratio=out_max/scale
    dg_ratio=dg_norm/scale
    bounded=bool(max_real<0 and out_ratio<=ratio_limit and dg_ratio<=dg_limit)
    return dict(in_band_max_norm=in_max,broadband_max_norm=out_max,out_of_band_ratio=out_ratio,
                Dg_frobenius_norm=dg_norm,Dg_to_in_band_ratio=dg_ratio,max_pole_real=max_real,
                ratio_limit=ratio_limit,dg_limit=dg_limit,bounded=bounded)


def evaluate(model,p):
    q=evaluate_hc(model,p)
    if 'Ag' in model:
        q[:,:,-1:]=gust_evaluate(model,p)
    return q


def fit_gust_cascade(k,values,zero,complex_blocks,decay_scale=.3,ridge=0.,frequency_scale=1.):
    """Conditioned real all-pass cascade basis with stable conjugate diagonal blocks."""
    k=np.asarray(k);p=1j*k;upper=float(max(k));count=complex_blocks
    blocks=[np.array([[-upper*.5]]),np.array([[-upper*2.]])]
    inputs=[np.array([[1.]]),np.array([[1.]])]
    outputs=[np.array([[-upper]]),np.array([[-4*upper]])]
    for frequency in np.linspace(upper/(count+1),upper,count)*frequency_scale:
        decay=upper*decay_scale
        blocks.append(np.array([[-decay,-frequency],[frequency,-decay]]))
        inputs.append(np.array([[1.],[0.]]))
        outputs.append(np.array([[-4*decay,4*decay*decay/frequency]]))
    A=np.zeros((0,0));B=np.zeros((0,1));through=np.zeros((1,0))
    for block,drive,output in zip(blocks,inputs,outputs):
        n=len(A);r=len(block)
        A=np.block([[A,np.zeros((n,r))],[drive@through,block]])
        B=np.r_[B,drive];through=np.c_[through,output]
    through_value=np.ones(len(p),complex);through_zero=1.;columns=[];zeros=[]
    for block,drive,output in zip(blocks,inputs,outputs):
        if len(block)==1:
            a=-block[0,0];local=(1/(p+a))[:,None];local0=np.array([1/a])
        else:
            a=-block[0,0];b=block[1,0];den=(p+a)**2+b*b
            local=np.c_[(p+a)/den,b/den];local0=np.array([a,b])/(a*a+b*b)
        columns.append(local*through_value[:,None]);zeros.extend(local0*through_zero)
        through_value*=1+(local@output.T).ravel();through_zero*=(1+output@local0).item()
    phi=np.column_stack(columns);phi0=np.array(zeros)
    design=phi-phi0[None,:]
    target=np.asarray(values).reshape(len(k),-1)-np.asarray(zero).reshape(1,-1)
    matrix=np.r_[design.real,design.imag];rhs=np.r_[target.real,target.imag]
    if ridge:
        u,s,v=np.linalg.svd(matrix,full_matrices=False)
        coefficient=(v.T@((s/(s*s+(ridge*s[0])**2))[:,None]*(u.T@rhs))).T
    else:
        coefficient=np.linalg.lstsq(matrix,rhs,rcond=1e-12)[0].T
    return dict(Ag=A,Bg=B,Cg=coefficient,Dg=np.asarray(zero).reshape(-1,1)-coefficient@phi0[:,None])


def fit_gust(k,values,zero,complex_blocks,real_count=2):
    """Stable real realization; variable projection adjusts poles using training only."""
    from scipy.linalg import block_diag
    p=1j*np.asarray(k)
    values=np.asarray(values).reshape(len(p),-1);zero=np.asarray(zero).reshape(-1)
    scale=np.full(values.shape[1],max(np.linalg.norm(values)/np.sqrt(values.size),1e-20))
    target=(values-zero)/scale
    upper=float(max(k));lower=float(min(np.asarray(k)[np.asarray(k)>1e-4]))
    nr=real_count;nc=complex_blocks
    real=np.geomspace(max(lower,.01),max(upper,lower*2),nr)
    centers=np.linspace(max(lower,upper/(nc+1)),upper,nc)
    damping=np.full(nc,max(upper/(nc+1)*.15,.01))
    def canonical(eigenvalues):
        real_poles=sorted([max(abs(v.real),1e-6) for v in eigenvalues if abs(v.imag)<1e-7])
        pairs=sorted([(max(abs(v.real),1e-6),abs(v.imag)) for v in eigenvalues if v.imag>1e-7],key=lambda v:v[1])
        blocks=[np.array([[-a]]) for a in real_poles]+[np.array([[-a,-b],[b,-a]]) for a,b in pairs]
        B=np.r_[np.ones(len(real_poles)),np.tile([1.,0.],len(pairs))][:,None]
        return block_diag(*blocks),B
    initial_poles=np.r_[-real,(-damping+1j*centers),(-damping-1j*centers)]
    A,B=canonical(initial_poles);best=None
    import math
    state_count=nr+2*nc
    delay=3.5
    coefficients=[math.exp(math.lgamma(2*state_count-j+1)+math.lgamma(state_count+1)-
                 math.lgamma(2*state_count+1)-math.lgamma(j+1)-math.lgamma(state_count-j+1))*delay**j
                 for j in range(state_count+1)]
    pade_poles=np.roots(coefficients[::-1])
    seeds=[initial_poles,pade_poles,pade_poles*.5,pade_poles*2]
    for poles in seeds:
        aa,bb=canonical(poles)
        phi=np.array([np.linalg.solve(z*np.eye(len(aa))-aa,bb).ravel() for z in p]);lag=p[:,None]*phi
        rr=np.linalg.lstsq(np.r_[lag.real,lag.imag],np.r_[target.real,target.imag],rcond=1e-12)[0]
        score=float(np.linalg.norm(lag@rr-target))
        if best is None or score<best[0]:best=score,aa,bb,rr
    A,B=best[1:3]
    for iteration in range(30):
        phi=np.array([np.linalg.solve(z*np.eye(len(A))-A,B).ravel() for z in p])
        lag=p[:,None]*phi
        lag_real=np.r_[lag.real,lag.imag]
        orthogonal=np.linalg.qr(lag_real,mode='reduced')[0]
        denominators=[];rhs=[]
        for column in range(target.shape[1]):
            design=-target[:,column,None]*phi
            design=np.r_[design.real,design.imag]
            y=np.r_[target[:,column].real,target[:,column].imag]
            denominators.append(design-orthogonal@(orthogonal.T@design))
            rhs.append(y-orthogonal@(orthogonal.T@y))
        denominator=np.linalg.lstsq(np.vstack(denominators),np.concatenate(rhs),rcond=1e-10)[0]
        residue=np.linalg.lstsq(lag_real,np.r_[target.real,target.imag],rcond=1e-11)[0]
        score=float(np.linalg.norm(lag@residue-target))
        if best is None or score<best[0]:best=score,A.copy(),B.copy(),residue.copy()
        poles=np.linalg.eigvals(A-B@denominator[None,:])
        A,B=canonical(poles)
    _,vfA,vfB,vfResidue=best
    vfResidue=(vfResidue*scale[None,:]).T
    vfModel=dict(Ag=vfA,Bg=vfB,Cg=vfResidue@vfA,Dg=(zero[:,None]+vfResidue@vfB))
    def design(theta):
        poles=np.exp(theta);a=poles[:nr];d=poles[nr:nr+nc];b=poles[nr+nc:]
        columns=[p/(p+x) for x in a]
        for decay,frequency in zip(d,b):
            den=(p+decay)**2+frequency**2
            columns.extend((p*(p+decay)/den,p/den))
        return np.column_stack(columns)
    def solve(theta):
        basis=design(theta);stack=np.r_[basis.real,basis.imag]
        coefficient=np.linalg.lstsq(stack,np.r_[target.real,target.imag],rcond=1e-11)[0]
        return basis,coefficient
    def residual(theta):
        basis,c=solve(theta);delta=basis@c-target
        return np.r_[delta.real.ravel(),delta.imag.ravel()]
    initial=np.log(np.r_[real,damping,centers])
    optimized=least_squares(residual,initial,bounds=(np.log(max(lower*1e-3,1e-6)),np.log(max(upper*20,1))),
                            max_nfev=120,ftol=1e-10,xtol=1e-10,gtol=1e-10)
    _,coefficient=solve(optimized.x);coefficient*=scale[None,:]
    poles=np.exp(optimized.x);blocks=[];B=[];C=[];D=zero.copy()
    for j,a in enumerate(poles[:nr]):
        blocks.append(np.array([[-a]]));B.append(np.array([1.]));C.append((-a*coefficient[j])[:,None]);D+=coefficient[j]
    for j,(a,b) in enumerate(zip(poles[nr:nr+nc],poles[nr+nc:])):
        u,v=coefficient[nr+2*j:nr+2*j+2]
        blocks.append(np.array([[-a,-b],[b,-a]]));B.append(np.array([1.,0.]))
        C.append(np.c_[v-a*u,-b*u-a*v/b]);D+=u
    A=block_diag(*blocks);B=np.concatenate(B)[:,None];C=np.column_stack(C)
    # Restore DC in floating arithmetic after stable-block conversion.
    D=zero+C@np.linalg.solve(A,B).ravel()
    model=dict(Ag=A,Bg=B,Cg=C,Dg=D[:,None])
    require(np.max(np.linalg.eigvals(A).real)<0,'Gust poles must be strictly stable.')
    vfError=np.linalg.norm((gust_evaluate(vfModel,p).squeeze(-1)-values)/scale)
    nonlinearError=np.linalg.norm((gust_evaluate(model,p).squeeze(-1)-values)/scale)
    return vfModel if vfError<nonlinearError else model


def fit_decoupled(k,samples,roles,zero,ranks=(12,16,20,24),gust_blocks=(2,4,6,8,10,12),
                  mechanical=None,gust_training=None):
    k=np.asarray(k);samples=np.asarray(samples);roles=np.asarray(roles)
    train=roles=='train';hold=roles=='holdout'
    q=samples.copy();q[:,:,-1]=0;static=zero.copy();static[:,-1]=0
    rr_norm=float(np.linalg.norm(q[train,:6,:6])) if mechanical is not None and q.shape[1]==18 else 0.
    ee_norm=float(np.linalg.norm(q[train,6:,6:18])) if mechanical is not None and q.shape[1]==18 else 0.
    alpha=float(np.sqrt(rr_norm/max(ee_norm,1e-30))) if rr_norm>ee_norm>0 else 1.
    row_balance=np.r_[np.full(6,max(1.,alpha**.5)),np.ones(12)] if mechanical is not None and q.shape[1]==18 else np.ones(q.shape[1])
    col_balance=np.ones(q.shape[2])
    if mechanical is not None and q.shape[1]==18:
        col_balance[:6]=max(1.,alpha**.75)
    q_train_bal=q[train]/row_balance[None,:,None]/col_balance[None,None,:]
    static_bal=static/row_balance[:,None]/col_balance[None,:]
    derivative=None if mechanical is None else (np.c_[-zero[:,5],zero[:,4]]*2/mechanical['cref'])/row_balance[:,None]/col_balance[None,1:3]
    candidates=[]
    initializers=('random','roger') if mechanical is not None else ('random',)
    for rank in ranks:
        rank_passed=False
        for init in initializers:
            hc_bal,history=_fit_rank(k[train],q_train_bal,static_bal,rank,iterations=240,initializer=init,row_power=0.,dc_derivative=derivative)
            hc=dict(polynomial=hc_bal['polynomial']*row_balance[None,:,None]*col_balance[None,None,:],
                    D=hc_bal['D']*row_balance[:,None],E=hc_bal['E']*col_balance[None,:],beta=hc_bal['beta'].copy())
            pole_audit={}
            if mechanical is not None:
                try:
                    hc,pole_audit=preserve_training_poles(hc,k[train],q[train],mechanical['mass'],
                            mechanical['stiffness'],mechanical['pressure'],mechanical['tau'])
                except ValueError:
                    continue
            error=block_errors(q[hold],evaluate_hc(hc,1j*k[hold]),18)
            score=max(max(error[b]['rms_relative']/.01,error[b]['point_max_relative']/.05) for b in ('hh','hdelta'))
            min_tmac=float(pole_audit.get('minimum_training_mac',1.))
            msp_ok=bool(pole_audit.get('training_msp_pass',True))
            passed_hc=bool(score<=1 and min_tmac>=.99 and msp_ok)
            candidates.append((score,rank,hc,error,pole_audit,passed_hc))
            if passed_hc:
                rank_passed=True
        if rank_passed:
            break
    require(bool(candidates),'No valid structural/control Minimum-State candidate converged.')
    accepted=[c for c in candidates if c[5]]
    chosen=min(accepted,key=lambda c:(c[1],c[0])) if accepted else min(candidates,key=lambda c:c[0])
    gust_candidates=[]
    k_max=float(np.max(k))
    for count in gust_blocks:
        if gust_training is None:
            gust=fit_gust(k[train],samples[train,:,-1],zero[:,-1],count)
            oob=gust_out_of_band_audit(gust,k_max)
            if not oob['bounded']:
                best=None
                for ridge in (1e-3,1e-4,1e-5):
                    for decay in (.3,.5,.7,1.,1.5):
                        for frequency_scale in (.5,1.,1.5):
                            candidate=fit_gust_cascade(k[train],samples[train,:,-1:],zero[:,-1],count,
                                                       decay_scale=decay,ridge=ridge,frequency_scale=frequency_scale)
                            cand_oob=gust_out_of_band_audit(candidate,k_max)
                            if not cand_oob['bounded']:continue
                            training_error=float(np.linalg.norm(gust_evaluate(candidate,1j*k[train])-samples[train,:,-1:]))
                            if best is None or training_error<best[0]:best=training_error,candidate,cand_oob
                if best is not None:
                    gust,oob=best[1],best[2]
        else:
            best=None
            for ridge in (1e-3,1e-4,1e-5):
                for decay in (.3,.5,.7,1.,1.5):
                    for frequency_scale in (.5,1.,1.5):
                        candidate=fit_gust_cascade(gust_training['k'],gust_training['Q'],zero[:,-1],count,
                                                   decay_scale=decay,ridge=ridge,frequency_scale=frequency_scale)
                        cand_oob=gust_out_of_band_audit(candidate,k_max)
                        if not cand_oob['bounded']:continue
                        training_error=float(np.linalg.norm(gust_evaluate(candidate,1j*gust_training['k'])-gust_training['Q']))
                        if best is None or training_error<best[0]:best=training_error,candidate,cand_oob
            if best is None:
                continue
            gust,oob=best[1],best[2]
        actual=samples[hold,:,-1:];pred=gust_evaluate(gust,1j*k[hold])
        rms=float(np.linalg.norm(actual-pred)/np.linalg.norm(actual))
        point=float(np.max(np.linalg.norm(actual-pred,axis=(1,2))/np.linalg.norm(actual,axis=(1,2))))
        score=max(rms/.01,point/.05) if oob['bounded'] else max(rms/.01,point/.05,10.)
        gust_candidates.append((score,count,gust,dict(rms_relative=rms,point_max_relative=point),oob))
        if score<=.6 and oob['bounded']:
            break
    require(bool(gust_candidates),'No out-of-band bounded gust model was found.')
    comfortable=[c for c in gust_candidates if c[0]<=.6 and c[4]['bounded']]
    accepted=[c for c in gust_candidates if c[0]<=1 and c[4]['bounded']]
    g=(min(comfortable,key=lambda c:c[1]) if comfortable
       else min(accepted,key=lambda c:c[1]) if accepted
       else min(gust_candidates,key=lambda c:c[0]))
    model=dict(**chosen[2],**g[2])
    return model,dict(status='HOLDOUT_PASS_PENDING_FINAL_BLIND' if chosen[5] and g[0]<=1 and g[4]['bounded'] else 'HOLDOUT_FAIL',
        order=chosen[1],gust_complex_blocks=g[1],gust_state_count=len(g[2]['Ag']),holdout_score=max(chosen[0],g[0]),
        holdout=dict(hh=chosen[3]['hh'],hdelta=chosen[3]['hdelta'],hg=g[3]),
        gust_out_of_band=g[4],
        hc_candidates=[dict(order=c[1],score=c[0],holdout=c[3],minimum_training_mac=float(c[4].get('minimum_training_mac',1.))) for c in candidates],
        coordinate_balance=dict(alpha_frob=alpha,rigid_row_scale=float(row_balance[0]),rigid_col_scale=float(col_balance[0])),
        gust_candidates=[dict(complex_blocks=c[1],score=c[0],holdout=c[3],out_of_band=c[4]) for c in gust_candidates],
        pole_preservation=chosen[4],gust_training_source='Physical training QHJ kernel with exact convection and SVD ridge regularization' if gust_training is not None else 'Native training samples',
        final_blind_evaluations=0,form='DECOUPLED_REAL_HC_STABLE_REAL_COMPLEX_GUST')


def block_errors(actual, predicted, n):
    result = {}
    for name, columns in (('hh', slice(0, n)), ('hdelta', slice(n, n+3)), ('hg', slice(n+3, n+4))):
        a, b = actual[:, :, columns], predicted[:, :, columns]
        global_norm = max(np.linalg.norm(a), 1e-30)
        scale = np.maximum(np.linalg.norm(a, axis=(1, 2)), global_norm * 1e-12)
        point = np.linalg.norm(a-b, axis=(1, 2)) / scale
        result[name] = dict(rms_relative=float(np.linalg.norm(a-b) / global_norm),
                            point_max_relative=float(point.max()))
    return result


def fit_output_rows(k,q,zero,rank,dc_derivative=None):
    """Sparse output-direction initialization of the same real-pole minimum-state form."""
    n,inputs=q.shape[1:];p=1j*np.asarray(k);poly=np.zeros((3,n,inputs));poly[0]=zero
    allocation={12:[0,0,0,0,0,0],16:[0,1,1,0,1,1],20:[0,1,2,1,2,2],24:[0,2,3,2,3,2]}[rank]+[1]*12
    D=np.zeros((n,rank));E=np.zeros((rank,inputs));all_beta=[];start=0
    for row,count in enumerate(allocation):
        fixed=np.zeros(inputs)
        if dc_derivative is not None:fixed[1:3]=dc_derivative[row]
        targets=q[:,row,:]-zero[row]-p[:,None]*fixed
        norms=np.maximum(np.linalg.norm(targets,axis=0),np.linalg.norm(targets)*1e-6)
        def linear(beta):
            lag=p[:,None]/(p[:,None]+beta)
            coeff=np.zeros((3+count,inputs));pred=np.zeros_like(targets)
            for j in range(inputs):
                slots=[1,2] if j<n else [1] if j<n+3 else []
                local=lag
                if dc_derivative is not None and j in (1,2):slots=[2];local=lag-p[:,None]/beta
                basis=np.column_stack([*(p**slot for slot in slots),local])
                if not basis.shape[1]:continue
                answer=np.linalg.lstsq(np.r_[basis.real,basis.imag],np.r_[targets[:,j].real,targets[:,j].imag],rcond=1e-12)[0]
                for index,slot in enumerate(slots):coeff[slot,j]=answer[index]
                coeff[3:,j]=answer[len(slots):];pred[:,j]=basis@answer
            return coeff,pred
        if count:
            seed=np.geomspace(max(k[k>1e-4].min(),.01),max(k)*2,count)
            def error(logbeta):
                _,prediction=linear(np.exp(logbeta));delta=(prediction-targets)/norms[None,:]
                return np.r_[delta.real.ravel(),delta.imag.ravel()]
            result=least_squares(error,np.log(seed),bounds=(np.log(1e-6),np.log(max(k)*1e4)),max_nfev=100)
            beta=np.exp(result.x)
        else:beta=np.zeros(0)
        coeff,_=linear(beta);poly[1:,row,:]=coeff[1:3];poly[1,row,:]+=fixed
        if dc_derivative is not None and count:poly[1,row,1:3]-=(coeff[3:,1:3]/beta[:,None]).sum(axis=0)
        D[row,start:start+count]=1;E[start:start+count]=coeff[3:];all_beta.extend(beta);start+=count
    return dict(polynomial=poly,D=D,E=E,beta=np.array(all_beta))


def _training_pole_targets(k,samples,mass,stiffness,pressure,tau):
    """Compute reference elastic poles and mode shapes from training Qhh natural cubic splines."""
    from scipy.interpolate import CubicSpline
    band=np.asarray(k)>1e-3
    waves=np.asarray(k)[band];data=samples[band,:,:18]
    real=CubicSpline(waves,data.real,bc_type='natural')
    damping=CubicSpline(waves,data.imag/waves[:,None,None],bc_type='natural')
    interpolation=lambda wave:real(wave)+1j*wave*damping(wave)
    natural=np.sqrt(np.maximum(np.linalg.eigvalsh(stiffness[6:,6:]),0))
    targets=[];vectors=[]
    for mode,frequency in enumerate(natural):
        pole=1j*frequency;shape=np.zeros(18,complex);shape[6+mode]=1
        converged=False
        last_delta=float('inf')
        for iteration in range(120):
            q=interpolation(abs(pole.imag)*tau);omega=max(abs(pole.imag),1e-12)
            a=np.block([[np.zeros((18,18)),np.eye(18)],
                       [pressure*q.real-stiffness,pressure*q.imag/omega]])
            metric=linalg.block_diag(np.eye(18),mass)
            values,shapes=linalg.eig(a,metric);valid=np.flatnonzero(values.imag>1)
            require(len(valid)>0,f'No positive-frequency training root found for elastic mode {mode+1}.')
            x=shapes[:18,valid]
            denom=np.maximum(np.real(shape.conj()@mass@shape)*np.real(np.sum(x.conj()*(mass@x),axis=0)),1e-30)
            mac=abs(shape.conj()@mass@x)**2/denom
            at=valid[np.argmin(1-mac+.02*abs(np.log(values[valid].imag/frequency)))]
            updated=values[at];shape=shapes[:18,at]
            last_delta=float(abs(updated-pole))
            if last_delta<1e-9:
                pole=updated
                converged=True
                break
            pole=.5*(pole+updated)
        norm_sq=float(np.real(shape.conj()@mass@shape))
        require(
            converged and np.isfinite(pole.real) and np.isfinite(pole.imag)
            and np.all(np.isfinite(shape)) and np.isfinite(norm_sq) and norm_sq>0,
            f'Training reference pole for elastic mode {mode+1} failed to converge within 120 iterations (delta={last_delta:.3e}).',
        )
        targets.append(pole);vectors.append(shape/np.sqrt(norm_sq))
    return np.asarray(targets),vectors,interpolation


def audit_training_poles(model,k,samples,mass,stiffness,pressure,tau):
    """Read-only audit of MS-PK MAC and MS-p off-axis growth/damping against training splines."""
    targets,vectors,_=_training_pole_targets(k,samples,mass,stiffness,pressure,tau)
    training_macs=[]
    max_msp_growth_rel=0.
    max_msp_damping_abs=0.
    training_msp_pass=True
    mode_rows=[]
    for idx,(p,v) in enumerate(zip(targets,vectors),1):
        x=solve_pk(p,mass,np.zeros_like(mass),stiffness,model,pressure,tau,'MS-PK')['vector']
        mac=float(abs(v.conj()@mass@x)**2/np.real((v.conj()@mass@v)*(x.conj()@mass@x)))
        training_macs.append(mac)
        rp=solve_pk(p,mass,np.zeros_like(mass),stiffness,model,pressure,tau,'MS-p')['pole']
        g_err=abs(rp.real-p.real);g_lim=max(1e-3,.05*abs(p.real))
        d_err=abs(rp.real/abs(rp)-p.real/abs(p));d_lim=max(1e-4,.05*abs(p.real/abs(p)))
        g_rel=float(g_err/max(abs(p.real),1e-12))
        max_msp_growth_rel=max(max_msp_growth_rel,g_rel)
        max_msp_damping_abs=max(max_msp_damping_abs,float(d_err))
        sign_ok=bool(np.sign(rp.real)==np.sign(p.real))
        mode_ok=bool(g_err<=g_lim and d_err<=d_lim and sign_ok)
        training_msp_pass=training_msp_pass and mode_ok
        mode_rows.append(dict(mode=idx,target_growth=float(p.real),msp_growth=float(rp.real),
                              growth_abs_err=float(g_err),damping_abs_err=float(d_err),
                              mac=mac,sign_match=sign_ok,pass_msp=mode_ok))
    return dict(
        minimum_training_mac=float(min(training_macs)),
        training_msp_pass=bool(training_msp_pass),
        maximum_training_msp_growth_relative=float(max_msp_growth_rel),
        maximum_training_msp_damping_abs=float(max_msp_damping_abs),
        target_poles=[[float(p.real),float(p.imag)] for p in targets],
        modes=mode_rows,
    )


def preserve_training_poles(model,k,samples,mass,stiffness,pressure,tau):
    """Tangential polynomial correction using only a training-kernel interpolant."""
    targets,vectors,interpolation=_training_pole_targets(k,samples,mass,stiffness,pressure,tau)
    # Match off-diagonal training coupling only for near-degenerate (<1% freq gap) elastic pairs.
    for i in range(len(targets)):
        for j in range(i+1,len(targets)):
            wi,wj=abs(targets[i].imag),abs(targets[j].imag)
            if abs(wi-wj)/max(min(wi,wj),1e-12)<.01:
                omega=.5*(wi+wj);kw=max(omega*tau,1e-12)
                delta_q=interpolation(kw)-evaluate(model,[1j*kw])[0][:,:18]
                for a,b in ((6+i,6+j),(6+j,6+i)):
                    model['polynomial'][1,a,b]+=float(delta_q[a,b].imag)/kw
                    model['polynomial'][2,a,b]+=-float(delta_q[a,b].real)/(kw*kw)
    base=model['polynomial'].copy()
    matrix=[];rhs=[]
    for pole,v in zip(targets,vectors):
        omega=abs(pole.imag);q=evaluate(model,[1j*omega*tau])[0][:,:18]
        op=pole*pole*mass-pole*pressure*q.imag/omega+stiffness-pressure*q.real
        weights=abs(v[6:])**2
        matrix.append(np.r_[-pressure*tau*pole*weights,pressure*omega**2*tau**2*weights])
        rhs.append(-v.conj()@op@v)
    matrix=np.array(matrix);rhs=np.array(rhs)
    initial=np.linalg.lstsq(np.r_[matrix.real,matrix.imag],np.r_[rhs.real,rhs.imag],rcond=1e-10)[0]
    def install(values):
        model['polynomial']=base.copy()
        at=np.arange(6,18)
        model['polynomial'][1,at,at]+=values[:12]
        model['polynomial'][2,at,at]+=values[12:]
    def errors(values):
        install(values);roots=np.array([solve_pk(p,mass,np.zeros_like(mass),stiffness,model,pressure,tau,'MS-PK')['pole'] for p in targets])
        return np.r_[(roots.imag-targets.imag)/targets.imag,
                     (-roots.real/abs(roots)+targets.real/abs(targets))]
    optimized=least_squares(errors,initial,x_scale='jac',max_nfev=20,ftol=1e-11,gtol=1e-11,xtol=1e-11)
    install(optimized.x)
    audit=audit_training_poles(model,k,samples,mass,stiffness,pressure,tau)
    return model,dict(source='Native TCUB (Re Q and Im Q/k natural splines), elastic-band training Qhh only',
        maximum_normalized_pole_error=float(abs(errors(optimized.x)).max()),
        minimum_training_mac=audit['minimum_training_mac'],
        training_msp_pass=audit['training_msp_pass'],
        maximum_training_msp_growth_relative=audit['maximum_training_msp_growth_relative'],
        diagonal_A1_correction=optimized.x[:12].tolist(),diagonal_A2_correction=optimized.x[12:].tolist(),
        target_poles=audit['target_poles'])


def _fit_rank(k, q, zero, rank, iterations=80,initializer='random',row_power=1.,control_quadratic=False,dc_derivative=None):
    n, inputs = q.shape[1:]
    # Normalize physical blocks, preserving relative entries within each block.
    row_scale = np.maximum(np.sqrt(np.mean(abs(q)**2,axis=(0,2))),1e-14)**row_power
    scaled = q/row_scale[None,:,None]
    scale = np.ones(inputs)
    for columns in (slice(0, n), slice(n, n+3), slice(n+3, n+4)):
        scale[columns] = max(np.linalg.norm(scaled[:, :, columns]) / np.sqrt(scaled[:, :, columns].size), 1e-14)
    y = scaled / scale[None, None, :]
    zero = zero / row_scale[:,None] / scale[None, :]
    beta = np.geomspace(max(k[k > 1e-4].min() * .25, 1e-4), 2*k.max(), rank)
    grouped=initializer.startswith('group')
    if grouped:
        groups=int(initializer[5:]);counts=np.full(groups,rank//groups);counts[:rank%groups]+=1
        beta=np.repeat(np.geomspace(beta[0],beta[-1],groups),counts)
    rng = np.random.default_rng(713 + rank)
    d = rng.normal(size=(n, rank))
    d /= np.linalg.norm(d, axis=0)
    polynomial = np.zeros((3, n, inputs))
    polynomial[0] = zero
    p = 1j*k
    control_powers=(p,p*p) if control_quadratic else (p,)
    e = np.zeros((rank, inputs))
    fixed=np.zeros((n,inputs))
    definitions=[(slice(0,n),(p,p*p),(1,2),False),
                 (slice(n,n+3),control_powers,tuple(range(1,len(control_powers)+1)),False),
                 (slice(n+3,n+4),(),(),False)]
    if dc_derivative is not None:
        fixed[:,1:3]=np.asarray(dc_derivative)/row_scale[:,None]/scale[None,1:3]
        definitions=[(slice(0,1),(p,p*p),(1,2),False),(slice(1,3),(p*p,),(2,),True),
                     (slice(3,n),(p,p*p),(1,2),False),*definitions[1:]]
    baseline=zero[None,:,:]+p[:,None,None]*fixed[None,:,:]

    def real_problem(design, rhs):
        return np.linalg.lstsq(np.r_[design.real, design.imag], np.r_[rhs.real, rhs.imag], rcond=1e-11)[0]

    if initializer=='roger' or grouped:
        roots=np.unique(beta) if grouped else beta
        residues=np.zeros((len(roots),n,inputs))
        lag=p[:,None]/(p[:,None]+roots)
        for cols,powers,slots,constrained in definitions:
            local_lag=lag-p[:,None]/roots if constrained else lag
            design=np.column_stack([*powers,local_lag])
            answer=real_problem(design,(y-baseline)[:,:,cols].reshape(len(p),-1))
            residues[:,:,cols]=answer[len(powers):].reshape(len(roots),n,-1)
        start=0
        for j in range(len(roots)):
            u,s,v=np.linalg.svd(residues[j],full_matrices=False)
            count=int(counts[j]) if grouped else 1
            d[:,start:start+count]=u[:,:count];start+=count

    blocks = []
    for cols,powers,slots,constrained in definitions:
        target = (y-baseline)[:,:,cols]
        target = np.r_[target.real, target.imag]
        if powers:
            design = np.column_stack(powers)
            design = np.r_[design.real, design.imag]
            orthogonal = np.linalg.qr(design, mode='reduced')[0]
        else:
            orthogonal = np.zeros((2*len(p), 0))
        projected = target - np.einsum('tl,lab->tab', orthogonal,
                                       np.einsum('tl,tab->lab', orthogonal, target))
        blocks.append((cols,orthogonal,projected,constrained))

    def projected_lag(values, orthogonal,constrained):
        lag = p[:, None] / (p[:, None] + values)
        if constrained:lag-=p[:,None]/values
        real_lag = np.r_[lag.real, lag.imag]
        return real_lag - orthogonal @ (orthogonal.T @ real_lag)

    def solve_e(values, output):
        answer = np.zeros((rank, inputs))
        for cols,orthogonal,target,constrained in blocks:
            basis = projected_lag(values,orthogonal,constrained)
            design = np.einsum('tr,ar->tar', basis, output).reshape(-1, rank)
            answer[:, cols] = np.linalg.lstsq(design, target.reshape(-1, target.shape[2]), rcond=1e-11)[0]
        return answer

    previous = np.inf
    history = []
    for iteration in range(iterations):
        lag = p[:, None] / (p[:, None] + beta)
        e = solve_e(beta, d)
        design_d, target_d = [], []
        for cols,orthogonal,target,constrained in blocks:
            basis = projected_lag(beta,orthogonal,constrained)
            design_d.append(np.einsum('tr,rb->tbr', basis, e[:, cols]).reshape(-1, rank))
            target_d.append(target.transpose(0, 2, 1).reshape(-1, n))
        d = np.linalg.lstsq(np.vstack(design_d), np.vstack(target_d), rcond=1e-11)[0].T
        norms = np.maximum(np.linalg.norm(d, axis=0), 1e-30)
        d /= norms
        e *= norms[:, None]
        polynomial[1]=fixed
        if dc_derivative is not None:
            polynomial[1,:,1:3]-=(d/beta)@e[:,1:3]
        residual = y-zero-p[:,None,None]*polynomial[1][None,:,:]-np.einsum('tr,ar,rb->tab',lag,d,e)
        for cols,powers,slots,constrained in definitions:
            if not powers:continue
            # Free linear terms were subtracted above only for constrained translations.
            target=residual[:,:,cols]
            if not constrained:target+=p[:,None,None]*polynomial[1,:,cols][None,:,:]
            answer=real_problem(np.column_stack(powers),target.reshape(len(p),-1)).reshape(len(powers),n,-1)
            for j,slot in enumerate(slots):polynomial[slot,:,cols]=answer[j]
        model = dict(polynomial=polynomial, D=d, E=e, beta=beta)
        error = evaluate(model, p) - y
        objective = float(np.linalg.norm(error)**2)
        history.append(objective)
        if (iteration>=20 or objective<1e-20) and abs(previous - objective) < 1e-9 * max(objective, 1e-20):
            break
        previous = objective
        if iteration in (9, 19, 39, 59):
            def root_error(log_beta):
                values = np.exp(log_beta)
                ee = solve_e(values, d)
                deltas = [target - np.einsum('tr,ar,rb->tab',projected_lag(values,orthogonal,constrained),d,ee[:,cols])
                          for cols,orthogonal,target,constrained in blocks]
                return np.concatenate([delta.ravel() for delta in deltas])
            roots = least_squares(root_error, np.log(beta), max_nfev=20,
                                  bounds=(np.log(max(1e-7, k.min() / 10)), np.log(20*k.max())))
            beta = np.exp(roots.x)
    return dict(polynomial=polynomial * row_scale[None,:,None] * scale[None, None, :], D=d*row_scale[:,None],
                E=e * scale[None, :], beta=beta), history


def fit_joint(k, samples, roles, zero, ranks=(12, 16, 20, 24)):
    k, samples, roles = map(np.asarray, (k, samples, roles))
    n = samples.shape[1]
    require(samples.shape == (len(k), n, n+4) and n == 18, 'Require 18 x (18+3+1) joint data.')
    require(np.isfinite(samples).all() and np.all(k > 0), 'Invalid frequency samples.')
    require(set(roles) == {'train', 'holdout', 'final_blind'}, 'Need disjoint train/holdout/final_blind roles.')
    require(roles.shape == k.shape and len(set(k)) == len(k), 'Duplicated frequency or invalid roles.')
    require(np.asarray(zero).shape == (n, n+4), 'Exact/extrapolated zero-frequency matrix required.')
    train, hold, blind = [np.flatnonzero(roles == role) for role in ('train', 'holdout', 'final_blind')]
    candidates = []
    for rank in ranks:
        require(rank in (12, 16, 20, 24), 'Unapproved Minimum-State order.')
        model, history = _fit_rank(k[train], samples[train], zero, rank)
        error = block_errors(samples[hold], evaluate(model, 1j*k[hold]), n)
        score = max(e['rms_relative'] / .01 for e in error.values())
        score = max(score, max(e['point_max_relative'] / .05 for e in error.values()))
        candidates.append((score, rank, model, dict(holdout=error, history=history)))
    accepted = [c for c in candidates if c[0] <= 1]
    chosen = min(accepted, key=lambda c: c[1]) if accepted else min(candidates, key=lambda c: c[0])
    score, rank, model, audit = chosen
    # The blind array is read only after the model and order have been locked.
    blind_error = block_errors(samples[blind], evaluate(model, 1j*k[blind]), n) if score <= 1 else {}
    passed = score <= 1 and all(e['rms_relative'] <= .01 and e['point_max_relative'] <= .05 for e in blind_error.values())
    return model, dict(order=rank, passed=passed, holdout=audit['holdout'], final_blind=blind_error,
                       blind_evaluations=int(score <= 1), candidates=[dict(order=c[1], holdout_score=c[0]) for c in candidates],
                       static_error=float(np.linalg.norm(evaluate(model, [0])[0] - zero)),
                       external_A2_constrained_zero=True)


def realize_joint(mass, stiffness, model, pressure, tau, zeta=0.):
    """Return A, B_delta, B_g for [q, v-F*u, y]; qdot=v+F*u.

    ydot=(E_h*q+E_u*u-beta*y)/tau. A derivative-free velocity shift
    removes external A1*udot; native external A2 requires actuator/gust augmentation.
    """
    if 'Ag' in model:
        base={key:value for key,value in model.items() if key not in ('Ag','Bg','Cg','Dg')}
        packet=realize_joint(mass,stiffness,base,pressure,tau,zeta)
        size=len(packet['A']);ng=len(model['Ag']);n=len(mass)
        coupling=np.zeros((size,ng));coupling[n:2*n]=linalg.solve(packet['mass_effective'],pressure*model['Cg'])
        packet['A']=np.block([[packet['A'],coupling],[np.zeros((ng,size)),model['Ag']/tau]])
        direct=np.zeros((size,1));direct[n:2*n]=linalg.solve(packet['mass_effective'],pressure*model['Dg'])
        packet['B_g']=np.r_[direct,model['Bg']/tau]
        packet['B_delta']=np.r_[packet['B_delta'],np.zeros((ng,3))]
        for key in ('C_displacement','C_velocity'):
            packet[key]=np.c_[packet[key],np.zeros((n,ng))]
        return packet
    mass, stiffness = np.asarray(mass), np.asarray(stiffness)
    n, r = len(mass), len(model['beta'])
    a0, a1, a2 = np.asarray(model['polynomial'])
    require(a0.shape == (n, n+4) and model['E'].shape == (r, n+4), 'Invalid joint MS dimensions.')
    require(zeta in (0., .01), 'Use the frozen zero/one-percent structural damping comparison.')
    require(np.linalg.norm(a2[:, n:]) < 1e-12, 'External A2 needs proper input shaping before realization.')
    eig, modes = linalg.eigh(stiffness, mass)
    require(eig.min() > -1e-9, 'Negative structural stiffness.')
    damping = mass @ modes @ np.diag(2*zeta*np.sqrt(np.maximum(eig, 0))) @ modes.T @ mass
    effective = mass - pressure*tau*tau*a2[:, :n]
    require(np.linalg.cond(effective) < 1e10, 'Ill-conditioned aerodynamic effective mass.')
    d, e, beta = model['D'], model['E'], np.asarray(model['beta'])
    h, u = e[:, :n], e[:, n:]
    shift = linalg.solve(effective, pressure*tau*a1[:, n:])
    aq = linalg.solve(effective, -stiffness + pressure*(a0[:, :n] + d @ h))
    av = linalg.solve(effective, -damping + pressure*tau*a1[:, :n])
    ay = linalg.solve(effective, -pressure*d*beta[None, :])
    bu = linalg.solve(effective, pressure*(a0[:, n:] + d @ u)) + av @ shift
    a = np.block([[np.zeros((n, n)), np.eye(n), np.zeros((n, r))],
                  [aq, av, ay], [h/tau, np.zeros((r, n)), -np.diag(beta)/tau]])
    b = np.r_[shift, bu, u/tau]
    velocity_c = np.c_[np.zeros((n, n)), np.eye(n), np.zeros((n, r))]
    return dict(A=a, B_delta=b[:, :3], B_g=b[:, 3:], mass_effective=effective,
                C_displacement=np.c_[np.eye(n), np.zeros((n, n+r))],
                C_velocity=velocity_c, D_velocity=shift, damping=damping,
                coordinate_convention='q,v=qdot-F*u,y; gust input alpha_g (divide B_g by V for m/s)')


def recovery_error(packet, mass, stiffness, model, pressure, tau, k):
    a, b = packet['A'], np.c_[packet['B_delta'], packet['B_g']]
    n = len(mass)
    errors = []
    for wave in k:
        s = 1j*wave/tau
        actual = packet['C_displacement'] @ linalg.solve(s*np.eye(len(a)) - a, b)
        q = evaluate(model, [1j*wave])[0]
        expected = linalg.solve(s*s*mass + s*packet['damping'] + stiffness - pressure*q[:, :n],
                                pressure*q[:, n:])
        errors.append(np.linalg.norm(actual-expected) / max(np.linalg.norm(expected), 1e-30))
    return float(max(errors))


def pk_residual(pole, vector, mass, damping, stiffness, model, pressure, tau, convention='MS-PK'):
    require(convention in ('MS-PK', 'MS-p'), 'Unknown PK convention.')
    p = 1j*abs(complex(pole).imag)*tau if convention == 'MS-PK' else complex(pole)*tau
    q = evaluate(model, [p])[0][:, :len(mass)]
    if convention=='MS-PK':
        frequency=max(abs(pole.imag),1e-12)
        operator=pole*pole*mass+pole*(damping-pressure*q.imag/frequency)+stiffness-pressure*q.real
    else:
        operator = pole*pole*mass + pole*damping + stiffness - pressure*q
    terms = (abs(pole)**2*np.linalg.norm(mass) + abs(pole)*np.linalg.norm(damping)
             + np.linalg.norm(stiffness) + abs(pressure)*np.linalg.norm(q))
    return float(np.linalg.norm(operator @ vector) / max(terms*np.linalg.norm(vector), 1e-30))


def solve_pk(seed, mass, damping, stiffness, model, pressure, tau, convention='MS-PK'):
    """Fixed-point quadratic PK for imaginary-axis or full complex MS-p operator."""
    pole = complex(seed)
    n = len(mass)
    for iteration in range(80):
        p = 1j*abs(pole.imag)*tau if convention == 'MS-PK' else pole*tau
        q = evaluate(model, [p])[0][:, :n]
        effective_damping=damping
        if convention=='MS-PK':
            effective_damping=damping-pressure*q.imag/max(abs(pole.imag),1e-12)
            q=q.real
        a = np.block([[np.zeros((n, n)), np.eye(n)],
                      [pressure*q-stiffness, -effective_damping]])
        # QZ avoids the severe balancing of near-null rigid coordinates in M^-1 K.
        values, vectors = linalg.eig(a,linalg.block_diag(np.eye(n),mass))
        idx = np.argmin(abs(values-pole))
        updated = values[idx]
        if abs(updated-pole) < 1e-10*max(1, abs(pole)):
            vector = vectors[:n, idx]
            return dict(pole=updated, vector=vector, iterations=iteration+1,
                        residual=pk_residual(updated, vector, mass, damping, stiffness,
                                             model, pressure, tau, convention))
        pole = .5*(pole+updated)
    raise ValueError('PK root failed to converge within 80 iterations.')
