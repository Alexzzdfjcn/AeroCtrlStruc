function results=test_ch4_rt_matlab(runSmoke)
%TEST_CH4_RT_MATLAB Offline regression, all artifacts confined to tempdir.
% runSmoke logical (default true); false skips only the Route A smoke search.
% Always checks full-budget rank/JC elastic retuning at Ma1.4/8/12 and timings.
% Uses installed pyNastran Python with -B, SciPy and actual Ch4StaticSurrogate.
% Errors fail MATLAB -batch; onCleanup removes this test's temporary files.
if nargin<1, runSmoke=true; end
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
main=root;
if ~exist(fullfile(main,'matlab/rt_morph_coopt'),'dir')
    main='E:/Project/PanxDissertation/AeroCtrlStruc';
end
addpath(fullfile(root,'matlab/ch4_static'),fullfile(main,'matlab/rt_morph_coopt'),fullfile(main,'matlab/rigid6dof'));
folder=tempname; mkdir(folder); cleanup=onCleanup(@()removeTemp(folder));
source=fullfile(root,'output/MA37B_RT_Ch4_Static_Aeroelastic/step5_doe_7d');
ch3=fullfile(main,'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis');
py=[
    "import sys, json, numpy as np"
    "from pathlib import Path"
    "from scipy.io import loadmat"
    "from scipy.interpolate import RBFInterpolator"
    "sys.path.insert(0,sys.argv[1])"
    "from Nastran.ch4_step5_doe_surrogate import Ch4StaticSurrogate"
    "src=Path(sys.argv[2]); out=Path(sys.argv[3])"
    "xm=np.array([[0,0,0],[-12.5,1.2,2400],[-40,-15,0],[40,15,2500],[13,-7,550],[-5,8,1800]],float)"
    "xs=np.array([[1,1,1,1],[.8,.7,1.1,1.4],[.5,.5,.5,.5],[1.5,1.5,1.5,1.5],[1.2,.6,1,1.3],[.9,1.1,.8,1.2]])"
    "xns=np.array([8.55,7.2,6,11.5,9,10.1])"
    "model=Ch4StaticSurrogate(src/'ch4_static_surrogate.npz'); y=model.predict_batch(xm,xs)"
    "s=loadmat(src/'ch4_static_surrogate.mat',simplify_cells=True)"
    "g=loadmat(src/'morph61_5group_mass.mat',simplify_cells=True)"
    "um=2*(xm-s['morph_lo'])/(s['morph_hi']-s['morph_lo'])-1"
    "v=RBFInterpolator(g['Um61'],g['G61'],kernel='thin_plate_spline',degree=1,smoothing=1e-10)(um)"
    "masses=[]"
    "T=np.diag([-1,1,-1])"
    "for i in range(len(xm)):"
    "    lam=np.r_[1,xs[i]]; mg=lam*s['G_mass']; rows=v[i].reshape(5,9); cg0=mg@rows[:,:3]/sum(mg)"
    "    io=np.zeros((3,3))"
    "    for l,r in zip(lam,rows):"
    "        io+=l*np.array([[r[3],r[6],r[7]],[r[6],r[4],r[8]],[r[7],r[8],r[5]]])"
    "    p=np.array([xns[i],0,0]); mass=sum(mg)+4000; cg=(sum(mg)*cg0+4000*p)/mass"
    "    it=io+4000*((p@p)*np.eye(3)-np.outer(p,p))-mass*((cg@cg)*np.eye(3)-np.outer(cg,cg))"
    "    masses.append(dict(bare_mass_kg=float(sum(mg)),cg_total_basic=cg.tolist(),I_total_frd=(T@it@T).tolist()))"
    "out.write_text(json.dumps(dict(X_m=xm.tolist(),X_s=xs.tolist(),x_ns=xns.tolist(),Y_py=y.tolist(),Y_singleton=np.vstack([model.predict_batch(xm[i:i+1],xs[i:i+1]) for i in range(6)]).tolist(),Y_three=model.predict_batch(xm[:3],xs[:3]).tolist(),Y_five=model.predict_batch(xm[:5],xs[:5]).tolist(),mass_py=masses)),encoding='utf-8')"
    ];
pyPath=fullfile(folder,'oracle.py'); writelines(py,pyPath);
oracle=fullfile(folder,'oracle.json');
cmd=sprintf('"D:/anaconda3/envs/pyNastran/python.exe" -B "%s" "%s" "%s" "%s"',pyPath,root,source,oracle);
[status,message]=system(cmd); assert(status==0,'%s',message);
r=ch4_verify_native_backsub('check_surrogate',oracle,fullfile(folder,'parity.json'));
fprintf('PARITY %s\n',jsonencode(r));
assert(r.passed && r.max_abs_Y_err<1e-11,'Ch4:Parity','Surrogate or rigid parity failed.');
input=jsondecode(fileread(oracle)); s=load(fullfile(source,'ch4_static_surrogate.mat'));
[~,mi]=ch4_eval_surrogate(s,input.X_m,input.X_s,input.x_ns);
% Cover scalar and odd batch tails of the reproducible SciPy reduction.
singleton=zeros(6,226);
for i=1:6, singleton(i,:)=ch4_eval_surrogate(s,input.X_m(i,:),input.X_s(i,:),input.x_ns(i)); end
three=ch4_eval_surrogate(s,input.X_m(1:3,:),input.X_s(1:3,:),input.x_ns(1:3));
five=ch4_eval_surrogate(s,input.X_m(1:5,:),input.X_s(1:5,:),input.x_ns(1:5));
tailErr=max([max(abs(singleton-input.Y_singleton),[],'all'), ...
    max(abs(three-input.Y_three),[],'all'),max(abs(five-input.Y_five),[],'all')]);
fprintf('BATCH_ERROR singleton=%.17g three=%.17g five=%.17g\n',max(abs(singleton-input.Y_singleton),[],'all'),max(abs(three-input.Y_three),[],'all'),max(abs(five-input.Y_five),[],'all'));
assert(tailErr<1e-10,'Ch4:BatchParity','Scalar/odd-batch surrogate parity failed.');
massErr=0;
for i=1:numel(mi)
    p=input.mass_py(i);
    massErr=max(massErr,max(abs(mi(i).I_total_frd-p.I_total_frd),[],'all')/max(abs(p.I_total_frd),[],'all'));
    assert(max(abs(mi(i).cg_total_basic-p.cg_total_basic))<1e-11);
    assert(abs(mi(i).bare_mass_kg-p.bare_mass_kg)<1e-11);
end
assert(massErr<1e-11);
S=load(fullfile(ch3,'chapter3_rt_coopt_results.mat'),'model'); model=S.model;
h=jsondecode(fileread(fullfile(ch3,'chapter3_rt_adopted_morph_strategies.json')));
fusion=rudderFusionChecks(model,s);
st=h.strategies.P_F_A_R_star_retuned; recs=cell(1,5); entries=cell(1,5);
for k=1:5
    e=st.per_mach(k); xm=[e.x_m.m_wing_SF_deg,e.x_m.m_wing_TW_deg,e.x_m.m_wing_HL];
    recs{k}=ch4_static_eval_point(model,s,xm,ones(1,4),8.55,k,"fixed_xc",reshape(e.weights,1,8),0);
    [P,tr]=rtm_query_case(model,xm,k,"smooth");
    [Y,~,cy]=rtm_predict(model,xm,"smooth"); [mass,cg]=rtm_mass(Y,8.55,cy);
    entries{k}=struct('Mach',model.data.machs(k),'x_m',xm,'weights',e.weights,'x_c',e.weights, ...
        'total_mass_kg',mass,'cg_total_basic_m',cg,'I_total_frd',P.I, ...
        'dC_el_alpha',zeros(6,1),'dC_el_beta',zeros(6,1),'dC_el_de',zeros(6,1), ...
        'dC_el_da',zeros(6,1),'dC_el_dr',zeros(6,1));
    assert(tr.rhs_residual<1e-8);
end
fprintf('INHERITED_JC %s\n',jsonencode(cellfun(@(e)e.J_Ck,recs)));
ka=mean(cellfun(@(e)e.LD_ratio,recs)); jc=mean(cellfun(@(e)e.J_Ck,recs));
expectedR1=logical([st.per_mach.all_feasible]);
assert(isequal(cellfun(@(e)e.R1_feasible,recs),expectedR1),'Ch4:R1','Inherited R1 replay disagrees with Ch3 handoff.');
assert(abs(ka-st.K_A)<1e-10 && abs(jc-st.J_C)<1e-10,'Ch4:ClosedLoopParity','Inherited aggregate differs.');
% Also confirm a 5/5-feasible Ch3 strategy (P_F_R_star_knee) replays 5/5 R1 cleanly.
stPF=h.strategies.P_F_R_star_knee; pfRecs=cell(1,5);
for k=1:5
    ep=stPF.per_mach(k); xmp=[ep.x_m.m_wing_SF_deg,ep.x_m.m_wing_TW_deg,ep.x_m.m_wing_HL];
    pfRecs{k}=ch4_static_eval_point(model,s,xmp,ones(1,4),8.55,k,"fixed_xc",reshape(ep.weights,1,8),0);
end
assert(all(cellfun(@(e)e.R1_feasible,pfRecs)),'Ch4:R1PF','Ch3 P_F_R_star_knee R1 replay failed.');
assert(abs(mean(cellfun(@(e)e.LD_ratio,pfRecs))-stPF.K_A)<1e-10 && abs(mean(cellfun(@(e)e.J_Ck,pfRecs))-stPF.J_C)<1e-10);
% Deliberately singular native increment tests candidate failure handling.
[Y,~,cy]=rtm_predict(model,[0 0 0],"smooth"); [~,mi0]=ch4_eval_surrogate(s,[0 0 0],ones(1,4),8.55);
[A,~]=rtm_aero(Y(13:33),Y,mi0.cg_total_basic'-[Y(2) cy Y(3)]); A=reshape(A,6,6);
pre=struct('nativeD',-A(:,2:6),'nativeMass',mi0);
[~,bad,badBase]=ch4_static_query(model,s,[0 0 0],ones(1,4),8.55,1,1,pre);
assert(bad.status=="FAILED" && ~badBase.static_feasible);
badS=s; badS.target_labels([32 44])=badS.target_labels([44 32]); rejected=false;
try
    ch4_static_query(model,badS,[0 0 0],ones(1,4),8.55,1);
catch exception
    rejected=strcmp(exception.identifier,'Ch4:TargetLayout');
end
assert(rejected);
% Replay real, already extracted Step3 Nastran/Piston increments without solves.
nativeRoot=fullfile(root,'output/MA37B_RT_Ch4_Static_Aeroelastic/step3_baseline_verify');
nativeMeta=jsondecode(fileread(fullfile(nativeRoot,'step3_meta.json')));
nativeSummary=jsondecode(fileread(fullfile(nativeRoot,'step3_verification_summary.json')));
nativeMass=nativeMeta.x_ns_cases.xns_8p550.mass_properties;
tags=["Ma0p6","Ma1p4","Ma4p0","Ma8p0","Ma12p0"]; nativeEntries=entries;
for k=1:5
    e=nativeEntries{k}; f=nativeSummary.baseline_ref_5mach.(tags(k));
    e=rmfield(e,'weights'); % Exercise the x_c alias as well as weights-only input.
    e.total_mass_kg=nativeMass.total_mass_kg; e.cg_total_basic_m=nativeMass.cg_total_basic_m;
    e.I_total_frd=nativeMass.I_total_frd_kg_m2;
    for field=["dC_el_alpha","dC_el_beta","dC_el_de","dC_el_da","dC_el_dr"], e.(field)=f.(field); end
    e.eta_dr_caero=f.eta_dr_caero; e.eta_dr_roll=f.eta_dr_roll;
    nativeEntries{k}=e;
end
for k=1:5, entries{k}=rmfield(entries{k},'x_c'); end
payload=struct('strategies',struct('zero_native',struct('per_mach',[entries{:}]), ...
    'step3_native',struct('per_mach',[nativeEntries{:}])));
nativeJson=fullfile(folder,'native.json'); writeJson(nativeJson,payload); trajPath=fullfile(folder,'trajectory.csv');
native=ch4_verify_native_backsub('replay_native',nativeJson,fullfile(folder,'native_out.json'),trajPath);
assert(native.strategies.zero_native.R1_all_ok==all(expectedR1));
assert(isequal(cellfun(@(e)e.R1_feasible,native.strategies.zero_native.per_mach),expectedR1));
actual=native.strategies.step3_native.per_mach;
assert(all(cellfun(@(e)e.trim_status=="CONVERGED" && e.control_failure=="",actual)));
fprintf('NATIVE_JC %s\n',jsonencode(cellfun(@(e)e.J_Ck,actual)));
nativeEta=cellfun(@(e)e.eta_dr,actual); nativeRoll=cellfun(@(e)e.eta_dr_roll,actual);
assert(max(abs(nativeEta-cellfun(@(e)e.eta_dr_caero,nativeEntries)))<1e-12);
assert(max(abs(nativeRoll-cellfun(@(e)e.eta_dr_roll,nativeEntries)))<1e-12);
assert(abs(nativeEta(5)-.9712741348082317)<1e-12 && abs(nativeEta(5)-.487)>.4);
etaAgreement=max(abs(fusion.surrogate_eta_dr-nativeEta));
assert(all(cellfun(@(e)e.pitch_decoupling_pass,actual)),'Ch4:Symmetry','Native pitch decoupling failed.');
assert(etaAgreement<.003,'Ch4:RudderRatioData','Refreshed intrinsic rudder targets disagree with native ratios.');
assert(abs(native.strategies.zero_native.K_A-ka)<1e-10 && abs(native.strategies.zero_native.J_C-jc)<1e-10);
T=readtable(trajPath,TextType='string');
expected=["time_s","alpha_rad","beta_rad","p_rad_s","q_rad_s","r_rad_s","phi_rad", ...
    "elevator_rad","elevator_rate_rad_s","aileron_rad","aileron_rate_rad_s","rudder_rad", ...
    "rudder_rate_rad_s","integral_alpha_rad_s","integral_phi_rad_s","command_fraction", ...
    "trim_alpha_rad","trim_phi_rad","strategy","Mach","trial"];
assert(isequal(string(T.Properties.VariableNames),expected) && all(isfinite(T{:,1:18}),'all'));
for k=1:5
    for strategy=["zero_native","step3_native"]
    for trial=["pitch","roll"]
        t=T.time_s(T.Mach==model.data.machs(k) & T.trial==trial & T.strategy==strategy);
        finish=15; if k>=4, finish=20; end
        assert(t(1)==0 && t(end)==finish && all(diff(t)>0 & diff(t)<=.01+1e-12));
    end
    end
end
results=struct('max_abs_Y_err',r.max_abs_Y_err,'rigid_max_err',r.rigid_max_err, ...
    'max_scalar_odd_batch_error',tailErr,'relative_mass_inertia_error',massErr,'K_A',ka,'J_C',jc, ...
    'R1_passes',sum(cellfun(@(e)e.R1_feasible,recs)),'PF_R1_passes',sum(cellfun(@(e)e.R1_feasible,pfRecs)),'trajectory_rows',height(T), ...
    'native_J_C',native.strategies.step3_native.J_C, ...
    'native_J_C_per_mach',cellfun(@(e)e.J_Ck,actual), ...
    'native_eta_dr',nativeEta,'native_eta_dr_roll',nativeRoll,'rudder_fusion',fusion, ...
    'surrogate_native_eta_max_error',etaAgreement, ...
    'native_sigma_max',cellfun(@(e)e.sigma_max,actual), ...
    'native_quality_violation',cellfun(@(e)e.quality_violation,actual), ...
    'native_pitch_decoupling',cellfun(@(e)e.pitch_decoupling_pass,actual), ...
    'native_pitch_dr_peak_deg',cellfun(@(e)e.pitch_dr_peak_deg,actual), ...
    'native_trim_rudder_deg',cellfun(@(e)e.trim_rudder_deg,actual), ...
    'native_R1_passes',sum(cellfun(@(e)e.R1_feasible,actual)), ...
    'native_R1_per_mach',cellfun(@(e)e.R1_feasible,actual), ...
    'native_min_GM_db',native.strategies.step3_native.min_GM_db, ...
    'native_min_PM_deg',native.strategies.step3_native.min_PM_deg, ...
    'inherited_K_A_error',abs(ka-st.K_A),'inherited_J_C_error',abs(jc-st.J_C));
% Full-budget elastic retuning uses the same warm rows as production.
% For any Mach where baseline M00_ref is already R1-infeasible in Ch3 rigid flight,
% evaluate full-budget elastic recovery on the 5/5-feasible Ch3 P_F_R_star_knee shape.
fullModel=model; fullModel.data.options.smoke_mode=false; tuned=cell(1,3); times=zeros(1,3);
retuneMachs=[2 4 5];
for i=1:3
    k=retuneMachs(i);
    xmRetune=[0 0 0];
    if ~expectedR1(k)
        ep=stPF.per_mach(k); xmRetune=[ep.x_m.m_wing_SF_deg,ep.x_m.m_wing_TW_deg,ep.x_m.m_wing_HL];
    end
    warm=[reshape(h.strategies.P_F_A_R_star_retuned.per_mach(k).weights,1,8); ...
        reshape(stPF.per_mach(k).weights,1,8); ...
        reshape(h.strategies.P_M_R_star_knee.per_mach(k).weights,1,8)];
    started=tic;
    tuned{i}=ch4_static_eval_point(fullModel,s,xmRetune,ones(1,4),8.55,k,"opt_xc",warm,1);
    times(i)=toc(started);
    assert(tuned{i}.control_failure=="" && isequal(size(tuned{i}.weights),[1 8]));
    assert(tuned{i}.pitch_decoupling_pass && tuned{i}.controller_evaluations>=50);
    fprintf('FULL_RETUNE elapsed_s=%.9g %s\n',times(i),jsonencode(tuned{i}));
end
results.full_retune=vertcat(tuned{:}); results.full_retune_elapsed_s=times;
% Invalid warm matrices and fixed-controller matrices must fail cleanly.
invalid=ch4_static_eval_point(model,s,[0 0 0],ones(1,4),8.55,1,"opt_xc",ones(2,7));
assert(~invalid.R1_feasible && invalid.control_failure~="");
invalid=ch4_static_eval_point(model,s,[0 0 0],ones(1,4),8.55,1,"fixed_xc",ones(2,8));
assert(~invalid.R1_feasible && invalid.control_failure~="");
if runSmoke
    summary=run_ch4_coopt(struct('smoke_mode',true,'output_dir',fullfile(folder,'coopt')));
    for name=["hardware_joint","hardware_only_xs"]
        hw=summary.(name); assert(hw.feasible_count>0 && hw.knee.all_static_feasible);
        assert(hw.knee.max_stress_ratio<=.94 && hw.knee.min_eta>=.60);
        assert(all(hw.knee.x_s>=.5 & hw.knee.x_s<=1.5) && hw.knee.x_ns>=6 && hw.knee.x_ns<=11.5);
        assert(hw.knee.bare_mass_kg<=s.bare_mass_base_kg+1e-6);
    end
    decoded=jsondecode(fileread(fullfile(folder,'coopt','ch4_coopt_summary.json')));
    saved=load(fullfile(folder,'coopt','ch4_coopt_results.mat'),'summary');
    assert(decoded.smoke_mode && saved.summary.hardware_joint.feasible_count>0);
    results.joint_feasible=summary.hardware_joint.feasible_count;
    results.only_xs_feasible=summary.hardware_only_xs.feasible_count;
    results.joint_hardware=summary.hardware_joint.knee;
    results.only_xs_hardware=summary.hardware_only_xs.knee;
    results.PF_knee_feasible=summary.coopt_joint.PF_knee.all_feasible;
    results.PM_knee_feasible=summary.coopt_joint.PM_knee.all_feasible;
    results.PF_front_size=numel(summary.coopt_joint.PF_pareto);
    results.PM_front_size=numel(summary.coopt_joint.PM_pareto);
    for name=["hardware_joint","hardware_only_xs"]
        hw=summary.(name); envelope=cell(1,10);
        for k=1:5
            envelope{k}=ch4_static_eval_point(model,s,[0 0 0],hw.knee.x_s,hw.knee.x_ns,k);
            envelope{k+5}=ch4_static_eval_point(model,s,hw.knee.adapted_xm(k,:),hw.knee.x_s,hw.knee.x_ns,k);
        end
        assert(all(cellfun(@(e)e.ch4_static_feasible && e.stress_ratio<=.94,envelope)));
        results.(name+"_envelope")=struct('max_stress_ratio',max(cellfun(@(e)e.stress_ratio,envelope)), ...
            'min_eta_de',min(cellfun(@(e)e.eta_de,envelope)),'min_eta_da',min(cellfun(@(e)e.eta_da,envelope)), ...
            'min_eta_dr',min(cellfun(@(e)e.eta_dr,envelope)),'max_J_Sk',max(cellfun(@(e)e.J_Sk,envelope)), ...
            'max_abs_twist_deg',max(cellfun(@(e)abs(e.twist_tip_deg),envelope)), ...
            'min_q_div_ratio',min(cellfun(@(e)e.q_div_ratio,envelope)));
    end
end
files=dir(fullfile(root,'matlab/ch4_static','*.m'));
for i=1:numel(files)
    messages=checkcode(fullfile(files(i).folder,files(i).name),'-id');
    if ~isempty(messages), disp(messages); end
    assert(isempty(messages),'Ch4:Checkcode','checkcode: %s',files(i).name);
end
results.checkcode_files=numel(files); results.checkcode_messages=0;
fprintf('VERIFICATION_RESULT %s\n',jsonencode(results));
assert(all(cellfun(@(e)e.R1_feasible,tuned)),'Ch4:Retuning','Full-budget elastic retuning did not recover R1 at every requested Mach.');
end

function out=rudderFusionChecks(model,s)
% Compare fusion at the current CG with scaling first, then transferring in 3D.
[Y,cov,cy]=rtm_predict(model,[0 0 0],"smooth");
[Yel,refMass]=ch4_eval_surrogate(s,[0 0 0],ones(1,4),8.55);
pre=struct('Y3',Y,'cov3',cov,'cy3',cy,'Yel',Yel,'mInfo',refMass);
scale=[Y(6);Y(5);Y(6)]; T=diag([-1 1 -1]);
columnErr=0; cgErr=0; additiveErr=0; eta=zeros(1,5);
for k=1:5
    v=Yel((k-1)*45+(1:45)); eta(k)=max(0,min(1.5,v(39)));
    [Ar,~]=rtm_aero(Y(12+(k-1)*21+(1:21)),Y,refMass.cg_total_basic'-[Y(2) cy Y(3)]);
    Ar=reshape(Ar,6,6); refColumn=eta(k)*Ar(:,6);
    for station=[6 8.55 11.5]
        [~,mi]=ch4_eval_surrogate(s,[0 0 0],ones(1,4),station); pre.mInfo=mi;
        [P,~,~,info]=ch4_static_query(model,s,[0 0 0],ones(1,4),station,k,1,pre);
        [A,~]=rtm_aero(Y(12+(k-1)*21+(1:21)),Y,mi.cg_total_basic'-[Y(2) cy Y(3)]);
        A=reshape(A,6,6);
        columnErr=max(columnErr,max(abs(P.controlGain(:,3)-eta(k)*A(:,6))));
        arm=T*(refMass.cg_total_basic-mi.cg_total_basic);
        transferred=refColumn;
        transferred(4:6)=(scale.*refColumn(4:6)+cross(arm,refColumn(1:3)))./scale;
        cgErr=max(cgErr,max(abs(P.controlGain(:,3)-transferred)));
        D=reshape(v(1:24),6,4);
        D(4:6,:)=(scale.*D(4:6,:)+cross(repmat(arm,1,4),D(1:3,:),1))./scale;
        D([2 4 6],[1 3])=0; D([1 3 5],[2 4])=0;
        actualD=[info.dC_a info.dC_b info.dC_de info.dC_da info.dC_dr];
        assert(all(actualD([2 4 6],[1 3])==0,'all') && all(actualD([1 3 5],[2 4 5])==0,'all'));
        additiveErr=max(additiveErr,max(abs(D-actualD(:,1:4)),[],'all'));
        assert(abs(info.eta_dr-eta(k))<1e-12 && abs(info.eta_dr_roll-eta(k))<1e-12);
    end
    pre.mInfo=refMass;
    for fraction=[0 .5]
        [~,~,~,info]=ch4_static_query(model,s,[0 0 0],ones(1,4),8.55,k,fraction,pre);
        assert(abs(info.eta_dr-(1+fraction*(eta(k)-1)))<1e-12);
        if fraction==0, assert(all(info.dC_dr==0)); end
    end
end
assert(columnErr<1e-12 && cgErr<1e-12 && additiveErr<1e-12);
% Explicit native ratios take precedence; nativeD alone keeps legacy behavior.
pre.nativeMass=refMass; pre.nativeD=zeros(6,5); pre.nativeD(:,5)=1e-3*(1:6)';
[~,~,~,legacy]=ch4_static_query(model,s,[0 0 0],ones(1,4),8.55,5,1,pre);
expectedDr=pre.nativeD(:,5); expectedDr([1 3 5])=0;
assert(isequal(legacy.dC_dr,expectedDr));
pre.nativeEtaDr=.97;
[~,~,~,info]=ch4_static_query(model,s,[0 0 0],ones(1,4),8.55,5,.5,pre);
assert(abs(info.eta_dr-.985)<1e-12 && abs(info.eta_dr_roll-.985)<1e-12);
pre.nativeEtaDrRoll=.96;
[~,~,~,info]=ch4_static_query(model,s,[0 0 0],ones(1,4),8.55,5,.5,pre);
assert(abs(info.eta_dr-.985)<1e-12 && abs(info.eta_dr_roll-.96)<1e-12);
[~,~,~,info]=ch4_static_query(model,s,[0 0 0],ones(1,4),8.55,5,0,pre);
assert(all(info.dC_dr==0));
pre=rmfield(pre,{'nativeMass','nativeD','nativeEtaDr','nativeEtaDrRoll'});
for ratio=[-1 2]
    pre.Yel(39)=ratio;
    [~,~,~,info]=ch4_static_query(model,s,[0 0 0],ones(1,4),8.55,1,.5,pre);
    assert(abs(info.eta_dr-(1+.5*(max(0,min(1.5,ratio))-1)))<1e-12);
end
out=struct('max_column_error',columnErr,'max_cg_transfer_error',cgErr, ...
    'max_additive_increment_error',additiveErr,'surrogate_eta_dr',eta);
end

function writeJson(path,value)
fid=fopen(path,'w','n','UTF-8'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(value));
end

function removeTemp(folder)
assert(startsWith(string(folder),string(tempdir)) && isfolder(folder));
rmdir(folder,'s');
end
