function tests = test_morph_ch3_coopt
%TEST_MORPH_CH3_COOPT Independent conservation, leakage, engine and full smoke.
tests=functiontests(localfunctions);
end

function setupOnce(t)
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
o=morph_ch3_options(struct('project_dir',project,'smoke_mode',true,'verbose',true));
d=morph_ch3_data(o); t.TestData.model=morph_ch3_fit(d);
t.TestData.project=project; t.TestData.temp=tempname; mkdir(t.TestData.temp);
t.TestData.formal=fullfile(project,'output/MA37B_Morph_Ch3_AeroCtrl_CoOpt');
t.TestData.formalBefore=inventory(t.TestData.formal);
fprintf('MORPH_CH3_TEST_OUTPUT %s\n',t.TestData.temp);
end

function testOptions(t)
o=morph_ch3_options(struct('smoke_mode',true)); verifyEqual(t,[o.pf_max_candidates o.pm_max_candidates_per_mach o.refine_rounds],[12 15 1]);
verifyEqual(t,morph_ch3_options(struct('x_ns_m',8.5)).x_ns_m,8.5);
for bad={NaN,Inf,5.49,11.51,single(8),[8 9]}
    verifyError(t,@()morph_ch3_options(struct('x_ns_m',bad{1})),'MorphCh3:InvalidXns');
end
verifyError(t,@()morph_ch3_options(struct('typo',true)),'MorphCh3:UnknownOption');
end

function testConservationAndSPD(t)
m=t.TestData.model; d=m.data; maximum=0;
verifyLessThan(t,d.roundtrip_error,1e-13);
terms=["xx","yy","zz","xy","xz","yz"];
for j=1:61
    [P,~,info]=morph_ch3_query(m,d.x(j,:),1,"cbaero");
    mass=d.mass_table(j,:); expected=mass{1,{'combined_cg_basic_x_m','combined_cg_basic_y_m','combined_cg_basic_z_m'}}';
    maximum=max([maximum abs(P.mass-mass.combined_mass_kg) max(abs(P.cgBasic-expected))]);
    values=[P.Ibody(1,1) P.Ibody(2,2) P.Ibody(3,3) P.Ibody(1,2) P.Ibody(1,3) P.Ibody(2,3)];
    for k=1:6, maximum=max(maximum,abs(values(k)-mass.("combined_I"+terms(k)+"_frd_kg_m2"))); end
    for side=1:2
        restored=morph_common_reference(info.combined_pair(:,:,side),info.local_reference,d.common{1});
        verifyLessThan(t,max(abs(restored-info.common_pair(:,:,side)),[],'all'),1e-13);
    end
end
verifyLessThan(t,maximum,1e-9); fprintf('MORPH_CH3_STEINER_MAX_ABS %.17g\n',maximum);
[a,b,c]=ndgrid([-1 1]); u=[a(:) b(:) c(:);morph_ch3_halton(20)];
for j=1:size(u,1)
    x=d.lower+(u(j,:)+1).*(d.upper-d.lower)/2; [P,~,info]=morph_ch3_query(m,x,3);
    verifyGreaterThan(t,min(eig(info.bare_Ibody)),0); verifyGreaterThan(t,min(eig(P.Ibody)),0);
    verifyEqual(t,P.Ibody,P.Ibody','AbsTol',0); verifyEqual(t,P.mass,35535.26710577486,'AbsTol',1e-10);
end
end

function testParametricMassAndReferenceInputs(t)
o=t.TestData.model.data.options; o.output_dir=t.TestData.temp; o.x_ns_m=8.5;
o.baseline_thickness_mm=[7 7 7 5]; h=t.TestData.model.data.mass_table;
h.bare_mass_kg(:)=h.bare_mass_kg(1)+100;
o.mass_csv=fullfile(t.TestData.temp,'derived_mass.csv');
writetable(h,o.mass_csv,'Encoding','UTF-8'); o.expected_bare_mass_kg=h.bare_mass_kg(1);
reference=[2 3 4 5 6]; o.reference_ld_mat=fullfile(t.TestData.temp,'reference.mat');
save(o.reference_ld_mat,'reference');
d=morph_ch3_data(o);
verifyEqual(t,d.x_ns_m,8.5); verifyEqual(t,d.referenceLD,reference);
verifyEqual(t,d.baseline_thickness_mm,[7 7 7 5]); verifyEqual(t,d.bare_mass_kg,h.bare_mass_kg(1),'AbsTol',1e-9);
verifyEqual(t,d.total_mass_kg,h.bare_mass_kg(1)+4000,'AbsTol',1e-9);
verifyEqual(t,d.options.mass_csv,o.mass_csv);
o.expected_bare_mass_kg=o.expected_bare_mass_kg+1;
verifyError(t,@()morph_ch3_data(o),'MorphCh3:Mass');
o.expected_bare_mass_kg=NaN; h.bare_mass_kg(61)=h.bare_mass_kg(61)+1;
writetable(h,o.mass_csv,'Encoding','UTF-8');
verifyError(t,@()morph_ch3_data(o),'MorphCh3:Mass');
end

function testParametricScreenParityAndExportSmoke(t)
m=t.TestData.model; m.data.x_ns_m=8.5; m.data.options.x_ns_m=8.5;
% A derived input exercises mass propagation independently of Fluent's recorded mass.
m.data.bare_mass_kg=m.data.bare_mass_kg+100;
m.data.total_mass_kg=m.data.bare_mass_kg+m.data.nonstructural_mass_kg;
m.data.baseline_thickness_mm=[7 7 7 5]; m.data.options.baseline_thickness_mm=[7 7 7 5];
d=m.data; screen=morph_ch3_screen(m,d.x);
for j=1:61
    for k=1:5
        [P,rows]=morph_ch3_query(m,d.x(j,:),k);
        r=morph_ch3_case(P,rows,d.cfg,d.referenceLD(k),"parametric",d.machs(k));
        verifyEqual(t,r.x_ns_m,8.5); verifyEqual(t,r.mass_kg,d.total_mass_kg);
        verifyEqual(t,r.static_feasible,screen.valid(j,k));
        verifyEqual(t,[r.LD_ratio r.SM r.Cn_beta_dynamic r.LCDP r.CD], ...
            [screen.ratio(j,k) screen.SM(j,k) screen.dynamic(j,k) screen.LCDP(j,k) screen.CD(j,k)],'AbsTol',1e-9);
    end
end
o=d.options; o.output_dir=fullfile(t.TestData.temp,'parametric_smoke');
o.pf_max_candidates=1; o.pm_max_candidates_per_mach=1; o.refine_rounds=0;
o.static_pool_size=1; o.static_local_starts=1; o.static_local_steps=1;
o.mass_csv=fullfile(t.TestData.temp,'parametric_mass.csv'); h=d.mass_table;
h.bare_mass_kg(:)=d.bare_mass_kg; writetable(h,o.mass_csv,'Encoding','UTF-8');
o.expected_bare_mass_kg=d.bare_mass_kg;
summary=run_morph_ch3_coopt(o);
verifyEqual(t,summary.x_ns_m,8.5); verifyEqual(t,summary.bare_mass_kg,d.bare_mass_kg,'AbsTol',1e-9);
verifyEqual(t,summary.baseline_thickness_mm,[7 7 7 5]);
written=jsondecode(fileread(fullfile(o.output_dir,'chapter3_coopt_summary.json')));
verifyEqual(t,written.x_ns_m,8.5); verifyEqual(t,written.mass_csv,o.mass_csv);
writeMetrics(t,'parametric_smoke',summary);
end

function testZeroValidationLeakage(t)
m=t.TestData.model; d=m.data; d.high(d.val_ids+1,:)=d.high(d.val_ids+1,:)+1e6;
changed=morph_ch3_fit(d);
verifyEqual(t,changed.corrected,m.corrected,'AbsTol',0);
verifyEqual(t,changed.fluent_only,m.fluent_only,'AbsTol',0);
before=morph_ch3_predict(m,d.x); after=morph_ch3_predict(changed,d.x);
verifyEqual(t,after,before,'AbsTol',0);
verifyEqual(t,morph_ch3_predict(changed,d.x,"holdout"),morph_ch3_predict(m,d.x,"holdout"),'AbsTol',0);
verifyEqual(t,numel(m.holdout_training_ids),57); verifyFalse(t,any(ismember(d.val_ids,m.holdout_training_ids)));
fprintf('MORPH_CH3_VALIDATION_TARGET_LEAKAGE_MAX_ABS 0\n');
end

function testLOOAndSmoothness(t)
u=morph_ch3_halton(12); y=[1+u(:,1)+u(:,2).^2 sin(u(:,3))];
[bundle,metrics]=morph_ch3_regression("fit",u,y,zeros(12,0),"smooth");
verifyEqual(t,sqrt(mean((bundle.loo_predictions-y).^2,1))',metrics.loo_rmse,'AbsTol',1e-14);
probe=[.125 -.16 .2]; h=1e-5;
left=morph_ch3_regression("predict",bundle,probe-[h 0 0],zeros(1,0));
mid=morph_ch3_regression("predict",bundle,probe,zeros(1,0));
right=morph_ch3_regression("predict",bundle,probe+[h 0 0],zeros(1,0));
verifyLessThan(t,max(abs((right-mid)/h-(mid-left)/h)),1e-3);
m=t.TestData.model; [~,coverage]=morph_ch3_predict(m,m.data.x);
verifyEqual(t,coverage.nearest_sample_id,m.data.ids); verifyEqual(t,coverage.nearest_distance_u,zeros(61,1),'AbsTol',0);
verifyTrue(t,all(coverage.inside_training_hull));
end

function testVectorScreenAgainstNativeEngine(t)
m=t.TestData.model; d=m.data; screen=morph_ch3_screen(m,d.x); maximum=0;
for j=1:61
    for k=1:5
        [P,rows]=morph_ch3_query(m,d.x(j,:),k);
        r=morph_ch3_case(P,rows,d.cfg,d.referenceLD(k),"check",d.machs(k));
        verifyEqual(t,r.static_feasible,screen.valid(j,k));
        maximum=max(maximum,abs(r.LD_ratio-screen.ratio(j,k)));
        verifyEqual(t,[r.SM r.Cn_beta_dynamic r.LCDP r.CD], ...
            [screen.SM(j,k) screen.dynamic(j,k) screen.LCDP(j,k) screen.CD(j,k)],'AbsTol',1e-9);
    end
end
verifyLessThan(t,maximum,1e-9); fprintf('MORPH_CH3_SCREEN_MAX_LD_RATIO_ABS %.17g\n',maximum);
end

function testParetoAndExactMinkowski(t)
KA=[1 1 2 3 2 3 NaN]; JC=[2 2 3 4 5 2 0];
verifyEqual(t,morph_ch3_pareto(KA,JC),6);
F=table([1;2;3],[1;2;3],[1;2;3],'VariableNames',{'candidate_id','K_A','J_C'});
G=F; G.candidate_id=G.candidate_id+3;
combined=morph_ch3_minkowski({F,G},[.3 .7]);
[a,b]=ndgrid(1:3); k=.3*F.K_A(a(:))+.7*G.K_A(b(:)); j=.3*F.J_C(a(:))+.7*G.J_C(b(:));
indices=morph_ch3_pareto(k,j);
verifyEqual(t,sortrows(combined{:,{'K_A','J_C'}}),sortrows([k(indices) j(indices)]),'AbsTol',0);
end

function testSourceHash(t)
verifyEqual(t,morph_ch3_source_hash(''),'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
verifyEqual(t,morph_ch3_source_hash('abc'),'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
verifyEqual(t,morph_ch3_source_hash('abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq'), ...
    '248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1');
[~,backend]=morph_ch3_rk4_mex;
verifyEqual(t,backend.source_sha256,string(morph_ch3_source_hash(morph_ch3_rk4_source)));
verifyTrue(t,startsWith(backend.cache_dir,string(fullfile(tempdir,'morph_ch3_rk4_mex'))));
verifyEqual(t,string(morph_ch3_source_hash(fileread(fullfile(backend.cache_dir,'rk4_kernel.c')))),backend.source_sha256);
end

function testRk4BackendsFiveMach(t)
m=t.TestData.model; d=m.data; maximum=zeros(1,3); flags=false(1,3);
[kernel,backend]=morph_ch3_rk4_mex; verifyFalse(t,isempty(kernel));
verifyEqual(t,backend.backend,"MEX_C_TEMPDIR");
weights=[1 1 1;.25 .0625 64;4 1 1];
for k=1:5
    [P,rows]=morph_ch3_query(m,[0 0 0],k,"true"); trim=unpowered_btt_trim(P,rows,d.cfg);
    designs=cell(3,1);
    for j=1:3, designs{j}=morph_ch3_lqi(P,trim,d.cfg,weights(j,:)); end
    [old,oldHistory]=unpowered_btt_batch_simulate(P,trim,designs,d.cfg);
    [pure,pureHistory,path]=morph_ch3_batch_simulate(P,trim,designs,d.cfg,[],"matlab");
    verifyEqual(t,path,"PURE_MATLAB_FALLBACK");
    [native,nativeHistory,path]=morph_ch3_batch_simulate(P,trim,designs,d.cfg,[],"mex");
    verifyEqual(t,path,"MEX_C_TEMPDIR");
    [serial,serialHistory]=morph_ch3_batch_simulate(P,trim,designs,d.cfg,[],"mex_serial");
    verifyEqual(t,size(nativeHistory),[7501 12 6]);
    maximum=max(maximum,[compareSimulation(t,pure,pureHistory,old,oldHistory), ...
        compareSimulation(t,native,nativeHistory,old,oldHistory), ...
        compareSimulation(t,native,nativeHistory,pure,pureHistory)]);
    verifyTrajectoryMetrics(t,pure,pureHistory,trim,d.cfg);
    verifyTrajectoryMetrics(t,native,nativeHistory,trim,d.cfg);
    verifyTrajectoryMetrics(t,serial,serialHistory,trim,d.cfg);
    compact=morph_ch3_batch_simulate(P,trim,designs,d.cfg,[],"matlab"); verifyEqual(t,compact,pure,'AbsTol',0);
    compact=morph_ch3_batch_simulate(P,trim,designs,d.cfg,[],"mex"); verifyEqual(t,compact,native,'AbsTol',0);
    verifyEqual(t,serial,native,'AbsTol',0); verifyEqual(t,serialHistory,nativeHistory,'AbsTol',0);
    flags=flags | [any(~[old.no_saturation]),any([old.crossed_zero_elevator]),any(~[old.elevator_in_sample_interval])];
    fprintf('MORPH_CH3_RK4_REGRESSION Ma=%g maxabs=%.17g\n',d.machs(k),max(maximum));
end
writeMetrics(t,'rk4_metrics',struct('machs',d.machs,'history_steps',7501,'controllers_per_mach',3, ...
    'pure_vs_original_max_abs',maximum(1),'mex_vs_original_max_abs',maximum(2), ...
    'mex_vs_pure_max_abs',maximum(3),'openmp_vs_serial_max_abs',0,'logical_flags_exact',true, ...
    'observed_saturation_zero_crossing_extrapolation',flags,'backend',backend));
end

function testRk4ProjectionAndFlags(t)
m=t.TestData.model; d=m.data; [P,rows]=morph_ch3_query(m,[0 0 0],3,"true");
trim=unpowered_btt_trim(P,rows,d.cfg); design=morph_ch3_lqi(P,trim,d.cfg,[1 1 1]);
cfg=d.cfg; cfg.duration_s=.16; cfg.command_times_s=[0 .02 .08 .12];
cfg.elevator_position_limit_deg=.1; cfg.aileron_position_limit_deg=.1; cfg.actuator_rate_limit_deg_s=1;
initial=[trim.x;deg2rad(.2);deg2rad(2);deg2rad(-.2);deg2rad(-2);1;1];
P.negativeSecantAvailable=false;
[old,H]=unpowered_btt_batch_simulate(P,trim,{design},cfg,initial);
[pure,Hp]=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"matlab");
[native,Hn,path]=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"mex");
verifyEqual(t,path,"MEX_C_TEMPDIR");
compareSimulation(t,pure,Hp,old,H); compareSimulation(t,native,Hn,old,H);
verifyTrue(t,all(~[native.no_saturation])); verifyTrue(t,all([native.crossed_zero_elevator]));
verifyTrue(t,all([native.negative_secant_extrapolated])); verifyFalse(t,any([native.elevator_in_sample_interval]));
verifyLessThanOrEqual(t,max(abs(Hn(:,[7 9],:)),[],'all'),deg2rad(.1));
verifyLessThanOrEqual(t,max(abs(Hn(:,[8 10],:)),[],'all'),deg2rad(1));
verifyEqual(t,Hn(1,[8 10],:),zeros(1,2,2),'AbsTol',0);
% A nonzero arm exercises the complete reference-point moment term.
P.armBody=[.03;-.01;.02]; initial(1)=deg2rad(86);
[old,H]=unpowered_btt_batch_simulate(P,trim,{design},cfg,initial);
[native,Hn]=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"mex");
[pure,Hp]=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"matlab");
compareSimulation(t,native,Hn,old,H); compareSimulation(t,pure,Hp,old,H);
verifyFalse(t,any([native.bounded]));
% Invalid derivatives retain the last finite state and reject the trial.
P.C0(1)=NaN;
[old,H]=unpowered_btt_batch_simulate(P,trim,{design},cfg,initial);
[native,Hn]=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"mex");
[pure,Hp]=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"matlab");
compareSimulation(t,native,Hn,old,H); compareSimulation(t,pure,Hp,old,H);
verifyFalse(t,any([native.finite])); verifyFalse(t,any([native.no_saturation]));
end

function testFlyingQualitiesEdgeCases(t)
m=t.TestData.model; d=m.data; [P,rows]=morph_ch3_query(m,[0 0 0],5,"true");
trim=unpowered_btt_trim(P,rows,d.cfg); design=morph_ch3_lqi(P,trim,d.cfg,[1 1 1]);
cfg=d.cfg; cfg.duration_s=.006; cfg.command_times_s=[.003 .004 8 9];
for value=[0 NaN Inf]
    initial=[trim.x;trim.elevator;0;trim.aileron;0;0;0]; initial([1 6])=initial([1 6])+value;
    [pure,Hp]=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"matlab");
    [native,Hn]=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"mex");
    serial=morph_ch3_batch_simulate(P,trim,{design},cfg,initial,"mex_serial");
    compareSimulation(t,native,Hn,pure,Hp); verifyEqual(t,serial,native,'AbsTol',0);
    verifyTrajectoryMetrics(t,pure,Hp,trim,cfg); verifyTrajectoryMetrics(t,native,Hn,trim,cfg);
    verifyTrue(t,all(isinf([native.rise_time_90_s])));
    [q,penalty]=morph_ch3_flying_qualities(native,cfg); verifyFalse(t,q.fq_pass);
    verifyTrue(t,isfinite(penalty));
    if ~isfinite(value), verifyTrue(t,all(isnan([native.overshoot_pct]))); end
end
s=repmat(struct('rise_time_90_s',3,'overshoot_pct',15,'hold_end_deg',2),2,1); s(2).hold_end_deg=4.25;
[q,penalty]=morph_ch3_flying_qualities(s,d.cfg); verifyTrue(t,q.fq_pass); verifyEqual(t,penalty,0);
s(1).rise_time_90_s=Inf; [q,penalty]=morph_ch3_flying_qualities(s,d.cfg);
verifyFalse(t,q.fq_pass); verifyEqual(t,penalty,10);
end

function testEngineRegressionFiveMach(t)
m=t.TestData.model; d=m.data; project=t.TestData.project;
models=readtable(fullfile(project,'output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv'), ...
    'VariableNamingRule','preserve','TextType','string');
geometry=readtable(fullfile(project,'output/MA37B_Morph_9pt_Screening/results_analysis/geometry_9pt_mass_inertia.csv'), ...
    'VariableNamingRule','preserve','TextType','string');
maximum=0; gainMaximum=0; wrappedTime=zeros(1,5); caseMaximum=0;
lqiOriginalTime=wrappedTime; lqiCachedTime=wrappedTime;
for k=1:5
    [old,P,trim]=unpowered_piecewise_diagnosis_case(models,geometry,d.environment(k,:),"M00_ref",d.machs(k),7.35,d.cfg,d.referenceLD(k));
    [~,rows]=piecewise_diagnosis_parameters(models,geometry,d.environment(k,:),"M00_ref",d.machs(k),7.35);
    P.x_ns_m=d.x_ns_m;
    [new,~,newTrim]=morph_ch3_case(P,rows,d.cfg,d.referenceLD(k),"M00_ref",d.machs(k));
    values=[abs(old.trim_alpha_deg-new.trim_alpha_deg),abs(old.trim_elevator_deg-new.trim_elevator_deg), ...
        abs(old.SM-new.SM),abs(old.Cn_beta_dynamic-new.Cn_beta_dynamic),abs(old.LD-new.LD)];
    verifyLessThan(t,max(values),1e-12);
    caseMaximum=max(caseMaximum,max(values));
    original=unpowered_btt_lqi_design(P,trim,d.cfg,[1 1 1]); wrapped=morph_ch3_lqi(P,newTrim,d.cfg,[1 1 1]);
    verifyEqual(t,wrapped.K,original.K,'AbsTol',1e-12);
    timer=tic; [wrappedRows,wrappedChoice]=morph_ch3_xc_search(P,newTrim,d.cfg,old); wrappedTime(k)=toc(timer);
    verifyEqual(t,height(wrappedRows),73); verifyEqual(t,sum(wrappedRows.mode=="grid"),49);
    verifyEqual(t,sum(wrappedRows.mode=="local"),24);
    weights=wrappedRows{:,{'xc_attitude','xc_integral','xc_input'}}; originals=cell(73,1);
    verifyTrue(t,all(weights>=[.001 .0625 .004] & weights<=[16 4096 256],'all'));
    [a,b,c]=ndgrid([.004 .25 4],[.25 4 64 1024],[.015625 .0625 .25 4]);
    verifyEqual(t,weights(1:49,:),[a(:) b(:) c(:);1 1 1],'AbsTol',0);
    verifyEqual(t,wrappedChoice{1,{'xc_attitude','xc_integral','xc_input'}},[1 1 1],'AbsTol',0);
    timer=tic;
    for j=1:73, originals{j}=unpowered_btt_lqi_design(P,trim,d.cfg,weights(j,:)); end
    lqiOriginalTime(k)=toc(timer); cached=cell(73,1); timer=tic;
    for j=1:73, cached{j}=morph_ch3_lqi(P,trim,d.cfg,weights(j,:)); end
    lqiCachedTime(k)=toc(timer);
    [sims,H]=morph_ch3_batch_simulate(P,trim,cached,d.cfg); verifyTrajectoryMetrics(t,sims,H,trim,d.cfg);
    direct=historyMetrics(H,trim,d.cfg);
    for j=1:73
        verifyEqual(t,cached{j}.K,originals{j}.K,'AbsTol',1e-12);
        verifyEqual(t,cached{j}.allMargins,originals{j}.allMargins,'AbsTol',1e-12);
        gainMaximum=max(gainMaximum,max(abs(cached{j}.K-originals{j}.K),[],'all'));
        pair=direct(2*j-1:2*j); [q,fqViolation]=morph_ch3_flying_qualities(pair,d.cfg);
        for field=fieldnames(q)', verifyEqual(t,wrappedRows.(field{1})(j),q.(field{1}),'AbsTol',1e-12); end
        samples=sims(2*j-1:2*j); expected=cached{j}.marginPass && all([samples.no_saturation]) && ...
            all([samples.bounded]) && all([samples.finite]) && q.fq_pass;
        verifyEqual(t,wrappedRows.R1_feasible(j),expected);
        gm=min(originals{j}.GM_dB); pm=min(originals{j}.PM_deg);
        verifyEqual(t,[wrappedRows.GM_min_db(j) wrappedRows.PM_min_deg(j) wrappedRows.sigma_max_per_s(j)], ...
            [gm pm originals{j}.sigmaMax],'AbsTol',1e-12);
        violation=max(0,(6-gm)/6)+max(0,(45-pm)/45)+max(0,originals{j}.sigmaMax)+ ...
            double(~all([samples.no_saturation]))+double(~all([samples.bounded]))+double(~all([samples.finite]))+fqViolation;
        verifyEqual(t,wrappedRows.R1_violation(j),violation,'AbsTol',1e-12);
        maximum=max(maximum,abs(wrappedRows.J_Ck(j)-mean([samples.J_active])));
    end
    if k==5
        choice=wrappedChoice(2,:); verifyTrue(t,choice.R1_feasible); verifyTrue(t,choice.fq_pass);
        verifyLessThanOrEqual(t,choice.pitch_rise_time_90_s,3); verifyLessThanOrEqual(t,choice.pitch_overshoot_pct,15);
        verifyLessThanOrEqual(t,choice.pitch_hold_error_pct,5); verifyGreaterThanOrEqual(t,choice.roll_hold_reach_pct,85);
        fields={'Mach','xc_attitude','xc_integral','xc_input','R1_feasible','fq_pass', ...
            'pitch_rise_time_90_s','pitch_overshoot_pct','pitch_hold_end_deg','pitch_hold_error_pct', ...
            'roll_hold_end_deg','roll_hold_reach_pct','GM_min_db','PM_min_deg','elevator_peak_deg', ...
            'elevator_rate_peak_deg_s','aileron_peak_deg','no_saturation'};
        writeMetrics(t,'ma12_tracking',table2struct(choice(:,fields)));
        disp(choice(:,{'xc_attitude','xc_integral','xc_input','R1_feasible','pitch_rise_time_90_s', ...
            'pitch_overshoot_pct','pitch_hold_error_pct','roll_hold_reach_pct'}));
    end
    fprintf('MORPH_CH3_ENGINE_REGRESSION Ma=%g maxabs=%.17g new_s=%.6f\n',d.machs(k),maximum,wrappedTime(k));
end
verifyLessThan(t,maximum,1e-12);
% Use the actual 73 search weights to measure independent-trajectory parallelism.
timer=tic; parallel=morph_ch3_batch_simulate(P,trim,cached,d.cfg,[],"mex"); parallelTime=toc(timer);
timer=tic; serial=morph_ch3_batch_simulate(P,trim,cached,d.cfg,[],"mex_serial"); serialTime=toc(timer);
verifyEqual(t,parallel,serial,'AbsTol',0);
writeMetrics(t,'engine_metrics',struct('machs',d.machs,'search_73_s',wrappedTime,'lqi_original_73_s',lqiOriginalTime, ...
    'lqi_cached_73_s',lqiCachedTime,'search_max_abs',maximum,'case_max_abs',caseMaximum,'gain_max_abs',gainMaximum, ...
    'mex_parallel_73_s',parallelTime,'mex_serial_73_s',serialTime));
end

function testBaseLqiFallback(t)
m=t.TestData.model; d=m.data;
[P,rows]=morph_ch3_query(m,[0 0 0],3,"true"); trim=unpowered_btt_trim(P,rows,d.cfg);
original=morph_ch3_lqi(P,trim,d.cfg,[1 1 1]); fallback=morph_ch3_lqi(P,trim,d.cfg,[1 1 1],"base");
verifyLessThan(t,norm(original.K-fallback.K,'fro')/norm(original.K,'fro'),1e-10);
verifyEqual(t,fallback.GM_dB,original.GM_dB,'AbsTol',1e-2);
verifyEqual(t,fallback.PM_deg,original.PM_deg,'AbsTol',1e-2);
verifyLessThan(t,fallback.frequencyCrossingResidual,1e-8);
verifyLessThan(t,fallback.careRelativeResidual,1e-7);
end

function testCompleteTemporarySmoke(t)
out=fullfile(t.TestData.temp,'smoke');
o=struct('project_dir',t.TestData.project,'smoke_mode',true,'pf_max_candidates',12, ...
    'pm_max_candidates_per_mach',15,'refine_rounds',1,'output_dir',out,'verbose',true);
timer=tic; summary=run_morph_ch3_coopt(o); elapsed=toc(timer); names=targetFiles();
for j=1:numel(names), verifyTrue(t,isfile(fullfile(out,names(j))),names(j)); end
verifyEqual(t,summary.external_solver_calls,0);
s=load(fullfile(out,'chapter3_coopt_results.mat'),'optimization','comparison','holdout'); opt=s.optimization;
closed=s.holdout.closedloop;
verifyTrue(t,all(closed.comparison=="INDEPENDENT_EQUAL_73_BUDGET_TUNING"));
verifyTrue(t,all(~closed.R1_feasible | closed.fq_pass));
verifyTrue(t,all(~closed.shared_true_xc_R1_feasible | closed.shared_true_xc_fq_pass));
verifyEqual(t,s.comparison.xc_evaluations_per_condition,73*ones(height(s.comparison),1));
labels=["PF","PM"]; fronts={opt.pareto_PF,opt.pareto_PM};
for j=1:2
    csv=readtable(fullfile(out,"pareto_"+labels(j)+"_joint.csv"),'VariableNamingRule','preserve');
    verifyEqual(t,csv{:,{'K_A','J_C'}},fronts{j}{:,{'K_A','J_C'}},'AbsTol',0);
    verifyEqual(t,numel(morph_ch3_pareto(csv.K_A,csv.J_C)),height(csv));
end
verifyEqual(t,numel(morph_ch3_pareto(opt.pareto_PF.K_A,opt.pareto_PF.J_C)),height(opt.pareto_PF));
verifyEqual(t,numel(morph_ch3_pareto(opt.pareto_PM.K_A,opt.pareto_PM.J_C)),height(opt.pareto_PM));
for j=[4 5]
    base=s.comparison(j,:); verifyTrue(t,base.all_feasible,'Required comparison anchor must be feasible in this smoke.');
    dominates=opt.pareto_PM.K_A>=base.K_A & opt.pareto_PM.J_C<=base.J_C;
    verifyTrue(t,any(dominates),'PM front must dominate/equal the mandatory anchor.');
end
verifyTrue(t,all(cellfun(@(r)r.controller_evaluations==73,opt.records)));
for j=1:numel(opt.records)
    weights=opt.records{j}.xc_evaluations(:,1:3);
    verifyTrue(t,all(weights>=[.001 .0625 .004] & weights<=[16 4096 256],'all'));
end
verifyEqual(t,inventory(t.TestData.formal),t.TestData.formalBefore);
[~,backend]=morph_ch3_rk4_mex("status"); verifyEqual(t,summary.rk4_backend,backend.backend);
written=jsondecode(fileread(fullfile(out,'chapter3_coopt_summary.json')));
verifyEqual(t,string(written.rk4_backend),backend.backend);
verifyEqual(t,[written.controller_grid_evaluations written.controller_local_evaluations],[49 24]);
verifyEqual(t,written.xc_bounds.lower(:)',[.001 .0625 .004]); verifyEqual(t,written.xc_bounds.upper(:)',[16 4096 256]);
verifyEqual(t,[written.flying_qualities_limits.pitch_rise_time_90_max_s written.flying_qualities_limits.pitch_overshoot_max_pct ...
    written.flying_qualities_limits.pitch_hold_error_max_pct written.flying_qualities_limits.roll_hold_reach_min_pct],[3 15 5 85]);
backsubFile=fullfile(out,'backsubstitution_candidates.csv');
import=detectImportOptions(backsubFile,'Delimiter',',','VariableNamingRule','preserve');
import=setvartype(import,{'used_by_strategies','used_at_machs'},'string');
import=setvartype(import,'is_representative_strategy','logical'); backsub=readtable(backsubFile,import);
verifyBacksubstitution(t,backsub,opt,morph_ch3_options(o));
module=fullfile(t.TestData.project,'matlab/morph_coopt'); buildFiles=dir(fullfile(module,'**/*'));
for j=find(~[buildFiles.isdir])
    [~,~,extension]=fileparts(buildFiles(j).name);
    verifyFalse(t,ismember(lower(string(extension)),[".c",".obj",".mexw64",".pdb",".lib",".exp"]));
end
writeMetrics(t,'smoke_metrics',struct('output_dir',out,'wall_elapsed_s',elapsed,'controller_cases',summary.controller_cases, ...
    'controller_evaluations',summary.controller_evaluations,'rk4_backend',summary.rk4_backend, ...
    'backsubstitution_count',height(backsub),'representative_count',sum(backsub.is_representative_strategy), ...
    'formal_output_exists',isfolder(t.TestData.formal),'formal_output_unchanged',true,'repository_build_artifacts',0,'standard_files',numel(names)));
fprintf('MORPH_CH3_SMOKE_WALL_S %.17g\n',elapsed);
fprintf('MORPH_CH3_SMOKE_OUTPUT %s\n',out);
end

function maximum=compareSimulation(t,actual,history,expected,reference)
fields=fieldnames(expected); trimmed=actual;
extra=setdiff(fieldnames(actual),fields); if ~isempty(extra), trimmed=rmfield(trimmed,extra); end
verifyEqual(t,trimmed,expected,'AbsTol',1e-12); verifyEqual(t,history,reference,'AbsTol',1e-12);
delta=abs(history-reference); maximum=max(delta(isfinite(delta)),[],'all');
if isempty(maximum), maximum=0; end
for j=1:numel(fields)
    value=actual(1).(fields{j});
    if islogical(value), verifyEqual(t,[actual.(fields{j})],[expected.(fields{j})]);
    else
        left=[actual.(fields{j})]; right=[expected.(fields{j})];
        verifyEqual(t,isnan(left),isnan(right)); verifyEqual(t,isinf(left),isinf(right));
        finite=isfinite(left) & isfinite(right); delta=abs(left(finite)-right(finite));
        if ~isempty(delta), maximum=max(maximum,max(delta)); end
    end
end
end

function verifyTrajectoryMetrics(t,s,H,trim,cfg)
direct=historyMetrics(H,trim,cfg); names=fieldnames(direct);
verifyEqual(t,numel(fieldnames(s)),20);
for field=names'
    actual=[s.(field{1})]; expected=[direct.(field{1})];
    verifyEqual(t,actual,expected,'AbsTol',1e-12);
    verifyEqual(t,isnan(actual),isnan(expected)); verifyEqual(t,isinf(actual),isinf(expected));
end
end

function direct=historyMetrics(H,trim,cfg)
steps=size(H,1)-1; first=max(0,min(steps,round(cfg.command_times_s(1)/cfg.dt_s)));
hold=max(0,min(steps,round(cfg.command_times_s(3)/cfg.dt_s)));
direct=repmat(struct('rise_time_90_s',Inf,'overshoot_pct',NaN,'hold_end_deg',NaN),size(H,3),1);
for j=1:numel(direct)
    if mod(j,2)==1, active=(H(:,1,j)-trim.alpha)*(180/pi); amplitude=cfg.pitch_command_deg;
    else, active=(H(:,6,j)-trim.phi)*(180/pi); amplitude=cfg.roll_command_deg; end
    direct(j).hold_end_deg=active(hold+1);
    if any(~isfinite(active)), continue; end
    reached=find(active(first+1:hold+1)>=.90*amplitude,1);
    if ~isempty(reached), direct(j).rise_time_90_s=(first+reached-1)*cfg.dt_s-cfg.command_times_s(1); end
    direct(j).overshoot_pct=max(0,(max(active)-amplitude)/amplitude)*100;
end
end

function verifyBacksubstitution(t,T,opt,o)
verifyClass(t,T.is_representative_strategy,'logical');
verifyTrue(t,all(diff(double(T.is_representative_strategy))<=0));
x=T{:,{'m_wing_SF_deg','m_wing_HL_mm','tail_deg'}}; machs=[.6 1.4 4 8 12];
verifyGreaterThan(t,height(T),0);
for j=1:height(T)
    names=strings(0,1); usedMachs=zeros(0,1);
    for strategy=opt.strategies
        for k=1:5
            id=strategy.ids(k);
            if id>0 && isequal(opt.records{id}.x,x(j,:))
                names(end+1,1)=strategy.name; usedMachs(end+1,1)=machs(k); %#ok<AGROW>
            end
        end
    end
    verifyEqual(t,T.is_representative_strategy(j),~isempty(names));
    if isempty(names), verifyEqual(t,T.used_by_strategies(j),"Pareto_front_only");
    else
        verifyEqual(t,T.used_by_strategies(j),join(unique(names,'stable'),';'));
        verifyEqual(t,T.used_at_machs(j),join(string(compose('%g',unique(usedMachs))),';'));
    end
    listed=sscanf(strrep(T.used_at_machs(j),';',' '),'%f');
    verifyTrue(t,all(ismember(listed,machs))); verifyFalse(t,isempty(listed));
end
verifyTrue(t,startsWith(string(o.output_dir),string(tempdir)));
end

function writeMetrics(t,name,value)
fid=fopen(fullfile(t.TestData.temp,name+".json"),'w','n','UTF-8'); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,'PrettyPrint',true));
end

function names=targetFiles()
names=["multifidelity_stage1_metrics.csv","multifidelity_stage2_metrics.csv","multifidelity_61_corrected_aero.csv", ...
    "holdout_4pt_aero_comparison.csv","holdout_4pt_closedloop_comparison.csv", ...
    "pareto_PF_joint.csv","pareto_PM_per_mach.csv","pareto_PM_joint.csv", ...
    "strategy_comparison_summary.csv","strategy_per_mach_details.csv","contribution_decomposition.csv", ...
    "selected_trajectories.csv","backsubstitution_candidates.csv","chapter3_coopt_results.mat","chapter3_coopt_summary.json"];
end

function value=inventory(folder)
value=struct('exists',isfolder(folder),'files',strings(0,1),'bytes',zeros(0,1),'dates',zeros(0,1));
if ~value.exists, return; end
files=dir(fullfile(folder,'**/*')); files=files(~[files.isdir]);
value.files=string(fullfile({files.folder},{files.name}))'; value.bytes=[files.bytes]'; value.dates=[files.datenum]';
end
