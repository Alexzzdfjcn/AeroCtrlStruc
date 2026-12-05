function tests=test_piecewise_xns_xc_diagnosis
%TEST_PIECEWISE_XNS_XC_DIAGNOSIS Read-only real inputs and synthetic trajectories.
tests=functiontests(localfunctions);
end

function setupOnce(t)
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(project,'matlab/rigid6dof'));
t.TestData.cfg=jsondecode(fileread(fullfile(project,'project_config_rigid_r1_closed_loop.json')));
t.TestData.models=readtable(fullfile(project,'output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv'), ...
    'VariableNamingRule','preserve','TextType','string');
t.TestData.geometry=readtable(fullfile(project,'output/MA37B_Morph_9pt_Screening/results_analysis/geometry_9pt_mass_inertia.csv'), ...
    'VariableNamingRule','preserve','TextType','string');
t.TestData.prior=readtable(fullfile(project,'output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_r1_cases.csv'), ...
    'VariableNamingRule','preserve','TextType','string');
t.TestData.source=load(fullfile(project,'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat'),'cases','records');
end

function [P,rows,check]=parameters(t,name,mach,xns)
s=t.TestData.source; j=find(s.cases.source=="Native_Fluent_exact_structure" & s.cases.Mach==mach,1);
old=s.records{j}.P;
[P,rows,check]=piecewise_diagnosis_parameters(t.TestData.models,t.TestData.geometry, ...
    [old.rho old.soundSpeed old.speed0],name,mach,xns);
end

function testZeroContinuityAtBareAndTotalCG(t)
for mach=[.6 1.4 4 8 12]
    [P,~,c]=parameters(t,"M00_ref",mach,7.35);
    for place=["bare","combined"]
        a=c.(place+"_positive"); b=c.(place+"_negative");
        verifyEqual(t,a(:,[1 2 4 5]),b(:,[1 2 4 5]),'AbsTol',1e-15);
        model=P; model.controlGain(:,1)=a(:,3); model.elevatorNegativeGain=b(:,3);
        [inc,missing]=piecewise_elevator_model(model,[-1e-14 0 1e-14]);
        verifyEqual(t,inc(:,2),zeros(6,1),'AbsTol',0);
        verifyLessThan(t,max(abs(inc(:,[1 3])),[],'all'),1e-12);
        verifyEqual(t,missing,[mach==.6 false false]);
    end
end
end

function testSingleSideReplayAll18FluentRecords(t)
models=t.TestData.models; previous=t.TestData.prior; cfg=t.TestData.cfg;
maximum=zeros(1,2);
for j=1:height(models)
    r=models(j,:); [P,rows]=parameters(t,r.case,r.Ma,7.35);
    side=1+double(r.track=="Fluent_negative_secant_diagnostic");
    gains=[P.controlGain(:,1),P.elevatorNegativeGain]; P.controlGain(:,1)=gains(:,side);
    P.elevatorNegativeGain=P.controlGain(:,1); rows=rows([side side],:);
    [load,trim]=piecewise_elevator_trim(P,rows,cfg);
    prior=previous(previous.case==r.case & previous.Mach==r.Ma & previous.source==r.track,:);
    errors=abs([load.elevator_deg-prior.load_elevator_deg,rad2deg(trim.elevator)-prior.strict_1g_elevator_deg]);
    maximum=max(maximum,errors);
    verifyLessThan(t,max(errors),1e-12,sprintf('%s Ma=%g %s',r.case,r.Ma,r.track));
end
fprintf('SINGLE_SIDE_MAX_ABSOLUTE_ERROR load=%.16g strict=%.16g deg\n',maximum);
end

function testSteinerMassAndFullTensorConservation(t)
T=diag([-1 1 -1]); hardware=t.TestData.geometry(t.TestData.geometry.case=="M00_ref",:);
cg=hardware{1,{'bare_cg_basic_x_m','bare_cg_basic_y_m','bare_cg_basic_z_m'}}';
v=hardware{1,{'bare_Ixx_tensor_kg_m2','bare_Iyy_tensor_kg_m2','bare_Izz_tensor_kg_m2', ...
    'bare_Ixy_tensor_kg_m2','bare_Ixz_tensor_kg_m2','bare_Iyz_tensor_kg_m2'}};
Ib=[v(1) v(4) v(5);v(4) v(2) v(6);v(5) v(6) v(3)];
for xns=[6.839 7.35 13.339]
    P=parameters(t,"M00_ref",4,xns); m=hardware.bare_mass_kg; ns=[xns;0;0];
    centre=(m*cg+4000*ns)/(m+4000); bareBasic=T*Ib*T;
    expected=bareBasic+steiner(m,cg-centre)+steiner(4000,ns-centre);
    verifyLessThan(t,abs(P.mass-(m+4000)),1e-12);
    verifyLessThan(t,max(abs(P.cgBasic-centre)),1e-12);
    verifyLessThan(t,norm(P.Ibody-T*expected*T,'fro')/norm(expected,'fro'),1e-12);
    originBare=bareBasic+steiner(m,cg)+steiner(4000,ns);
    originTotal=T*P.Ibody*T+steiner(P.mass,P.cgBasic);
    verifyLessThan(t,norm(originBare-originTotal,'fro')/norm(originBare,'fro'),1e-12);
    if xns==7.35
        combined=hardware{1,{'combined_Ixx_tensor_kg_m2','combined_Iyy_tensor_kg_m2','combined_Izz_tensor_kg_m2', ...
            'combined_Ixy_tensor_kg_m2','combined_Ixz_tensor_kg_m2','combined_Iyz_tensor_kg_m2'}};
        actual=[P.Ibody(1,1) P.Ibody(2,2) P.Ibody(3,3) P.Ibody(1,2) P.Ibody(1,3) P.Ibody(2,3)];
        verifyLessThan(t,max(abs(actual-combined)),1e-12);
    end
end
end

function I=steiner(m,d)
I=m*(dot(d,d)*eye(3)-d*d');
end

function testEmptyAndMultipleFeasibleWindows(t)
A=table((1:5)',false(5,1),'VariableNames',{'x_ns_m','feasible'});
W=piecewise_xns_windows(A,'feasible',"empty"); verifySize(t,W,[0 6]);
A.feasible=[false;true;true;false;true]; W=piecewise_xns_windows(A,'feasible',"test");
verifyEqual(t,W.sampled_start_x_ns_m,[2;5]); verifyEqual(t,W.sampled_end_x_ns_m,[3;5]);
verifyEqual(t,W.lower_outside_x_ns_m,[1;4]); verifyEqual(t,W.upper_outside_x_ns_m(1),4);
verifyTrue(t,isnan(W.upper_outside_x_ns_m(2)));
end

function testThreeDimensionalWrenchConservation(t)
source=struct('sref',3,'cref',2,'bref',7,'cg',[1;2;3],'alpha0',.1);
target=struct('sref',5,'cref',4,'bref',6,'cg',[-2;1;4],'alpha0',.13);
raw=reshape(sin(1:30),6,5); shifted=morph_common_reference(raw,source,target);
restored=morph_common_reference(shifted,target,source);
verifyLessThan(t,max(abs(restored-raw),[],'all'),1e-12);
arm=diag([-1 1 -1])*(source.cg-target.cg);
old=raw; old(:,1)=old(:,1)+old(:,2)*(target.alpha0-source.alpha0);
force=source.sref*old(1:3,:); moment=source.sref*[source.bref;source.cref;source.bref].*old(4:6,:);
verifyLessThan(t,max(abs(target.sref*shifted(1:3,:)-force),[],'all'),1e-12);
actual=target.sref*[target.bref;target.cref;target.bref].*shifted(4:6,:);
verifyLessThan(t,max(abs(actual-moment-cross(repmat(arm,1,5),force,1)),[],'all'),1e-12);
end

function testCrossZeroNonlinearSwitchAndScalarRegression(t)
[P,rows]=parameters(t,"M00_ref",4,7.35); cfg=t.TestData.cfg;
[~,trim,localP]=piecewise_elevator_trim(P,rows,cfg);
m=base_fusion_metrics(localP,trim,cfg); d=rigid_r1_lqi_design(P,trim,m,cfg);
cfg.duration_s=.12; initial=[trim.x;deg2rad(1);deg2rad(-60);trim.aileron;0;0;0];
[s,h]=piecewise_r1_batch_simulate(P,trim,{d},cfg,initial);
scalar=rigid_r1_simulate(P,trim,d,cfg,'pitch',initial);
verifyTrue(t,s(1).crossed_zero_elevator);
verifyLessThan(t,max(abs(h(:,:,1)-scalar.states),[],'all'),1e-10);
verifyLessThan(t,abs(s(1).J_active-scalar.summary.J_active),1e-12);
for k=[1 size(h,1)]
    x=h(k,1:12,1)'; u=[h(k,13,1);h(k,15,1);trim.thrust];
    linear=rmfield(P,{'elevatorNegativeGain','negativeSecantAvailable'});
    if u(1)<0, linear.controlGain(:,1)=P.elevatorNegativeGain; end
    verifyLessThan(t,max(abs(max37b_rigid_rhs(x,u,P)-max37b_rigid_rhs(x,u,linear))),1e-12);
end
P.negativeSecantAvailable=false;
s=piecewise_r1_batch_simulate(P,trim,{d},cfg,initial);
verifyTrue(t,s(1).negative_secant_extrapolated);
end

function testXcInterfaceAndSearchBudgetRegression(t)
[P,rows]=parameters(t,"M00_ref",.6,7.35); cfg=t.TestData.cfg;
[~,trim,localP]=piecewise_elevator_trim(P,rows,cfg); m=base_fusion_metrics(localP,trim,cfg);
original=rigid_r1_lqi_design(P,trim,m,cfg); explicit=rigid_r1_lqi_design(P,trim,m,cfg,[1 1 1]);
verifyEqual(t,original.K,explicit.K,'AbsTol',1e-12);
retuned=rigid_r1_lqi_design(P,trim,m,cfg,[.25 .0625 16]);
verifyGreaterThan(t,norm(retuned.K-original.K,'fro'),1e-4);
cfg.duration_s=.002;
base=struct('case',"synthetic",'Mach',.6,'x_ns_m',7.35,'hardware',"baseline",'static_feasible',true, ...
    'negative_secant_extrapolated',false,'coverage_status',"WITHIN_ELEVATOR_SECANTS");
[evaluations,best]=piecewise_xc_search(P,trim,m,cfg,base);
verifyEqual(t,height(evaluations),65); verifyEqual(t,sum(evaluations.mode=="grid"),45); verifyEqual(t,sum(evaluations.mode=="local"),20);
weights=evaluations{:,{'xc_attitude','xc_integral','xc_input'}};
verifyTrue(t,all(weights>=[.0625 .015625 .25] & weights<=[16 4 1024],'all'));
verifyEqual(t,best{1,{'xc_attitude','xc_integral','xc_input'}},[1 1 1],'AbsTol',1e-12);
end
