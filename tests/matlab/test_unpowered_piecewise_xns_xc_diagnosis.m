function tests=test_unpowered_piecewise_xns_xc_diagnosis
%TEST_UNPOWERED_PIECEWISE_XNS_XC_DIAGNOSIS Read-only inputs and independent checks.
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
t.TestData.source=load(fullfile(project,'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat'),'cases','records');
end

function [P,trim,rows]=parameters(t,name,mach,xns)
s=t.TestData.source; j=find(s.cases.source=="Native_Fluent_exact_structure" & s.cases.Mach==mach,1);
old=s.records{j}.P;
[P,rows]=piecewise_diagnosis_parameters(t.TestData.models,t.TestData.geometry, ...
    [old.rho old.soundSpeed old.speed0],name,mach,xns);
P.nz=rows.n_z(1); trim=unpowered_btt_trim(P,rows,t.TestData.cfg);
end

function testUnpoweredAllConditionsAndLoadCrosscheck(t)
for name=["M00_ref","M01_center"]
    machs=[.6 1.4 4 8 12]; if name=="M01_center", machs=[.6 8 12]; end
    for mach=machs
        for xns=[7.35 8.839]
            [P,trim]=parameters(t,name,mach,xns);
            verifyEqual(t,trim.status,"CONVERGED"); verifySize(t,trim.x,[6 1]); verifySize(t,trim.u,[2 1]);
            verifyLessThan(t,trim.scaledResidual,1e-12);
            verifyLessThan(t,norm(unpowered_btt_rhs(trim.x,trim.u,P),inf),1e-8);
            verifyEqual(t,trim.side,1+double(trim.elevator<0));
            verifyLessThan(t,abs(trim.symmetric_elevator_difference_deg),1e-3);
            verifyLessThan(t,abs(trim.symmetric_alpha_difference_deg),1e-3);
            expected=1; if mach==8, expected=.89; elseif mach==12, expected=.75; end
            verifyEqual(t,P.nz,expected);
            d=unpowered_btt_lqi_design(P,trim,t.TestData.cfg);
            verifyEqual(t,d.controllabilityRank,8);
            verifyLessThan(t,d.careRelativeResidual,1e-7);
            verifyLessThan(t,d.jacobianRelativeDifference,1e-6);
        end
    end
end
end

function testFiveUnknownNewtonAndSignConsistency(t)
[P,~,rows]=parameters(t,"M00_ref",4,8.839);
P.C0([2 4 6])=P.C0([2 4 6])+[.001;.0001;-.0001];
trim=unpowered_btt_trim(P,rows,t.TestData.cfg);
verifyEqual(t,trim.status,"CONVERGED"); verifyGreaterThan(t,trim.iterations,1);
verifyGreaterThan(t,norm([trim.beta trim.phi trim.aileron]),1e-6);
verifyLessThan(t,norm(unpowered_btt_rhs(trim.x,trim.u,P),inf),1e-8);
end

function testForceProjectionAndColumnVectorization(t)
[P,trim]=parameters(t,"M00_ref",4,7.35);
x=trim.x+[.01;-.02;.03;-.04;.05;.06]; u=trim.u+[.01;-.02];
c=P.C0+P.angleGain*x(1:2)+P.controlGain(:,2)*u(2)+piecewise_elevator_model(P,u(1));
F=.5*P.rho*P.speed0^2*P.forceScale*c; a=x(1); b=x(2); phi=x(6);
velocity=P.speed0*[cos(a)*cos(b);sin(b);sin(a)*cos(b)];
vdot=F/P.mass-cross(x(3:5),velocity);
normal=[-sin(a);0;cos(a)]; lateral=[-cos(a)*sin(b);cos(b);-sin(a)*sin(b)];
dx=unpowered_btt_rhs(x,u,P);
normalGravity=P.nz*P.g*(sin(a)^2+cos(phi)*cos(a)^2);
lateralGravity=P.nz*P.g*cos(b)*sin(phi)*cos(a);
verifyEqual(t,dx(1),(dot(normal,vdot)+normalGravity)/(P.speed0*cos(b)),'AbsTol',1e-12);
verifyEqual(t,dx(2),(dot(lateral,vdot)+lateralGravity)/P.speed0,'AbsTol',1e-12);
batch=unpowered_btt_rhs([x trim.x],[u trim.u],P);
verifyEqual(t,batch(:,1),dx,'AbsTol',1e-12);
verifyEqual(t,batch(:,2),unpowered_btt_rhs(trim.x,trim.u,P),'AbsTol',1e-12);
end

function testEightStateLQIAndTwelveStateJacobian(t)
[P,trim]=parameters(t,"M00_ref",4,8.839); cfg=t.TestData.cfg;
d=unpowered_btt_lqi_design(P,trim,cfg);
verifyEqual(t,d.controllabilityRank,8); verifySize(t,d.K,[2 8]); verifySize(t,d.Acl12,[12 12]);
verifyLessThan(t,d.careRelativeResidual,1e-7); verifyLessThan(t,d.jacobianRelativeDifference,1e-6);
verifyEqual(t,d.Acl12,d.Aopen12-d.Bcmd12*d.K12,'AbsTol',1e-13);
verifyEqual(t,d.Ctrack(:,[1 6]),eye(2),'AbsTol',0);
cfg.duration_s=0; [~,~,ops]=unpowered_btt_batch_simulate(P,trim,{d},cfg);
y=[trim.x;trim.elevator;0;trim.aileron;0;0;0]; order=[1:6 11 12 7:10]; J=zeros(12);
for k=1:12
    e=zeros(12,1); e(order(k))=1e-6;
    plus=ops.rhs(0,y+e,1); minus=ops.rhs(0,y-e,1); J(:,k)=(plus(order)-minus(order))/(2e-6);
end
verifyLessThan(t,norm(J-d.Acl12,'fro')/norm(d.Acl12,'fro'),1e-7);
F=zeros(12,2); F(7:8,:)=eye(2); ref=deg2rad([2;5]); steady=-d.Acl12\(F*ref);
verifyEqual(t,d.Ctrack*steady(1:6),ref,'AbsTol',1e-10);
end

function testZeroCommandHardStopsAndIntegralClamping(t)
[P,trim]=parameters(t,"M00_ref",.6,7.35); cfg=t.TestData.cfg; cfg.duration_s=.05;
d=unpowered_btt_lqi_design(P,trim,cfg); [s,h,ops]=unpowered_btt_batch_simulate(P,trim,{d},cfg);
verifyLessThan(t,max(abs(h(:,1:6,1)-trim.x'),[],'all'),1e-10); verifyLessThan(t,s(1).J_active,1e-10);
y=[trim.x;deg2rad(25);deg2rad(100);deg2rad(15);deg2rad(100);10;10];
[~,h]=unpowered_btt_batch_simulate(P,trim,{d},cfg,y);
verifyLessThanOrEqual(t,max(abs(rad2deg(h(:,7,:))),[],'all'),20);
verifyLessThanOrEqual(t,max(abs(rad2deg(h(:,9,:))),[],'all'),10);
verifyLessThanOrEqual(t,max(abs(rad2deg(h(:,[8 10],:))),[],'all'),60);
y(1)=trim.alpha-.1; y(6)=trim.phi-.1;
[~,~,clamped]=ops.rhs(0,y,1); verifyTrue(t,any(clamped));
end

function testBatchScalarProjectedRK4AndCrossZero(t)
[P,trim]=parameters(t,"M00_ref",.6,7.35); cfg=t.TestData.cfg; cfg.duration_s=.12;
cfg.command_times_s=[0 .01 .07 .09]; d1=unpowered_btt_lqi_design(P,trim,cfg);
d2=unpowered_btt_lqi_design(P,trim,cfg,[.25 .25 4]);
initial=[trim.x;deg2rad(.02);deg2rad(-60);trim.aileron;0;0;0];
[s,h,ops]=unpowered_btt_batch_simulate(P,trim,{d1,d2},cfg,initial); maximum=0;
for column=1:4
    y=ops.project(initial); scalar=zeros(size(h,1),12); scalar(1,:)=y';
    for step=1:size(h,1)-1
        time=(step-1)*cfg.dt_s; dt=cfg.dt_s; k1=ops.rhs(time,y,column);
        k2=ops.rhs(time+dt/2,ops.project(y+dt*k1/2),column);
        k3=ops.rhs(time+dt/2,ops.project(y+dt*k2/2),column);
        k4=ops.rhs(time+dt,ops.project(y+dt*k3),column);
        y=ops.project(y+dt*(k1+2*k2+2*k3+k4)/6); scalar(step+1,:)=y';
    end
    maximum=max(maximum,max(abs(scalar-h(:,:,column)),[],'all'));
end
verifyLessThan(t,maximum,1e-10); verifyTrue(t,any([s.crossed_zero_elevator]));
verifyTrue(t,any([s.negative_secant_extrapolated]));
fprintf('UNPOWERED_BATCH_SCALAR_MAX_ABSOLUTE_ERROR %.16g\n',maximum);
end

function testIdenticalSearchBudgetAndBounds(t)
[P,trim]=parameters(t,"M00_ref",.6,7.35); cfg=t.TestData.cfg; cfg.duration_s=.002;
base=struct('case',"synthetic",'Mach',.6,'x_ns_m',7.35,'hardware',"baseline",'static_feasible',true, ...
    'negative_secant_extrapolated',false,'coverage_status',"WITHIN_ELEVATOR_SECANTS");
[evaluations,selected]=unpowered_piecewise_xc_search(P,trim,cfg,base);
verifyEqual(t,height(evaluations),65); verifyEqual(t,sum(evaluations.mode=="grid"),45);
verifyEqual(t,sum(evaluations.mode=="local"),20); verifyEqual(t,height(selected),2);
weights=evaluations{:,{'xc_attitude','xc_integral','xc_input'}};
verifyTrue(t,all(weights>=[.0625 .015625 .25] & weights<=[16 4 1024],'all'));
verifyEqual(t,selected{1,{'xc_attitude','xc_integral','xc_input'}},[1 1 1],'AbsTol',1e-12);
verifyFalse(t,ismember('GM_T_db',evaluations.Properties.VariableNames));
end
