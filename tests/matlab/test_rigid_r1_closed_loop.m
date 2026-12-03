function tests = test_rigid_r1_closed_loop
%TEST_RIGID_R1_CLOSED_LOOP Physical equilibrium and independent analytic checks.
tests=functiontests(localfunctions);
end

function setupOnce(t)
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
t.TestData.cfg=jsondecode(fileread(fullfile(project,'project_config_rigid_r1_closed_loop.json')));
s=load(fullfile(project,'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat'), ...
    'representatives');
r=s.representatives{end}.records{2};
t.TestData.P=r.P; t.TestData.trim=r.level;
t.TestData.design=rigid_r1_lqi_design(r.P,r.level,[],t.TestData.cfg);
end

function testTenStateControllabilityCARE(t)
d=t.TestData.design;
verifyEqual(t,d.controllabilityRank,10); verifyLessThan(t,d.careRelativeResidual,1e-7);
verifySize(t,d.K,[3 10]); verifyLessThan(t,max(real(eig(d.A10-d.B10*d.K))),0);
verifyEqual(t,d.A_cl_14,d.Aopen14-d.Bcommand14*d.K14,'AbsTol',1e-13);
end

function testFull18StateJacobianMatches14StateMatrix(t)
P=t.TestData.P; trim=t.TestData.trim; cfg=t.TestData.cfg; d=t.TestData.design;
cfg.duration_s=.002; [~,rhs]=rigid_r1_simulate(P,trim,d,cfg,'zero');
y=[trim.x;trim.elevator;0;0;0;0;0]; indices=[d.bodyIndices 17 18 13:16]; J=zeros(14);
for k=1:14
    h=1e-5*max(1,abs(y(indices(k)))); e=zeros(18,1); e(indices(k))=h;
    a=rhs(0,y+e); b=rhs(0,y-e); J(:,k)=(a(indices)-b(indices))/(2*h);
end
scale=diag([d.stateScale;ones(4,1)]);
verifyLessThan(t,norm(scale\(J-d.A_cl_14)*scale,'fro')/norm(scale\d.A_cl_14*scale,'fro'),2e-8);
end

function testStrictZeroCommandEquilibrium(t)
cfg=t.TestData.cfg; cfg.duration_s=1;
r=rigid_r1_simulate(t.TestData.P,t.TestData.trim,t.TestData.design,cfg,'zero');
verifyLessThan(t,max(abs(r.states(:,4:12)-t.TestData.trim.x(4:12)'),[],'all'),1e-8);
verifyLessThan(t,r.summary.J_active,1e-8); verifyTrue(t,r.summary.no_saturation);
verifyEqual(t,r.states(end,1),t.TestData.trim.x(1)+t.TestData.P.speed0,'AbsTol',1e-8);
end

function testPositionRateStopsAndConditionalIntegral(t)
cfg=t.TestData.cfg; cfg.duration_s=.05; trim=t.TestData.trim;
y=[trim.x;deg2rad(25);deg2rad(100);deg2rad(15);deg2rad(100);10;10];
[r,rhs]=rigid_r1_simulate(t.TestData.P,trim,t.TestData.design,cfg,'zero',y);
verifyLessThanOrEqual(t,max(abs(rad2deg(r.states(:,13)))),20);
verifyLessThanOrEqual(t,max(abs(rad2deg(r.states(:,15)))),10);
verifyLessThanOrEqual(t,max(abs(rad2deg(r.states(:,[14 16]))),[],'all'),60);
state=[trim.x;trim.elevator;0;0;0;0;0]; state(8)=trim.x(8)-.1;
state(17:18)=[100;100]; [~,a]=rhs(0,state);
verifyTrue(t,any(a.integralClamped));
end

function testSyntheticAnalyticZeroSteadyError(t)
cfg=t.TestData.cfg; P=t.TestData.P; trim=t.TestData.trim;
body=[4 5 6 7 8 10 11 12]; m.A=zeros(12); m.B=zeros(12,3);
m.A(body,body)=-diag(1:8);
m.B(body,:)=[0 0 1;0 1 0;1 0 0;0 1 0;1 0 0;0 1 0;1 0 0;0 1 0];
d=rigid_r1_lqi_design(P,trim,m,cfg);
F=zeros(14,2); F(9:10,:)=eye(2); ref=deg2rad([2;5]);
steady=-d.A_cl_14\(F*ref);
verifyEqual(t,d.Ctrack*steady(1:8),ref,'AbsTol',1e-12);
final=steady-expm(d.A_cl_14*1000)*steady;
verifyEqual(t,d.Ctrack*final(1:8),ref,'AbsTol',1e-10);
end

function testSavedCasesAndAllConfiguredPositions(t)
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
p=fullfile(project,'output/MA37B_Base_rigid_r1_closed_loop/results_analysis/r1_validation_data.json');
verifyTrue(t,isfile(p)); s=jsondecode(fileread(p));
verifyEqual(t,numel(s.cases),5*(3+numel(s.cfg.knee_xns_m))); verifyEqual(t,s.source_checks.model_count,87);
positions=[s.cases(16:end).record];
verifyEqual(t,sort(unique([positions.x_ns_m])),sort(s.cfg.knee_xns_m(:))','AbsTol',1e-12);
verifyLessThan(t,s.source_checks.knee_best_csv_max_abs_error,1e-10);
for k=1:numel(s.cases)
    c=s.cases(k); verifyEqual(t,c.design.controllabilityRank,10);
    verifyLessThan(t,c.design.careRelativeResidual,1e-7);
    verifyLessThan(t,c.record.trim.accelerationResidual,1e-8);
    verifyLessThan(t,c.record.trim.angularResidual,1e-8);
end
end
