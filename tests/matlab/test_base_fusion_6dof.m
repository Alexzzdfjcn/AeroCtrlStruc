function tests = test_base_fusion_6dof
%TEST_BASE_FUSION_6DOF Analytic trim, derivative and reference-frame fixtures.
tests=functiontests(localfunctions);
end

function testSuppliedModelReferenceAndNoSecondCGTransfer(t)
[~,~,row,environment,reference]=fixture();
Q=base_fusion_parameters(row,environment,reference);
verifyEqual(t,Q.C0+Q.angleGain(:,1)*Q.alphaRef,Q.Cref6,'AbsTol',1e-14);
verifyEqual(t,Q.armBody,zeros(3,1));
verifyEqual(t,Q.Ibody,reference.inertiaBodyKgM2);
verifyEqual(t,Q.Cref6,[row.CX0;0;row.CZ0;0;row.Cm0;0]);
verifyEqual(t,Q.controlGain(:,1),[row.CX_delta_e;0;row.CZ_delta_e;0;row.Cm_delta_e;0]);
end

function testExactLevelTrimBalancesAllSixEquations(t)
[P,options]=fixture(); trim=base_fusion_trim(P,options);
verifyEqual(t,trim.alpha,P.alphaRef,'AbsTol',1e-12);
verifyEqual(t,trim.elevator,.02,'AbsTol',1e-12);
expected=P.mass*P.g*(sin(P.alphaRef)+.1);
verifyEqual(t,trim.thrust,expected,'RelTol',1e-12);
dx=max37b_rigid_rhs(trim.x,trim.u,P);
verifyEqual(t,dx,[P.speed0;zeros(11,1)],'AbsTol',1e-10);
verifyTrue(t,trim.controlsWithinLimit); verifyTrue(t,trim.nonnegativeThrust);
end

function testRequiredOutOfLimitElevatorIsNeverClipped(t)
[P,options]=fixture(); P.C0(5)=-P.controlGain(5,1)*deg2rad(40)-P.angleGain(5,1)*P.alphaRef;
trim=base_fusion_trim(P,options);
verifyEqual(t,rad2deg(trim.elevator),40,'AbsTol',1e-10);
verifyFalse(t,trim.controlsWithinLimit); verifyLessThan(t,trim.scaledResidual,1e-12);
end

function testNegativeRequiredThrustIsFlaggedNotReplaced(t)
[P,options]=fixture(); P.C0(1)=.5; P.angleGain(1,1)=0;
trim=base_fusion_trim(P,options);
verifyLessThan(t,trim.thrust,0); verifyFalse(t,trim.nonnegativeThrust);
verifyLessThan(t,trim.scaledResidual,1e-12);
end

function testLCDPAndLiftDerivativeAtActualTrim(t)
[P,options]=fixture(); trim=base_fusion_trim(P,options); m=base_fusion_metrics(P,trim,options);
verifyEqual(t,m.lcdp,.21,'AbsTol',1e-12);
verifyEqual(t,m.CnBetaDynamic,.2*cos(trim.alpha)+.3*sin(trim.alpha),'AbsTol',1e-12);
h=1e-6; lift=@(a)liftCoefficient(P,a,trim.elevator);
derivative=(lift(trim.alpha+h)-lift(trim.alpha-h))/(2*h);
verifyEqual(t,m.CLalpha,derivative,'AbsTol',1e-9);
verifyEqual(t,m.staticMargin,.2/derivative,'AbsTol',1e-10);
verifySize(t,m.A,[12 12]); verifySize(t,m.B,[12 3]); verifyNumElements(t,m.bodyPoles,8);
end

function testIxzDiagnosticMatchesAngularAcceleration(t)
[P,options]=fixture(); trim=base_fusion_trim(P,options); m=base_fusion_metrics(P,trim,options);
I=P.Ibody; moment=P.qReference*P.Sref*P.Bref*[P.angleGain(4,2);0;P.angleGain(6,2)];
angular=I\moment; determinant=I(1,1)*I(3,3)-I(1,3)^2;
expected=(cos(trim.alpha)*angular(3)-sin(trim.alpha)*angular(1))* ...
    determinant/(P.qReference*P.Sref*P.Bref*I(1,1));
verifyEqual(t,m.CnBetaDynamicTensor,expected,'AbsTol',1e-12);
end

function testNoRollControlAuthorityLeavesLCDPUndefined(t)
[P,options]=fixture(); P.controlGain(4,2)=0;
m=base_fusion_metrics(P,base_fusion_trim(P,options),options);
verifyTrue(t,isnan(m.lcdp)); verifyFalse(t,m.lcdpPass);
end

function testAbsentElevatorPitchAuthorityDoesNotInventTrim(t)
[P,options]=fixture(); P.controlGain(5,1)=0;
trim=base_fusion_trim(P,options);
verifyEqual(t,trim.status,"NO_ELEVATOR_PITCH_AUTHORITY");
verifyTrue(t,isnan(trim.elevator)); verifyFalse(t,trim.controlsWithinLimit);
end

function CL = liftCoefficient(P,alpha,de)
c=P.C0+P.angleGain*[alpha;0]+P.controlGain*[de;0];
CL=c(1)*sin(alpha)-c(3)*cos(alpha);
end

function [P,options,row,environment,reference] = fixture()
names={'mass (kg)','Xref_A (m)','Yref_A (m)','Zref_A (m)', ...
    'Sref (m2)','Cref (m)','Bref (m)','alpha0 (rad)','q (Pa)','H (km)', ...
    'CX0','CX_alpha','CX_delta_e','CZ0','CZ_alpha','CZ_delta_e', ...
    'Cm0','Cm_alpha','Cm_delta_e','CY_beta','CY_delta_a','Cl_beta','Cl_delta_a','Cn_beta','Cn_delta_a'};
mass=100; g=9.80665; alpha=.1;
values=[mass,16,0,.4,1,2,3,alpha,mass*g,1, ...
    -.1,0,0,-cos(alpha),-4,0,.01,-.2,-.5,-.5,0,-.1,.2,.2,.02];
row=array2table(values,'VariableNames',names);
environment=array2table([2*mass*g/100^2,100,300], ...
    'VariableNames',{'rho (kg/m3)','V (m/s)','a (m/s)'});
reference=struct('inertiaBodyKgM2',[10 0 -1;0 20 0;-1 0 30]);
P=base_fusion_parameters(row,environment,reference);
options=struct('criterion_tolerance',1e-10,'physical_alpha_bounds_deg',[-89 89], ...
    'control_limit_deg',30,'trim_residual_tolerance',1e-8, ...
    'jacobian_comparison_tolerance',1e-6,'pole_tolerance_per_s',1e-7);
end
