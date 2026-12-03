function metrics = base_fusion_metrics(P,trim,options)
%BASE_FUSION_METRICS Fixed-control static screens and frozen-aero open loop.
% Positive departure parameters are screens, not sufficient modal stability.
alpha=trim.alpha; de=trim.elevator; tolerance=options.criterion_tolerance;
c=P.C0+P.angleGain*[alpha;0]+P.controlGain*[de;0];
ca=P.angleGain(:,1); clb=P.angleGain(4,2); cnb=P.angleGain(6,2);
cla=P.controlGain(4,2); cna=P.controlGain(6,2);
CLalpha=ca(1)*sin(alpha)+c(1)*cos(alpha)-ca(3)*cos(alpha)+c(3)*sin(alpha);
margin=NaN;
if CLalpha>tolerance, margin=-ca(5)/CLalpha; end
lcdp=NaN;
if abs(cla)>tolerance, lcdp=cnb-clb*cna/cla; end
ratio=P.Ibody(3,3)/P.Ibody(1,1);
dynamic=cnb*cos(alpha)-ratio*clb*sin(alpha);
% The tensor's off-diagonal Ixz is retained by the full 6DOF equations.
% This diagnostic retains it in the beta-acceleration restoring coefficient;
% the conventional Cn_beta_dyn screen above neglects products of inertia.
ixz=P.Ibody(1,3)/P.Ibody(1,1);
dynamicTensor=cnb*(cos(alpha)+ixz*sin(alpha))-clb*(ratio*sin(alpha)+ixz*cos(alpha));
[A,B]=jacobian(P,trim.x,trim.u,1);
[Ah,Bh]=jacobian(P,trim.x,trim.u,.5);
sx=diag([1000;1000;1000;P.speed0;P.speed0;P.speed0;ones(6,1)]);
su=diag([1;1;P.mass*P.g]);
scaledA=sx\A*sx; scaledB=sx\B*su;
error=max(norm(sx\(A-Ah)*sx,'fro')/max(1,norm(scaledA,'fro')), ...
    norm(sx\(B-Bh)*su,'fro')/max(1,norm(scaledB,'fro')));
assert(error<options.jacobian_comparison_tolerance, ...
    'Base6DOF:Jacobian','Step-halving Jacobian comparison failed.');
body=[4:8 10:12]; poles=eig(A(body,body)); sigma=max(real(poles));
poleTolerance=options.pole_tolerance_per_s; openStatus="NEAR_NEUTRAL_NOT_ASYMPTOTICALLY_STABLE";
if sigma>poleTolerance, openStatus="UNSTABLE_FROZEN_STATIC_AERO";
elseif sigma < -poleTolerance, openStatus="STABLE_FROZEN_STATIC_AERO"; end
metrics=struct('CLalpha',CLalpha,'Cmalpha',ca(5),'staticMargin',margin, ...
    'lcdp',lcdp,'lcdpPass',isfinite(lcdp)&&lcdp>tolerance, ...
    'staticMarginPass',isfinite(margin)&&margin>tolerance, ...
    'CnBetaDynamic',dynamic,'dynamicPass',dynamic>tolerance, ...
    'CnBetaDynamicTensor',dynamicTensor,'dynamicTensorPass',dynamicTensor>tolerance, ...
    'CnBeta',cnb,'ClBeta',clb,'directionStaticPass',cnb>tolerance, ...
    'rollStaticPass',clb < -tolerance,'A',A,'B',B,'bodyIndices',body, ...
    'bodyPoles',poles,'bodySigmaMax',sigma,'openLoopStatus',openStatus, ...
    'jacobianRelativeDifference',error,'trimCL',c(1)*sin(alpha)-c(3)*cos(alpha), ...
    'trimCD',-c(1)*cos(alpha)-c(3)*sin(alpha));
end

function [A,B] = jacobian(P,x,u,factor)
A=zeros(12); B=zeros(12,3);
for j=1:12
    h=factor*1e-5*max(1,abs(x(j))); e=zeros(12,1); e(j)=h;
    A(:,j)=(max37b_rigid_rhs(x+e,u,P)-max37b_rigid_rhs(x-e,u,P))/(2*h);
end
for j=1:3
    h=factor*1e-5*max(1,abs(u(j))); e=zeros(3,1); e(j)=h;
    B(:,j)=(max37b_rigid_rhs(x,u+e,P)-max37b_rigid_rhs(x,u-e,P))/(2*h);
end
end
