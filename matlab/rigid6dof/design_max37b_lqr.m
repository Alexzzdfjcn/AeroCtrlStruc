function [P,L] = design_max37b_lqr()
%DESIGN_MAX37B_LQR Straight-level trim and 12-state trajectory LQR.
folder=fileparts(mfilename('fullpath')); plant='MAX37B_Rigid6DOF_Ma4';
P=max37b_rigid6dof_parameters();
% Unknowns: alpha, beta, roll, elevator, aileron [rad], thrust / weight.
y=[P.alphaRef;0;0;0;0;0.5];
for iteration=1:25
    residual=trimResidual(y,P);
    if norm(residual,inf)<1e-11, break; end
    J=zeros(6); h=1e-5;
    for j=1:6
        e=zeros(6,1); e(j)=h;
        J(:,j)=(trimResidual(y+e,P)-trimResidual(y-e,P))/(2*h);
    end
    y=y-J\residual;
end
[residual,x,u]=trimResidual(y,P);
assert(norm(residual,inf)<1e-9,'MAX37B:Trim','Straight-level trim did not converge.');
assert(y(1)>P.alphaLocalBounds(1) && y(1)<P.alphaLocalBounds(2), ...
    'MAX37B:Trim','Trim alpha outside local derivative interval.');
assert(u(3)>0,'MAX37B:Trim','Trim requires negative thrust.');
P.position0=x(1:3);P.velocity0=x(4:6);P.euler0=x(7:9);P.rates0=x(10:12);
L=struct('xTrim',x,'uTrim',u,'trimResidualScaled',residual, ...
    'trimIterations',iteration,'alphaTrim',y(1),'betaTrim',y(2));
L.referenceRate=max37b_rigid_rhs(x,u,P);
L.stateNames=["north_m","east_m","down_m","u_mps","v_mps","w_mps", ...
    "roll_rad","pitch_rad","yaw_rad","p_radps","q_radps","r_radps"];
L.inputNames=["elevator_rad","aileron_rad","thrust_n"];
% Central-difference Jacobians independently check the Simulink linearization.
Af=zeros(12);Bf=zeros(12,3);
for j=1:12
    e=zeros(12,1);h=1e-5*max(1,abs(x(j)));e(j)=h;
    Af(:,j)=(max37b_rigid_rhs(x+e,u,P)-max37b_rigid_rhs(x-e,u,P))/(2*h);
end
for j=1:3
    e=zeros(3,1);h=1e-5*max(1,abs(u(j)));e(j)=h;
    Bf(:,j)=(max37b_rigid_rhs(x,u+e,P)-max37b_rigid_rhs(x,u-e,P))/(2*h);
end
open_system(fullfile(folder,[plant '.slx']));
mw=get_param(plant,'ModelWorkspace'); original=getVariable(mw,'P');
cleanup=onCleanup(@()assignin(mw,'P',original));
assignin(mw,'P',P);
op=operpoint(plant);
for j=1:3, op.Inputs(j).u=u(j); end
sys=linearize(plant,op,linearizeOptions('BlockReduction','off'));
% First output contains physical states in documented order. This avoids
% assuming an internal native-block state order.
Cstate=sys.C(1:12,:);
assert(isequal(size(Cstate),[12 12]) && rank(Cstate)==12, ...
    'MAX37B:Linearization','Physical state output must span all native states.');
L.A=Cstate*sys.A/Cstate;L.B=Cstate*sys.B;
L.linearizationRelativeErrorA=norm(L.A-Af,'fro')/norm(Af,'fro');
L.linearizationRelativeErrorB=norm(L.B-Bf,'fro')/norm(Bf,'fro');
assert(max([L.linearizationRelativeErrorA L.linearizationRelativeErrorB])<1e-6, ...
    'MAX37B:Linearization','Simulink/independent Jacobians differ.');
% Bryson scales are design weights, not certified hardware limits.
L.stateScale=[1000;100;50;10;P.speed0*deg2rad(0.5);P.speed0*deg2rad(0.5); ...
    deg2rad([1;1;1;1;1;1])];
L.inputScale=[deg2rad(5);deg2rad(5);20000];
Sx=diag(L.stateScale);Su=diag(L.inputScale);
An=Sx\L.A*Sx;Bn=Sx\L.B*Su;
L.Q=diag(1./L.stateScale.^2);L.R=diag(1./L.inputScale.^2);
[Kn,Sn,L.closedPoles]=lqr(An,Bn,eye(12),eye(3));
L.K=Su*Kn/Sx;
L.openPoles=eig(L.A);L.controllabilityRank=rank(ctrb(An,Bn));
L.careResidual=norm(An'*Sn+Sn*An-Sn*(Bn*Bn')*Sn+eye(12),'fro')/max(1,norm(Sn,'fro'));
assert(L.controllabilityRank==12 && max(real(L.closedPoles))<0 && L.careResidual<1e-7, ...
    'MAX37B:LQR','LQR controllability, poles or CARE residual invalid.');
% User authorized linear extrapolation for this control-method demonstration.
% Numerical trial envelope only: no actuator/engine authority is established.
L.inputLower=[deg2rad(-30);deg2rad(-10);0];
L.inputUpper=[deg2rad(30);deg2rad(10);2*u(3)];
L.stopTime=600;
L.feedbackEnable=1;
L.outputDir=fullfile(fileparts(fileparts(folder)),'output','MA37_shape0_Ma4_rigid6dof_lqr');
P.assumptions=["Frozen Ma4 / 30 km rigid static aerodynamic model"; ...
    "Trim elevator exceeds sampled +/-15 deg; extrapolation authorized"; ...
    "Ideal full-state feedback, thrust and control surfaces"; ...
    "Trial amplitude limits do not establish hardware capability"];
L.aeroExtrapolationAuthorized=true;
L.trimOutsideElevatorSamples=abs(u(1))>deg2rad(15);
fprintf('Trim alpha %.8f deg, beta %.8f deg, roll %.8f deg.\n',rad2deg(y(1:3)));
fprintf('Trim de %.8f deg, da %.8f deg, thrust %.3f N.\n',rad2deg(u(1:2)),u(3));
fprintf('Controllability %d/12; max closed pole %.6g /s; CARE %.3g.\n', ...
    L.controllabilityRank,max(real(L.closedPoles)),L.careResidual);
end

function [residual,x,u]=trimResidual(y,P)
a=y(1);b=y(2);phi=y(3);
v=P.speed0*[cos(a)*cos(b);sin(b);sin(a)*cos(b)];
theta=atan2(sin(phi)*v(2)+cos(phi)*v(3),v(1));
vh=[cos(theta)*v(1)+sin(theta)*(sin(phi)*v(2)+cos(phi)*v(3)); ...
    cos(phi)*v(2)-sin(phi)*v(3)];
psi=-atan2(vh(2),vh(1));
x=[P.position0;v;phi;theta;psi;zeros(3,1)];
u=[y(4:5);y(6)*P.mass*P.g];
[dx,~,w]=max37b_rigid_rhs(x,u,P);
residual=[dx(4:6)/P.g;w(4:6)./(P.mass*P.g*[P.Bref;P.Cref;P.Bref])];
end
