function [P,L] = ase5_rigid_baseline()
%ASE5_RIGID_BASELINE Common latest shape0 mass, physical point and rigid LQR.
folder=fileparts(mfilename('fullpath'));
project=fileparts(fileparts(folder));
options=jsondecode(fileread(fullfile(project,'project_config_locked_reference_ase.json')));
addpath(fullfile(project,'matlab','rigid6dof'));
inputFile=fullfile(project,'output','MA37_locked_reference_0_Ma4_5S5A_ASE', ...
    'results_analysis','aircraft_inputs.mat');
P=max37b_rigid6dof_parameters(inputFile);
P.outputDir=fullfile(project,'output','MA37_locked_reference_0_Ma4_5S5A_ASE');
analysis=fullfile(P.outputDir,'results_analysis');
s=load(fullfile(analysis,'aircraft_inputs.mat'));
r=jsondecode(fileread(fullfile(analysis,'analysis_summary.json')));
P.mass=s.massKg;P.cgBasic=s.cgBasicM(:);P.Ibody=s.inertiaBodyKgM2;
P.inertiaSource=fullfile(analysis,'aircraft_inputs.mat');
P.armBody=P.basicToBody*(P.refBasic-P.cgBasic);
d=P.armBody;P.armCross=[0 -d(3) d(2);d(3) 0 -d(1);-d(2) d(1) 0];
P.rho=s.rho;P.soundSpeed=s.soundSpeed;P.speed0=s.speed;
P.altitude0=s.altitudeM;P.position0=[0;0;-P.altitude0];
P.gravityNED=[0;0;P.mass*P.g];
a=r.rigid_trim.alpha_rad;b=r.rigid_trim.beta_rad;phi=r.rigid_trim.roll_rad;
v=P.speed0*[cos(a)*cos(b);sin(b);sin(a)*cos(b)];
theta=atan2(sin(phi)*v(2)+cos(phi)*v(3),v(1));
vh=[cos(theta)*v(1)+sin(theta)*(sin(phi)*v(2)+cos(phi)*v(3));cos(phi)*v(2)-sin(phi)*v(3)];
psi=-atan2(vh(2),vh(1));
x=[P.position0;v;phi;theta;psi;zeros(3,1)];
u=[r.rigid_trim.elevator_rad;r.rigid_trim.aileron_rad;r.rigid_trim.thrust_n];
P.velocity0=v;P.euler0=[phi;theta;psi];P.rates0=zeros(3,1);
P.C0=s.C0(:);P.angleGain=s.angleGain;P.controlGain=s.controlGain;
P.defaultStopTime=.2;
P.assumptions=["Locked shape0 material mass including reference NSM and intrinsic inertia";...
    "Mach4 standard-atmosphere point selected for rigid trim inside sampled alpha/elevator";...
    "CBAERO static coefficients frozen at original Mach4 / 30km sample; altitude Reynolds effects unverified";...
    "Ideal thrust and full-state rigid LQR baseline; provisional IMU"];
L=struct('xTrim',x,'uTrim',u,'referenceRate',max37b_rigid_rhs(x,u,P));
assert(norm(L.referenceRate(4:12),inf)<1e-8,'ASE5:Trim','Rigid dynamic trim residual.');
assert(a>=P.alphaLocalBounds(1) && a<=P.alphaLocalBounds(2) && abs(u(1))<=deg2rad(15),...
    'ASE5:TrimDomain','Trim outside sampled aerodynamic domain.');
L.A=zeros(12);L.B=zeros(12,3);
for j=1:12
    h=1e-5*max(1,abs(x(j)));e=zeros(12,1);e(j)=h;
    L.A(:,j)=(max37b_rigid_rhs(x+e,u,P)-max37b_rigid_rhs(x-e,u,P))/(2*h);
end
for j=1:3
    h=1e-5*max(1,abs(u(j)));e=zeros(3,1);e(j)=h;
    L.B(:,j)=(max37b_rigid_rhs(x,u+e,P)-max37b_rigid_rhs(x,u-e,P))/(2*h);
end
L.stateScale=[1000;100;50;10;P.speed0*deg2rad(.5);P.speed0*deg2rad(.5);deg2rad([1;1;1;1;1;1])];
L.inputScale=[deg2rad(5);deg2rad(5);20000];
Sx=diag(L.stateScale);Su=diag(L.inputScale);
An=Sx\L.A*Sx;Bn=Sx\L.B*Su;
[Kn,Sn,L.closedPoles]=lqr(An,Bn,eye(12),eye(3));
L.K=Su*Kn/Sx;L.openPoles=eig(L.A);
L.controllabilityRank=rank(ctrb(An,Bn));
L.careResidual=norm(An'*Sn+Sn*An-Sn*(Bn*Bn')*Sn+eye(12),'fro')/max(1,norm(Sn,'fro'));
assert(L.controllabilityRank==12 && max(real(L.closedPoles))<0 && L.careResidual<1e-7,...
    'ASE5:LQR','Rigid LQR numerical checks failed.');
limit=deg2rad(options.actuator_position_limit_deg);
L.inputLower=[-limit;-limit;0];
L.inputUpper=[limit;limit;2*u(3)];
L.stopTime=30;L.feedbackEnable=1;
L.outputDir=P.outputDir;
save(fullfile(analysis,'rigid_baseline.mat'),'P','L');
fprintf('Locked0 rigid trim: alpha %.8f deg, de %.8f deg, q %.6f Pa, H %.6f m.\n',rad2deg(a),rad2deg(u(1)),s.qbar,P.altitude0);
fprintf('Rigid LQR: rank %d/12, max pole %.8g /s, CARE %.3g.\n',L.controllabilityRank,max(real(L.closedPoles)),L.careResidual);
end
