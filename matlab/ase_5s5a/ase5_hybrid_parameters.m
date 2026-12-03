function [P,L,E,S] = ase5_hybrid_parameters(point)
%ASE5_HYBRID_PARAMETERS Local CBAERO-static + full ZONA51 increment model.
% Rigid coordinates are replaced by the existing 12-state nonlinear 6DOF.
folder=fileparts(mfilename('fullpath'));project=fileparts(fileparts(folder));
analysis=fullfile(project,'output','MA37_locked_reference_0_Ma4_5S5A_ASE','results_analysis');
status=jsondecode(fileread(fullfile(analysis,'analysis_summary.json')));
options=jsondecode(fileread(fullfile(project,'project_config_locked_reference_ase.json')));
assert(strcmp(status.rfa_status,'REALIZATION_PK_PASS'),'ASE5:RFA','RFA and native PK checks must pass first.');
[P,L]=ase5_rigid_baseline();S=load(fullfile(analysis,'aircraft_inputs.mat'));
nominal=nargin==0;
if ~nominal
    P.rho=point.density_kg_m3;P.speed0=point.velocity_m_s;P.soundSpeed=point.speed_of_sound_m_s;
    P.altitude0=point.altitude_m;P.position0=[0;0;-P.altitude0];
    S.rho=P.rho;S.speed=P.speed0;S.soundSpeed=P.soundSpeed;S.altitudeM=P.altitude0;
    S.qbar=point.dynamic_pressure_pa;
end
R=load(fullfile(analysis,'roger_realization.mat'));
Q=squeeze(R.physical_coefficients(1,:,:));q=S.qbar;tau=R.tau;
Ke=S.K_modal;Ce=zeros(10);Mr=blkdiag(P.mass*eye(3),P.Ibody);
% The static source is a near-zero extrapolated ZONA51 operator. Its zero
% incidence lifting-surface reference has no camber-load offset. Gravity is
% orthogonal to MASS elastic coordinates; ideal thrust acts in rigid CG only.
G=(Ke-q*Q(7:16,7:16))\(q*Q(7:16,[5 6 17 18]));
initial=[status.rigid_trim.alpha_rad;status.rigid_trim.beta_rad;status.rigid_trim.roll_rad;...
    status.rigid_trim.elevator_rad;status.rigid_trim.aileron_rad;status.rigid_trim.thrust_n/(P.mass*P.g)];
y=initial;
for iteration=1:15
    f=trimResidual(y,P,G,Q,q);
    if norm(f,inf)<1e-11,break;end
    J=zeros(6);
    for j=1:6
        h=1e-6;e=zeros(6,1);e(j)=h;
        J(:,j)=(trimResidual(y+e,P,G,Q,q)-trimResidual(y-e,P,G,Q,q))/(2*h);
    end
    y=y-J\f;
end
[residual,x,u,etaTrim,wStatic]=trimResidual(y,P,G,Q,q);
assert(norm(residual,inf)<1e-9,'ASE5:FlexTrim','Hybrid trim did not converge.');
assert(y(1)>=P.alphaLocalBounds(1)&&y(1)<=P.alphaLocalBounds(2)&&abs(y(4))<=deg2rad(15)&&abs(y(5))<=deg2rad(10),...
    'ASE5:FlexDomain','Hybrid trim outside static samples.');
P.position0=x(1:3);P.velocity0=x(4:6);P.euler0=x(7:9);P.rates0=zeros(3,1);
L.xTrim=x;L.uTrim=u;L.referenceRate=baseRhs(x,u,P,wStatic);
% Retain the re-designed common-mass rigid LQR gains, then evaluate spillover.
Ac=zeros(12);Bc=zeros(12,3);
for j=1:12
    h=1e-5*max(1,abs(x(j)));e=zeros(12,1);e(j)=h;
    Ac(:,j)=(baseRhs(x+e,u,P,wStatic)-baseRhs(x-e,u,P,wStatic))/(2*h);
end
for j=1:3
    h=1e-5*max(1,abs(u(j)));e=zeros(3,1);e(j)=h;
    Bc(:,j)=(baseRhs(x,u+e,P,wStatic)-baseRhs(x,u-e,P,wStatic))/(2*h);
end
phi=x(7);theta=x(8);Rnb=ase5_body_to_ned(x(7:9));
J0=[1 sin(phi)*tan(theta) cos(phi)*tan(theta);0 cos(phi) -sin(phi);0 sin(phi)/cos(theta) cos(phi)/cos(theta)];
% Exact kinematics avoid subtracting two nearly equal 1.2 km/s position
% derivatives for the tiny trimmed lateral velocity; loads remain independent
% central differences and are checked against the actual Simulink model.
Ac(1:3,4:6)=Rnb;Ac(1:3,7:9)=-Rnb*ase5_skew3(x(4:6))/J0;Ac(7:9,10:12)=J0;
Tr=zeros(12);Tr(1:3,1:3)=Rnb';Tr(4:6,7:9)=J0\eye(3);
Tr(7:9,4:6)=eye(3);Tr(7:9,7:9)=-ase5_skew3(x(4:6))/J0;Tr(10:12,10:12)=eye(3);
Ar=Tr*Ac/Tr;Br=Tr*Bc;
kinematicError=norm(Ar(1:6,:)-[zeros(6) eye(6)],'fro');
assert(kinematicError<1e-7,'ASE5:Kinematics','Rigid modal/flight coordinate map residual %.6g.',kinematicError);
v=x(4:6);V=norm(v);uv=hypot(v(1),v(3));
angles=[-v(3)/uv^2 0 v(1)/uv^2;-v(1)*v(2)/(V^2*uv) uv/V^2 -v(3)*v(2)/(V^2*uv)];
angleMap=zeros(2,32);angleMap(:,4:6)=angles*ase5_skew3(v);angleMap(:,17:19)=angles;
% ZONA51 rigid static load uses alpha and beta from body velocity, not theta.
staticRigid=Q(1:6,[5 6])*diag([1 -1])*angleMap;
coeff=R.physical_coefficients;nl=numel(R.beta);nf=32+16*nl;
M=blkdiag(Mr,eye(10));K=blkdiag(zeros(6),Ke);C=blkdiag(zeros(6),Ce);
A0=squeeze(coeff(1,:,:));A1=squeeze(coeff(2,:,:));A2=squeeze(coeff(3,:,:));
Meff=M-q*tau^2*A2(:,1:16);scale=diag(1./sqrt(diag(M)));
effectiveMassCondition=cond(scale*Meff*scale);
assert(isfinite(effectiveMassCondition)&&effectiveMassCondition<1e8,'ASE5:Mass','Hybrid effective mass is ill-conditioned.');
A=zeros(nf);B=zeros(nf,7);A(1:16,17:32)=eye(16);
force=zeros(16,nf);force(:,1:16)=q*A0(:,1:16)-K;force(:,17:32)=q*tau*A1(:,1:16)-C;
rigidState=zeros(12,nf);rigidState(1:6,1:6)=eye(6);rigidState(7:12,17:22)=eye(6);
force(1:6,:)=force(1:6,:)+Mr*Ar(7:12,:)*rigidState;
force(1:6,1:32)=force(1:6,1:32)-q*staticRigid;
control=q*[A0(:,17:18),tau*A1(:,17:18),tau^2*A2(:,17:18),zeros(16,1)];
control(1:6,[1 2 7])=control(1:6,[1 2 7])+Mr*Br(7:12,:);
control(1:6,1:2)=control(1:6,1:2)-q*Q(1:6,17:18);
for j=1:nl
    z=(33:48)+16*(j-1);Aj=squeeze(coeff(3+j,:,:));
    force(:,z)=q*eye(16);A(z,z)=-R.beta(j)/tau*eye(16);
    A(z,17:32)=Aj(:,1:16);B(z,3:4)=Aj(:,17:18);
end
A(17:32,:)=Meff\force;B(17:32,:)=Meff\control;
permutation=[1:6 17:22 7:16 23:32 33:nf];
T=blkdiag(Tr\eye(12),eye(nf-12));T=T(:,invperm(permutation));
Af=T*A/T;Bf=T*B;ne=nf-12;accelerationRows=[4:6 10:12];
baseB=[Bc(:,1:2),zeros(12,4),Bc(:,3)];
E.A=Af(13:end,13:end);E.B=[Af(13:end,1:12),Bf(13:end,:)];
Wc=Mr*Af(accelerationRows,13:end);
Wd=Mr*[Af(accelerationRows,1:12)-Ac(accelerationRows,:),Bf(accelerationRows,:)-baseB(accelerationRows,:)];
Ceta=[eye(10),zeros(10,ne-10)];Cvelocity=[zeros(10),eye(10),zeros(10,ne-20)];
E.C=[Wc;Ceta;Cvelocity;E.A(11:20,:);S.imuPsiBody*Cvelocity];
E.D=[Wd;zeros(20,19);E.B(11:20,:);zeros(3,19)];
E.x0=zeros(ne,1);E.staticWrench=wStatic;E.etaTrim=etaTrim;
E.inputTrim=[zeros(12,1);u(1:2);zeros(4,1);u(3)];
E.outputOrder='W_dynamic6,Delta_eta10,eta_dot10,eta_ddot10,gyro_elastic3';
E.inputOrder='flight_error12,delta2,delta_dot2,delta_ddot2,thrust1';
E.baselineA=Ac;E.baselineB=Bc;E.flightA=Af;E.flightB=Bf;E.Tr=Tr;
E.referenceRho=S.rho;E.referenceSpeed=S.speed;E.referenceQbar=q;E.tau=tau;
E.kinematicError=kinematicError;E.effectiveMassCondition=effectiveMassCondition;
E.trimResidual=max(abs(residual));E.staticLimitSource=status.static_limit_source;E.enable=1;
S.etaTrim=etaTrim;S.staticWrench=wStatic;
% Assemble the same local equations with two physical second-order actuators.
E.actuator=ase5_actuator_parameters(options,u(1:2));
wn=E.actuator.wn;c=2*E.actuator.zeta*wn;
Ws=[eye(2) zeros(2);zeros(2) eye(2);-wn^2*eye(2) -c*eye(2);zeros(1,4)];
Wu=[zeros(4,3);wn^2*eye(2) zeros(2,1);0 0 1];
E.openA=[Af Bf*Ws;zeros(4,nf) [zeros(2) eye(2);-wn^2*eye(2) -c*eye(2)]];
E.openB=[Bf*Wu;zeros(2,3);wn^2*eye(2) zeros(2,1)];
E.measurement=[eye(12) zeros(12,nf+4-12)];
E.measurement(10:12,23:32)=S.imuPsiBody;
E.closedA=E.openA-E.openB*L.K*E.measurement;
E.unfilteredClosedA=E.closedA;E.unfilteredClosedPoles=eig(E.closedA);
F=ase5_control_filter();
E.filterA=F.A;E.filterB=F.B;E.filterC=F.C;E.filterD=F.D;
E.closedA=[E.openA-E.openB*F.D*L.K*E.measurement,E.openB*F.C;...
    -F.B*L.K*E.measurement,F.A];
E.closedB=[E.openB;zeros(size(F.A,1),3)];
E.stateCount=size(E.closedA,1);E.closedPoles=eig(E.closedA);
E.controllerFilter=struct('lowpassOrder',4,'lowpassFrequencyHz',10,...
    'commonNotchHz',[13.6 24.04],'aileronOnlyNotchHz',[10.92 35.87],...
    'pitchLeadCenterHz',.8,'pitchLeadRatio',1.5,'aileronLeadCenterHz',2.2,...
    'aileronLeadRatio',4,'aileronDCGain',.38,'status',"NOMINAL_POINT_CANDIDATE");
E.assumptions=["Fixed Mach4, qbar and modal basis for elastic/unsteady increments";...
    "CBAERO nonlinear rigid static + full ZONA51 perturbation - matching ZONA51 rigid static";...
    "Ideal navigation states; body-aligned trim-calibrated gyro with first-order elastic rotation rate";...
    "Ideal CG thrust; relative control mass/inertia, fuselage unsteady and camber-load offsets absent"];
if nominal,save(fullfile(analysis,'hybrid_ase_parameters.mat'),'P','L','E','S');end
fprintf('Hybrid trim: alpha %.7f deg; de %.7f deg; residual %.3g; %d states.\n',rad2deg(y(1)),rad2deg(y(4)),E.trimResidual,E.stateCount);
end

function [f,x,u,eta,wStatic]=trimResidual(y,P,G,Q,q)
a=y(1);b=y(2);phi=y(3);v=P.speed0*[cos(a)*cos(b);sin(b);sin(a)*cos(b)];
theta=atan2(sin(phi)*v(2)+cos(phi)*v(3),v(1));
vh=[cos(theta)*v(1)+sin(theta)*(sin(phi)*v(2)+cos(phi)*v(3));cos(phi)*v(2)-sin(phi)*v(3)];
psi=-atan2(vh(2),vh(1));x=[P.position0;v;phi;theta;psi;zeros(3,1)];
u=[y(4);y(5);y(6)*P.mass*P.g];eta=G*[a;-b;u(1:2)];wStatic=q*Q(1:6,7:16)*eta;
[~,~,w]=max37b_rigid_rhs(x,u,P);R=ase5_body_to_ned([phi;theta;psi]);
f=[(w(1:3)+wStatic(1:3)+[u(3);0;0]+R'*P.gravityNED)/(P.mass*P.g);...
    (w(4:6)+wStatic(4:6))./(P.mass*P.g*[15;8.3382;15])];
end

function dx=baseRhs(x,u,P,w)
dx=max37b_rigid_rhs(x,u,P);dx(4:6)=dx(4:6)+w(1:3)/P.mass;dx(10:12)=dx(10:12)+P.Ibody\w(4:6);
end

function indices=invperm(p)
indices(p)=1:numel(p);
end
