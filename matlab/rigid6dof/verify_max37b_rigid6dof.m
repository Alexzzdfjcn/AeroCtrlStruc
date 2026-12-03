function summary = verify_max37b_rigid6dof()
%VERIFY_MAX37B_RIGID6DOF Check the native block against independent equations.
folder = fileparts(mfilename('fullpath'));
mdl = 'MAX37B_Rigid6DOF_Ma4';
open_system(fullfile(folder,[mdl '.slx']));
P = max37b_rigid6dof_parameters();
matlabPath=addpath(fileparts(folder));
pathCleanup=onCleanup(@()path(matlabPath));
cleanup=aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep the cache alive for this call.
summary = struct('status',"PASS",'caseCount',0);
% Default reference and a disturbed state exercise all inertia products.
for k=1:2
    Q=P; command=[0;0;0];
    if k==2
        command=[deg2rad(0.2);deg2rad(0.3);10000];
        Q.euler0=[0.05;Q.alphaRef;0.04]; Q.rates0=[0.01;-0.015;0.02];
        b=deg2rad(0.25);
        Q.velocity0=Q.speed0*[cos(Q.alphaRef)*cos(b);sin(b);sin(Q.alphaRef)*cos(b)];
    end
    in=Simulink.SimulationInput(mdl);
    in=in.setVariable('P',Q,'Workspace',mdl);
    ds=Simulink.SimulationData.Dataset;
    for j=1:3
        ds=ds.addElement(timeseries([command(j);command(j)],[0;Q.defaultStopTime]));
    end
    in=in.setExternalInput(ds);
    out=sim(in);
    time=out.yout{1}.Values.Time; states=out.yout{1}.Values.Data;
    x0=[Q.position0;Q.velocity0;Q.euler0;Q.rates0];
    sol=ode45(@(~,x)independentRHS(x,Q,command),[0 Q.defaultStopTime],x0, ...
        odeset('RelTol',1e-11,'AbsTol',1e-12,'MaxStep',0.0005));
    reference=deval(sol,time)';
    delta=abs(states-reference);
    errors=[max(delta(:,1:3),[],'all'),max(delta(:,4:6),[],'all'), ...
        max(delta(:,7:9),[],'all'),max(delta(:,10:12),[],'all')];
    assert(all(errors<[1e-5 1e-5 1e-8 1e-8]), ...
        'MAX37B:IndependentODE','Simulink and independent Newton-Euler equations differ.');
    coeff=out.yout{4}.Values.Data; wrench=out.yout{3}.Values.Data;
    qbar=out.yout{2}.Values.Data(:,5);
    maximumTransferError=0;
    for j=1:numel(time)
        fA=Q.basicToBody'*(qbar(j)*Q.Sref*coeff(j,1:3)');
        mA=Q.basicToBody'*(qbar(j)*Q.Sref*diag([Q.Bref Q.Cref Q.Bref])*coeff(j,4:6)');
        expected=Q.basicToBody*(mA+cross(Q.refBasic-Q.cgBasic,fA));
        maximumTransferError=max(maximumTransferError,norm(expected-wrench(j,4:6)'));
    end
    assert(maximumTransferError<1e-7,'MAX37B:CGTransfer','CG moment transfer mismatch.');
    summary.cases(k)=struct('name',caseName(k), ...
        'maxPositionErrorM',errors(1),'maxVelocityErrorMps',errors(2), ...
        'maxEulerErrorRad',errors(3),'maxRateErrorRadps',errors(4), ...
        'maxCGTransferErrorNm',maximumTransferError);
end
% With no aerodynamic loads or thrust, gravity must appear exactly once.
Q=P; Q.forceScale=zeros(3,6); Q.momentScale=zeros(3,6);
in=Simulink.SimulationInput(mdl); in=in.setVariable('P',Q,'Workspace',mdl);
ds=Simulink.SimulationData.Dataset;
for j=1:3,ds=ds.addElement(timeseries([0;0],[0;Q.defaultStopTime]));end
in=in.setExternalInput(ds); out=sim(in);
time=out.yout{1}.Values.Time; states=out.yout{1}.Values.Data;
expectedZ=Q.position0(3)+0.5*Q.g*time.^2;
summary.freefallPositionErrorM=max(abs(states(:,3)-expectedZ));
assert(summary.freefallPositionErrorM<1e-7,'MAX37B:Gravity','Free fall must have acceleration +g in NED.');
summary.caseCount=3;
summary.referenceRecoveryError=max(abs(P.C0+P.angleGain*[P.alphaRef;0]-P.Cref6));
assert(summary.referenceRecoveryError<1e-12,'MAX37B:Intercept','Reference coefficient recovery failed.');
fprintf('Three physical checks PASS; reference recovery %.3g.\n',summary.referenceRecoveryError);
end

function dx=independentRHS(x,P,u)
% Direct scalar Newton-Euler equations; no Aerospace/Simulink helper calls.
v=x(4:6); w=x(10:12); phi=x(7); theta=x(8); psi=x(9);
cp=cos(phi); sp=sin(phi); ct=cos(theta); st=sin(theta); cy=cos(psi); sy=sin(psi);
R=[ct*cy,sp*st*cy-cp*sy,cp*st*cy+sp*sy; ...
   ct*sy,sp*st*sy+cp*cy,cp*st*sy-sp*cy; ...
   -st,sp*ct,cp*ct];
V=norm(v); alpha=atan2(v(3),v(1)); beta=asin(v(2)/V);
c=P.C0+P.angleGain*[alpha;beta]+P.controlGain*u(1:2);
q=0.5*P.rho*V^2;
f=q*P.Sref*c(1:3);
m=q*P.Sref*[P.Bref*c(4);P.Cref*c(5);P.Bref*c(6)];
m=m+cross(P.basicToBody*(P.refBasic-P.cgBasic),f);
f=f+[u(3);0;0]+R'*[0;0;P.mass*P.g];
J=[1 sp*tan(theta) cp*tan(theta);0 cp -sp;0 sp/ct cp/ct];
dx=[R*v;f/P.mass-cross(w,v);J*w;P.Ibody\(m-cross(w,P.Ibody*w))];
end

function name=caseName(k)
names=["zero_controls","all_axes_disturbed"]; name=names(k);
end
