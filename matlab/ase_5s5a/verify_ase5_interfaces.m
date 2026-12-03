function summary = verify_ase5_interfaces()
%VERIFY_ASE5_INTERFACES Verify actual limited actuator and IMU kinematics.
folder=fileparts(mfilename('fullpath'));project=fileparts(fileparts(folder));
analysis=fullfile(project,'output','MA37_locked_reference_0_Ma4_5S5A_ASE','results_analysis');
S=load(fullfile(analysis,'aircraft_inputs.mat'));
R=load(fullfile(analysis,'rigid_baseline.mat'),'L');
options=jsondecode(fileread(fullfile(project,'project_config_locked_reference_ase.json')));
A5=ase5_actuator_parameters(options,R.L.uTrim(1:2));
mdl='MAX37B_ASE_Actuator';open_system(fullfile(folder,[mdl '.slx']));
workspace=get_param(mdl,'ModelWorkspace');workspace.assignin('A5',A5);
workspace.assignin('A5rateLimit',A5.rateLimit);workspace.assignin('A5positionLimit',A5.positionLimit);save_system(mdl);
matlabPath=addpath(fileparts(folder));
pathCleanup=onCleanup(@()path(matlabPath));
cleanup=aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep the cache alive for this call.
t=(0:.001:2.5)';u=repmat(A5.initialPosition',numel(t),1);
u(t>=.05,1)=deg2rad(40);u(t>=.8,1)=deg2rad(-40);u(t>=1.5,1)=A5.initialPosition(1);
u(t>=.05,2)=deg2rad(-40);u(t>=.8,2)=deg2rad(40);u(t>=1.5,2)=A5.initialPosition(2);
ds=Simulink.SimulationData.Dataset;ds=ds.addElement(timeseries(u,t),'CommandRad');
in=Simulink.SimulationInput(mdl);in=in.setExternalInput(ds);in=in.setModelParameter('StopTime','2.5');
out=sim(in);position=out.yout{1}.Values.Data;rate=out.yout{2}.Values.Data;
positionPeak=max(abs(position),[],'all');ratePeak=max(abs(rate),[],'all');
assert(positionPeak<=A5.positionLimit+1e-8 && ratePeak<=A5.rateLimit+1e-8,'ASE5:ActuatorLimits','Actuator limits failed.');
assert(all(isfinite(position),'all')&&all(isfinite(rate),'all'),'ASE5:ActuatorFinite','Nonfinite actuator states.');
assert(norm(position(end,:)'-A5.initialPosition)<1e-4,'ASE5:ActuatorRecovery','Actuator failed to recover after reversal.');
% Interior small-signal step has the specified second-order dynamics.
t=(0:.0002:.2)';step=deg2rad(.001);u=repmat(A5.initialPosition',numel(t),1);u(:,1)=u(:,1)+step;
ds=Simulink.SimulationData.Dataset;ds=ds.addElement(timeseries(u,t),'CommandRad');
in=in.setExternalInput(ds);in=in.setModelParameter('StopTime','.2');out=sim(in);
tn=out.yout{1}.Values.Time;actual=out.yout{1}.Values.Data(:,1)-A5.initialPosition(1);
wd=A5.wn*sqrt(1-A5.zeta^2);
expected=step*(1-exp(-A5.zeta*A5.wn*tn).*(cos(wd*tn)+A5.zeta/sqrt(1-A5.zeta^2)*sin(wd*tn)));
actuatorRelativeError=norm(actual-expected)/norm(expected);
assert(actuatorRelativeError<1e-4,'ASE5:ActuatorLinear','Actuator small-signal dynamics failed.');
z=zeros(3,1);em=zeros(10,1);g=[0;0;9.80665];
[gyro,f]=ase5_imu(z,z,g,g,em,em,em,S);freeFallError=norm([gyro;f]);
[~,f]=ase5_imu(z,z,z,g,em,em,em,S);gravitySignError=norm(f+g);
w=[.1;-.2;.3];dw=[.02;.03;-.04];
[~,f]=ase5_imu(w,dw,z,z,em,em,em,S);
leverArmError=norm(f-cross(dw,S.imuArmBody(:))-cross(w,cross(w,S.imuArmBody(:))));
mode=zeros(10,1);mode(3)=.02;md=mode*2;mdd=mode*3;
[gg,ff,ae]=ase5_imu(z,z,z,z,em,md,mdd,S);
modalError=norm([gg-S.imuPsiBody*md;ff-S.imuPhiBody*mdd;ae-S.imuPhiBody*mdd]);
assert(max([freeFallError,gravitySignError,leverArmError,modalError])<1e-12,'ASE5:IMU','IMU reconstruction failed.');
summary=struct('status',"INTERFACES_VERIFIED",'positionPeakDeg',rad2deg(positionPeak), ...
    'ratePeakDegPerSec',rad2deg(ratePeak),'actuatorSmallSignalRelativeError',actuatorRelativeError, ...
    'imuFreeFallError',freeFallError,'imuGravitySignError',gravitySignError, ...
    'imuLeverArmError',leverArmError,'imuModalReconstructionError',modalError, ...
    'actuatorHardStopImpulseAerodynamicsValidated',false);
save(fullfile(analysis,'interface_verification.mat'),'summary','A5');
fid=fopen(fullfile(analysis,'interface_verification.json'),'w','n','UTF-8');
fileCleanup=onCleanup(@()fclose(fid));fprintf(fid,'%s\n',jsonencode(summary,'PrettyPrint',true));disp(summary);
end
