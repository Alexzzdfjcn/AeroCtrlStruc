function metrics = evaluate_ase5_performance()
%EVALUATE_ASE5_PERFORMANCE Same-input, same-point numerical ASE baseline.
folder=fileparts(mfilename('fullpath'));project=fileparts(fileparts(folder));
analysis=fullfile(project,'output','MA37_locked_reference_0_Ma4_5S5A_ASE','results_analysis');
v=load(fullfile(analysis,'closed_loop_verification.mat'),'summary','P','L','E','S');
assert(strcmp(v.summary.status,'CLOSED_LOOP_LOCAL_VERIFIED'),'ASE5:Verification','Closed loop has not been verified.');
P=v.P;L=v.L;E=v.E;S=v.S;n=size(E.openA,1);nf=size(E.filterA,1);
loop=ss([E.openA zeros(n,nf);E.filterB*L.K*E.measurement E.filterA],...
    [E.openB;zeros(nf,3)],[E.filterD*L.K*E.measurement E.filterC],zeros(3));
rawLoop=ss(E.openA,E.openB,L.K*E.measurement,zeros(3));
margins=allmargin(loop);rawMargins=allmargin(rawLoop);marginSummary=struct([]);
for j=1:3
    gainDB=20*log10(margins(j).GainMargin);gainDB=gainDB(isfinite(gainDB));
    pm=margins(j).PhaseMargin;pm=pm(isfinite(pm));
    marginSummary(j).channel=j;
    marginSummary(j).finiteGainCrossing=~isempty(gainDB);
    marginSummary(j).finitePhaseCrossing=~isempty(pm);
    marginSummary(j).nearestGainBoundaryDB=min([abs(gainDB(:));inf]);
    marginSummary(j).nearestPhaseBoundaryDeg=min([abs(pm(:));inf]);
    marginSummary(j).nominalClosedStable=logical(margins(j).Stable);
    marginSummary(j).gainTargetPass=isempty(gainDB)||all(abs(gainDB)>=6);
    marginSummary(j).phaseTargetPass=isempty(pm)||all(abs(pm)>=45);
end
R=load(fullfile(analysis,'roger_realization.mat'),'physical_coefficients');Q=squeeze(R.physical_coefficients(1,:,:));
q=S.qbar;Ke=S.K_modal;H=Ke-q*Q(7:16,7:16);
etaControl=H\(q*Q(7:16,17:18));
rigidDerivative=q*[P.forceScale;P.momentScale+P.armCross*P.forceScale]*P.controlGain;
flexDerivative=rigidDerivative+q*Q(1:6,7:16)*etaControl;
efficiency=[flexDerivative(5,1)/rigidDerivative(5,1);flexDerivative(4,2)/rigidDerivative(4,2)];
fd=zeros(6,2);h=1e-5;angles=[atan2(P.velocity0(3),P.velocity0(1));asin(P.velocity0(2)/P.speed0)];
for j=1:2
    d=zeros(3,1);d(j)=h;
    fd(:,j)=(staticWrench(L.uTrim+d)-staticWrench(L.uTrim-d))/(2*h);
end
staticFDError=norm(fd-flexDerivative,'fro')/norm(flexDerivative,'fro');
assert(staticFDError<1e-7,'ASE5:StaticDerivative','Static finite difference failed.');
% Use continuous, small command doublets, downstream of the feedback filter.
% This tests the first LQR baseline; it is not a BTT maneuver or physical gust.
t=(0:.005:30)';u=zeros(numel(t),3);id=t>=1&t<=3;u(id,1)=deg2rad(.05)*sin(pi*(t(id)-1));
id=t>=7&t<=9;u(id,2)=deg2rad(.05)*sin(pi*(t(id)-7));
mdl='MAX37B_Locked0_ASE_Ma4';open_system(fullfile(folder,[mdl '.slx']));
matlabPath=addpath(fileparts(folder));
pathCleanup=onCleanup(@()path(matlabPath));
cleanup=aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep the cache alive for this call.
ds=Simulink.SimulationData.Dataset;ds=ds.addElement(timeseries(u,t),'CommandPerturbation3');
in=Simulink.SimulationInput(mdl);in=in.setVariable('P',P,'Workspace',mdl);
in=in.setVariable('L',L,'Workspace',mdl);in=in.setVariable('E',E,'Workspace',mdl);
in=in.setVariable('A5',E.actuator,'Workspace','MAX37B_ASE_Actuator');
in=in.setExternalInput(ds);in=in.setModelParameter('StopTime','30');out=sim(in);
elastic=readResponse(out,t,L,S,P,true);
base=load(fullfile(analysis,'rigid_baseline.mat'),'P','L');E0=E;E0.enable=0;A5=E.actuator;A5.initialPosition=base.L.uTrim(1:2);
in0=in.setVariable('P',base.P,'Workspace',mdl);in0=in0.setVariable('L',base.L,'Workspace',mdl);
in0=in0.setVariable('E',E0,'Workspace',mdl);in0=in0.setVariable('A5',A5,'Workspace','MAX37B_ASE_Actuator');
rigid=readResponse(sim(in0),t,base.L,S,base.P,false);
metrics=struct('status',"NOMINAL_POINT_ASE_BASELINE_EVALUATED",'stateCount',E.stateCount,...
    'maxUnfilteredPolePerSec',max(real(E.unfilteredClosedPoles)),...
    'maxFilteredPolePerSec',max(real(E.closedPoles)),'margins',marginSummary,...
    'controlEfficiencyElevator',efficiency(1),'controlEfficiencyAileron',efficiency(2),...
    'controlEfficiencyTargetPass',all(efficiency>=.60),'staticFiniteDifferenceRelativeError',staticFDError,...
    'elasticResponse',elastic.metrics,'rigidResponse',rigid.metrics,...
    'timeWindowSec',[0 30],'commandType',"SEPARATE_SMOOTH_0.05_DEG_ACTUATOR_COMMAND_DOUBLETS",...
    'diskMarginStatus',"NOT_AVAILABLE_ROBUST_CONTROL_TOOLBOX",'gustStatus',"NOT_RUN_NO_PHYSICAL_GUST_OPERATOR",...
    'bttStatus',"DEFERRED_AFTER_LQR_BASELINE",'mechanicalEnergyStatus',"NOT_COMPUTED_NO_HINGE_TORQUE_OR_POWER");
assert(max(real(E.closedPoles))<0,'ASE5:ClosedStability','Compensated nominal loop is unstable.');
save(fullfile(analysis,'ase_performance.mat'),'metrics','margins','rawMargins','loop','rawLoop',...
    'rigidDerivative','flexDerivative','etaControl','elastic','rigid','t','u','P','L','E','S');
fid=fopen(fullfile(analysis,'ase_performance.json'),'w','n','UTF-8');fileCleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',jsonencode(metrics,'PrettyPrint',true));
fig=figure('Visible','off','Color','w');tl=tiledlayout(3,1);
nexttile;plot(t,rad2deg([rigid.error(:,7),elastic.error(:,7)]));ylabel('Roll error (deg)');legend('Rigid','ASE');grid on;
nexttile;plot(t,rad2deg([rigid.motion(:,1)-base.L.uTrim(1),elastic.motion(:,1)-L.uTrim(1)]));ylabel('Elevator increment (deg)');grid on;
nexttile;plot(t,elastic.elasticAcceleration);xlabel('Time (s)');ylabel('Elastic a_{IMU} (m/s^2)');legend('x','y','z');grid on;
title(tl,'Ma4 locked0, identical 0.05 deg command doublets');exportgraphics(fig,fullfile(analysis,'ase_time_response.png'),'Resolution',200);close(fig);
fig=figure('Visible','off','Color','w');p1=E.unfilteredClosedPoles;p2=E.closedPoles;
plot(real(p1),imag(p1)/(2*pi),'rx',real(p2),imag(p2)/(2*pi),'b.');xlim([-1 6]);ylim([0 46]);xline(0,'k--');grid on;
xlabel('Growth rate (1/s)');ylabel('Frequency (Hz)');legend('Unfiltered LQR','Compensated LQR');
exportgraphics(fig,fullfile(analysis,'ase_closed_poles.png'),'Resolution',200);close(fig);
disp(metrics);

    function w=staticWrench(controls)
        [~,~,w]=max37b_rigid_rhs(L.xTrim,controls,P);
        eta=H\(q*(Q(7:16,5:6)*[angles(1);-angles(2)]+Q(7:16,17:18)*controls(1:2)));
        w=w+q*Q(1:6,7:16)*eta;
    end
end

function response=readResponse(out,t,L,S,P,elasticEnabled)
interpolate=@(index)interp1(out.yout{index}.Values.Time,out.yout{index}.Values.Data,t);
state=interpolate(1);air=interpolate(2);wrench=interpolate(3);command=interpolate(6);
error=interpolate(10);motion=interpolate(9);elasticMotion=interpolate(8);
if elasticEnabled,eta=elasticMotion(:,1:10)+S.etaTrim';else,eta=zeros(numel(t),10);elasticMotion(:)=0;end
phi=S.imuPhiBody;elasticAcceleration=elasticMotion(:,21:30)*phi';specificForce=zeros(numel(t),3);gyro=zeros(numel(t),3);
for k=1:numel(t)
    x=state(k,:)';omega=x(10:12);R=ase5_body_to_ned(x(7:9));g=R'*[0;0;P.g];
    omegaDot=P.Ibody\(wrench(k,4:6)'-cross(omega,P.Ibody*omega));
    acceleration=(wrench(k,1:3)'+[command(k,3);0;0])/P.mass+g;
    [gyro(k,:),specificForce(k,:)]=ase5_imu(omega,omegaDot,acceleration,g,...
        eta(k,:)',elasticMotion(k,11:20)',elasticMotion(k,21:30)',S);
end
delta=motion(:,1:2)-L.uTrim(1:2)';duration=t(end)-t(1);
rmsTime=@(z)sqrt(trapz(t,z.^2,1)/duration);
ms=struct('absoluteControlPeakDeg',rad2deg(max(abs(motion(:,1:2)),[],1)),...
    'controlIncrementRMSDeg',rad2deg(rmsTime(delta)),...
    'controlRatePeakDegPerSec',rad2deg(max(abs(motion(:,3:4)),[],1)),...
    'controlIntegralSquaredRad2Sec',trapz(t,delta.^2,1),...
    'elasticAccelerationRMSMPerSec2',rmsTime(elasticAcceleration),...
    'rollPitchTrackingRMSDeg',rad2deg(rmsTime(error(:,7:8))),...
    'normalLoadIncrementRMS',rmsTime(-specificForce(:,3)/P.g+specificForce(1,3)/P.g),...
    'alphaRangeDeg',rad2deg([min(air(:,1)),max(air(:,1))]),...
    'maximumAbsBetaDeg',rad2deg(max(abs(air(:,2)))),...
    'maximumRelativeQbarChange',max(abs(air(:,5)/S.qbar-1)),...
    'positionLimitTimeSec',trapz(t,double(any(abs(motion(:,1:2))>=deg2rad(20)-1e-8,2))),...
    'rateLimitTimeSec',trapz(t,double(any(abs(motion(:,3:4))>=deg2rad(60)-1e-8,2))),...
    'aerodynamicSampleBoundsPass',all(air(:,1)>=P.alphaLocalBounds(1)&air(:,1)<=P.alphaLocalBounds(2))...
    &&all(abs(motion(:,1))<=deg2rad(15))&&all(abs(motion(:,2))<=deg2rad(10)));
assert(all(isfinite(state),'all')&&ms.aerodynamicSampleBoundsPass,'ASE5:ResponseDomain','Response left sampled domain or became nonfinite.');
response=struct('error',error,'motion',motion,'air',air,'elasticAcceleration',elasticAcceleration,...
    'specificForceIMU',specificForce,'gyroIMU',gyro,'metrics',ms);
end
