function summary = verify_ase5_closed_loop()
%VERIFY_ASE5_CLOSED_LOOP Actual Simulink trim, IO linearization and degeneration.
[P,L,E,S]=ase5_hybrid_parameters();folder=fileparts(mfilename('fullpath'));
analysis=fullfile(P.outputDir,'results_analysis');mdl='MAX37B_Locked0_ASE_Ma4';
open_system(fullfile(folder,[mdl '.slx']));w=get_param(mdl,'ModelWorkspace');
w.assignin('P',P);w.assignin('L',L);w.assignin('E',E);save_system(mdl);
open_system(fullfile(folder,'MAX37B_ASE_Actuator.slx'));aw=get_param('MAX37B_ASE_Actuator','ModelWorkspace');
aw.assignin('A5',E.actuator);aw.assignin('A5rateLimit',E.actuator.rateLimit);aw.assignin('A5positionLimit',E.actuator.positionLimit);save_system('MAX37B_ASE_Actuator');
matlabPath=addpath(fileparts(folder));
pathCleanup=onCleanup(@()path(matlabPath));
cleanup=aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep the cache alive for this call.
in=Simulink.SimulationInput(mdl);in=in.setVariable('P',P,'Workspace',mdl);
in=in.setVariable('L',L,'Workspace',mdl);in=in.setVariable('E',E,'Workspace',mdl);
in=in.setVariable('A5',E.actuator,'Workspace','MAX37B_ASE_Actuator');
ds=Simulink.SimulationData.Dataset;ds=ds.addElement(timeseries(zeros(2,3),[0;1]),'CommandPerturbation3');
in=in.setExternalInput(ds);in=in.setModelParameter('StopTime','1');out=sim(in);
t=out.yout{1}.Values.Time;x=out.yout{1}.Values.Data;
holdError=max(abs((x-L.xTrim'-t*L.referenceRate')./L.stateScale'),[],'all');
elasticHold=max(abs(out.yout{8}.Values.Data),[],'all');
assert(holdError<1e-7&&elasticHold<1e-7,'ASE5:HybridHold','Hybrid trim hold failed.');
op=operpoint(mdl);actual=linearize(mdl,op);
assert(size(actual.A,1)==E.stateCount,'ASE5:StateCount','Unexpected duplicated or missing dynamic states.');
flight=actual(84:95,:);expected=ss(E.closedA,E.closedB,[eye(12) zeros(12,E.stateCount-12)],zeros(12,3));
omega=logspace(log10(.05),log10(2/E.tau),80);
a=freqresp(flight,omega);b=freqresp(expected,omega);ioError=0;
for j=1:numel(omega)
    an=diag(1./L.stateScale)*a(:,:,j)*diag(L.inputScale);
    bn=diag(1./L.stateScale)*b(:,:,j)*diag(L.inputScale);
    ioError=max(ioError,norm(an-bn,'fro')/max(norm(bn,'fro'),1e-12));
end
assert(ioError<1e-4,'ASE5:Linearization','Actual Simulink/local coupled IO mismatch.');
t=(0:.0005:1)';u=zeros(numel(t),3);u(:,1)=deg2rad(.001)*sin(2*pi*t).^2;
u(:,2)=deg2rad(.001)*sin(3*pi*t).^2;
ds=Simulink.SimulationData.Dataset;ds=ds.addElement(timeseries(u,t),'CommandPerturbation3');
in=in.setExternalInput(ds);out=sim(in);
ys=out.yout{10}.Values;nonlinear=interp1(ys.Time,ys.Data,t);
linear=lsim(expected,u,t);
smallError=norm((nonlinear-linear)./L.stateScale','fro')/norm(linear./L.stateScale','fro');
assert(smallError<.01,'ASE5:HybridSmallSignal','Actual nonlinear/local linear response mismatch.');
% Disable all newly added loads and gyro contamination, retain the same real
% actuators, and reproduce the common-mass rigid equations at their own trim.
base=load(fullfile(analysis,'rigid_baseline.mat'),'P','L');P0=base.P;L0=base.L;E0=E;E0.enable=0;
A5=E.actuator;A5.initialPosition=L0.uTrim(1:2);wn=A5.wn;c=2*A5.zeta*wn;
Ar=[L0.A L0.B(:,1:2) zeros(12,2);zeros(2,14) eye(2);zeros(2,12) -wn^2*eye(2) -c*eye(2)];
Br=[zeros(12,2) L0.B(:,3);zeros(2,3);wn^2*eye(2) zeros(2,1)];
Cr=[eye(12) zeros(12,4)];Af=E.filterA;Bf=E.filterB;Cf=E.filterC;Df=E.filterD;
rigid=ss([Ar-Br*Df*L0.K*Cr,Br*Cf;-Bf*L0.K*Cr,Af],...
    [Br;zeros(size(Af,1),3)],[Cr zeros(12,size(Af,1))],zeros(12,3));
in0=in.setVariable('P',P0,'Workspace',mdl);in0=in0.setVariable('L',L0,'Workspace',mdl);
in0=in0.setVariable('E',E0,'Workspace',mdl);in0=in0.setVariable('A5',A5,'Workspace','MAX37B_ASE_Actuator');
out0=sim(in0);ys=out0.yout{10}.Values;rigidNonlinear=interp1(ys.Time,ys.Data,t);rigidLinear=lsim(rigid,u,t);
rigidError=norm((rigidNonlinear-rigidLinear)./L0.stateScale','fro')/norm(rigidLinear./L0.stateScale','fro');
assert(rigidError<.01,'ASE5:RigidDegeneration','Rigid degeneration failed.');
summary=struct('status',"CLOSED_LOOP_LOCAL_VERIFIED",'stateCount',E.stateCount,...
    'trimResidual',E.trimResidual,'trimHoldScaledError',holdError,'elasticTrimHoldError',elasticHold,...
    'linearizationMaxRelativeIOError',ioError,'smallSignalRelativeError',smallError,...
    'rigidDegenerationRelativeError',rigidError,'maxClosedPolePerSec',max(real(E.closedPoles)),...
    'maxUnfilteredClosedPolePerSec',max(real(E.unfilteredClosedPoles)),...
    'alphaTrimDeg',rad2deg(atan2(P.velocity0(3),P.velocity0(1))),...
    'elevatorTrimDeg',rad2deg(L.uTrim(1)),'thrustTrimN',L.uTrim(3),...
    'sensorMode',"IDEAL_NAVIGATION_PLUS_TRIM_ALIGNED_ELASTIC_GYRO");
save(fullfile(analysis,'closed_loop_verification.mat'),'summary','actual','expected','P','L','E','S');
fid=fopen(fullfile(analysis,'closed_loop_verification.json'),'w','n','UTF-8');
fileCleanup=onCleanup(@()fclose(fid));fprintf(fid,'%s\n',jsonencode(summary,'PrettyPrint',true));disp(summary);
end
