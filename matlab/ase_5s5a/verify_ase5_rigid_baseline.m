function summary = verify_ase5_rigid_baseline()
%VERIFY_ASE5_RIGID_BASELINE Validate updated mass/point in the actual models.
[P,L]=ase5_rigid_baseline();
folder=fileparts(mfilename('fullpath'));
mdl='MAX37B_Locked0_LQR_Ma4';
open_system(fullfile(folder,[mdl '.slx']));
workspace=get_param(mdl,'ModelWorkspace');
assignin(workspace,'P',P);assignin(workspace,'L',L);save_system(mdl);
matlabPath=addpath(fileparts(folder));
pathCleanup=onCleanup(@()path(matlabPath));
cleanup=aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep the cache alive for this call.
in=Simulink.SimulationInput(mdl);
in=in.setVariable('P',P,'Workspace',mdl);in=in.setVariable('L',L,'Workspace',mdl);
in=in.setModelParameter('StopTime','1');
out=sim(in);
t=out.yout{1}.Values.Time;x=out.yout{1}.Values.Data;
reference=L.xTrim'+t*L.referenceRate';
trimError=max(abs((x-reference)./L.stateScale'),[],'all');
assert(trimError<1e-7,'ASE5:Hold','Simulink trim hold failed.');
% Compare a small physical perturbation against the independent closed Jacobian.
perturbation=zeros(12,1);perturbation(4)=.001;perturbation(7)=deg2rad(.001);
perturbed=P;perturbed.velocity0=P.velocity0+perturbation(4:6);
perturbed.euler0=P.euler0+perturbation(7:9);
in=in.setVariable('P',perturbed,'Workspace',mdl);out=sim(in);
t=out.yout{1}.Values.Time;x=out.yout{1}.Values.Data;
err=x-L.xTrim'-t*L.referenceRate';
linear=zeros(numel(t),12);
for k=1:numel(t),linear(k,:)=(expm((L.A-L.B*L.K)*t(k))*perturbation)';end
relativeError=norm((err-linear)./L.stateScale','fro')/norm(linear./L.stateScale','fro');
assert(relativeError<.01,'ASE5:LinearResponse','Nonlinear/small-signal response inconsistent.');
summary=struct('status',"RIGID_BASELINE_VERIFIED",'massKg',P.mass,'altitudeM',P.altitude0,...
    'trimHoldScaledError',trimError,'smallSignalRelativeError',relativeError,...
    'controllabilityRank',L.controllabilityRank,'maxIdealRigidClosedPole',max(real(L.closedPoles)),...
    'careResidual',L.careResidual,'actuatorIncluded',false,'elasticityIncluded',false);
save(fullfile(P.outputDir,'results_analysis','rigid_baseline_verification.mat'),'summary');
fid=fopen(fullfile(P.outputDir,'results_analysis','rigid_baseline_verification.json'),'w','n','UTF-8');
assert(fid>=0);fileCleanup=onCleanup(@()fclose(fid));fprintf(fid,'%s\n',jsonencode(summary,'PrettyPrint',true));
disp(summary);
end
