function result = verify_rt_base_fixed_opt
%VERIFY_RT_BASE_FIXED_OPT Offline mechanics, fusion leakage and RK4 parity.
folder=fileparts(mfilename('fullpath')); addpath(folder);
temporary=tempname; mkdir(temporary); cleanup=onCleanup(@()removeTemporary(temporary));
cfg=rt_options(struct('output_dir',temporary,'smoke_mode',true));
addpath(fullfile(cfg.project,'matlab','rigid6dof'),fullfile(cfg.project,'matlab','ma37b_multifidelity'));
mkdir(fullfile(temporary,'stage1_multifidelity')); mkdir(fullfile(temporary,'stage2_4d_kriging'));
[data,~]=rt_fusion(cfg); assert(data.validation_target_leakage==0);
Y=data.Y(1,:); station=9; cy=data.mass.cg_y_m(1);
[mass,cg,I,spd]=rt_mass(Y,station,cy); assert(spd);
T=diag([-1 1 -1]); Ib=[Y(7) Y(10) Y(11);Y(10) Y(8) Y(12);Y(11) Y(12) Y(9)];
base=T*Ib*T; bare=[Y(2);cy;Y(3)]; concentrated=[station;0;0];
ds=bare-cg'; dn=concentrated-cg'; exact=T*(base+Y(1)*(dot(ds,ds)*eye(3)-ds*ds')+4000*(dot(dn,dn)*eye(3)-dn*dn'))*T;
tensor=[I(1) I(4) I(5);I(4) I(2) I(6);I(5) I(6) I(3)];
steinerError=max(abs(exact-tensor),[],'all')/max(abs(exact),[],'all'); assert(steinerError<1e-14 && mass==Y(1)+4000);
r=rt_evaluate(Y,station,data,ones(1,5),cy);
for k=1:5
    [P,tr]=rt_case(Y,station,cy,data,k,r);
    [~,c]=rt_rhs(tr.x,tr.u,P);
    assert(abs((c(1)*sin(tr.x(1))-c(3)*cos(tr.x(1)))/r.CL(k)-1)<1e-12);
    assert(max(abs(c(4:6)))<1e-12);
end
[P,tr]=rt_case(Y,station,cy,data,1,r); linear=rt_linearize(P,tr); d=rt_lqi(linear,[1 10 1 1 10 1 1 1]);
cfg.duration=15; K=cat(3,d.K,d.K*.999); [s,h]=rt_simulate(P,tr,K,cfg,"matlab");
[kernel,backend]=rt_mex; assert(~isempty(kernel),'RT:MexRequired','MEX compiler check failed: %s',backend.fallback_reason);
[sm,hm]=rt_simulate(P,tr,K,cfg); mask=isfinite(s) & isfinite(sm);
summaryError=max(abs(s(mask)-sm(mask))); historyError=max(abs(h-hm),[],'all');
assert(isequal(isinf(s),isinf(sm)) && isequal(isnan(s),isnan(sm)) && summaryError<1e-10 && historyError<1e-10);
assert(isequal(size(s),[4 18]));
endValues=[(reshape(h(end,1,1:2:end),[],1)-tr.x(1))/deg2rad(2), ...
    (reshape(h(end,6,2:2:end),[],1)-tr.x(6))/deg2rad(5)]';
assert(max(abs(s(:,18)-endValues(:)))<1e-12);
X=data.X; model=universal_kriging_fit(X,data.Y(:,1)); y=universal_kriging_predict(model,X(1:3,:));
assert(all(isfinite(y)) && numel(model.loo_pred)==61);
batch=rt_evaluate(data.Y(1:3,:),[9;10;11],data,ones(1,5),data.mass.cg_y_m(1:3)); replay=0;
for j=1:3
    single=rt_evaluate(data.Y(j,:),8+j,data,ones(1,5),data.mass.cg_y_m(j));
    replay=max(replay,max(abs([batch.KA(j)-single.KA,batch.peak(j)-single.peak,batch.LD(j,:)-single.LD])));
    independent=rt_replay(data.Y(j,:),8+j,data.mass.cg_y_m(j),data,ones(1,5));
    replay=max(replay,max(abs([single.KA-independent.KA,single.peak-independent.peak,single.LD-independent.LD])));
end
assert(replay<1e-10);
ref=deg2rad(15); [A,even]=rt_aero(Y(13:33),Y,[-.5 0 -.03]); A=reshape(A,6,6);
testP=P; testP.controlGain=A(:,4:6); testP.rudderEvenGain=even(:);
zero=zeros(3,1); plus=zero; plus(3)=ref; minus=-plus;
[~,c0]=rt_rhs(tr.x,zero,testP); [~,cp]=rt_rhs(tr.x,plus,testP); [~,cm]=rt_rhs(tr.x,minus,testP);
assert(max(abs(cp([1 3 5])-cm([1 3 5])))<1e-14);
assert(max(abs(cp([2 4 6])+cm([2 4 6])-2*c0([2 4 6])))<1e-14);
assert(max(abs(cp-c0-ref*(A(:,6)+even(:))))<1e-14);
small=zero; small(3)=1e-6; [~,cp]=rt_rhs(tr.x,small,testP); [~,cm]=rt_rhs(tr.x,-small,testP);
assert(max(abs((cp([1 3 5])-cm([1 3 5]))/2e-6))<1e-14);
pitchPeaks=zeros(5,4);
for k=1:5
    [P,tr]=rt_case(Y,station,cy,data,k,r); linear=rt_linearize(P,tr);
    d=rt_lqi(linear,[1 10 1 10 10 1 1 1]); stats=rt_simulate(P,tr,d.K,cfg);
    pitchPeaks(k,:)=stats(1,[6 4 10 17]);
end
assert(all(pitchPeaks<.1,'all'),'RT:PitchCoupling','Spurious pure-pitch lateral response.');
cfg.smoke_mode=true;
[~,~,search]=rt_control_search(P,tr,cfg,[1e-8 1e8 1e-8 1e-8 1e8 1e-8 1e8 1e8]);
weights=log10(search{:,1:8}); lower=[-2 -2 -2 0 -2 -2 -3 -2]; upper=[3 4 2 4 4 2 3 3];
assert(all(weights>=lower-1e-12 & weights<=upper+1e-12,'all'));
rejected=stats; rejected(2,10)=2; quality=rt_metrics(rejected,d,1.5); assert(~quality.flying_quality_pass);
rejected=stats; rejected(1,6)=.1; quality=rt_metrics(rejected,d,1.5); assert(~quality.flying_quality_pass);
accepted=zeros(2,18); accepted(:,12)=1; accepted(:,13)=1; accepted(:,15)=1;
quality=rt_metrics(accepted,d,1.5); assert(quality.flying_quality_pass);
for hold=[.96 1.04]
    rejected=accepted; rejected(2,15)=hold; quality=rt_metrics(rejected,d,1.5); assert(~quality.flying_quality_pass);
end
for endpoint=[-.04 .04]
    rejected=accepted; rejected(2,18)=endpoint; quality=rt_metrics(rejected,d,1.5); assert(~quality.flying_quality_pass);
end
rejected=accepted; rejected(2,14)=10.01; quality=rt_metrics(rejected,d,1.5); assert(~quality.flying_quality_pass);
special=[13 4.01;14 2.01;15 1.02;18 .02;10 1.3;16 .001];
for j=1:size(special,1)
    rejected=accepted; rejected(2,special(j,1))=special(j,2);
    quality=rt_metrics(rejected,d,1.5,12); assert(~quality.flying_quality_pass);
end
result=struct('status',"PASSED",'checks',19,'summary_columns',18,'roll_settling_constraints_pass',true, ...
    'high_mach_acceptance_pass',true, ...
    'steiner_relative_error',steinerError,'mex_summary_error',summaryError, ...
    'mex_history_error',historyError,'batch_replay_error',replay,'backend',backend,'solver_calls',0);
result.pure_pitch_peaks=struct('Mach',num2cell(data.mach), ...
    'dr_deg',num2cell(pitchPeaks(:,1)'),'da_deg',num2cell(pitchPeaks(:,2)'), ...
    'beta_deg',num2cell(pitchPeaks(:,3)'),'phi_deg',num2cell(pitchPeaks(:,4)'));
result.rudder_parity_pass=true; result.weight_bounds_pass=true;
disp(jsonencode(result));
end

function removeTemporary(folder)
root=char(java.io.File(tempdir).getCanonicalPath()); target=char(java.io.File(folder).getCanonicalPath());
assert(startsWith(lower(target),[lower(root) filesep])); rmdir(target,'s');
end
