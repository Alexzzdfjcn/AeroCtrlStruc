function result = verify_rt_morph_ch3_coopt
%VERIFY_RT_MORPH_CH3_COOPT Actual source, data, integration and smoke assertions.
folder=fileparts(mfilename('fullpath')); addpath(folder); o=rtm_options(struct);
threads=maxNumCompThreads(1); cleanup=onCleanup(@()maxNumCompThreads(threads));
started=tic; model=rtm_prepare(o); d=model.data; checks=0;
files=dir(fullfile(folder,'*.m')); warnings=0;
for file=files', warnings=warnings+numel(checkcode(fullfile(file.folder,file.name),'-id')); end
assert(warnings==0,'RTM:Checkcode','Code Analyzer warnings: %d',warnings); checks=checks+1;
assert(isequal(d.fit_ids,[0 7 13 19 20 27 40 41 43 49 55 58]) ...
    && isempty(intersect(d.fit_ids,d.val_ids))); checks=checks+1;
assert(height(model.stage1_metrics)==105 && height(model.sensitivity)==42);
for j=1:105
    c=model.correction{j}; assert(c.training_count==12);
    assert(abs(min(c.candidate_rmse)-model.stage1_metrics.loo_rmse(j))<1e-12);
    assert(size(model.independent{j}.X,1)==57);
end
checks=checks+1;
[Y,~,cy]=rtm_predict(model,[d.x;d.lower;d.upper;0 0 1250]);
[mass,~,~,spd]=rtm_mass(Y,d.x_ns_m+zeros(size(Y,1),1),cy);
assert(all(Y(:,1)==31665.30723232659) && all(abs(mass-35665.30723232659)<1e-8) && all(spd));
checks=checks+1;
[P,tr]=rtm_query_case(model,[0 0 0],5,"true");
names=string(d.baseline.control.weight_order); w=zeros(1,8);
for j=1:8, w(j)=d.baseline.control.controllers(5).weights.(names(j)); end
design=rtm_lqi(rtm_linearize(P,tr),w,true);
gains=cat(3,design.K,.97*design.K);
parity=zeros(2,2); decoupling=zeros(2,1);
[kernel,backend]=rtm_mex; assert(~isempty(kernel) && backend.openmp); checks=checks+1;
for k=1:2
    cfg=rtm_profile(o,4); if k==2, cfg=rtm_profile(o,12); end
    [s,h]=rtm_simulate(P,tr,gains,cfg,"mex");
    [ref,hr]=rtm_simulate(P,tr,gains,cfg,"matlab");
    assert(isequal(isfinite(s),isfinite(ref)) && isequal(isnan(s),isnan(ref)));
    finite=isfinite(s); parity(k,:)=[max(abs(s(finite)-ref(finite))),max(abs(h-hr),[],'all')];
    assert(all(parity(k,:)<1e-10),'RTM:Parity','15/20s RK4 parity failed.');
    decoupling(k)=max(s(1:2:end,[4 6 10 17]),[],'all'); assert(decoupling(k)<.1);
    t=(0:size(h,1)-1)'*o.dt; v=rad2deg(h(:,6,2)-tr.x(6))/5;
    index=round(cfg.profile(4)/o.dt)+1;
    assert(abs(s(2,15)-v(index))<1e-12 && abs(s(2,18)-v(end))<1e-12);
    assert(abs(s(2,16)-max(0,-min(v(t>=1)))*5)<1e-10);
    checks=checks+3;
end
assert(all(rtm_command([0 1 1.5 10.5 11 20],[20 1 1.5 10.5 11 20])==[0 0 1 1 0 0]));
checks=checks+1;
holdout=rtm_holdout(model); assert(height(holdout.aero)==420 && height(holdout.closedloop)==20);
assert(all(isfinite(holdout.aero.error)) && all(isfinite(holdout.closedloop.pred_J_Ck)));
checks=checks+1;
smoke=model; smoke.data.options=rtm_options(struct('smoke_mode',true));
r=rtm_optimize(smoke); assert(r.controller_cases>0 && numel(r.strategies)==10); checks=checks+1;
result=struct('status','PASSED','checks',checks,'checkcode_files',numel(files),'checkcode_warnings',warnings, ...
    'parity_summary_and_history_max',parity,'pitch_decoupling_peak_deg',decoupling,'batch_controllers',2, ...
    'holdout_closedloop_cases',20,'elapsed_s',toc(started),'matlab_version',version);
rtm_json(fullfile(o.output_dir,'matlab_verification.json'),result); disp(result);
end
