function result = verify_rt_morph_ch3_coopt(options)
%VERIFY_RT_MORPH_CH3_COOPT Actual source, data, integration and smoke assertions.
if nargin==0, options=struct; end
folder=fileparts(mfilename('fullpath')); addpath(folder);
baseOpts=rtm_options(options);
legacyCheck=false;
if ~isfield(options,'high_csv')
    try
        rtm_data(rtm_options(struct('allow_limit_cases',false)));
        error('RTM:ExpectedLimitGuard','Legacy dataset unexpectedly passed allow_limit_cases=false.');
    catch err
        assert(ismember(err.identifier,{'RTM:LimitCases','RTM:IncompleteStates'}), ...
            'RTM:UnexpectedErr','Unexpected error: %s',err.identifier);
        legacyCheck=true;
    end
end
tmpOut=tempname; mkdir(tmpOut); cleanupDir=onCleanup(@()rmdir(tmpOut,'s'));
o=baseOpts; o.output_dir=tmpOut;
if legacyCheck && ~isfield(options,'allow_limit_cases'), o.allow_limit_cases=true; end
threads=maxNumCompThreads(1); cleanup=onCleanup(@()maxNumCompThreads(threads));
started=tic; model=rtm_prepare(o); d=model.data; checks=0;
files=dir(fullfile(folder,'*.m')); warnings=0;
for file=files', warnings=warnings+numel(checkcode(fullfile(file.folder,file.name),'-id')); end
assert(warnings==0,'RTM:Checkcode','Code Analyzer warnings: %d',warnings); checks=checks+1;
assert(isempty(intersect(d.fit_ids,d.val_ids)) && isequal(d.val_ids,[3 31 36 60]));
assert(d.options.allow_limit_cases || sum(d.statuses.status=="ITERATION_LIMIT_SAVED")==0);
checks=checks+1;
assert(height(model.stage1_metrics)==105 && height(model.sensitivity)==42);
assert(all(ismember(model.selected_branch,["mf_correction","direct_hf"])));
assert(all(ismember(model.validation_branch,["mf_correction","direct_hf"])));
nTrainLow=size(d.u,1)-numel(d.val_ids);
for j=1:105
    c=model.correction{j}; assert(c.training_count==numel(d.fit_ids));
    assert(abs(min(c.candidate_rmse)-model.stage1_metrics.loo_rmse(j))<1e-12);
    assert(size(model.independent{j}.X,1)==nTrainLow);
end
checks=checks+1;
[Y,covPts,cy]=rtm_predict(model,[d.x;d.lower;d.upper;0 0 1250]);
[mass,~,~,spd]=rtm_mass(Y,d.x_ns_m+zeros(size(Y,1),1),cy);
assert(all(Y(:,1)==31665.30723232659) && all(abs(mass-35665.30723232659)<1e-8) && all(spd));
assert(all(covPts.inside_training_hull(1:size(d.x,1))));
% Synthetic hull exclusion test using a strict interior subset.
subModel=model; subIdx=d.ids~=d.ids(end);
subModel.data.ids=d.ids(subIdx); subModel.data.u=d.u(subIdx,:);
subModel.data.options.enforce_training_hull=true;
extPoint=d.upper;
if any(ismember(subModel.data.u,[1 1 1],'rows'))
    extPoint=d.lower;
end
sHull=rtm_screen(subModel,extPoint);
assert(~sHull.inside_training_hull && all(~sHull.valid) && all(sHull.violation>=1));
checks=checks+1;
[P,tr]=rtm_query_case(model,[0 0 0],5,"true");
tz=rtm_tzero_metrics(P,tr);
assert(isfinite(tz.tzero_2in_de_da_max_real) && isfinite(tz.tzero_3in_sq_max_real));
names=string(d.baseline.control.weight_order); w=zeros(1,8);
for j=1:8, w(j)=d.baseline.control.controllers(5).weights.(names(j)); end
design=rtm_lqi(rtm_linearize(P,tr),w,true);
% Continuous saturation penalty keeps hard pass/fail gates intact.
syn=zeros(2,18); syn(:,12)=1; syn(:,13)=1; syn(:,15)=1;
dOk=struct('sigma',-1,'GM_dB',[6 6 6],'PM_deg',[45 45 45],'margin_pass',true);
mOk=rtm_metrics(syn,dOk,1.5,4); assert(mOk.r1_pass && mOk.sat_violation==0);
synSat=syn; synSat(1,11)=1; synSat(1,2)=40; synSat(1,3)=60;
mSat=rtm_metrics(synSat,dOk,1.5,4);
assert(~mSat.no_saturation && ~mSat.flying_quality_pass && ~mSat.r1_pass);
assert(abs(mSat.sat_violation-0.05)<1e-12 && mSat.quality_violation<1);
synInf=syn; synInf(1,12)=0;
mInf=rtm_metrics(synInf,dOk,1.5,4); assert(~mInf.r1_pass && mInf.quality_violation>=1e3);
checks=checks+1;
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
holdout=rtm_holdout(model); assert(height(holdout.aero)==5*21*numel(d.val_ids) && height(holdout.closedloop)==5*numel(d.val_ids));
assert(all(isfinite(holdout.aero.error)) && all(isfinite(holdout.closedloop.pred_J_Ck)));
checks=checks+1;
smoke=model; smoke.data.options=rtm_options(struct('smoke_mode',true,'allow_limit_cases',o.allow_limit_cases));
r=rtm_optimize(smoke); assert(r.controller_cases>0 && numel(r.strategies)==10); checks=checks+1;
result=struct('status','PASSED','checks',checks,'checkcode_files',numel(files),'checkcode_warnings',warnings, ...
    'n_samples',size(d.x,1),'fit_count',numel(d.fit_ids),'direct_hf_selected_count',sum(model.selected_branch=="direct_hf"), ...
    'legacy_limit_guard_tested',legacyCheck,'parity_summary_and_history_max',parity, ...
    'pitch_decoupling_peak_deg',decoupling,'batch_controllers',2, ...
    'holdout_closedloop_cases',height(holdout.closedloop),'elapsed_s',toc(started),'matlab_version',version);
clear cleanupDir;
rtm_json(fullfile(baseOpts.output_dir,'matlab_verification.json'),result); disp(result);
end
