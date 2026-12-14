function result = run_rt_base_fixed_opt(options)
%RUN_RT_BASE_FIXED_OPT Local three-input fixed-geometry Chapter 3.2 pipeline.
if nargin==0, options=struct; end
cfg=rt_options(options); folder=fileparts(mfilename('fullpath'));
addpath(folder,fullfile(cfg.project,'matlab','rigid6dof'), ...
    fullfile(cfg.project,'matlab','ma37b_multifidelity'));
previous=maxNumCompThreads(1); cleanup=onCleanup(@()maxNumCompThreads(previous));
for name=["stage1_multifidelity","stage2_4d_kriging","stage3_r1_3ch_selection","results_analysis"]
    if ~isfolder(fullfile(cfg.output_dir,name)), mkdir(fullfile(cfg.output_dir,name)); end
end
fprintf('RT_BASE start: %s, smoke=%d\n',cfg.output_dir,cfg.smoke_mode);
state=struct('status',"RUNNING",'smoke_mode',cfg.smoke_mode,'solver_calls',0);
writestruct(state,fullfile(cfg.output_dir,'results_analysis','matlab_summary.json'));
writestruct(state,fullfile(cfg.output_dir,'results_analysis','analysis_summary.json'));
try
modelPath=fullfile(cfg.output_dir,'stage2_4d_kriging','optimization.mat');
if isfile(modelPath) && ~cfg.smoke_mode
    saved=load(modelPath,'models','data','accuracy');
    models=saved.models; data=saved.data; accuracy=saved.accuracy;
    assert(numel(models)==117 && isequal(size(data.Y),[61 117]));
    mass=readtable(cfg.mass_csv); assert(isequal(data.X,mass{:,{'Lhead','Hbody','Wbody'}}));
    fprintf('Reusing unchanged 21-coefficient fusion and 117 UK models\n');
else
    [data,fusion]=rt_fusion(cfg);
    save(fullfile(cfg.output_dir,'stage1_multifidelity','fusion_models.mat'),'fusion','data','cfg','-v7');
    [models,accuracy]=rt_fit(data,cfg);
end
reference=rt_evaluate(data.Y(1,:),data.mass.cg_x_m(1),data,ones(1,5),data.mass.cg_y_m(1));
reference=reference.LD;
assert(isequal(size(reference),[1 5]) && all(reference>0 & isfinite(reference)));
runs=rt_search(models,data,cfg,reference);
[representatives,front]=rt_representatives(runs,data,reference,models,cfg);
save(fullfile(cfg.output_dir,'stage2_4d_kriging','optimization.mat'), ...
    'models','data','reference','runs','representatives','front','accuracy','cfg','-v7');
result=rt_selection(representatives,front,models,data,reference,cfg);
result.reference_ld=reference; result.smoke_mode=cfg.smoke_mode;
result.solver_calls=0; result.matlab_version=version;
writestruct(result,fullfile(cfg.output_dir,'results_analysis','matlab_summary.json'));
fprintf('RT_BASE complete: %s\n',result.status);
catch exception
    state.status="FAILED"; state.failure_reason=string(exception.message);
    writestruct(state,fullfile(cfg.output_dir,'results_analysis','matlab_summary.json'));
    writestruct(state,fullfile(cfg.output_dir,'results_analysis','analysis_summary.json'));
    rethrow(exception);
end
end
