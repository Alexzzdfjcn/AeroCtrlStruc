function verification = verify_ma37b_ma06_fusion(modelFolder)
% Verify independent residual calculations, full source use, and no HF leakage.
% All perturbation runs use automatically removed temporary directories.
scriptDir=fileparts(mfilename('fullpath'));
if nargin==0
    cfg=readstruct(fullfile(scriptDir,'ma37b_ma06_fusion_config.json'));
    modelFolder=fullfile(cfg.output_dir,'results_analysis');
end
loaded=load(fullfile(modelFolder,'fusion_results.mat'),'results'); r=loaded.results;
m=load(fullfile(modelFolder,'fusion_model.mat'),'model'); m=m.model;
h=readtable(m.config.fluent_csv,TextType="string",VariableNamingRule="preserve",Encoding="UTF-8");
allHF=h; conditionRows=abs(h.mach-m.config.mach)<1e-8 & abs(h.height_km-m.config.height_km)<1e-8;
sourceRows=find(conditionRows); h=h(conditionRows,:);
names=m.target_names; tr=h.sample_use=="拟合"; va=h.sample_use=="独立验证";
assert(isempty(intersect(m.training_ids,m.validation_ids)));
assert(isequal(h.geometry_id(tr),m.training_ids) && isequal(h.geometry_id(va),m.validation_ids));
assert(isequaln(r.matched{:,names+"_HF"},h{:,names}));
for j=1:numel(names)
    assert(isequal(m.training_ids_per_coefficient{j},h.geometry_id(tr)));
    assert(m.regressors{j}.n_train==nnz(tr));
end
assert(numel(names)==15 && all(m.mode=="FUSION"));
assert(all(isfinite(m.low_database{:,names}),"all"));
[pred,~]=predict_ma37b_ma06_fusion(m,h.geometry_id);
assert(max(abs(pred{:,names}-r.prediction{:,names}),[],"all")<1e-12);
[allPred,allSupport]=predict_ma37b_ma06_fusion(m,m.low_database.geometry_id);
assert(height(allPred)==61 && all(isfinite(allPred{:,names}),"all"));
assert(max(abs(allPred{:,names}-r.all_prediction{:,names}),[],"all")<1e-12);
assert(isequal(allSupport.inside_training_hull,r.all_support.inside_training_hull));
metricError=0;
for j=1:numel(names)
    error=pred{va,names(j)}-h{va,names(j)};
    independent=[sqrt(sum(error.^2)/nnz(va)),sum(abs(error))/nnz(va),max(abs(error)),sum(error)/nnz(va)];
    saved=r.comparison{j,["RMSE_corrected","MAE_corrected","MaxAE_corrected","Bias_corrected"]};
    metricError=max(metricError,max(abs(independent-saved)));
end
assert(metricError<1e-12);
parent=string(tempdir); temporary=string(tempname(parent)); mkdir(temporary);
cleanup=onCleanup(@()removeTemporary(temporary,parent));
cfg=m.config; cfg.export_figures=false; cfg.output_dir=fullfile(temporary,'target_perturbation');
changed=h; n=nnz(va)*numel(names);
changed{va,names}=changed{va,names}+reshape((1:n)/7,nnz(va),numel(names));
cfg.fluent_csv=fullfile(temporary,'changed_validation.csv');
writeChangedCSV(m.config.fluent_csv,cfg.fluent_csv,sourceRows(va),names,compose("%.17g",changed{va,names}));
perturbed=run_ma37b_ma06_fusion(cfg);
leakageError=max(abs(perturbed.prediction{:,names}-pred{:,names}),[],"all");
assert(leakageError<1e-12);
for j=1:numel(names), assert(isequaln(perturbed.model.regressors{j},m.regressors{j})); end
cfg.output_dir=fullfile(temporary,'status_perturbation');
changed=h; statuses=["REF_status","ALPHA_p5_status","BETA_p5_status","DE_p15_status","DA_p10_status"];
for name=statuses, changed.(name)=repmat("ITERATION_LIMIT_SAVED",height(h),1); end
cfg.fluent_csv=fullfile(temporary,'changed_status.csv'); writeChangedCSV(m.config.fluent_csv,cfg.fluent_csv,sourceRows,statuses,changed{:,statuses});
changedStatus=run_ma37b_ma06_fusion(cfg);
statusError=max(abs(changedStatus.prediction{:,names}-pred{:,names}),[],"all");
assert(statusError<1e-12);
otherRows=find(~conditionRows); conditionError=0;
if ~isempty(otherRows)
    cfg.output_dir=fullfile(temporary,'other_conditions');
    cfg.fluent_csv=fullfile(temporary,'changed_other_conditions.csv');
    writeChangedCSV(m.config.fluent_csv,cfg.fluent_csv,otherRows,names,compose("%.17g",allHF{otherRows,names}+100));
    changedOther=run_ma37b_ma06_fusion(cfg);
    conditionError=max(abs(changedOther.prediction{:,names}-pred{:,names}),[],"all");
    assert(conditionError<1e-12);
    for j=1:numel(names), assert(isequaln(changedOther.model.regressors{j},m.regressors{j})); end
end
cfg.output_dir=fullfile(temporary,'mismatch_check'); changed=h; changed.lhead_mm(1)=changed.lhead_mm(1)+1;
cfg.fluent_csv=fullfile(temporary,'changed_geometry.csv'); writeChangedCSV(m.config.fluent_csv,cfg.fluent_csv,sourceRows(1),"lhead_mm",compose("%.17g",changed.lhead_mm(1)));
rejected=false;
try
    run_ma37b_ma06_fusion(cfg);
catch err
    rejected=strcmp(err.identifier,'ma37b:GeometryMismatch');
end
assert(rejected);
verification=struct('status',"PASS",'checks', ...
    ["disjoint_original_split","all_supplied_HF_values_preserved","all_12_training_geometries_used_per_coefficient", ...
    "all_15_targets_including_beta_use_finite_CBAERO","saved_model_predictions_reproduced","independent_metrics_recomputed", ...
    "validation_HF_perturbation_no_effect_on_model","solver_status_perturbation_no_effect_on_predictions", ...
    "geometry_mismatch_rejected","all_61_predictions_reproduced","other_condition_targets_no_effect"], ...
    'maximum_metric_recalculation_error',metricError,'maximum_validation_target_leakage_error',leakageError, ...
    'maximum_status_dependence_error',statusError,'maximum_other_condition_dependence_error',conditionError,'training_count',nnz(tr),'validation_count',nnz(va));
writestruct(verification,fullfile(modelFolder,'verification.json'));
disp(verification);
clear cleanup
end

function removeTemporary(folder,parent)
f=string(java.io.File(folder).getCanonicalPath());
p=string(java.io.File(parent).getCanonicalPath())+filesep;
assert(startsWith(lower(f),lower(p)) && f~=extractBefore(p,strlength(p)), ...
    'ma37b:TemporaryPath','Temporary cleanup target is outside the temporary directory.');
if isfolder(f), rmdir(f,'s'); end
end

function writeChangedCSV(source,destination,rows,columns,values)
% Preserve every unchanged CSV field verbatim, including full-precision training values.
lines=readlines(source,Encoding="UTF-8",EmptyLineRule="skip");
header=split(erase(lines(1),char(65279)),",");
[found,indices]=ismember(columns,header); assert(all(found));
selected=rows;
for k=1:numel(selected)
    fields=split(lines(selected(k)+1),",");
    assert(numel(fields)==numel(header),'ma37b:TestCSV','Unexpected quoted or multiline test CSV.');
    fields(indices)=values(k,:);
    lines(selected(k)+1)=join(fields,",");
end
writelines(lines,destination,Encoding="UTF-8");
end
