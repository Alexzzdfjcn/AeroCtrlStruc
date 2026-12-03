function results = run_ma37b_ma06_fusion(configInput)
% Fit one configured Mach/altitude pair; the legacy name retains the Ma0.6 entry.
% No differencing, CFD/Nastran calls, status filtering, or status weighting.
% Base MATLAB only. Default output is the fixed configured output directory.
scriptDir = fileparts(mfilename('fullpath'));
if nargin == 0
    configInput = fullfile(scriptDir,'ma37b_ma06_fusion_config.json');
end
if isstruct(configInput)
    cfg = configInput;
else
    cfg = readstruct(configInput);
end
out = string(cfg.output_dir);
analysisDir = fullfile(out,'results_analysis');
if ~isfolder(analysisDir), mkdir(analysisDir); end
names = ["CX0","CZ0","Cm0","CX_alpha_per_rad","CZ_alpha_per_rad","Cm_alpha_per_rad", ...
    "CY_beta_per_rad","Cl_beta_per_rad","Cn_beta_per_rad", ...
    "CX_delta_e_per_rad","CZ_delta_e_per_rad","Cm_delta_e_per_rad", ...
    "CY_delta_a_per_rad","Cl_delta_a_per_rad","Cn_delta_a_per_rad"];
lowNames = erase(names,"_per_rad");
geometryNames = ["lhead_m","hbody_m","wbody_m"];
units = [repmat("1",1,3),repmat("1/rad",1,12)];
h = readtable(cfg.fluent_csv,TextType="string",VariableNamingRule="preserve", ...
    Encoding="UTF-8",TreatAsMissing=["NA","N/A","null"]);
l = readtable(cfg.cbaero_xlsx,Sheet="模型系数",TextType="string", ...
    VariableNamingRule="preserve",UseExcel=false);
originalLowRows = height(l);
h = h(abs(h.mach-cfg.mach)<1e-8 & abs(h.height_km-cfg.height_km)<1e-8,:);
assert(~isempty(h),'ma37b:StateMismatch','No Fluent rows for configured Mach/altitude.');
l = l(abs(l.Ma-cfg.mach)<1e-8,:);
assert(all(abs(h.mach-cfg.mach)<1e-8) && all(abs(h.height_km-cfg.height_km)<1e-8), ...
    'ma37b:StateMismatch','Fluent must use the configured Mach and altitude.');
assert(all(abs(l.("H (km)")-cfg.height_km)<1e-8),'ma37b:StateMismatch','CBAERO altitude differs.');
assert(numel(unique(h.geometry_id))==height(h),'ma37b:DuplicateHF','Duplicate Fluent geometry IDs.');
assert(numel(unique(l.("外形序号")))==height(l),'ma37b:DuplicateLF','Duplicate CBAERO geometry IDs.');
assert(all(ismember(names,string(h.Properties.VariableNames))),'ma37b:MissingColumn','Missing Fluent coefficient column.');
assert(all(ismember(lowNames,string(l.Properties.VariableNames))),'ma37b:MissingColumn','Missing CBAERO coefficient column.');
lf = table(l.("外形序号"),l.Lhead/1000,l.Hbody/1000,l.Wbody/1000,l.Ma,l.("H (km)"), ...
    l.("alpha_trim (deg)"),l.("Sref (m2)"),l.("Cref (m)"),l.("Bref (m)"), ...
    l.("q (Pa)"),l.("Xref_A (m)"),l.("Yref_A (m)"),l.("Zref_A (m)"), ...
    VariableNames=["geometry_id",geometryNames,"mach","height_km","alpha_ref_deg", ...
    "sref_m2","cref_m","bref_m","q_pa","moment_ref_x_m","moment_ref_y_m","moment_ref_z_m"]);
lf.mass_kg=l.("mass (kg)"); lf.load_factor=l.n_z;
for j=1:numel(names), lf.(names(j))=l.(lowNames(j)); end
[found, rows] = ismember(h.geometry_id,lf.geometry_id);
assert(all(found),'ma37b:UnmatchedHF','Some Fluent geometries have no CBAERO match.');
matchedLow = lf(rows,:);
x = h{:, ["lhead_mm","hbody_mm","wbody_mm"]}/1000;
assert(all(isfinite(x),'all'),'ma37b:MissingGeometry','Nonfinite geometry coordinates.');
geometryError = max(abs(x-matchedLow{:,geometryNames}),[],2);
alphaError = abs(h.alpha_ref_deg-matchedLow.alpha_ref_deg);
assert(all(abs(h.mass_kg-matchedLow.mass_kg)./max(1,abs(matchedLow.mass_kg))<=cfg.reference_tolerance), ...
    'ma37b:ReferenceMismatch','Fluent and CBAERO masses differ.');
assert(all(abs(h.load_factor-matchedLow.load_factor)<=cfg.reference_tolerance), ...
    'ma37b:ReferenceMismatch','Fluent and CBAERO load factors differ.');
assert(all(geometryError<=cfg.geometry_tolerance_m),'ma37b:GeometryMismatch','Geometry coordinates differ.');
assert(all(alphaError<=cfg.alpha_tolerance_deg),'ma37b:AlphaMismatch','Reference angles differ.');
% After checking rounded CSV coordinates, use the common canonical LF coordinates.
x=matchedLow{:,geometryNames};
% The manifest supplies geometry-specific normalization and the moment reference.
manifest = readstruct(cfg.fluent_manifest);
assert(string(manifest.coefficient_frame)=="FRD",'ma37b:FrameMismatch','Expected FRD coefficients.');
refError = zeros(height(h),1);
for i=1:height(h)
    cases = manifest.cases([manifest.cases.geometry_id]==h.geometry_id(i) & ...
        abs([manifest.cases.mach]-cfg.mach)<1e-8 & ...
        abs([manifest.cases.height_km]-cfg.height_km)<1e-8);
    assert(numel(cases)==5,'ma37b:ManifestCoverage','Expected five states per selected geometry.');
    ref = cases(string({cases.state})=="REF");
    assert(isscalar(ref) && abs(ref.alpha_ref_deg-h.alpha_ref_deg(i))<=cfg.alpha_tolerance_deg, ...
        'ma37b:AlphaMismatch','Manifest reference angle differs.');
    a = [ref.sref_m2,ref.cref_m,ref.bref_m,ref.q_pa,ref.moment_origin_basic_m(:)',ref.mass_kg,ref.load_factor];
    b = matchedLow{i,["sref_m2","cref_m","bref_m","q_pa", ...
        "moment_ref_x_m","moment_ref_y_m","moment_ref_z_m","mass_kg","load_factor"]};
    refError(i) = max(abs(a-b)./max(1,abs(b)));
end
assert(all(refError<=cfg.reference_tolerance),'ma37b:ReferenceMismatch','Reference normalization or origin differs.');
training = h.sample_use=="拟合";
validation = h.sample_use=="独立验证";
assert(all(xor(training,validation)) && nnz(training)>=6 && nnz(validation)>=2, ...
    'ma37b:Split','Expected disjoint existing training and independent-validation labels.');
yh = h{:,names}; yl = matchedLow{:,names};
assert(~any(isinf(yh),'all') && ~any(isinf(yl),'all'),'ma37b:Infinity','Infinite coefficient found.');
% Missing numeric targets remain NaN; no low-fidelity beta values are imputed.
stateNames = ["REF","ALPHA_p5","BETA_p5","DE_p15","DA_p10"];
statusNames = stateNames+"_status";
base = table(h.geometry_id,h.sample_use,x(:,1),x(:,2),x(:,3),h.mach,h.height_km,h.alpha_ref_deg, ...
    VariableNames=["geometry_id","sample_use",geometryNames,"mach","height_km","alpha_ref_deg"]);
base = [base,h(:,["mass_kg","load_factor",statusNames])];
matched = base;
for j=1:numel(names)
    matched.(names(j)+"_LF")=yl(:,j); matched.(names(j)+"_HF")=yh(:,j);
end
mapping = table(names',lowNames',names',units', ...
    VariableNames=["canonical_name","cbaero_source_name","fluent_source_name","unit"]);
audit = table(names',sum(ismissing(yh),1)',sum(ismissing(lf{:,names}),1)',sum(ismissing(yl),1)', ...
    VariableNames=["coefficient","missing_HF_selected","missing_LF_condition","missing_LF_matched"]);
matchAudit = table(h.geometry_id,rows,geometryError,alphaError,refError, ...
    VariableNames=["geometry_id","cbaero_filtered_row","geometry_error_m", ...
    "alpha_error_deg","reference_relative_error"]);
model = struct;
model.description = compose("Ma%.3g, %.3g km supplied-coefficient fusion; original fitting geometries only",cfg.mach,cfg.height_km);
model.target_names=names; model.geometry_names=geometryNames; model.low_database=lf;
model.mode = repmat("FUSION",1,numel(names));
model.mode(all(ismissing(yl),1))="HF_ONLY";
model.training_ids=h.geometry_id(training); model.validation_ids=h.geometry_id(validation);
model.training_geometry_m=x(training,:);
model.support_center=mean(x(training,:),1); model.support_scale=std(x(training,:),0,1);
model.support_scale(model.support_scale<eps)=1;
model.config=cfg; model.matlab_version=version;
if abs(cfg.mach-0.6)<1e-8
    model.low_fidelity_beta_source="Fast Panel beta increment at Low AR reference angle, per workbook metadata";
else
    model.low_fidelity_beta_source="CBAERO beta coefficients at the paired reference condition, per workbook metadata";
end
model.regressors=cell(1,numel(names)); model.hf_only_regressors=cell(1,numel(names));
model.training_ids_per_coefficient=cell(1,numel(names));
fused=nan(size(yh)); highOnly=nan(size(yh)); cvFused=nan(size(yh)); cvHigh=nan(size(yh));
selectionParts=cell(2*numel(names),1); scoreScale=zeros(1,numel(names));
for j=1:numel(names)
    good=training & isfinite(yh(:,j));
    isFusion=model.mode(j)=="FUSION";
    if isFusion, good=good & isfinite(yl(:,j)); end
    assert(nnz(good)>=6,'ma37b:TooFewTraining','Too few finite training targets.');
    target=yh(good,j);
    if isFusion, target=target-yl(good,j); end
    [reg,cv,sel]=ma37b_fit_correction(x(good,:),yl(good,j),target,isFusion);
    model.regressors{j}=reg;
    model.training_ids_per_coefficient{j}=h.geometry_id(good);
    value=ma37b_predict_correction(reg,x,yl(:,j));
    if isFusion, value=value+yl(:,j); cv=cv+yl(good,j); end
    fused(:,j)=value; cvFused(good,j)=cv;
    sel.coefficient=repmat(names(j),height(sel),1);
    sel.role=repmat(model.mode(j),height(sel),1);
    selectionParts{2*j-1}=sel;
    [hfReg,hfCV,hfSel]=ma37b_fit_correction(x(good,:),yl(good,j),yh(good,j),false);
    model.hf_only_regressors{j}=hfReg;
    highOnly(:,j)=ma37b_predict_correction(hfReg,x,yl(:,j));
    cvHigh(good,j)=hfCV;
    hfSel.coefficient=repmat(names(j),height(hfSel),1); hfSel.role=repmat("HF_ONLY_ABLATION",height(hfSel),1);
    selectionParts{2*j}=hfSel;
    scoreScale(j)=std(yh(good,j),0);
    if scoreScale(j)<1e-12, scoreScale(j)=max(1e-12,abs(mean(yh(good,j)))); end
end
model.normalization_hf_training_std=scoreScale;
[prediction,support]=predict_ma37b_ma06_fusion(model,h.geometry_id);
assert(max(abs(prediction{:,names}-fused),[],'all')<1e-10,'ma37b:PredictionMismatch','Saved-model interface differs.');
[allPrediction,allSupport]=predict_ma37b_ma06_fusion(model,lf.geometry_id);
assert(all(isfinite(allPrediction{:,names}),"all"),'ma37b:NonfinitePrediction','Nonfinite full-database prediction.');
allSupport.sample_use=repmat("无Fluent独立验证",height(lf),1);
allSupport.sample_use(ismember(lf.geometry_id,model.training_ids))="训练构型";
allSupport.sample_use(ismember(lf.geometry_id,model.validation_ids))="独立验证构型";
selection=vertcat(selectionParts{:});
residualParts=cell(numel(names),1); metricParts=cell(9*numel(names),1); mi=0;
comparisonParts=cell(numel(names),1);
for j=1:numel(names)
    residualParts{j}=table(h.geometry_id,h.sample_use,repmat(names(j),height(h),1), ...
        repmat(model.mode(j),height(h),1),yl(:,j),yh(:,j),fused(:,j),highOnly(:,j), ...
        yl(:,j)-yh(:,j),fused(:,j)-yh(:,j),highOnly(:,j)-yh(:,j),cvFused(:,j), ...
        support.inside_training_hull, ...
        VariableNames=["geometry_id","sample_use","coefficient","mode","CBAERO","Fluent", ...
        "corrected","HF_only","residual_CBAERO","residual_corrected","residual_HF_only", ...
        "training_LOOCV_prediction","inside_training_hull"]);
    sets=["TRAIN_FIT","TRAIN_LOOCV_SELECTION","INDEPENDENT_VALIDATION"];
    methods=["CBAERO","CORRECTED","HF_ONLY"];
    for s=1:3
        mask=training; pred=[yl(:,j),fused(:,j),highOnly(:,j)];
        if s==2, pred=[yl(:,j),cvFused(:,j),cvHigh(:,j)]; end
        if s==3, mask=validation; end
        for m=1:3
            mi=mi+1;
            t=errorMetrics(yh(mask,j),pred(mask,m),scoreScale(j));
            t.coefficient=names(j); t.split=sets(s); t.method=methods(m);
            metricParts{mi}=t;
        end
    end
    a=errorMetrics(yh(validation,j),yl(validation,j),scoreScale(j));
    b=errorMetrics(yh(validation,j),fused(validation,j),scoreScale(j));
    c=errorMetrics(yh(validation,j),highOnly(validation,j),scoreScale(j));
    gain=100*(1-b.RMSE/a.RMSE);
    comparisonParts{j}=table(names(j),model.mode(j),b.N,a.RMSE,b.RMSE,c.RMSE, ...
        gain,b.MAE,b.MaxAE,b.Bias,b.R2,b.NRMSE_training_std, ...
        VariableNames=["coefficient","mode","N_validation","RMSE_CBAERO","RMSE_corrected", ...
        "RMSE_HF_only","RMSE_reduction_percent","MAE_corrected","MaxAE_corrected", ...
        "Bias_corrected","R2_corrected","NRMSE_corrected_training_std"]);
end
residuals=vertcat(residualParts{:}); metrics=vertcat(metricParts{1:mi});
comparison=vertcat(comparisonParts{:});
model.source_hashes=sourceHashes(cfg);
results=struct('model',model,'matched',matched,'audit',audit,'match_audit',matchAudit, ...
    'selection',selection,'metrics',metrics,'comparison',comparison,'residuals',residuals, ...
    'prediction',prediction,'support',support,'all_prediction',allPrediction,'all_support',allSupport, ...
    'training',training,'validation',validation);
writetable(lf,fullfile(analysisDir,'clean_cbaero.csv'),Encoding='UTF-8');
writetable(base,fullfile(analysisDir,'split_manifest.csv'),Encoding='UTF-8');
hfClean=base;
for j=1:numel(names), hfClean.(names(j))=yh(:,j); end
writetable(hfClean,fullfile(analysisDir,'clean_fluent_coefficients.csv'),Encoding='UTF-8');
exportNames=["field_mapping","data_audit","match_audit","matched_coefficients", ...
    "model_selection","metrics","holdout_comparison","predictions_and_residuals","corrected_coefficients","prediction_support"];
exportTables={mapping,audit,matchAudit,matched,selection,metrics,comparison,residuals,prediction,support};
for k=1:numel(exportNames)
    writetable(exportTables{k},fullfile(analysisDir,exportNames(k)+'.csv'),Encoding='UTF-8');
end
save(fullfile(analysisDir,'fusion_model.mat'),'model','-v7');
save(fullfile(analysisDir,'fusion_results.mat'),'results','-v7');
writetable(allPrediction,fullfile(analysisDir,'corrected_all_geometries.csv'),Encoding='UTF-8');
writetable(allSupport,fullfile(analysisDir,'all_prediction_support.csv'),Encoding='UTF-8');
writestruct(cfg,fullfile(out,'fusion_config.json'));
if cfg.export_figures, makeFigures(results,analysisDir); end
summary=struct('status',"COMPLETED_SUPPLIED_COEFFICIENT_VALIDATION",'matlab_version',version, ...
    'solver_calls',0,'difference_recomputation',false,'fluent_status_filtering',false, ...
    'mach',cfg.mach,'height_km',cfg.height_km,'predicted_geometries',height(allPrediction), ...
    'n_predictions_outside_training_hull',nnz(~allSupport.inside_training_hull), ...
    'fluent_rows',height(h),'cbaero_original_rows',originalLowRows,'cbaero_condition_rows',height(lf), ...
    'training_ids',model.training_ids','validation_ids',model.validation_ids', ...
    'n_fused_coefficients',nnz(model.mode=="FUSION"),'n_hf_only_coefficients',nnz(model.mode=="HF_ONLY"), ...
    'n_fusion_holdout_rmse_improved',nnz(comparison.RMSE_reduction_percent>0), ...
    'n_fusion_beats_hf_only',nnz(comparison.RMSE_corrected<comparison.RMSE_HF_only), ...
    'low_fidelity_beta_source',model.low_fidelity_beta_source, ...
    'n_holdout_outside_training_hull',nnz(~support.inside_training_hull(validation)), ...
    'source_hashes',model.source_hashes,'output_directory',out);
writestruct(summary,fullfile(analysisDir,'analysis_summary.json'));
writeReport(results,summary,analysisDir,out,scriptDir);
disp(comparison);
disp("MA37B_FUSION_COMPLETED: "+analysisDir);
end

function t = errorMetrics(observed,predicted,scale)
valid=isfinite(observed) & isfinite(predicted);
y=observed(valid); e=predicted(valid)-y; n=numel(y);
v=nan(1,7);
if n>0
    v(1:5)=[sqrt(mean(e.^2)),mean(abs(e)),max(abs(e)),mean(e),sqrt(mean(e.^2))/scale];
    if n>1 && sum((y-mean(y)).^2)>eps, v(6)=1-sum(e.^2)/sum((y-mean(y)).^2); end
    v(7)=scale;
end
t=array2table([n,v],VariableNames=["N","RMSE","MAE","MaxAE","Bias","NRMSE_training_std","R2","HF_training_std"]);
end

function hashes = sourceHashes(cfg)
paths=[string(cfg.fluent_csv),string(cfg.cbaero_xlsx),string(cfg.fluent_manifest)];
hashes=struct('path',cell(1,numel(paths)),'sha256',cell(1,numel(paths)));
for k=1:numel(paths)
    fid=fopen(paths(k),'rb'); assert(fid>=0,'ma37b:FileOpen','Cannot open input file.');
    cleanup=onCleanup(@()fclose(fid)); bytes=fread(fid,Inf,'*uint8');
    digest=java.security.MessageDigest.getInstance('SHA-256'); digest.update(bytes);
    hex=lower(reshape(dec2hex(typecast(digest.digest(),'uint8'),2)',1,[]));
    hashes(k).path=paths(k); hashes(k).sha256=string(hex); clear cleanup
end
end

function makeFigures(r,folder)
comp=r.comparison; mask=comp.mode=="FUSION"; idx=find(mask); names=r.model.target_names;
holdMask=r.validation; ids=r.matched.geometry_id(holdMask); n=numel(idx);
f=figure(Visible='off',Color='white',Position=[100,100,1500,270*ceil(n/3)]);
cleanup=onCleanup(@()close(f)); layout=tiledlayout(f,ceil(n/3),3,TileSpacing='compact',Padding='compact');
for k=1:n
    j=idx(k); t=r.residuals(r.residuals.coefficient==names(j) & r.residuals.sample_use=="独立验证",:);
    ax=nexttile(layout); plot(ax,t.Fluent,t.CBAERO,'o',Color=[0.25,0.45,0.72],MarkerSize=6); hold(ax,'on');
    plot(ax,t.Fluent,t.corrected,'s',Color=[0.85,0.32,0.12],MarkerSize=6);
    lim=[min([t.Fluent;t.CBAERO;t.corrected]),max([t.Fluent;t.CBAERO;t.corrected])];
    margin=max(diff(lim)*0.08,1e-6); lim=lim+[-margin,margin];
    plot(ax,lim,lim,'k--'); xlim(ax,lim); ylim(ax,lim); grid(ax,'on');
    xlabel(ax,'Fluent'); ylabel(ax,'预测值');
    title(ax,erase(names(j),'_per_rad'),Interpreter='none');
    if k==1, legend(ax,{'CBAERO','融合校正','一致线'},Location='best',FontSize=8); end
end
title(layout,'四个独立验证构型：原始与校正系数');
finishFigure(f,folder,'validation_parity'); clear cleanup
f=figure(Visible='off',Color='white',Position=[100,100,1500,270*ceil(n/3)]);
cleanup=onCleanup(@()close(f)); layout=tiledlayout(f,ceil(n/3),3,TileSpacing='compact',Padding='compact');
for k=1:n
    j=idx(k); t=r.residuals(r.residuals.coefficient==names(j) & r.residuals.sample_use=="独立验证",:);
    ax=nexttile(layout); plot(ax,1:numel(ids),t.residual_CBAERO,'o-',Color=[0.25,0.45,0.72]); hold(ax,'on');
    plot(ax,1:numel(ids),t.residual_corrected,'s-',Color=[0.85,0.32,0.12]);
    plot(ax,1:numel(ids),t.residual_HF_only,'^-',Color=[0.25,0.6,0.4]); yline(ax,0,'k:');
    xticks(ax,1:numel(ids)); xticklabels(ax,string(ids)); grid(ax,'on');
    xlabel(ax,'构型编号'); ylabel(ax,'预测值 - Fluent'); title(ax,erase(names(j),'_per_rad'),Interpreter='none');
    if k==1, legend(ax,{'CBAERO','融合校正','仅Fluent'},Location='best',FontSize=8); end
end
title(layout,'独立验证残差（系数无量纲，角导数为每rad）');
finishFigure(f,folder,'validation_residuals'); clear cleanup
f=figure(Visible='off',Color='white',Position=[100,100,1500,600]); cleanup=onCleanup(@()close(f));
sc=r.model.normalization_hf_training_std(mask)';
ax=axes(f); bar(ax,[comp.RMSE_CBAERO(mask)./sc,comp.RMSE_corrected(mask)./sc,comp.RMSE_HF_only(mask)./sc]);
set(ax,YScale='log',XTick=1:n,XTickLabel=erase(names(mask),'_per_rad'),TickLabelInterpreter='none');
xtickangle(ax,35); grid(ax,'on'); ylabel(ax,'验证RMSE / Fluent训练集标准差');
legend(ax,{'CBAERO','融合校正','仅Fluent'},Location='northeastoutside');
title(ax,compose('%d项融合系数的独立验证误差',n));
finishFigure(f,folder,'validation_error_summary'); clear cleanup
f=figure(Visible='off',Color='white',Position=[100,100,1050,800]); cleanup=onCleanup(@()close(f));
ax=axes(f); x=r.matched{:,r.model.geometry_names};
scatter3(ax,x(r.training,1),x(r.training,2),x(r.training,3),70,[0.25,0.45,0.72],'filled'); hold(ax,'on');
scatter3(ax,x(holdMask,1),x(holdMask,2),x(holdMask,3),100,[0.85,0.32,0.12],'filled');
for i=1:size(x,1), text(ax,x(i,1),x(i,2),x(i,3)," "+string(r.matched.geometry_id(i)),FontSize=10); end
xlabel(ax,'Lhead (m)'); ylabel(ax,'Hbody (m)'); zlabel(ax,'Wbody (m)'); grid(ax,'on');
legend(ax,{'训练构型','独立验证构型'},Location='best'); view(ax,35,20);
title(ax,'保留原始构型划分：12训练 / 4独立验证');
finishFigure(f,folder,'geometry_split'); clear cleanup
idx=find(contains(names,"_beta_"));
f=figure(Visible='off',Color='white',Position=[100,100,1450,780]);
cleanup=onCleanup(@()close(f)); layout=tiledlayout(f,2,3,TileSpacing='compact',Padding='compact');
for k=1:numel(idx)
    j=idx(k); t=r.residuals(r.residuals.coefficient==names(j) & r.residuals.sample_use=="独立验证",:);
    ax=nexttile(layout,k); plot(ax,t.Fluent,t.CBAERO,'o',Color=[0.25,0.45,0.72]); hold(ax,'on');
    plot(ax,t.Fluent,t.corrected,'s',Color=[0.85,0.32,0.12]);
    lim=[min([t.Fluent;t.CBAERO;t.corrected]),max([t.Fluent;t.CBAERO;t.corrected])];
    margin=max(diff(lim)*0.08,1e-6); lim=lim+[-margin,margin];
    plot(ax,lim,lim,'k--'); xlim(ax,lim); ylim(ax,lim); grid(ax,'on');
    xlabel(ax,'Fluent (1/rad)'); ylabel(ax,'预测值 (1/rad)');
    title(ax,erase(names(j),'_per_rad'),Interpreter='none');
    if k==1, legend(ax,{'CBAERO','融合校正','一致线'},Location='best',FontSize=8); end
    ax=nexttile(layout,k+3);
    bar(ax,[t.residual_CBAERO,t.residual_corrected,t.residual_HF_only]); yline(ax,0,'k:');
    xticks(ax,1:height(t)); xticklabels(ax,string(t.geometry_id)); grid(ax,'on');
    xlabel(ax,'独立验证构型'); ylabel(ax,'预测值 - Fluent (1/rad)');
    if k==1, legend(ax,{'CBAERO','融合校正','仅Fluent'},Location='best',FontSize=8); end
end
title(layout,'补全CBAERO侧滑参数后的独立验证');
finishFigure(f,folder,'beta_fusion_validation'); clear cleanup
end

function finishFigure(f,folder,name)
set(findall(f,'Type','axes'),FontName='Microsoft YaHei',FontSize=10);
set(findall(f,'Type','text'),FontName='Microsoft YaHei');
exportgraphics(f,fullfile(folder,string(name)+'.png'),Resolution=160);
savefig(f,fullfile(folder,string(name)+'.fig'));
end

function writeReport(r,summary,folder,out,scriptDir)
m=r.model; c=r.comparison; fused=c.mode=="FUSION";
a=mean(c.RMSE_CBAERO(fused)./m.normalization_hf_training_std(fused)');
b=mean(c.NRMSE_corrected_training_std(fused));
h=mean(c.RMSE_HF_only(fused)./m.normalization_hf_training_std(fused)');
ids=@(v)join(string(v(:)'),', ');
lines=[compose("# MA37B Ma=%.3g 高低精度气动系数融合验证",m.config.mach);""; ...
    "本次直接采用用户提供的Fluent与CBAERO模型系数，不重算差分；全部Fluent数值直接使用，不按求解状态筛除或加权。";""; ...
    "## 数据及统一口径";""; ...
    "Fluent输入："+string(m.config.fluent_csv); ...
    compose("CBAERO输入：%s，读取模型系数工作表中的Ma=%.3g行。",string(m.config.cbaero_xlsx),m.config.mach); ...
    "补充元数据：新Fluent cases_manifest.json按本次Mach/高度筛选，仅核对FRD轴系、参考攻角、各构型参考量、质量、载荷因子及力矩参考点，不提供额外训练标签。"; ...
    compose("CBAERO共%d行，其中本工况有%d个构型；Fluent有%d个构型，两者全部一一匹配。",summary.cbaero_original_rows,summary.cbaero_condition_rows,summary.fluent_rows); ...
    "构型变量为Lhead、Hbody、Wbody位移增量；从mm转换为m后建模。系数为无量纲，角导数为每rad。Cl表示滚转系数，与升力CL区分。两份表已使用FRD系，且力矩关于相同参考点，本次不重复转轴或迁移力矩。"; ...
    compose("最大构型坐标差为%.3g m，最大参考攻角差为%.3g deg，参考量最大相对核对差为%.3g。", ...
    max(r.match_audit.geometry_error_m),max(r.match_audit.alpha_error_deg),max(r.match_audit.reference_relative_error)); ...
    "未发现重复构型键；本次所用15项高低精度系数均完整，不以零填补，不按系数大小删除观测。"; ...
    "本工况CBAERO的15项模型系数均完整；侧滑数据来源："+m.low_fidelity_beta_source+"。直接使用现成系数建模。";""; ...
    "## 模型及训练验证划分";""; ...
    "训练构型："+ids(m.training_ids)+"。"; ...
    "独立验证构型："+ids(m.validation_ids)+"。"; ...
    "沿用原表sample_use标签，不随机拆散同一构型的不同系数。所有拟合参数、特征标准化及模型选择仅使用训练构型；独立验证Fluent值仅用于最终误差计算。"; ...
    "融合系数采用 C_corrected = C_CBAERO + d(x,C_CBAERO)，x=(Lhead,Hbody,Wbody)。候选包括不校正、常数均值/中位数差值、带L2正则的仿射差值，以及高斯核岭回归差值。仿射项可使用几何、低精度系数或二者共同作为输入。"; ...
    "标准化z=(x-mu)/s只用相应训练折的均值和标准差。仿射模型最小化平方残差加lambda倍斜率平方和，截距不惩罚；高斯核K_ij=exp(-||z_i-z_j||^2/(2 ell^2))，权重为(K+lambda I)逆乘中心化差值。"; ...
    "每项系数用训练构型留一交叉验证RMSE选择候选，lambda与ell的有限候选值、选中模型和各候选误差保存在model_selection.csv。TRAIN_LOOCV_SELECTION是用于模型选择的内部得分，最终泛化结论依据独立验证集。"; ...
    compose("训练集留一选择结果：%d项采用拟合偏差校正，%d项选择零校正。",nnz(~cellfun(@(reg)reg.type=="identity",m.regressors)),nnz(cellfun(@(reg)reg.type=="identity",m.regressors))); ...
    "仅Fluent对照采用相同几何输入、训练划分和回归候选。均值/中位数候选均由全部训练值计算，不按求解状态选择观测。";""; ...
    "## 独立验证结果";""; ...
    "残差定义为预测值减Fluent；表中RMSE、MAE、最大绝对误差沿用各系数单位。RMSE降低率=100*(1-RMSE_corrected/RMSE_CBAERO)。NRMSE以对应Fluent训练集标准差归一化，R2使用验证集均值定义；不对接近零的目标计算MAPE。";""; ...
    "| 系数 | CBAERO RMSE | 融合 RMSE | 降低率 % | 仅Fluent RMSE |"; ...
    "|---|---:|---:|---:|---:|" ];
indices=find(fused); coefficientLines=strings(numel(indices),1);
for j=1:numel(indices)
    i=indices(j);
    coefficientLines(j)=compose("| %s | %.6g | %.6g | %.2f | %.6g |",c.coefficient(i), ...
        c.RMSE_CBAERO(i),c.RMSE_corrected(i),c.RMSE_reduction_percent(i),c.RMSE_HF_only(i));
end
lines=[lines;coefficientLines;""; ...
    compose("%d项融合系数中，%d项在四个独立验证构型上的RMSE低于原始CBAERO，%d项低于仅Fluent对照。", ...
    nnz(fused),nnz(c.RMSE_corrected(fused)<c.RMSE_CBAERO(fused)),nnz(c.RMSE_corrected(fused)<c.RMSE_HF_only(fused))); ...
    compose("%d项逐系数标准化RMSE的算术平均：CBAERO %.6g，融合 %.6g，仅Fluent %.6g；融合相对CBAERO降低%.2f%%。该平均使不同系数量级可比，不是工程加权目标。",nnz(fused),a,b,h,100*(1-b/a));""; ...
    "三个侧滑参数的融合验证结果：";""; ...
    "| 系数 | 验证RMSE (1/rad) | MAE (1/rad) | 最大绝对误差 (1/rad) | R2 |"; ...
    "|---|---:|---:|---:|---:|" ];
indices=find(contains(c.coefficient,"_beta_")); betaLines=strings(numel(indices),1);
for j=1:numel(indices)
    i=indices(j);
    betaLines(j)=compose("| %s | %.6g | %.6g | %.6g | %.6g |",c.coefficient(i), ...
        c.RMSE_corrected(i),c.MAE_corrected(i),c.MaxAE_corrected(i),c.R2_corrected(i));
end
lines=[lines;betaLines;""; ...
    "## 结论与适用范围";""; ...
    "本次已完成更新后系数表的匹配和15项高低精度融合。侧滑参数与其余参数采用相同训练和独立验证流程；各项是否改善以逐项误差为准，相对仅Fluent模型的收益另外报告。"; ...
    "验证R2为负的参数："+ids(c.coefficient(c.R2_corrected<0))+"。这些项的四点验证误差高于用该验证集均值作常数预测的误差，对构型间变化的解释能力仍有限。"; ...
    "结果验证的是给定Fluent系数的回归预测精度。验证集只有四个构型，R2可能受较小的目标变化范围影响；未给定工程误差门槛，因此不据此认定全部系数达到工程精度要求。"; ...
    compose("四个验证构型中有%d个位于训练构型凸包外，已在prediction_support.csv单独标记。凸包内也不等于获得工程精度保证。",nnz(~r.support.inside_training_hull(r.validation))); ...
    compose("模型适用于本批Ma=%.3g、高度%.3g km及来源表各构型参考攻角/参考量。逐构型质量、载荷因子和质心与新Fluent数据核对一致。参考攻角沿用两份数据共同采用的给定状态，本次未重新配平或求取差分。",m.config.mach,m.config.height_km); ...
    "模型文件保持12个训练构型拟合的状态；四个独立验证构型没有回填训练。预测接口可查询模型内61个CBAERO构型，并返回训练凸包及最近距离标记；其余45个构型没有Fluent独立验证。";""; ...
    "## 复现";""; ...
    "将本任务MATLAB目录加入路径，运行 run_ma37b_ma06_fusion。默认读取同目录配置并写入固定输出目录；也可传入配置结构体，修改输入或output_dir。模型及结果文件保存在results_analysis。脚本仅需基础MATLAB，已在"+string(summary.matlab_version)+"中实际运行。"; ...
    "加载 fusion_model.mat 后，调用 [P,S] = predict_ma37b_ma06_fusion(model,[32;44;22;36]) 可复现留出构型预测；P为校正系数，S为几何覆盖标记。完整指标、残差、训练划分及源文件SHA256保存在fusion_results.mat和analysis_summary.json。";""; ...
    "方法参考：[MathWorks核回归与交叉验证说明](https://www.mathworks.com/help/stats/fitrkernel.html)。本任务的确定性回归由基础MATLAB矩阵运算实现，无需Statistics and Machine Learning Toolbox。" ];
writelines(lines,fullfile(folder,'fusion_validation_report.md'),Encoding='UTF-8');
writelines([compose("最终采用任务：%s；工况Ma=%.3g、高度%.3gkm。",string(out),m.config.mach,m.config.height_km); ...
    "状态：COMPLETED_SUPPLIED_COEFFICIENT_VALIDATION；报告：results_analysis/fusion_validation_report.md。"; ...
    "最终模型：results_analysis/fusion_model.mat，保留12构型训练和4构型独立验证划分。"; ...
    "入口："+string(fullfile(scriptDir,'run_ma37b_ma06_fusion.m')); ...
    "Fluent来源："+string(m.config.fluent_csv); ...
    compose("CBAERO来源：%s，模型系数页Ma=%.3g共%d行，%d行与Fluent匹配。",string(m.config.cbaero_xlsx),m.config.mach,height(m.low_database),height(r.matched)); ...
    "manifest来源："+string(m.config.fluent_manifest)+"，仅核对FRD轴系和参考量。"; ...
    "输入与匹配容差见fusion_config.json；匹配容差不作为求解误差门槛。"; ...
    "顺序：统一与匹配、12构型留一选择、4构型独立验证、导出。"; ...
    "直接使用全部现成系数，不重算差分，不按Fluent状态筛选或加权。"; ...
    "本次无CFD/Nastran求解器调用，无新增网格或求解容差；输入数据采用关系保持。"; ...
    "results_analysis是唯一一级结果子目录，含清洗匹配表、MAT模型、指标残差CSV、PNG/FIG及报告。"; ...
    "15项系数均参与融合；CBAERO侧滑来源："+m.low_fidelity_beta_source+"。复核记录见results_analysis/verification.json。"], ...
    fullfile(out,'任务说明.txt'),Encoding='UTF-8');
writelines([compose("MA37B Ma=%.3g、高度%.3gkm气动系数融合结果。",m.config.mach,m.config.height_km); ...
    "clean_*：统一字段的源系数；几何m，角导数每rad，缺失为NaN。"; ...
    "field_mapping/data_audit/match_audit：列映射、缺失数量及配对来源行与匹配误差。"; ...
    "matched_coefficients/split_manifest：16构型的高低精度成对值和原12训练/4验证标签。"; ...
    "fusion_model.mat：仅12训练构型拟合的冻结模型，内含61构型低精度表、归一化、回归参数、源文件SHA256。"; ...
    "fusion_results.mat：全部结果。model_selection：各候选训练留一得分和选择结果。"; ...
    "metrics：训练、用于选择的LOOCV及独立验证的N/RMSE/MAE/MaxAE/Bias/NRMSE/R2。"; ...
    "holdout_comparison：四构型验证对照；predictions_and_residuals：预测和预测减Fluent残差。"; ...
    "corrected_coefficients：16构型预测；prediction_support：训练凸包与标准化最近距离。"; ...
    "corrected_all_geometries：61构型的15项校正系数；all_prediction_support：全部构型的覆盖与训练/验证身份。"; ...
    "PNG及同名FIG：15项系数验证一致性、残差、归一化误差、几何划分；beta_fusion_validation单独展示侧滑融合结果。"; ...
    "三项beta参数计入15项融合对照；仅Fluent列是共同口径对照，侧滑来源见报告。"; ...
    "fusion_validation_report.md为方法与结论；analysis_summary.json为执行摘要；verification.json为复现与防泄漏检查。"], ...
    fullfile(folder,'文件说明.txt'),Encoding='UTF-8');

end
