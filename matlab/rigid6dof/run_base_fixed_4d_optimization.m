function summary = run_base_fixed_4d_optimization(configFile)
%RUN_BASE_FIXED_4D_OPTIMIZATION Pure-MATLAB physical UK and paired searches.
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin<1, configFile=fullfile(project,'project_config_base_fixed_4d_kriging_optimization.json'); end
cfg=jsondecode(fileread(configFile));
for field=["workbook","structure_root"]
    value=char(cfg.(field));
    if isempty(regexp(value,'^([A-Za-z]:[\\/]|[\\/])','once')), cfg.(field)=fullfile(project,value); end
end
cfg.lower_bounds=cfg.lower_bounds(:)'; cfg.upper_bounds=cfg.upper_bounds(:)';
out=fullfile(project,cfg.output_dir,'results_analysis');
assert(strcmp(strrep(cfg.output_dir,'\','/'),'output/MA37B_Base_fixed_4d_kriging_optimization'), ...
    'UK:OutputScope','Only the authorized fixed output directory is permitted.');
assert(cfg.population_size==80 && cfg.generations==49 && isequal(cfg.seeds(:)',[11 23 37 53 71]));
assert(cfg.nonstructural_mass_kg==4000 && cfg.control_limit_deg==20);
assert(isequal(cfg.lower_bounds,[-1000 0 -500 6.839]) && isequal(cfg.upper_bounds,[1000 500 500 13.339]));
assert(isequal(cfg.weights(:)',[.2 .2 .2 .2 .2]) && cfg.ld_ratio_min==.95);
assert(isequal(cfg.static_margin_min(:)',[-.15 .02 .02 .02 0]));
if ~isfolder(out), mkdir(out); end
data=base_fixed_4d_data(cfg); fprintf('61 structure JSON files aligned; training 87 UK models.\n');
models=cell(87,1); loo=zeros(61,87);
for j=1:87
    models{j}=universal_kriging_fit(data.X,data.Y(:,j)); loo(:,j)=models{j}.loo_pred;
    fprintf('UK %02d/87 %s: LOO R2 %.6g\n',j,data.names(j),models{j}.loo_r2);
end
save(fullfile(out,'kriging_4d_opt_results.mat'),'cfg','data','models','loo','-v7');
raw=base_fixed_4d_evaluate(data.Y(1,:),data.Y(1,2),data,cfg,ones(1,5),4000);
reference=raw.LD;
zero=base_fixed_4d_evaluate(data.Y(1,:),data.Y(1,2),data,cfg,ones(1,5),0);
baseline=base_fixed_4d_evaluate(data.Y(1,:),cfg.lower_bounds(4),data,cfg,reference,4000);
fprintf('Reference zero-shift V %.6g; Shape0@BH1 V %.6g.\n',raw.V,baseline.V);
truth=base_fixed_4d_evaluate(data.Y,repmat(cfg.lower_bounds(4),61,1),data,cfg,reference,4000);
prediction=base_fixed_4d_evaluate(loo,repmat(cfg.lower_bounds(4),61,1),data,cfg,reference,4000);
metrics=looMetrics(models,data,truth,prediction);
writetable(metrics,fullfile(out,'surrogate_loo_metrics.csv'),'Encoding','UTF-8');
% Compare every endpoint LOO prediction to the protected load-trim solver.
looCoreError=0;
for i=1:61
    for kind=1:2
        if kind==1, y=data.Y(i,:); expected=truth; else, y=loo(i,:); expected=prediction; end
        rec=base_fixed_4d_replay(y,cfg.lower_bounds(4),data,cfg);
        for k=1:5
            looCoreError=max(looCoreError,max(abs([rec{k}.load.CL/rec{k}.load.CD-expected.LD(i,k), ...
                rec{k}.load.elevator_deg-expected.elevator(i,k),rec{k}.metrics.staticMargin-expected.SM(i,k), ...
                rec{k}.metrics.lcdp-expected.LCDP(i,k),rec{k}.metrics.CnBetaDynamic-expected.dynamic(i,k)])));
        end
    end
end
assert(looCoreError<1e-10,'UK:LOOReplay','Batch LOO and original solvers disagree.');
fprintf('Endpoint LOO protected-core replay max error %.3g.\n',looCoreError);
runs=base_fixed_4d_search(models,data,cfg,reference);
[representatives,pareto,doeSweep]=selectRepresentatives(runs,models,data,cfg,reference,truth);
bestRows=cell(numel(representatives),1); trimRows=cell(5*numel(representatives),1); maxReplay=0;
for i=1:numel(representatives)
    rep=representatives{i}; y=rep.Y; x=rep.x;
    result=base_fixed_4d_evaluate(y,x(4),data,cfg,reference,4000);
    rec=base_fixed_4d_replay(y,x(4),data,cfg); rep.result=result; rep.records=rec;
    [rep.kriging_mean,uncertainty,rep.kriging_std]=base_fixed_4d_predict(models,x(1:3));
    distance=min(vecnorm((data.X-x(1:3))./(cfg.upper_bounds(1:3)-cfg.lower_bounds(1:3)),2,2));
    inside=~isnan(pointLocation(delaunayTriangulation(data.X),x(1:3)));
    boundsOK=all(x>=cfg.lower_bounds & x<=cfg.upper_bounds);
    feasible=result.V==0 && inside && boundsOK;
    if rep.is_optimized, assert(feasible,'UK:Feasibility','Selected optimized design violates constraints.'); end
    bestRows{i}=struct('case_id',rep.name,'source',rep.source,'Lhead_mm',x(1),'Hbody_mm',x(2), ...
        'Wbody_mm',x(3),'x_ns_m',x(4),'KA',result.KA,'KA_0t',mean(result.LD./zero.LD), ...
        'max_abs_elevator_deg',result.peak,'constraint_violation',result.V, ...
        'within_design_bounds',boundsOK,'feasible',feasible,'mass_kg',result.mass, ...
        'cg_x_basic_m',result.cg_x,'max_relative_kriging_std',uncertainty,'nearest_DOE_distance',distance);
    for k=1:5
        r=rec{k}; err=max(abs([result.LD(k)-r.load.CL/r.load.CD,result.elevator(k)-r.load.elevator_deg, ...
            result.SM(k)-r.metrics.staticMargin,result.LCDP(k)-r.metrics.lcdp,result.dynamic(k)-r.metrics.CnBetaDynamic]));
        maxReplay=max(maxReplay,err);
        % A new geometry has no measured alpha coverage; use nearest DOE bounds for monitoring only.
        [~,near]=min(vecnorm((data.X-x(1:3))./std(data.X),2,2));
        ab=squeeze(data.alpha_bounds(near,k,:));
        covered=r.load.alpha_deg>=ab(1) && r.load.alpha_deg<=ab(2) && abs(r.load.elevator_deg)<=15;
        trimRows{(i-1)*5+k}=struct('case_id',rep.name,'Mach',data.env(k,2),'H_km',data.env(k,1), ...
            'n_z',data.env(k,3),'alpha_deg',r.load.alpha_deg,'elevator_deg',r.load.elevator_deg, ...
            'CL',r.load.CL,'CD',r.load.CD,'LD',result.LD(k),'LD_ratio',result.LD(k)/reference(k), ...
            'SM',r.metrics.staticMargin,'LCDP',r.metrics.lcdp,'Cn_beta_dynamic',r.metrics.CnBetaDynamic, ...
            'Cn_beta_dynamic_tensor',r.metrics.CnBetaDynamicTensor,'T_ref_N',r.load.thrust, ...
            'within_sample_domain',covered,'coverage_nearest_shape',near-1,'alpha_low_deg',ab(1),'alpha_high_deg',ab(2), ...
            'load_sigma_max_per_s',r.metrics.bodySigmaMax,'strict_1g_alpha_deg',rad2deg(r.level.alpha), ...
            'strict_1g_elevator_deg',rad2deg(r.level.elevator),'strict_1g_thrust_N',r.level.thrust, ...
            'strict_1g_sigma_max_per_s',r.level_metrics.bodySigmaMax, ...
            'jacobian_step_error',max(r.metrics.jacobianRelativeDifference,r.level_metrics.jacobianRelativeDifference), ...
            'load_residual',r.load.scaled_lift_residual,'strict_1g_residual',r.level.scaledResidual);
    end
    representatives{i}=rep;
end
assert(maxReplay<1e-10,'UK:Replay','Search and protected 6DOF replay disagree.');
best=struct2table(vertcat(bestRows{:})); trims=struct2table(vertcat(trimRows{:}));
runRows=cell(numel(runs),1);
for i=1:numel(runs)
    r=runs{i}; score=r.score(r.best_index,:);
    runRows{i}=struct('algorithm',r.method,'seed',r.seed,'evaluations',r.evaluations, ...
        'best_KA',score(1),'best_peak_deg',score(2),'best_V',score(3), ...
        'feasible_evaluations',nnz(r.score(:,3)==0),'pareto_count',numel(r.front_indices),'elapsed_seconds',r.elapsed_seconds);
end
algorithm=struct2table(vertcat(runRows{:}));
writetable(best,fullfile(out,'best_designs.csv'),'Encoding','UTF-8');
writetable(trims,fullfile(out,'trim_by_condition.csv'),'Encoding','UTF-8');
writetable(algorithm,fullfile(out,'algorithm_runs.csv'),'Encoding','UTF-8');
writetable(pareto,fullfile(out,'nsga2_pareto.csv'),'Encoding','UTF-8');
writetable(doeSweep,fullfile(out,'design_sensitivity.csv'),'Encoding','UTF-8');
summary=struct('status','MATLAB_COMPLETE_PENDING_INDEPENDENT_VALIDATION','matlab_version',version, ...
    'model_count',87,'alignment',data.alignment,'LD_ref',reference,'LD_ref_0t',zero.LD, ...
    'max_search_replay_error',maxReplay,'max_loo_core_error',looCoreError, ...
    'scalar_loo_min_r2',min(metrics.r2(metrics.level=="scalar")), ...
    'end_to_end_loo',table2struct(metrics(metrics.level=="end_to_end",:)), ...
    'evaluations_per_run',4000,'total_algorithm_evaluations',sum(algorithm.evaluations), ...
    'nastran_calls',0,'cbaero_calls',0,'fluent_calls',0, ...
    'independent_validation',struct('status','PENDING'),'report_status','PENDING', ...
    'high_fidelity_validation','PENDING_INDEPENDENT_AERODYNAMIC_AND_STRUCTURAL_REEVALUATION');
save(fullfile(out,'kriging_4d_opt_results.mat'),'cfg','data','models','loo','truth','prediction', ...
    'reference','runs','representatives','best','trims','algorithm','pareto','summary','-v7');
export=struct('cfg',cfg,'X',data.X,'Y',data.Y,'names',data.names,'alpha',data.alpha, ...
    'env',data.env,'q',data.q,'alpha_bounds',data.alpha_bounds,'models',{models}, ...
    'reference',reference,'reference_0t',zero.LD,'loo',loo,'truth',truth,'prediction',prediction, ...
    'representatives',{representatives},'runs',{runs});
writeText(fullfile(out,'validation_data.json'),jsonencode(export));
writeText(fullfile(out,'analysis_summary.json'),jsonencode(summary,'PrettyPrint',true));
fprintf('BASE_FIXED_4D_DONE: %d representatives, %d condition rows.\n',height(best),height(trims));
end

function metrics = looMetrics(models,data,truth,prediction)
rows=cell(112,1);
for j=1:87
    rows{j}=metricRow("scalar",data.names(j),NaN,data.Y(:,j),models{j}.loo_pred);
end
fields=["LD","elevator","SM","LCDP","dynamic"]; idx=87;
for k=1:5
    for f=fields
        idx=idx+1; rows{idx}=metricRow("end_to_end",f,data.env(k,2),truth.(f)(:,k),prediction.(f)(:,k));
    end
end
metrics=struct2table(vertcat(rows{:}));
end

function row = metricRow(level,name,mach,y,p)
ok=isfinite(y)&isfinite(p); delta=p(ok)-y(ok); denominator=sum((y(ok)-mean(y(ok))).^2);
r2=NaN; if denominator>eps(max(1,max(abs(y))))^2, r2=1-sum(delta.^2)/denominator; end
row=struct('level',level,'model',name,'Mach',mach,'rmse',sqrt(mean(delta.^2)), ...
    'relative_rmse',sqrt(mean((delta./max(abs(y(ok)),1e-12)).^2)), ...
    'r2',r2,'n_valid',nnz(ok),'n_failed',nnz(~ok));
end

function [reps,pareto,sensitivity] = selectRepresentatives(runs,models,data,cfg,ref,truth)
lower=cfg.lower_bounds(4); upper=cfg.upper_bounds(4);
reps={makeRep("参考_0号_4t零前移",[data.X(1,:),data.Y(1,2)],data.Y(1,:),"actual_DOE",false); ...
    makeRep("参考_0号_4t@BH1",[data.X(1,:),lower],data.Y(1,:),"actual_DOE",false)};
ok=find(truth.V==0); assert(~isempty(ok),'UK:DOE','No feasible DOE at BH1.');
[~,j]=max(truth.KA(ok)); index=ok(j);
reps{end+1}=makeRep("最优DOE_4t@BH1",[data.X(index,:),lower],data.Y(index,:),"actual_DOE",true);
bestKA=-Inf; bestIndex=NaN; bestX=NaN; sens=cell(61,1);
for i=1:61
    grid=linspace(lower,upper,131)'; Y=repmat(data.Y(i,:),numel(grid),1);
    r=base_fixed_4d_evaluate(Y,grid,data,cfg,ref,4000);
    sens{i}=table(repmat(i-1,numel(grid),1),grid,r.KA,r.peak,r.V, ...
        'VariableNames',{'shape_id','x_ns_m','KA','peak_deg','V'});
    feasible=find(r.V==0); if isempty(feasible), continue; end
    [~,j]=max(r.KA(feasible)); j=feasible(j); x=grid(j); ka=r.KA(j);
    % Resolve each feasible grid interval; inspect boundary with feasible-side bisection.
    first=feasible(1); last=feasible(end); a=grid(first); b=grid(last);
    if first>1, a=boundary(grid(first-1),a,i); end
    if last<numel(grid), b=boundary(grid(last+1),b,i); end
    [candidate,~]=fminbnd(@(v) objective(v,i),a,b,optimset('TolX',1e-10,'Display','off'));
    points=[x;a;b;candidate]; rr=base_fixed_4d_evaluate(repmat(data.Y(i,:),4,1),points,data,cfg,ref,4000);
    valid=find(rr.V==0); [value,jj]=max(rr.KA(valid));
    if value>ka, ka=value; x=points(valid(jj)); end
    if ka>bestKA, bestKA=ka; bestIndex=i; bestX=x; end
end
sensitivity=vertcat(sens{:});
reps{end+1}=makeRep("最优DOE_4t最优xns",[data.X(bestIndex,:),bestX],data.Y(bestIndex,:),"actual_DOE",true);
px=[]; ps=[]; bestPSO=-Inf; psoX=[];
for j=1:numel(runs)
    r=runs{j}; idx=r.best_index;
    if r.method=="PSO" && r.score(idx,3)==0 && r.score(idx,1)>bestPSO
        bestPSO=r.score(idx,1); psoX=r.X(idx,:);
    elseif r.method=="NSGA2"
        px=[px;r.X(r.front_indices,:)]; ps=[ps;r.score(r.front_indices,:)]; %#ok<AGROW>
    end
end
assert(~isempty(psoX) && ~isempty(px),'UK:Search','No feasible algorithm results.');
keep=true(size(px,1),1);
for j=1:size(px,1)
    keep(j)=~any(ps(:,1)>=ps(j,1)&ps(:,2)<=ps(j,2)&(ps(:,1)>ps(j,1)|ps(:,2)<ps(j,2)));
end
points=unique([px(keep,:),ps(keep,:)],'rows'); [~,order]=sort(points(:,5)); points=points(order,:);
pareto=array2table(points,'VariableNames',{'Lhead_mm','Hbody_mm','Wbody_mm','x_ns_m','KA','peak_deg','V'});
[~,iKA]=max(points(:,5)); [~,iPeak]=min(points(:,6));
benefit=(points(:,5)-min(points(:,5)))/max(eps,max(points(:,5))-min(points(:,5)));
cost=(points(:,6)-min(points(:,6)))/max(eps,max(points(:,6))-min(points(:,6)));
% Knee: maximum perpendicular benefit from the normalized endpoint chord.
[~,iKnee]=max(benefit-cost);
names=["PSO_最大KA","NSGA2_最大KA","NSGA2_最小峰值舵偏","NSGA2_折中拐点(Knee)"];
designs=[psoX;points([iKA iPeak iKnee],1:4)];
for j=1:4
    reps{end+1}=makeRep(names(j),designs(j,:),base_fixed_4d_predict(models,designs(j,1:3)),"surrogate",true); %#ok<AGROW>
end
    function value = objective(x,i)
        r=base_fixed_4d_evaluate(data.Y(i,:),x,data,cfg,ref,4000); value=-r.KA+1e4*r.V;
    end
    function x = boundary(outside,inside,i)
        for iteration=1:42
            middle=(outside+inside)/2; r=base_fixed_4d_evaluate(data.Y(i,:),middle,data,cfg,ref,4000);
            if r.V==0, inside=middle; else, outside=middle; end
        end
        x=inside;
    end
end

function r = makeRep(name,x,Y,source,optimized)
r=struct('name',name,'x',x,'Y',Y,'source',source,'is_optimized',optimized);
end

function writeText(path,value)
fid=fopen(path,'w','n','UTF-8'); assert(fid>=0); cleanup=onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',value);
end
