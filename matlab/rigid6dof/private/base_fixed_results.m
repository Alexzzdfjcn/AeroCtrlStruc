function summary = base_fixed_results(project,cfg,configFile,model,result)
%BASE_FIXED_RESULTS Recheck the selected points and export the comparison.
reference = result.referenceIndex;
bestZ = model.z(reference,:);
labels = "参考构型";
shapeID = model.IDs(reference);
selectedSeed = NaN;
feasibleDOE = find(result.doeViolation == 0);
if ~isempty(feasibleDOE)
    [~,i] = max(result.doeRatio(feasibleDOE,:)*cfg.weights.');
    i = feasibleDOE(i);
    bestZ(end+1,:) = model.z(i,:);
    labels(end+1,1) = "最优 DOE 样本";
    shapeID(end+1,1) = model.IDs(i);
    selectedSeed(end+1,1) = NaN;
end

runs = table('Size',[0 8],'VariableTypes',{'string','double','double','double','double','double','double','double'}, ...
    'VariableNames',{'method','seed','evaluations','inside_hull_evaluations','feasible_evaluations',...
    'best_KA','first_best_evaluation','seconds'});
n = cfg.population_size;
blocks = (1:cfg.generations+1)'*n;
history = nan(numel(blocks),numel(cfg.seeds),numel(result.methods));
frontZ = zeros(0,3);
frontRatio = zeros(0,5);
for m = 1:numel(result.methods)
    winningKA = -inf;
    for s = 1:numel(cfg.seeds)
        a = result.archives{s,m};
        if isempty(a), continue; end
        feasible = a.violation == 0;
        ka = a.ratio*cfg.weights.';
        ka(~feasible) = -inf;
        [top,idx] = max(ka);
        series = cummax(ka);
        series(~isfinite(series)) = NaN;
        history(:,s,m) = series(blocks);
        runs(end+1,:) = {result.methods(m),cfg.seeds(s),numel(ka),nnz(a.inside), ...
            nnz(feasible),series(end),idx,result.seconds(s,m)}; %#ok<AGROW>
        if ~isfinite(top)
            runs.first_best_evaluation(end) = NaN;
        end
        if top > winningKA
            winningKA = top;
            winner = a.z(idx,:);
            winnerSeed = cfg.seeds(s);
        end
        if result.methods(m) == "NSGA-II"
            frontZ = [frontZ; a.z(feasible,:)]; %#ok<AGROW>
            frontRatio = [frontRatio; a.ratio(feasible,:)]; %#ok<AGROW>
        end
    end
    if isfinite(winningKA)
        labels(end+1,1) = result.methods(m); %#ok<AGROW>
        bestZ(end+1,:) = winner; %#ok<AGROW>
        shapeID(end+1,1) = NaN; %#ok<AGROW>
        selectedSeed(end+1,1) = winnerSeed; %#ok<AGROW>
    end
end

trim = base_fixed_trim(bestZ,model);
referenceLD = trim.LD(1,:);
ratio = trim.LD./referenceLD;
ka = ratio*cfg.weights.';
margin = ratio-cfg.minimum_ld_ratios;
floorPass = all(margin >= 0,2);
covered = all(trim.coveredTrim,2);
isSolver = ismember(labels,result.methods);
assert(all(floorPass(isSolver)) && all(trim.inside) && ...
    (~cfg.require_covered_trim || all(covered(isSolver))), ...
    'BaseFixed:FinalCheck','A reported optimum failed its configured constraints on re-evaluation.');
for m = result.methods
    k = find(labels == m,1);
    if ~isempty(k)
        assert(abs(ka(k)-max(runs.best_KA(runs.method == m),[],'omitnan')) < 1e-10, ...
            'BaseFixed:FinalCheck','The returned objective changed on re-evaluation.');
    end
end
assert(all(runs.evaluations == blocks(end)), ...
    'BaseFixed:Budget','The two algorithms must use the same candidate budget.');
toMM = @(z) cfg.lower_bounds_mm+z.*(cfg.upper_bounds_mm-cfg.lower_bounds_mm);
x = toMM(bestZ);
designs = table(labels,shapeID,selectedSeed,x(:,1),x(:,2),x(:,3),ka,100*(ka-1), ...
    min(ratio,[],2),floorPass,covered, ...
    'VariableNames',{'design','shape_id','seed','Lhead_mm','Hbody_mm','Wbody_mm','KA','KA_gain_pct',...
    'worst_ld_ratio','all_floors_pass','all_covered_trim'});
k = size(model.flight,1);
nDesigns = height(designs);
flat = @(a) reshape(a.',[],1);
condition = table(repelem(labels,k,1),repmat(model.flight(:,1),nDesigns,1), ...
    repmat(model.flight(:,2),nDesigns,1),repmat(cfg.weights.',nDesigns,1), ...
    repmat(cfg.minimum_ld_ratios.',nDesigns,1),flat(trim.CL),flat(trim.CD),flat(trim.LD), ...
    repmat(referenceLD.',nDesigns,1),flat(ratio),flat(margin),flat(trim.alpha),flat(trim.elevator), ...
    flat(trim.thrust),flat(trim.residual),flat(trim.alphaLower),flat(trim.alphaUpper), ...
    flat(trim.actuatorPass),flat(trim.alphaPass),flat(trim.elevatorSamplePass),flat(trim.coveredTrim),...
    'VariableNames',{'design','H_km','Mach','weight','ld_floor_ratio','CL_trim','CD_trim','LD_trim',...
    'LD_reference','LD_ratio','floor_margin','alpha_deg','elevator_deg','thrust_N','trim_residual',...
    'alpha_lower_deg','alpha_upper_deg','actuator_limit_pass','alpha_sample_pass',...
    'elevator_sample_pass','covered_trim'});
front = paretoTable(toMM(frontZ),frontRatio,cfg.weights);
certificate = model.certificate;
noTrim = certificate.infeasible_within_actuator_limit;
status = "AERODYNAMIC_SCREENING_COMPLETE";
if cfg.require_covered_trim
    if any(noTrim)
        status = "NO_TRIM_WITHIN_ACTUATOR_LIMIT_CERTIFIED";
    else
        status = "COVERED_TRIM_SEARCH_COMPLETE";
    end
elseif any(noTrim)
    status = "AERODYNAMIC_SCREENING_COMPLETE_NO_TRIM_WITHIN_ACTUATOR_LIMIT";
end
if ~any(isSolver) && ~isempty(runs)
    status = "NO_FEASIBLE_CANDIDATE_FOUND";
    if ~isempty(feasibleDOE), status = "DOE_CANDIDATE_ONLY"; end
end

summary = struct('status',status,'assessment_mat',model.file,'workbook',model.workbook, ...
    'matlab_version',string(version),'common_mass_kg',model.P(1).mass,'DOEs',numel(model.IDs), ...
    'reference_shape_id',cfg.reference_shape_id,'reference_ld',referenceLD, ...
    'lower_bounds_mm',cfg.lower_bounds_mm,'upper_bounds_mm',cfg.upper_bounds_mm, ...
    'conditions_H_km_Mach',model.flight,'weights',cfg.weights,'minimum_ld_ratios',cfg.minimum_ld_ratios, ...
    'trim_sample_limit_deg',model.trimOptions.elevator_sample_limit_deg, ...
    'trim_actuator_limit_deg',model.trimOptions.control_limit_deg, ...
    'require_covered_trim',cfg.require_covered_trim,'generation_budget',cfg.generations, ...
    'population_size',n,'candidate_budget_per_seed',blocks(end),'seeds',cfg.seeds, ...
    'covered_doe_count',result.coveredDoeCount, ...
    'search_feasible_doe_count',nnz(result.doeViolation == 0), ...
    'model_validation',result.validation,'trim_certificate',table2struct(certificate), ...
    'designs',table2struct(designs),'pareto_count',height(front), ...
    'native_solver_calls',0);

parent = fullfile(project,cfg.output_dir);
folder = fullfile(parent,'results_analysis');
if ~isfolder(folder), mkdir(folder); end
writetable(designs,fullfile(folder,'best_designs.csv'),'Encoding','UTF-8');
writetable(condition,fullfile(folder,'trim_by_condition.csv'),'Encoding','UTF-8');
writetable(runs,fullfile(folder,'algorithm_runs.csv'),'Encoding','UTF-8');
writetable(front,fullfile(folder,'nsga2_pareto.csv'),'Encoding','UTF-8');
base_fixed_report(folder,summary,designs,condition,runs);
makePlot(fullfile(folder,'comparison.png'),blocks,history,designs,ratio,cfg,model.flight);
writeText(fullfile(folder,'文件说明.txt'),join([
    "best_designs.csv 记录参考构型、合格 DOE 样本与两种算法代表点。三个构型变量为毫米位移增量。"
    "trim_by_condition.csv 记录每个代表点的风轴升力、阻力系数与升阻比、舵偏和配平状态。攻角与舵偏为 °，推力为 N。"
    "algorithm_runs.csv 记录每种算法各随机种子的候选数、凸包内候选数、满足搜索约束的候选数、最佳 K_A 和耗时。"
    "nsga2_pareto.csv 记录 NSGA-II 搜索中满足约束的五目标非支配点。r_1 至 r_5 按高度 10、15、30、40、50 km 排列。"
    "comparison.png 比较归一化配平升阻比及各随机种子最优 K_A 的中位数。"
    "analysis_summary.json 给出输入、假设、状态、插值检查与舵限不可行性判定。"
    "optimization_report.md 给出优化设置、实际对比与结论边界。"],newline));
writeText(fullfile(parent,'任务说明.txt'),join([
    "父级任务 MA37B_Base_fixed_aero_optimization。状态 "+status+"。采用算例与模型为共同质量下的五工况刚性配平筛查。"
    "报告位于 results_analysis/optimization_report.md。无新气动网格，沿用已有刚性模型的归一化配平容差 "+string(model.trimOptions.trim_residual_tolerance)+"。"
    "入口 matlab/rigid6dof/run_base_fixed_optimization.m。配置 "+string(configFile)+"。"
    "输入 "+model.file+" 提供五工况的 DOE 结点模型、配平口径和力矩参考。上游气动表 "+model.workbook+"。"
    "顺序为核对结点与参考构型、插值与留一评价、PSO 和 NSGA-II 搜索、代表点回代和报告。"
    "results_analysis 包含本次 MATLAB 优化结果。原生气动和结构求解器调用数为 0。"],newline));
writeText(fullfile(folder,'analysis_summary.json'),jsonencode(summary,'PrettyPrint',true));
end

function front = paretoTable(x,ratio,w)
% Lexicographic descending order ensures no later row dominates an earlier row.
[ratio,order] = sortrows(ratio,-(1:size(ratio,2)));
x = x(order,:);
selected = zeros(size(ratio,1),1);
nKeep = 0;
for i = 1:size(ratio,1)
    if ~any(all(ratio(selected(1:nKeep),:) >= ratio(i,:),2))
        nKeep = nKeep+1;
        selected(nKeep) = i;
    end
end
i = selected(1:nKeep);
front = array2table([x(i,:),ratio(i,:)*w.',ratio(i,:)],'VariableNames', ...
    {'Lhead_mm','Hbody_mm','Wbody_mm','KA','r_1','r_2','r_3','r_4','r_5'});
front = sortrows(front,'KA','descend');
end

function makePlot(file,budget,history,designs,ratio,cfg,flight)
labels = designs.design;
fig = figure('Visible','off','Color','w','Position',[50 50 1050 415]);
cleanup = onCleanup(@()close(fig));
tiledlayout(fig,1,2,'TileSpacing','compact','Padding','compact');
nexttile;
hold on;
color = [0.08 0.39 0.66;0.77 0.30 0.13];
if any(isfinite(history),'all')
    methods = ["PSO","NSGA-II"];
    for m = 1:2
        plot(budget,median(history(:,:,m),2,'omitnan'),'LineWidth',2, ...
            'Color',color(m,:),'DisplayName',methods(m));
    end
    doe = labels == "最优 DOE 样本";
    if any(doe)
        yline(designs.KA(doe),'-.','Color',[.40 .40 .40],'DisplayName','最优 DOE 样本');
    end
    legend('Location','southeast');
else
    text(0.5,0.5,'本轮无满足搜索约束的结果','Units','normalized','HorizontalAlignment','center');
end
grid on;
xlabel('累计候选评价数');
ylabel('最优 K_A 的种子中位数','Interpreter','none');
set(gca,'FontName','Microsoft YaHei');
nexttile;
hold on;
solvers = ["PSO","NSGA-II"];
styles = ["-o","--^"];
for m = 1:2
    i = labels == solvers(m);
    if any(i)
        plot(1:5,ratio(i,:),styles(m),'LineWidth',1.8,'Color',color(m,:),'DisplayName',solvers(m));
    end
end
plot(1:5,cfg.minimum_ld_ratios,'--','Color',[.3 .3 .3],'DisplayName','逐工况保底');
yline(1,':','HandleVisibility','off','Color',[.4 .4 .4]);
lo = min([ratio(:);cfg.minimum_ld_ratios(:);1]);
hi = max([ratio(:);cfg.minimum_ld_ratios(:);1]);
ylim([lo-0.008 hi+0.008]);
xticks(1:5);
xticklabels(compose('Ma %g',flight(:,2)));
grid on;
ylabel('配平升阻比相对参考值');
legend('Location','best');
set(gca,'FontName','Microsoft YaHei');
exportgraphics(fig,file,'Resolution',180);
end

function writeText(file,value)
fid = fopen(file,'w','n','UTF-8');
assert(fid >= 0,'BaseFixed:Output','Cannot open %s.',file);
cleanup = onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',value);
end
