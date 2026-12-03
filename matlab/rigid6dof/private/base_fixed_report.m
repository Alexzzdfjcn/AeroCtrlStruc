function base_fixed_report(folder,s,designs,conditions,runs)
%BASE_FIXED_REPORT Record the assumptions and the limits of the comparison.
fid = fopen(fullfile(folder,'optimization_report.md'),'w','n','UTF-8');
assert(fid >= 0,'BaseFixed:Report','Cannot open optimization report.');
cleanup = onCleanup(@()fclose(fid));
fprintf(fid,'# 基准固定构型配平升阻比优化\n\n');
fprintf(fid,'采用同一组 Lhead、Hbody、Wbody 跨五个代表工况评价。Lhead 范围为 [%g, %g] mm，Hbody 为 [%g, %g] mm，Wbody 为 [%g, %g] mm。实际搜索域为变量边界与 %d 个 DOE 几何的凸包交集。\n\n',s.lower_bounds_mm(1),s.upper_bounds_mm(1),s.lower_bounds_mm(2),s.upper_bounds_mm(2), ...
    s.lower_bounds_mm(3),s.upper_bounds_mm(3),s.DOEs);
fprintf(fid,'共同质量为 %.3f kg。Ma 0.6 采用 Fluent–CBAERO 融合数据，其他四个工况沿用定常 CBAERO 数据。机体轴 Fx、Fz 和质心俯仰力矩 My 的常数项及攻角、舵偏增益在四面体内线性插值。沿用直线定高匀速配平，求解攻角、等效升降舵和理想质心推力。升阻比由风轴气动升力及阻力计算。\n\n',s.common_mass_kg);
fprintf(fid,'工况依次为 %s。以 %d 号构型的各工况配平升阻比为分母，得到比值 r_k。目标 K_A 为比值的加权和，权重为 [%s]，逐工况比值下限为 [%s]。候选须在 DOE 凸包内、五工况均有数学配平、推力非负且升力和阻力为正。\n\n', ...
    join(compose("Ma %g / %g km",s.conditions_H_km_Mach(:,2),s.conditions_H_km_Mach(:,1)),'、'), ...
    s.reference_shape_id,join(compose("%.4g",s.weights),', '),join(compose("%.4g",s.minimum_ld_ratios),', '));
if s.require_covered_trim
    fprintf(fid,'覆盖内配平模式逐工况加入舵限和数据覆盖约束。攻角覆盖取插值贡献结点所用攻角区间的交集，升降舵采样范围为 ±%g°，实际舵限为 ±%g°。\n\n', ...
        s.trim_sample_limit_deg,s.trim_actuator_limit_deg);
else
    fprintf(fid,'本轮为数学配平气动筛查。升降舵采样范围为 ±%g°，实际舵限为 ±%g°。两项检查和攻角区间检查随结果输出。攻角区间取各插值贡献结点的区间交集。\n\n', ...
        s.trim_sample_limit_deg,s.trim_actuator_limit_deg);
end
fprintf(fid,'PSO 直接最大化 K_A。NSGA-II 最大化五个 r_k，采用约束支配、非支配排序、拥挤距离和父代子代精英选择，按同一 K_A 选取对比点。每个种子下，两种算法从相同的初始种群出发，由参考构型和按体积均匀抽取的凸包内随机点组成。DOE 最优样本单独用于对照。每次搜索的种群大小为 %d，更新 %d 代，候选评价预算为 %d 次，包含凸包外提案。随机种子为 [%s]。算法运行至预算上限。 [NSGA-II 原始论文](https://doi.org/10.1109/4235.996017)\n\n', ...
    s.population_size,s.generation_budget,s.candidate_budget_per_seed,join(string(s.seeds),', '));
fprintf(fid,'## 构型与算法比较\n\n');
fprintf(fid,'| 构型 | Lhead / mm | Hbody / mm | Wbody / mm | K_A | 相对参考增益 | 最低 r_k | 五工况覆盖内配平 |\n');
fprintf(fid,'|---|---:|---:|---:|---:|---:|---:|---|\n');
for i = 1:height(designs)
    covered = "通过";
    if ~designs.all_covered_trim(i), covered = "未通过"; end
    fprintf(fid,'| %s | %.3f | %.3f | %.3f | %.7f | %+.3f%% | %.5f | %s |\n', ...
        designs.design(i),designs.Lhead_mm(i),designs.Hbody_mm(i),designs.Wbody_mm(i), ...
        designs.KA(i),designs.KA_gain_pct(i),designs.worst_ld_ratio(i),covered);
end
fprintf(fid,'\n');
for method = ["PSO","NSGA-II"]
    r = runs(runs.method == method,:);
    if height(r) > 0
        fprintf(fid,'%s 的种子末值中位数为 %.7f，范围为 [%.7f, %.7f]，单次运行耗时中位数为 %.2f s。%d/%d 次运行找到满足搜索约束的构型。\n\n', ...
            method,median(r.best_KA,'omitnan'),min(r.best_KA,[],'omitnan'),max(r.best_KA,[],'omitnan'), ...
            median(r.seconds),nnz(isfinite(r.best_KA)),height(r));
    end
end
fprintf(fid,'NSGA-II 搜索档案含 %d 个满足本轮约束的非支配响应。代表构型的各工况 L/D、攻角、所需舵偏和余量见 [逐工况结果](trim_by_condition.csv)。\n\n',s.pareto_count);
fprintf(fid,'## 配平及插值验证\n\n');
proof = s.trim_certificate([s.trim_certificate.infeasible_within_actuator_limit]);
for k = 1:numel(proof)
    p = proof(k);
    if isfinite(p.vertical_residual_lower_N)
        fprintf(fid,'Ma %g（%g km）在 ±%g° 舵限下，俯仰力矩平衡要求攻角至多为 %.3f°。在该攻角范围内，垂向力平衡式的残差下界为正，至少为 %.3f kN。整个 DOE 凸包内均无法同时满足两项平衡。\n\n', ...
            p.Mach,p.H_km,s.trim_actuator_limit_deg,p.pitch_alpha_upper_deg,p.vertical_residual_lower_N/1000);
    else
        fprintf(fid,'Ma %g（%g km）的可配平攻角上界低于模型规定的物理区间，凸包内无法在舵限下完成配平。\n\n',p.Mach,p.H_km);
    end
end
fprintf(fid,'最终代表点回代的最大归一化平衡残差为 %.3g。DOE 结点上，L/D 和升降舵偏与已有配平结果的最大差分别为 %.3g 和 %.3g°。留一检验中 %d/%d 个样本落在减少一个训练点后的凸包内。各工况 L/D 的留一 RMSE 相对参考 L/D 依次为 [%s]%%，反映凸包内插值误差的量级。\n\n', ...
    max(conditions.trim_residual,[],'omitnan'),s.model_validation.max_node_ld_error, ...
    s.model_validation.max_node_elevator_error_deg,s.model_validation.loo_inside_count, ...
    s.model_validation.loo_total_count,join(compose("%.3f",100*s.model_validation.loo_rmse_relative_to_reference_ld),', '));
fprintf(fid,'结论适用于上述共同质量、刚性定常气动和局部线性攻角与升降舵模型。候选点的独立气动回代与闭环稳定性验证状态为待验证。\n');
end
