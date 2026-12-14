function summary = morph_ch3_export(model,optimization,holdout,elapsed)
%MORPH_CH3_EXPORT All fifteen standard artifacts, UTF-8 and explicit boundaries.
exportTimer=tic; d=model.data; o=d.options; out=o.output_dir; if ~isfolder(out), mkdir(out); end
write(model.stage1_metrics,'multifidelity_stage1_metrics.csv'); write(model.stage2_metrics,'multifidelity_stage2_metrics.csv');
corrected=table();
for k=1:5
    T=array2table(model.corrected(:,(k-1)*18+(1:18)),'VariableNames',d.targets);
    T.id=d.ids; T.case=d.mass_table.case; T.Mach=repmat(d.machs(k),61,1);
    T.m_wing_SF_deg=d.x(:,1); T.m_wing_HL_mm=d.x(:,2); T.tail_deg=d.x(:,3);
    T.common_Sref_m2=repmat(d.common{k}.sref,61,1); T.common_Cref_m=repmat(d.common{k}.cref,61,1);
    T.common_Bref_m=repmat(d.common{k}.bref,61,1); T.common_alpha0_rad=repmat(d.common{k}.alpha0,61,1);
    T.common_cg_basic_x_m=repmat(d.common{k}.cg(1),61,1); T.common_cg_basic_y_m=repmat(d.common{k}.cg(2),61,1);
    T.common_cg_basic_z_m=repmat(d.common{k}.cg(3),61,1); corrected=[corrected;T]; %#ok<AGROW>
end
write(corrected,'multifidelity_61_corrected_aero.csv');
write(holdout.aero,'holdout_4pt_aero_comparison.csv'); write(holdout.closedloop,'holdout_4pt_closedloop_comparison.csv');
write(globalFront(optimization.pareto_PF),'pareto_PF_joint.csv');
write(globalFront(optimization.pareto_PM),'pareto_PM_joint.csv');
local=table();
for k=1:5
    T=optimization.pareto_PM_per_mach{k}; T.Mach=repmat(d.machs(k),height(T),1);
    T=addCoordinates(T,T.candidate_id); local=[local;T]; %#ok<AGROW>
end
write(local,'pareto_PM_per_mach.csv');
[comparison,details]=strategies(); write(comparison,'strategy_comparison_summary.csv'); write(details,'strategy_per_mach_details.csv');
pairs=[1 2;2 3;3 5;5 6;4 6;9 5;10 6]; effects=["control_tuning","fixed_morph_sequential_and_retuning", ...
    "fixed_joint_selection","allow_per_Mach_morph_with_equal_controller_freedom","morph_joint_selection", ...
    "fixed_continuous_vs_discrete","morph_continuous_vs_discrete"];
decomposition=table(comparison.strategy(pairs(:,1)),comparison.strategy(pairs(:,2)),effects', ...
    comparison.K_A(pairs(:,2))-comparison.K_A(pairs(:,1)),comparison.J_C(pairs(:,2))-comparison.J_C(pairs(:,1)), ...
    comparison.all_feasible(pairs(:,1)) & comparison.all_feasible(pairs(:,2)), ...
    'VariableNames',{'from_strategy','to_strategy','effect','delta_K_A','delta_J_C','both_feasible'});
decomposition.x_ns_m=repmat(d.x_ns_m,height(decomposition),1);
decomposition.definition=repmat("delta=to-from; maximize K_A, minimize J_C; all hardware identical",height(decomposition),1);
write(decomposition,'contribution_decomposition.csv');
trajectories=traces(); write(trajectories,'selected_trajectories.csv');
backsub=backsubstitution(); write(backsub,'backsubstitution_candidates.csv');
summary=struct('status',"COMPLETED_WITH_SURROGATE_AND_COVERAGE_LIMITATIONS",'matlab_version',version, ...
    'output_dir',out,'elapsed_s',elapsed+toc(exportTimer),'fit_ids',d.fit_ids,'validation_ids',d.val_ids,'stage2_sites',61, ...
    'holdout_stage2_sites',57,'holdout_stage2_training_ids',model.holdout_training_ids', ...
    'bare_mass_kg',d.bare_mass_kg,'nonstructural_mass_kg',d.nonstructural_mass_kg,'total_mass_kg',d.total_mass_kg, ...
    'baseline_thickness_mm',d.baseline_thickness_mm,'reference_ld',d.referenceLD, ...
    'legacy_reference_ld',d.legacyReferenceLD,'reference_ld_mat',o.reference_ld_mat, ...
    'x_b_star_file',o.x_b_star_file,'mass_csv',o.mass_csv,'x_ns_m',d.x_ns_m,'machs',d.machs,'condition_weights',optimization.weights,'controller_grid_evaluations',49, ...
    'controller_local_evaluations',24,'elevator_trim_limit_deg',20,'dynamic_position_limits_deg',[40 20], ...
    'actuator_rate_limit_deg_s',60,'thrust_N',0,'n_z',[1 1 1 .89 .75], ...
    'reference_roundtrip_error',d.roundtrip_error,'objective_normalization',optimization.objective_scaling, ...
    'PF_front_size',height(optimization.pareto_PF),'PM_front_size',height(optimization.pareto_PM), ...
    'controller_cases',optimization.controller_cases,'controller_evaluations',optimization.controller_evaluations, ...
    'backsubstitution_count',height(backsub),'trajectory_rows',height(trajectories),'options',o, ...
    'pareto_guarantee',"EXACT_NONDOMINANCE_AND_MINKOWSKI_SUM_FOR_EVALUATED_FINITE_CANDIDATE_SETS", ...
    'continuous_global_optimality_proven',false,'external_solver_calls',0,'native_backsubstitution_performed',false, ...
    'limitations',"Frozen-trajectory attitude model; finite secants and surrogate predictions; convex-hull membership does not prove physical feasibility; no continuous transition validation.");
if isempty(optimization.pareto_PF) || isempty(optimization.pareto_PM), summary.status="COMPLETED_WITH_NO_FEASIBLE_JOINT_STRATEGY"; end
summary.flying_qualities_limits=struct('pitch_rise_time_90_max_s',3,'pitch_overshoot_max_pct',15, ...
    'pitch_hold_error_max_pct',5,'roll_hold_reach_min_pct',85);
summary.xc_bounds=struct('lower',[.001 .0625 .004],'upper',[16 4096 256]);
summary.lqi_backend="BASE_CONTINUOUS_FREQUENCY_ROOTS";
if exist('lqr','file')==2 && license('test','Control_Toolbox'), summary.lqi_backend="ORIGINAL_ENGINE_CACHED"; end
[~,rk4]=morph_ch3_rk4_mex("status"); summary.rk4_backend=rk4.backend;
summary.rk4_openmp=rk4.openmp; summary.rk4_max_threads=rk4.max_threads;
if rk4.backend=="PURE_MATLAB_FALLBACK", summary.rk4_fallback_reason=rk4.fallback_reason; end
writeJson(fullfile(out,'chapter3_coopt_summary.json'),summary);
save(fullfile(out,'chapter3_coopt_results.mat'),'model','optimization','holdout','comparison','details','summary','-v7');
description=["本目录由 run_morph_ch3_coopt 生成；CSV/JSON 为 UTF-8。"; ...
    "multifidelity_*：两级训练折留一指标及61构型公共参考量气动；舵效/角导数为每弧度。"; ...
    "holdout_4pt_*：4个独立验证构型×5Ma的18项系数与闭环误差；57点代理剔除4点几何及气动。"; ...
    "pareto_*：最大化K_A、最小化J_C，candidate_id与MAT文件optimization.records逐一对应。"; ...
    "strategy_*：逐工况及加权策略结果；不可行状态明确保留；零ID表示无可行策略。"; ...
    "contribution_decomposition：to-from的成对差异，硬件固定；行名明确是否同时改变构型和控制器。"; ...
    "selected_trajectories：15s攻角/滚转指令试验；状态单位rad、rad/s、rad*s，时间s。"; ...
    "backsubstitution_candidates：代表策略用点优先；is_representative_strategy标识代表解，used_by_strategies列出归属，used_at_machs列出所用Ma。"; ...
    "Pareto_front_only仅为前沿储备点；清单中的原生回代尚未执行。"; ...
    "chapter3_coopt_results.mat：训练模型、折留一、各候选控制权重/指标、ID及最终策略。"; ...
    "公共18项系数另通过几何参考量重建横向力矩附加项，完整6×5转换保存在查询接口。"];
writeText(fullfile(out,'文件说明.txt'),join(description,newline));
% A caller-specified temporary directory owns its own task note, never its parent.
[~,name]=fileparts(out); taskRoot=out;
if strcmp(name,'results_analysis'), taskRoot=fileparts(out); end
task=["采用任务：第3章R4-R7两级代理与刚性变构—控制协同优化；入口 run_morph_ch3_coopt。"; ...
    compose("固定硬件 x_ns=%.6fm、总质量%.9fkg、翼面厚度[%g %g %g %g]mm；冻结点BTT。",d.x_ns_m,d.total_mass_kg,d.baseline_thickness_mm); ...
    "状态："+summary.status+"；正式/冒烟标记：smoke_mode="+string(o.smoke_mode)+"；报告："+string(out); ...
    "输入依赖（只读）："+string(o.cbaero_csv); string(o.mass_csv); string(o.fluent_csv); ...
    "参考依赖："+string(o.reference_ld_mat)+" 的reference用于L/D分母；采用点登记："+string(o.x_b_star_file); ...
    "大气依赖："+string(fullfile(o.project_dir,'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat'))+" 中Native_Fluent_exact_structure记录仅用于rho/a/V。"; ...
    "执行顺序：共同参考→12点融合→61/57点平滑→静态筛选→73评次控制→有限候选Pareto/Minkowski→独立验证/导出。"; ...
    "实际产物目录："+string(out)+"；原始输入、旧气动/结构/控制结果仅作上述依赖。"; ...
    "连续构型本次仅代理预测，原生回代、外部气动/结构求解与连续过渡验证均未执行；其他既有目录本次未参与。"];
writeText(fullfile(taskRoot,'任务说明.txt'),join(task,newline));

    function write(T,name)
        if ismember('is_representative_strategy',T.Properties.VariableNames)
            T.is_representative_strategy=string(T.is_representative_strategy);
        end
        for field=T.Properties.VariableNames
            if isa(T.(field{1}),'double'), T.(field{1})=compose('%.17g',T.(field{1})); end
        end
        writetable(T,fullfile(out,name),'Encoding','UTF-8');
    end

    function T=globalFront(F)
        T=F(:,{'K_A','J_C'});
        for kk=1:5, T.(sprintf('candidate_id_Ma%g',d.machs(kk)))=F.candidate_ids(:,kk); end
    end

    function T=addCoordinates(T,ids)
        x=zeros(numel(ids),3);
        for ii=1:numel(ids), x(ii,:)=optimization.records{ids(ii)}.x; end
        T.m_wing_SF_deg=x(:,1); T.m_wing_HL_mm=x(:,2); T.tail_deg=x(:,3);
    end

    function [T,per]=strategies()
        entries=cell(numel(optimization.strategies),1); per=table();
        for ii=1:numel(entries)
            strategy=optimization.strategies(ii); ids=strategy.ids; ka=NaN; jc=NaN; ok=false; stat=0; dynamic=0;
            coverage15=false; coverage10=false;
            if all(ids>0)
                choices=cell(5,1);
                for kk=1:5
                    r=optimization.records{ids(kk)}; choice=r.selected;
                    if strategy.mode=="default", choice=r.default; end
                    choice.strategy=strategy.name; choice.candidate_id=ids(kk); choices{kk}=choice;
                end
                part=vertcat(choices{:}); per=[per;part]; %#ok<AGROW>
                ka=0; jc=0;
                for kk=1:5, ka=ka+optimization.weights(kk)*part.LD_ratio(kk); jc=jc+optimization.weights(kk)*part.J_Ck(kk); end
                stat=sum(part.static_feasible); dynamic=sum(part.R1_feasible); ok=all(part.all_feasible);
                coverage15=all(part.response_elevator_in_15deg); coverage10=all(part.response_aileron_in_10deg);
            end
            entries{ii}=struct('strategy',strategy.name,'K_A',ka,'J_C',jc,'all_feasible',ok, ...
                'static_feasible_count',stat,'R1_feasible_count',dynamic,'x_ns_m',d.x_ns_m, ...
                'response_elevator_in_15deg',coverage15,'response_aileron_in_10deg',coverage10, ...
                'xc_evaluations_per_condition',73,'status',"EVALUATED");
            if any(ids==0), entries{ii}.status="NO_FEASIBLE_STRATEGY_FOUND"; end
        end
        T=struct2table(vertcat(entries{:}));
    end

    function T=traces()
        ids=[1 2 5 4 6]; pieces=cell(numel(ids)*10,1); count=0;
        for ii=ids
            strategy=optimization.strategies(ii);
            for kk=1:5
                id=strategy.ids(kk); if id==0, continue; end
                r=optimization.records{id}; if r.trim.status~="CONVERGED", continue; end
                selected=r.selected; if strategy.mode=="default", selected=r.default; end
                xc=selected{1,{'xc_attitude','xc_integral','xc_input'}};
                design=morph_ch3_lqi(r.P,r.trim,d.cfg,xc); [~,history]=morph_ch3_batch_simulate(r.P,r.trim,{design},d.cfg);
                for trial=1:2
                    n=size(history,1); A=array2table([(0:n-1)'*d.cfg.dt_s history(:,:,trial)],'VariableNames', ...
                        {'time_s','alpha_rad','beta_rad','p_rad_s','q_rad_s','r_rad_s','phi_rad','elevator_rad', ...
                        'elevator_rate_rad_s','aileron_rad','aileron_rate_rad_s','integral_alpha_rad_s','integral_phi_rad_s'});
                    A.strategy=repmat(strategy.name,n,1); A.Mach=repmat(d.machs(kk),n,1);
                    trials=["alpha","roll"]; A.trial=repmat(trials(trial),n,1); A.candidate_id=repmat(id,n,1);
                    count=count+1; pieces{count}=A;
                end
            end
        end
        T=table(); if count>0, T=vertcat(pieces{1:count}); end
    end

    function T=backsubstitution()
        used=optimization.pareto_PF.candidate_ids(:);
        for kk=1:5, used=[used;optimization.pareto_PM_per_mach{kk}.candidate_id]; end %#ok<AGROW>
        for ii=1:numel(optimization.strategies), used=[used;optimization.strategies(ii).ids(:)]; end %#ok<AGROW>
        used=unique(nonzeros(used)); x=zeros(numel(used),3);
        for ii=1:numel(used), x(ii,:)=optimization.records{used(ii)}.x; end
        x=unique(x,'rows','stable'); [~,C]=morph_ch3_predict(model,x);
        keep=C.nearest_distance_u>1e-10; x=x(keep,:); T=C(keep,:);
        T.m_wing_SF_deg=x(:,1); T.m_wing_HL_mm=x(:,2); T.tail_deg=x(:,3);
        T.status=repmat("SURROGATE_SELECTED_NATIVE_BACKSUBSTITUTION_REQUIRED",size(x,1),1);
        T.is_representative_strategy=false(size(x,1),1);
        T.used_by_strategies=strings(size(x,1),1); T.used_at_machs=strings(size(x,1),1);
        for point=1:size(x,1)
            strategyNames=strings(5*numel(optimization.strategies),1);
            machIndices=zeros(size(strategyNames)); matches=0;
            for strategyIndex=1:numel(optimization.strategies)
                for machIndex=1:5
                    id=optimization.strategies(strategyIndex).ids(machIndex);
                    if id>0 && isequal(optimization.records{id}.x,x(point,:))
                        matches=matches+1; strategyNames(matches)=optimization.strategies(strategyIndex).name;
                        machIndices(matches)=machIndex;
                    end
                end
            end
            if matches>0
                T.is_representative_strategy(point)=true;
                T.used_by_strategies(point)=join(unique(strategyNames(1:matches),'stable'),';');
                selectedMachs=unique(machIndices(1:matches));
            else
                frontMachs=zeros(numel(used),1); count=0;
                for usedId=reshape(used,1,[])
                    if isequal(optimization.records{usedId}.x,x(point,:))
                        count=count+1; frontMachs(count)=optimization.records{usedId}.k;
                    end
                end
                selectedMachs=unique(frontMachs(1:count));
                T.used_by_strategies(point)="Pareto_front_only";
            end
            T.used_at_machs(point)=join(compose('%g',d.machs(selectedMachs)),';');
        end
        T=T([find(T.is_representative_strategy);find(~T.is_representative_strategy)],:);
    end
end

function writeJson(filename,value)
writeText(filename,string(jsonencode(value,'PrettyPrint',true)));
end

function writeText(filename,value)
fid=fopen(filename,'w','n','UTF-8'); assert(fid>=0,'MorphCh3:Write','Cannot open output file.');
cleanup=onCleanup(@()fclose(fid)); fprintf(fid,'%s\n',value);
end
