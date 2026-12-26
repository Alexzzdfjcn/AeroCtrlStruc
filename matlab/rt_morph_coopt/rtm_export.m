function summary = rtm_export(model,result,holdout,elapsed)
%RTM_EXPORT Strategies, Pareto identity, trajectories and input provenance.
d=model.data; o=d.options; out=o.output_dir;
write(model.stage1_metrics,'multifidelity_stage1_metrics.csv');
write(holdout.aero,'holdout_4pt_aero_comparison.csv'); write(holdout.closedloop,'holdout_4pt_closedloop_comparison.csv');
write(holdout.mass,'mass_geometry_loocv.csv'); write(holdout.parity,'M00_native_surrogate_parity.csv');
write(model.sensitivity,'iteration_limit_sensitivity.csv'); write(d.statuses,'source_status_flags.csv');
writeFront(result.pareto_PF,'pareto_PF_joint.csv'); writeFront(result.pareto_PM,'pareto_PM_joint.csv');
local=table();
for k=1:5
    T=result.pareto_PM_per_mach{k}; T.Mach=repmat(d.machs(k),height(T),1); local=[local;T]; %#ok<AGROW>
end
write(local,'pareto_PM_per_mach.csv');
pairedSlices=buildPairedSlices(result);
write(pairedSlices,'pareto_paired_slices.csv');
details=table(); tzeroRows=cell(0,1); entries=cell(numel(result.strategies),1); adopted=struct;
keys=["P_F_A_R_star_default","P_F_A_R_star_retuned","P_F_seq_R_star","P_M_seq_R_star", ...
    "P_F_R_star_knee","P_M_R_star_knee","P_M_R_max_KA","P_M_R_min_JC", ...
    "P_F_disc61_R_star","P_M_disc61_R_star"];
for j=1:numel(result.strategies)
    strategy=result.strategies(j); ids=strategy.ids; ka=nan; jc=nan; feasible=false; per=struct([]);
    if all(ids>0)
        part=table();
        for k=1:5
            record=result.records{ids(k)}; row=record.selected; design=record.design;
            if strategy.mode=="default", row=record.default; design=record.default_design; end
            row.strategy=strategy.name; row.candidate_id=ids(k); part=[part;row]; %#ok<AGROW>
            tz=rtm_tzero_metrics(record.P,record.trim);
            tz.strategy=strategy.name; tz.Mach=d.machs(k); tz.candidate_id=ids(k);
            tzeroRows{end+1,1}=struct2table(tz); %#ok<AGROW>
            per(k).Mach=d.machs(k); per(k).x_m=struct('m_wing_SF_deg',record.x(1), ...
                'm_wing_TW_deg',record.x(2),'m_wing_HL',record.x(3));
            per(k).weights=design.weights; per(k).K_3_by_8=design.K;
            per(k).LD=row.LD; per(k).J_Ck=row.J_Ck; per(k).all_feasible=row.all_feasible;
            per(k).cg_basic_m=[row.cg_x_m row.cg_y_m row.cg_z_m];
            per(k).trim_elevator_deg=row.trim_elevator_deg; per(k).SM=row.SM;
        end
        ka=mean(part.LD_ratio); jc=mean(part.J_Ck); feasible=all(part.all_feasible); details=[details;part]; %#ok<AGROW>
    end
    entries{j}=struct('strategy',strategy.name,'K_A',ka,'J_C',jc,'all_feasible',feasible);
    adopted.(keys(j))=struct('strategy',strategy.name,'K_A',ka,'J_C',jc,'all_feasible',feasible,'per_mach',per);
end
if ~isempty(tzeroRows), write(vertcat(tzeroRows{:}),'ch3_openloop_tzero.csv'); end
comparison=struct2table(vertcat(entries{:}));
write(comparison,'strategy_comparison_summary.csv'); write(details,'strategy_per_mach_details.csv');
pairs=[1 2;2 3;3 5;5 6]; effect=["controller_tuning","fixed_sequential_morph", ...
    "fixed_joint_cooptimization","per_Mach_morph_with_equal_controller_freedom"];
decomposition=table(comparison.strategy(pairs(:,1)),comparison.strategy(pairs(:,2)),effect', ...
    comparison.K_A(pairs(:,2))-comparison.K_A(pairs(:,1)),comparison.J_C(pairs(:,2))-comparison.J_C(pairs(:,1)), ...
    comparison.all_feasible(pairs(:,1)) & comparison.all_feasible(pairs(:,2)), ...
    VariableNames=["from_strategy","to_strategy","effect","delta_K_A","delta_J_C","both_feasible"]);
write(decomposition,'contribution_decomposition.csv');
trajectories=table();
for j=[1 2 3 5 4 6]
    strategy=result.strategies(j);
    for k=1:5
        id=strategy.ids(k); if id==0, continue; end
        r=result.records{id}; design=r.design; if strategy.mode=="default", design=r.default_design; end
        cfg=rtm_profile(o,d.machs(k)); [~,history]=rtm_simulate(r.P,r.trim,design.K,cfg);
        for trial=1:2
            n=size(history,1); t=(0:n-1)'*o.dt;
            T=array2table([t history(:,:,trial)],VariableNames=["time_s","alpha_rad","beta_rad", ...
                "p_rad_s","q_rad_s","r_rad_s","phi_rad","elevator_rad","elevator_rate_rad_s", ...
                "aileron_rad","aileron_rate_rad_s","rudder_rad","rudder_rate_rad_s", ...
                "integral_alpha_rad_s","integral_phi_rad_s"]);
            T.command_fraction=rtm_command(t,cfg.profile); T.trim_alpha_rad=repmat(r.trim.x(1),n,1);
            T.trim_phi_rad=repmat(r.trim.x(6),n,1); T.strategy=repmat(strategy.name,n,1);
            T.Mach=repmat(d.machs(k),n,1); trials=["pitch","roll"]; T.trial=repmat(trials(trial),n,1);
            trajectories=[trajectories;T]; %#ok<AGROW>
        end
    end
end
write(trajectories,'selected_trajectories.csv');
used=unique(nonzeros([result.strategies.ids])); backsub=table();
for id=reshape(used,1,[])
    r=result.records{id}; row=r.selected; row.candidate_id=id;
    row.native_aero_available=row.nearest_distance_u<1e-10 && ismember(row.nearest_sample_id,[d.fit_ids d.val_ids]);
    row.new_native_aero_required=~row.native_aero_available;
    row.native_backsubstitution_required=true;
    backsub=[backsub;row]; %#ok<AGROW>
end
write(backsub,'backsubstitution_candidates.csv');
[~,backend]=rtm_mex('status');
summary=struct('matlab_version',version,'smoke_mode',o.smoke_mode,'elapsed_s',elapsed, ...
    'external_solver_calls',0,'fit_ids',d.fit_ids,'validation_ids',d.val_ids, ...
    'holdout_low_sites',size(d.u,1)-numel(d.val_ids), ...
    'bare_mass_kg',d.bare_mass_kg,'nonstructural_mass_kg',4000,'total_mass_kg',d.total_mass_kg, ...
    'x_ns_m',d.x_ns_m,'reference_ld',d.referenceLD,'machs',d.machs,'dt_s',o.dt, ...
    'duration_s',[15 15 15 20 20],'hold_s',[8 8 8 10.5 10.5], ...
    'controller_cases',result.controller_cases,'controller_evaluations',result.controller_evaluations, ...
    'controller_polish_passes',2,'mass_geometry_loocv',table2struct(holdout.mass), ...
    'PF_front_size',height(result.pareto_PF),'PM_front_size',height(result.pareto_PM), ...
    'all_adopted_feasible',all(comparison.all_feasible),'rk4_backend',backend, ...
    'iteration_limit_sensitivity',table2struct(model.sensitivity),'options',o, ...
    'finite_budget_pareto_only',true,'holdout_aero',table2struct(model.stage1_metrics), ...
    'direct_hf_selected_count',sum(model.selected_branch=="direct_hf"), ...
    'source_counts',struct('low_rows',height(d.low_table),'mass_rows',height(d.mass_table), ...
        'high_rows',height(d.high_table),'converged',sum(d.statuses.status=="MONITOR_CONVERGED"), ...
        'iteration_limit_saved',sum(d.statuses.status=="ITERATION_LIMIT_SAVED")));
handoff=struct('frozen_baseline',d.baseline,'hardware',struct('bare_mass_kg',d.bare_mass_kg, ...
    'nonstructural_mass_kg',4000,'x_ns_basic_m',[8.55 0 0]),'strategies',adopted, ...
    'morph_parameters',["m_wing_SF_deg","m_wing_TW_deg","m_wing_HL"],'morph_units',["deg","deg","mm"]);
rtm_json(fullfile(out,'chapter3_rt_adopted_morph_strategies.json'),handoff);
rtm_json(fullfile(out,'analysis_summary.json'),summary);
save(fullfile(out,'chapter3_rt_coopt_results.mat'),'model','result','holdout','comparison','details','summary','-v7');
rtm_text(fullfile(out,'文件说明.txt'),"CSV 为 UTF-8；气动导数每弧度，角度 deg，时间 s，质量 kg，惯量 kg m2。"+newline+ ...
    "multifidelity/holdout：105 项模型选择、四构型独立气动与同权重闭环比较；质量插值留一检查。"+newline+ ...
    "strategy/pareto/contribution：十策略、候选身份、四步 to-from 贡献分解及等 KA/JC 切片对照。"+newline+ ...
    "ch3_openloop_tzero：2输入[de,da]与3输入[de,da,dr]开环传输零点RHP计数与最大正实部。"+newline+ ...
    "selected_trajectories：三通道14状态，低中马赫15s、高马赫20s；backsubstitution：代表策略用点。"+newline+ ...
    "rtm_surrogates.mat：匹配输入及实现的可复用代理；chapter3_rt_coopt_results.mat：完整模型和有限预算搜索记录。");
rtm_text(fullfile(fileparts(out),'任务说明.txt'),"采用任务：MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt；12分区固定硬件R4-R7。"+newline+ ...
    "入口：run_rt_morph_ch3_coopt；状态：本次本地模型计算完成；外部求解调用0。"+newline+ ...
    "冻结来源："+string(o.baseline)+"，用于外形、硬件、参考升阻比与控制权重。"+newline+ ...
    "气动来源："+string(o.low_csv)+"；"+string(o.high_csv)+"；只读复用建模系数。"+newline+ ...
    sprintf("质量来源：%s；%d构型裸质量守恒，非结构质量4000kg于BASIC[8.55,0,0]m。",o.mass_csv,height(d.mass_table))+newline+ ...
    "顺序：输入核对、UK与差异校正/直接高保真竞争、独立留出、静态筛选、8维控制、Pareto及策略导出、Python图表和几何重建。"+newline+ ...
    sprintf("网格：只读原生%d份msh运动学重建；RK4步长0.002s，配平残差小于1e-8。",height(d.mass_table))+newline+ ...
    "实际一级目录：results_analysis，全部表格、JSON、图、报告和MAT；其他既有任务本次未参与。");

    function write(T,name)
        writetable(T,fullfile(out,name),Encoding='UTF-8');
    end
    function writeFront(F,name)
        T=F(:,{'K_A','J_C'});
        for kk=1:5, T.("candidate_id_Ma"+string(d.machs(kk)))=F.candidate_ids(:,kk); end
        write(T,name);
    end
    function T=buildPairedSlices(res)
        pf=sortrows(res.pareto_PF,'K_A'); pm=sortrows(res.pareto_PM,'K_A');
        rows=cell(0,1);
        pfKnee=strategyObj(res,5); pmKnee=strategyObj(res,6);
        if all(isfinite([pfKnee pmKnee]))
            dual=pmKnee(1)>=pfKnee(1) && pmKnee(2)<=pfKnee(2) && (pmKnee(1)>pfKnee(1) || pmKnee(2)<pfKnee(2));
            rows{end+1,1}=sliceRow("knee_check",nan,pfKnee(1),pfKnee(2),pmKnee(1),pmKnee(2),dual,"exact");
        end
        if ~isempty(pf) && ~isempty(pm)
            [pfUka,ipf]=unique(pf.K_A,'stable'); pfUjc=pf.J_C(ipf);
            [pmUka,ipm]=unique(pm.K_A,'stable'); pmUjc=pm.J_C(ipm);
            kaLo=max(min(pfUka),min(pmUka)); kaHi=min(max(pfUka),max(pmUka));
            if kaLo<=kaHi
                targets=unique([pfUka(pfUka>=kaLo & pfUka<=kaHi);pmUka(pmUka>=kaLo & pmUka<=kaHi);linspace(kaLo,kaHi,5)']);
                for val=targets(:)'
                    jpf=interp1(pfUka,pfUjc,val,'linear'); jpm=interp1(pmUka,pmUjc,val,'linear');
                    rows{end+1,1}=sliceRow("equal_KA",val,val,jpf,val,jpm,jpm<jpf,"linear_interp"); %#ok<AGROW>
                end
            end
            pfByJc=sortrows(pf,'J_C'); pmByJc=sortrows(pm,'J_C');
            [pfSjc,ipfj]=unique(pfByJc.J_C,'stable'); pfSka=pfByJc.K_A(ipfj);
            [pmSjc,ipmj]=unique(pmByJc.J_C,'stable'); pmSka=pmByJc.K_A(ipmj);
            jcLo=max(min(pfSjc),min(pmSjc)); jcHi=min(max(pfSjc),max(pmSjc));
            if jcLo<=jcHi
                targets=unique([pfSjc(pfSjc>=jcLo & pfSjc<=jcHi);pmSjc(pmSjc>=jcLo & pmSjc<=jcHi);linspace(jcLo,jcHi,5)']);
                for val=targets(:)'
                    kpf=interp1(pfSjc,pfSka,val,'linear'); kpm=interp1(pmSjc,pmSka,val,'linear');
                    rows{end+1,1}=sliceRow("equal_JC",val,kpf,val,kpm,val,kpm>kpf,"linear_interp"); %#ok<AGROW>
                end
            end
        end
        if isempty(rows)
            T=table(strings(0,1),zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1),zeros(0,1), ...
                zeros(0,1),zeros(0,1),false(0,1),strings(0,1), ...
                VariableNames=["slice_type","target_value","PF_K_A","PF_J_C","PM_K_A","PM_J_C", ...
                "delta_KA","delta_JC","PM_dominates_PF","method"]);
        else
            T=vertcat(rows{:});
        end
    end
    function obj=strategyObj(res,idx)
        ids=res.strategies(idx).ids; obj=[nan nan];
        if all(ids>0)
            ka=zeros(1,5); jc=ka;
            for kk=1:5
                rec=res.records{ids(kk)}; row=rec.selected;
                ka(kk)=row.LD_ratio; jc(kk)=row.J_Ck;
            end
            obj=[mean(ka) mean(jc)];
        end
    end
    function row=sliceRow(kind,target,pka,pjc,mka,mjc,dom,method)
        row=table(kind,target,pka,pjc,mka,mjc,mka-pka,mjc-pjc,logical(dom),method, ...
            VariableNames=["slice_type","target_value","PF_K_A","PF_J_C","PM_K_A","PM_J_C", ...
            "delta_KA","delta_JC","PM_dominates_PF","method"]);
    end
end
