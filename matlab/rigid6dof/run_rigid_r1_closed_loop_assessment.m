function summary = run_rigid_r1_closed_loop_assessment(configFile)
%RUN_RIGID_R1_CLOSED_LOOP_ASSESSMENT Fixed-output, solver-free R1 run.
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin<1, configFile=fullfile(project,'project_config_rigid_r1_closed_loop.json'); end
cfg=jsondecode(fileread(configFile));
if isempty(regexp(cfg.structure_root,'^([A-Za-z]:[\\/]|[\\/])','once'))
    cfg.structure_root=fullfile(project,cfg.structure_root);
end
assert(strcmp(strrep(cfg.output_dir,'\','/'),'output/MA37B_Base_rigid_r1_closed_loop'), ...
    'R1:OutputScope','Only the authorized fixed output directory is permitted.');
assert(cfg.dt_s>0 && cfg.actuator_frequency_hz>0 && cfg.actuator_damping>0);
assert(numel(cfg.condition_weights)==5 && abs(sum(cfg.condition_weights)-1)<1e-12);
assert(size(cfg.tuning_grid,2)==3 && all(cfg.tuning_grid>0,'all'));
root=fullfile(project,cfg.output_dir); out=fullfile(root,'results_analysis');
if ~isfolder(out), mkdir(out); end
[records,sourceCheck]=rigid_r1_inputs(cfg,project); nCases=numel(records); results=cell(nCases,1);
rows=cell(nCases,1); trials=cell(2*nCases,1); tunedRows=cell(nCases,1); tuningLog=cell(nCases,1);
for i=1:nCases
    r=records{i}; design=rigid_r1_lqi_design(r.P,r.trim,r.metrics,cfg);
    pitch=rigid_r1_simulate(r.P,r.trim,design,cfg,'pitch');
    roll=rigid_r1_simulate(r.P,r.trim,design,cfg,'roll');
    base=caseRow(r,design,pitch.summary,roll.summary);
    tuned=struct('attempted',false,'selected_candidate',1,'design',design, ...
        'pitch',pitch,'roll',roll,'summary',base);
    log=zeros(size(cfg.tuning_grid,1),6);
    needsTune=~design.marginPass || ~pitch.summary.no_saturation || ~roll.summary.no_saturation;
    if needsTune
        tuned.attempted=true;
        % Same finite grid for every case; linear gates rank candidates before two-trial replay.
        candidates=cell(size(cfg.tuning_grid,1),1);
        for j=1:numel(candidates)
            d=rigid_r1_lqi_design(r.P,r.trim,r.metrics,cfg,cfg.tuning_grid(j,:)); candidates{j}=d;
            log(j,1:5)=[j d.sigmaMax min(d.GM_dB) min(d.PM_deg) d.marginPass];
        end
        order=find(log(:,5)>0)';
        if isempty(order), [~,order]=max(min(log(:,3)/cfg.gain_margin_target_db,log(:,4)/cfg.phase_margin_target_deg)); end
        bestScore=inf;
        for j=order
            d=candidates{j}; p=rigid_r1_simulate(r.P,r.trim,d,cfg,'pitch');
            a=rigid_r1_simulate(r.P,r.trim,d,cfg,'roll'); score=(p.summary.J_active+a.summary.J_active)/2;
            good=d.marginPass && p.summary.no_saturation && a.summary.no_saturation && p.summary.bounded && a.summary.bounded;
            log(j,6)=1;
            score=score+1e3*(~good);
            if score<bestScore
                bestScore=score;
                tuned=struct('attempted',true,'selected_candidate',j,'design',d,'pitch',p,'roll',a, ...
                    'summary',caseRow(r,d,p.summary,a.summary));
            end
        end
    end
    results{i}=struct('record',r,'design',design,'pitch',pitch,'roll',roll,'tuned',tuned);
    rows{i}=base; tunedRows{i}=tuned.summary; tuningLog{i}=log;
    trials{2*i-1}=trialRow(r,pitch.summary); trials{2*i}=trialRow(r,roll.summary);
    fprintf('R1 %02d/%d Ma=%g %s sigma=%+.6g GM=%.3f PM=%.3f J=%.6f sat=%d\n', ...
        i,nCases,r.Mach,r.case_id,design.sigmaMax,min(design.GM_dB),min(design.PM_deg),base.J_Ck,~base.no_saturation);
end
caseTable=struct2table(vertcat(rows{:})); trialTable=struct2table(vertcat(trials{:}));
tunedTable=struct2table(vertcat(tunedRows{:}));
writetable(caseTable,fullfile(out,'r1_case_summary.csv'),'Encoding','UTF-8');
writetable(trialTable,fullfile(out,'r1_trial_metrics.csv'),'Encoding','UTF-8');
writetable(tunedTable,fullfile(out,'r1_tuned_summary.csv'),'Encoding','UTF-8');
groups=cell(nCases/5,1);
for g=1:numel(groups)
    ix=(g-1)*5+(1:5); groups{g}=struct('case_id',rows{ix(1)}.case_id,'group',g, ...
        'J_C',cfg.condition_weights(:)'*caseTable.J_Ck(ix), ...
        'tuned_J_C',cfg.condition_weights(:)'*tunedTable.J_Ck(ix));
end
writetable(struct2table(vertcat(groups{:})),fullfile(out,'r1_group_objectives.csv'),'Encoding','UTF-8');
% Half-step audit covers all four core groups at the two critical Mach numbers.
halfRows=cell(16,1); n=0; halfCfg=cfg; halfCfg.dt_s=cfg.dt_s/2;
for i=reshape([2:5:17;5:5:20],1,[])
    r=results{i};
    for trial={'pitch','roll'}
        n=n+1; name=trial{1}; fine=rigid_r1_simulate(r.record.P,r.record.trim,r.design,halfCfg,name);
        coarse=r.(name); fields={'J_active','elevator_peak_deg','aileron_peak_deg', ...
            'elevator_rate_peak_deg_s','aileron_rate_peak_deg_s','beta_peak_deg'};
        delta=zeros(1,numel(fields));
        for f=1:numel(fields), delta(f)=abs(fine.summary.(fields{f})-coarse.summary.(fields{f})); end
        halfRows{n}=struct('case_id',r.record.case_id,'Mach',r.record.Mach,'trial',name, ...
            'J_abs_difference',delta(1),'elevator_peak_difference_deg',delta(2), ...
            'aileron_peak_difference_deg',delta(3),'elevator_rate_difference_deg_s',delta(4), ...
            'aileron_rate_difference_deg_s',delta(5),'beta_peak_difference_deg',delta(6));
    end
end
halfTable=struct2table(vertcat(halfRows{:}));
writetable(halfTable,fullfile(out,'r1_step_halving.csv'),'Encoding','UTF-8');
summary=struct('status','MATLAB_COMPLETE_PENDING_INDEPENDENT_VALIDATION','matlab_version',version, ...
    'case_count',nCases,'core_case_count',20,'trial_count',2*nCases,'source_checks',sourceCheck, ...
    'nastran_calls',0,'cbaero_calls',0,'fluent_calls',0,'rate_derivatives','ALL_ZERO', ...
    'report_status','PENDING','figure_visual_check','PENDING');
validation=results;
for i=1:nCases
    r=results{i}; d=rmfield(r.design,'loop_14'); td=rmfield(r.tuned.design,'loop_14');
    validation{i}=struct('record',r.record,'design',d,'pitch',r.pitch.summary,'roll',r.roll.summary, ...
        'case_summary',rows{i},'tuned_design',td,'tuned_summary',tunedRows{i}, ...
        'tuning_attempted',r.tuned.attempted,'selected_candidate',r.tuned.selected_candidate,'tuning_log',tuningLog{i});
end
save(fullfile(out,'r1_closed_loop_results.mat'),'cfg','results','sourceCheck','summary','halfTable','-v7');
writeText(fullfile(out,'r1_validation_data.json'),jsonencode(struct('cfg',cfg,'source_checks',sourceCheck,'cases',{validation})));
writeText(fullfile(out,'analysis_summary.json'),jsonencode(summary,'PrettyPrint',true));
writeText(fullfile(root,'任务说明.txt'),sprintf(['最终采用父任务：MA37B_Base_rigid_r1_closed_loop；%d个严格1g刚性闭环算例。\n' ...
    '网格/原生求解容差：本任务不适用；外部求解器0次。状态：MATLAB完成，独立复核及报告待完成。\n' ...
    '入口：run_rigid_r1_closed_loop_assessment；执行顺序：MATLAB→Python --run-tests→图件目视→报告科学范围核查。\n' ...
    '来源：5Mach predictions_and_residuals.csv的Fluent列→0/55系数；0/55 mass_properties.json→结构质量惯量；\n' ...
    'fixed_4d kriging_4d_opt_results.mat及best_designs.csv→Knee 87模型预测；以上只读复用。\n' ...
    '无来源结构求解结果继承、无原生求解；独立ASE结果本次未参与，仅比较作动器设定。\n' ...
    '一级子目录results_analysis：CSV/MAT/JSON、4图和r1_closed_loop_report.md；无嵌套独立算例目录。\n'],nCases));
fprintf('R1_MATLAB_DONE: %d cases and %d default trials.\n',nCases,2*nCases);
end

function row = caseRow(r,d,p,a)
row=struct('case_id',r.case_id,'group',r.group,'Mach',r.Mach,'H_km',r.H_km, ...
    'source_n_z',r.source_n_z,'x_ns_m',r.x_ns_m,'mass_kg',r.P.mass,'cg_x_m',r.P.cgBasic(1), ...
    'strict_1g_alpha_deg',rad2deg(r.trim.alpha),'strict_1g_elevator_deg',rad2deg(r.trim.elevator), ...
    'strict_1g_thrust_N',r.trim.thrust,'load_alpha_deg',r.loadTrim.alpha_deg, ...
    'load_elevator_deg',r.loadTrim.elevator_deg,'acceleration_residual',r.trim.accelerationResidual, ...
    'angular_residual',r.trim.angularResidual,'static_margin',r.metrics.staticMargin, ...
    'LCDP',r.metrics.lcdp,'Cn_beta_dynamic',r.metrics.CnBetaDynamic, ...
    'sigma_max_per_s',d.sigmaMax,'GM_e_db',d.GM_dB(1),'GM_a_db',d.GM_dB(2),'GM_T_db',d.GM_dB(3), ...
    'PM_e_deg',d.PM_deg(1),'PM_a_deg',d.PM_deg(2),'PM_T_deg',d.PM_deg(3), ...
    'margin_pass',d.marginPass,'J_theta',p.J_active,'J_phi',a.J_active,'J_Ck',(p.J_active+a.J_active)/2, ...
    'elevator_peak_deg',max(p.elevator_peak_deg,a.elevator_peak_deg), ...
    'aileron_peak_deg',max(p.aileron_peak_deg,a.aileron_peak_deg), ...
    'elevator_rate_peak_deg_s',max(p.elevator_rate_peak_deg_s,a.elevator_rate_peak_deg_s), ...
    'aileron_rate_peak_deg_s',max(p.aileron_rate_peak_deg_s,a.aileron_rate_peak_deg_s), ...
    'beta_peak_deg',max(p.beta_peak_deg,a.beta_peak_deg), ...
    'no_saturation',p.no_saturation && a.no_saturation,'bounded',p.bounded && a.bounded);
end

function row = trialRow(r,s)
row=struct('case_id',r.case_id,'group',r.group,'Mach',r.Mach);
fields=fieldnames(s);
for j=1:numel(fields), row.(fields{j})=s.(fields{j}); end
end

function writeText(path,value)
fid=fopen(path,'w','n','UTF-8'); assert(fid>=0,'R1:Write','Cannot write output.');
c=onCleanup(@()fclose(fid)); fprintf(fid,'%s',value);
end
