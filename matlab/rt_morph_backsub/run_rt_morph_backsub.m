function summary = run_rt_morph_backsub(options)
%RUN_RT_MORPH_BACKSUB Inherited/retuned native 3-channel Chapter 3 replay.
if nargin==0, options=struct; end
p=rtmb_paths(options); d=p.model.data;
check=jsondecode(fileread(fullfile(p.output,'collection_summary.json')));
assert(check.validated && check.cases==60 && check.model_groups==10,'RTMB:Incomplete','Collect all 60 cases first.');
if ~p.allow_limit_cases
    assert(isempty(check.iteration_limit_cases),'RTMB:LimitCases','Expected 0 iteration-limit cases.');
end
file=fullfile(p.output,'native_model_coefficients.csv');
actual=rtm_sha256(readbytes(file));
assert(strcmp(actual,check.model_sha256),'RTMB:Changed','Collected model table changed.');
high=readtable(file,TextType='string',VariableNamingRule='preserve');
assert(height(high)==10 && all(strcmpi(string(high.complete_six_states),'true')));
threads=maxNumCompThreads(1); cleanup=onCleanup(@()maxNumCompThreads(threads));
records=cell(30,1); tzeroRows=cell(30,1); trajectories=cell(60,1); index=0; ti=0;
wNames=string(d.baseline.control.weight_order);
keys=["P_F_R_star_knee","P_M_R_star_knee"];
for strategy=1:2
    adopted=p.adopted.strategies.(keys(strategy));
    for k=1:5
        point=adopted.per_mach(k); sid=1; if strategy==2, sid=k+1; end
        x=point.x_m; weights=point.weights(:)';
        baselineW=zeros(1,8);
        for j=1:8, baselineW(j)=d.baseline.control.controllers(k).weights.(wNames(j)); end
        cfg=rtm_profile(d.options,d.mach(k)); cfg.smoke_mode=false;
        [Ps,ts,bs]=rtm_query_case(p.model,[x.m_wing_SF_deg x.m_wing_TW_deg x.m_wing_HL],k);
        native=high(high.geometry_id==sid & high.mach==d.mach(k),:);
        mass=p.mass(p.mass.shape_id==sid,:);
        [Pn,tn,bn]=rtmb_native_case(native,mass,d,k);
        for mode=1:3
            P=Pn; tr=tn; b=bn; label="Native_inherited";
            if mode==1, P=Ps; tr=ts; b=bs; label="Surrogate_inherited"; end
            beta=1.5; if k==1, beta=.99; end
            evaluations=1;
            if mode==3
                label="Native_retuned";
                [r,design,audit1]=rtm_control_search(P,tr,cfg,[baselineW;weights],"JC");
                [r2,design2,audit2]=rtm_control_search(P,tr,cfg,[baselineW;weights;design.weights],"JC");
                if (r2.r1_pass && (~r.r1_pass || r2.J_Ck<=r.J_Ck)) || ...
                        (~r.r1_pass && ~r2.r1_pass && (r2.quality_violation<r.quality_violation || ...
                        (r2.quality_violation==r.quality_violation && r2.J_Ck<r.J_Ck)))
                    r=r2; design=design2;
                end
                audit=[audit1;audit2];
                evaluations=height(audit);
                writetable(audit,fullfile(p.output,sprintf('G%d_Ma%g_retuning.csv',sid,d.mach(k))),Encoding='UTF-8');
            else
                design=rtm_lqi(rtm_linearize(P,tr),weights,true);
                stats=rtm_simulate(P,tr,design.K,cfg);
                r=rtm_metrics(stats,design,beta,P.mach);
            end
            [~,history]=rtm_simulate(P,tr,design.K,cfg);
            row=rtm_controller_row(b,r,design); row.strategy=keys(strategy); row.model=label;
            row.geometry_id=sid; row.duration_s=cfg.duration; row.controller_evaluations=evaluations;
            index=index+1; records{index}=row;
            tz=rtm_tzero_metrics(P,tr);
            tz.strategy=keys(strategy); tz.model=label; tz.Mach=P.mach; tz.geometry_id=sid;
            tzeroRows{index}=struct2table(tz);
            for channel=1:2
                ti=ti+1; h=history(:,:,channel);
                trajectories{ti}=array2table([(0:size(h,1)-1)'*cfg.dt h], ...
                    VariableNames=["time_s","alpha_rad","beta_rad","p_rad_s","q_rad_s","r_rad_s","phi_rad", ...
                    "de_rad","de_rate_rad_s","da_rad","da_rate_rad_s","dr_rad","dr_rate_rad_s","z_alpha","z_phi"]);
                writetable(trajectories{ti},fullfile(p.output,sprintf('G%d_Ma%g_%s_input%d.csv',sid,P.mach,label,channel)),Encoding='UTF-8');
            end
        end
    end
end
% Struct field sets differ between native and surrogate base records.
common=fieldnames(records{1});
for j=2:numel(records), common=intersect(common,fieldnames(records{j}),'stable'); end
T=table();
for j=1:numel(records)
    row=records{j}; row=rmfield(row,setdiff(fieldnames(row),common));
    T=[T;struct2table(orderfields(row,common))]; %#ok<AGROW>
end
writetable(T,fullfile(p.output,'native_replay_comparison.csv'),Encoding='UTF-8');
writetable(vertcat(tzeroRows{:}),fullfile(p.output,'ch3_openloop_tzero.csv'),Encoding='UTF-8');
aggregates=repmat(struct('strategy',"",'model',"",'K_A',nan,'J_C',nan,'all_feasible',false),6,1); a=0;
for key=keys
    for mode=["Surrogate_inherited","Native_inherited","Native_retuned"]
        part=T(T.strategy==key & T.model==mode,:); assert(height(part)==5);
        a=a+1; aggregates(a)=struct('strategy',key,'model',mode,'K_A',mean(part.LD_ratio), ...
            'J_C',mean(part.J_Ck),'all_feasible',all(part.all_feasible));
    end
end
summary=struct('status','COMPLETED','strategies',aggregates,'per_mach',table2struct(T), ...
    'iteration_limit_cases',check.iteration_limit_cases,'duration_s',[15 15 15 20 20], ...
    'weight_order',{{'q_att_lon','q_int_lon','r_de','q_beta','q_int_lat','r_da','r_dr','q_phi'}}, ...
    'matlab_version',version,'native_model_sha256',actual);
rtm_json(fullfile(p.output,'chapter3_rt_morph_knee_backsub_summary.json'),summary);
nLimit=numel(check.iteration_limit_cases);
lines=["# 第三章采用变构策略原生回代", "", ...
    "六个连续外形的原生质量与 Fluent 气动已在十个代表工况完成回放。下表给出相同采用外形下，继承权重与原生重整定的性能变化。", "", ...
    "| 策略 | 评价 | $K_A$ | $J_C$ | 全工况通过 |", "| :--- | :--- | ---: | ---: | :--- |"];
for j=1:numel(aggregates)
    r=aggregates(j); symbol="$P_F^{R*}$"; if r.strategy==keys(2), symbol="$P_M^{R*}$"; end
    lines(end+1)=sprintf('| %s | %s | %.8f | %.8f | %d |',symbol,r.model,r.K_A,r.J_C,r.all_feasible); %#ok<AGROW>
end
lines=[lines,"","逐工况配平、$\mathrm{SM}$、$\det(L,N)$、三个通道的增益/相位裕度，以及高马赫滚转响应见 `native_replay_comparison.csv`；2 输入与 3 输入开环传输零点见 `ch3_openloop_tzero.csv`。", ...
    "","控制采用冻结轨迹点、三气动输入和 14 状态模型，低中马赫观察 15 s、高马赫对称指令观察 20 s；原生重整定采用与协同优化同等的双热启 `[baselineW; inheritedW]` 与两阶段 `rtm_control_search` 精修。", ...
    "",sprintf("本次 60 例原生 Fluent 回代全部监控收敛（`ITERATION_LIMIT_SAVED` 计数为 %d），校验摘要与 SHA-256 保存在 `collection_summary.json`。",nLimit)];
rtm_text(fullfile(p.output,'MA37B_RT_Morph_Knee_backsub_stage_b_report.md'),join(lines,newline)+newline);
rtm_text(fullfile(p.output,'文件说明.txt'),"CSV 为 UTF-8；气动导数每弧度，角度 deg，时间 s，质量 kg，惯量 kg m2。"+newline+ ...
    "native_model_coefficients / native_coefficients / collection_summary：新 60 例全收敛原生 Fluent 系数与 SHA-256 校验（0 限步）。"+newline+ ...
    "structure_mass_properties：G1-G6 锁定硬件原生质量与惯量。"+newline+ ...
    "native_replay_comparison / chapter3_rt_morph_knee_backsub_summary：代理继承、原生继承与同等预算双热启两阶段原生重整定结果。"+newline+ ...
    "ch3_openloop_tzero / ch3_native_control_margin_release：开环 RHP 传输零点与舵偏/舵率/裕度释放量化表。"+newline+ ...
    "G*_Ma*_{model}_input{1,2}.csv：14 状态时域轨迹；G*_Ma*_retuning.csv：重整定评次记录。"+newline+ ...
    "legacy_G1_G6_retune_before_after.csv：旧 60 例离线只读重整定修复前后对照记录。"+newline+ ...
    "MA37B_RT_Morph_Knee_backsub_stage_b_report.md：VNote 回代报告。");
rtm_text(fullfile(fileparts(p.output),'任务说明.txt'),"采用父级任务：MA37B_RT_Morph_Knee_backsubstitution；新 60 例原生回代（G1 固定、G2-G6 变构）。"+newline+ ...
    "入口：run_rt_morph_backsub；状态：本次原生回代完成；外部求解器调用 0。"+newline+ ...
    sprintf("来源：MA37B_RT_Morph_Ch3_Repair_Backsub_Fluent_60cases (SHA-256=%s) 与 MA37B_RT_Morph_Ch3_Repair_Backsub_Validation 质量表。",actual)+newline+ ...
    "控制口径：15/20 s 窗、RK4 步长 0.002 s、双热启两阶段 JC 精修；`ITERATION_LIMIT_SAVED=0`。"+newline+ ...
    "报告：results_analysis/MA37B_RT_Morph_Knee_backsub_stage_b_report.md。"+newline+ ...
    "实际一级目录：results_analysis；其他既有任务本次未参与。");
end

function bytes=readbytes(file)
fid=fopen(file,'rb'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid));
bytes=fread(fid,Inf,'*uint8');
end
