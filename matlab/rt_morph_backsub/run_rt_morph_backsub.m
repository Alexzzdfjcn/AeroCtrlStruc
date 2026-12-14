function summary = run_rt_morph_backsub
%RUN_RT_MORPH_BACKSUB Inherited/retuned native 3-channel Chapter 3 replay.
p=rtmb_paths; d=p.model.data;
check=jsondecode(fileread(fullfile(p.output,'collection_summary.json')));
assert(check.validated && check.cases==60 && check.model_groups==10,'RTMB:Incomplete','Collect all 60 cases first.');
file=fullfile(p.output,'native_model_coefficients.csv');
actual=lower(reshape(dec2hex(typecast(java.security.MessageDigest.getInstance('SHA-256').digest(readbytes(file)),'uint8'),2)',1,[]));
assert(strcmp(actual,check.model_sha256),'RTMB:Changed','Collected model table changed.');
high=readtable(file,TextType='string',VariableNamingRule='preserve');
assert(height(high)==10 && all(strcmpi(string(high.complete_six_states),'true')));
threads=maxNumCompThreads(1); cleanup=onCleanup(@()maxNumCompThreads(threads));
records=cell(30,1); trajectories=cell(60,1); index=0; ti=0;
keys=["P_F_R_star_knee","P_M_R_star_knee"];
for strategy=1:2
    adopted=p.adopted.strategies.(keys(strategy));
    for k=1:5
        point=adopted.per_mach(k); sid=1; if strategy==2, sid=k+1; end
        x=point.x_m; weights=point.weights(:)';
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
                [r,design,audit]=rtm_control_search(P,tr,cfg,weights,"JC");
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
lines=["# 第三章采用变构策略原生回代", "", ...
    "六个连续外形的原生质量与 Fluent 气动已在十个代表工况完成回放。下表给出相同采用外形下，继承权重与原生重整定的性能变化。", "", ...
    "| 策略 | 评价 | $K_A$ | $J_C$ | 全工况通过 |", "| :--- | :--- | ---: | ---: | :--- |"];
for j=1:numel(aggregates)
    r=aggregates(j); symbol="$P_F^{R*}$"; if r.strategy==keys(2), symbol="$P_M^{R*}$"; end
    lines(end+1)=sprintf('| %s | %s | %.8f | %.8f | %d |',symbol,r.model,r.K_A,r.J_C,r.all_feasible); %#ok<AGROW>
end
lines=[lines,"","逐工况配平、$\mathrm{SM}$、$\det(L,N)$、三个通道的增益/相位裕度，以及高马赫滚转响应见 `native_replay_comparison.csv`。", ...
    "","控制采用冻结轨迹点、三气动输入和14状态模型，低中马赫观察15 s、高马赫对称指令观察20 s。", ...
    "","到达最终迭代上限的 Fluent 样本直接参与回代，其节点、worker与算例编号完整保存在 `iteration_limit_cases_by_node.csv`。"];
rtm_text(fullfile(p.output,'MA37B_RT_Morph_Knee_backsub_stage_b_report.md'),join(lines,newline)+newline);
end

function bytes=readbytes(file)
fid=fopen(file,'rb'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid));
bytes=fread(fid,Inf,'*uint8');
end
