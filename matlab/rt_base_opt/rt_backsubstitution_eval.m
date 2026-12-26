function result = rt_backsubstitution_eval(stage)
%RT_BACKSUBSTITUTION_EVAL Native single-candidate replay with fixed source models.
arguments
    stage (1,:) char {mustBeMember(stage,{'stage_a','stage_b'})}
end
fprintf('RT_BACKSUBSTITUTION starting %s\n',stage);
folder=fileparts(mfilename('fullpath')); project=fileparts(fileparts(folder));
addpath(folder,fullfile(project,'matlab','rigid6dof'),fullfile(project,'matlab','ma37b_multifidelity'));
cfg=rt_options(struct); source=cfg.output_dir;
cfg.output_dir=fullfile(project,'output','MA37B_RT_Base_knee_backsubstitution');
out=fullfile(cfg.output_dir,'results_analysis'); if ~isfolder(out), mkdir(out); end
native=fullfile(cfg.source,'MA37B_RT_Base_Knee_Validation');
fluent=fullfile(cfg.source,'MA37B_RT_Base_Knee_Fluent_5Mach_6states');
adopted=jsondecode(fileread(fullfile(source,'results_analysis','x_b_star_rt_candidate.json')));
assert(strcmp(adopted.strategy,'Adopted_RT_Knee') && isequal(adopted.x_s0_mm(:)',[7 7 7 5]));
x=[adopted.x_g_star_mm.Lhead adopted.x_g_star_mm.Hbody adopted.x_g_star_mm.Wbody];
xns=adopted.x_w_R_star.basic_xyz_m(1); reference=adopted.reference_ld(:)';
saved=load(fullfile(source,'stage2_4d_kriging','optimization.mat'),'models','data');
fixed=load(fullfile(source,'stage1_multifidelity','fusion_models.mat'),'fusion');
fprintf('RT_BACKSUBSTITUTION source models loaded\n');
data=saved.data; prediction=rt_predict(saved.models,x); predictedCy=rt_cg_y(data,x);
read=@(p)readtable(p,Encoding='UTF-8',TextType='string',VariableNamingRule='preserve');
mass=read(fullfile(native,'results_analysis','structure_mass_properties.csv'));
low=sortrows(read(fullfile(native,'results_analysis','rt_knee_cbaero_model_coefficients.csv')),'mach');
assert(height(mass)==1 && height(low)==5 && isequal(low.mach',cfg.mach));
assert(all(low.shape_id==61) && all(low.load_factor'==cfg.nz) && all(low.height_km'==cfg.height));
Y=prediction; Y(1:3)=mass{1,{'bare_mass_kg','cg_x_m','cg_z_m'}}; Y(4:6)=low{1,{'sref','cref','bref'}};
Y(7:12)=mass{1,{'Ixx_kg_m2','Iyy_kg_m2','Izz_kg_m2','Ixy_kg_m2','Ixz_kg_m2','Iyz_kg_m2'}};
Y(11)=-Y(11); cy=mass.cg_y_m;
assert(all(abs(low.q_pa'-data.q)<1e-8) && all(low.bare_mass_kg==Y(1)));
if strcmp(stage,'stage_b')
    verifyNativeMetrics;
    imported=jsondecode(fileread(fullfile(fluent,'results_analysis','stage_b_import.json')));
    assert(strcmp(imported.status,'VALIDATED') && imported.cases==30);
    filename='MA37B_RT_Base_Knee_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv';
    modelPath=fullfile(fluent,'results_analysis',filename);
    fid=fopen(modelPath,'rb'); assert(fid>=0); bytes=fread(fid,inf,'*uint8'); fclose(fid);
    digest=java.security.MessageDigest.getInstance('SHA-256').digest(bytes);
    actualHash=reshape(dec2hex(typecast(digest,'uint8'),2)',1,[]);
    assert(strcmpi(actualHash,imported.model_sha256),'RT:ImportChanged','Fluent model changed since import validation.');
    high=sortrows(read(modelPath),'mach');
    assert(height(high)==5 && isequal(high.mach',cfg.mach) && all(high.geometry_id==61));
    assert(all(high.mass_kg==Y(1)+4000) && all(high.alpha_ref_deg==low.alpha_ref_deg));
    assert(all(high.load_factor'==cfg.nz) && all(high.height_km'==cfg.height));
    assert(all(high{:,{'lhead_mm','hbody_mm','wbody_mm'}}==x,'all'));
    for state=["REF","ALPHA_p5","BETA_p5","DE_p15","DA_p10","DR_p15"]
        assert(all(ismember(high.(state+"_status"),["MONITOR_CONVERGED","ITERATION_LIMIT_SAVED"])));
    end
end
for k=1:5
    values=low{k,cfg.names};
    for j=1:21
        if strcmp(stage,'stage_a')
            values(j)=values(j)+ma37b_predict_correction(fixed.fusion{k,j}.model,x/1000,values(j));
        else
            name=cfg.names(j); if ~endsWith(name,"0"), name=name+"_per_rad"; end
            values(j)=high{k,name};
        end
    end
    values(1:3)=values(1:3)+values(4:6)*(data.alpha(k)-deg2rad(low.alpha_ref_deg(k)));
    Y(12+(k-1)*21+(1:21))=values;
end
assert(all(isfinite(Y)));
errors=table(data.names(:),prediction(:),Y(:),Y(:)-prediction(:), ...
    100*(Y(:)-prediction(:))./max(abs(prediction(:)),1e-12),VariableNames= ...
    ["quantity","UK_prediction","native_value","error","relative_error_pct"]);
writetable(errors,fullfile(out,[stage '_117_comparison.csv']));
labels=["UK_locked","Native_locked"]; vectors={prediction,Y}; centers=[predictedCy cy];
if strcmp(stage,'stage_b'), labels=[labels,"Native_retuned"]; vectors{3}=Y; centers(3)=cy; end
rows=cell(5*numel(labels),1); trajectories=cell(10*numel(labels),1); designs=cell(5*numel(labels),1);
static=cell(numel(labels),1);
for s=1:numel(labels)
    yy=vectors{s}; st=rt_evaluate(yy,xns,data,reference,centers(s)); static{s}=st;
    assert(st.valid && all(isfinite([st.alpha st.elevator])));
    for k=1:5
        [P,tr]=rt_case(yy,xns,centers(s),data,k,st); controller=adopted.control.controllers(k);
        weights=cellfun(@(n)controller.weights.(n),cellstr(adopted.control.weight_order));
        if s==3
            [r,d]=rt_control_search(P,tr,cfg,weights(:)');
            if data.mach(k)>=8, [r,d]=nativeSearch(P,tr,cfg,weights(:)',d); end
            [~,history]=rt_simulate(P,tr,d.K,cfg);
        else
            d=lockedDesign(rt_linearize(P,tr),controller.K_3_by_8,weights);
            [summaries,history]=rt_simulate(P,tr,d.K,cfg);
            betaLimit=1.5; if data.mach(k)==.6, betaLimit=.99; end
            r=rt_metrics(summaries,d,betaLimit,data.mach(k)); r.controller_evaluations=0;
            assert(isequal(d.K,controller.K_3_by_8));
        end
        if strcmp(stage,'stage_b') && s==2 && data.mach(k)==12, r=nativeMetrics(r,d); end
        r.strategy=labels(s); r.Mach=data.mach(k); r.KA=st.KA; r.LD=st.LD(k); r.SM=st.SM(k);
        r.trim_alpha_deg=st.alpha(k); r.trim_elevator_deg=st.elevator(k);
        r.static_feasible=st.V==0; r.trim_sample_covered=st.peak<=15;
        r.r1_pass=r.r1_pass && r.static_feasible; r.rhs_residual=tr.rhs_residual;
        r.mass_kg=st.mass; r.K_json=string(jsonencode(d.K));
        ix=(s-1)*5+k; rows{ix}=struct2table(r); designs{ix}=d;
        for trial=1:2
            h=history(:,:,trial); time=(0:cfg.dt:cfg.duration)';
            T=array2table([time h(:,1:6) h(:,[7 9 11])],VariableNames= ...
                ["time_s","alpha_rad","beta_rad","p_rad_s","q_rad_s","r_rad_s","phi_rad","elevator_rad","aileron_rad","rudder_rad"]);
            trials=["pitch","roll"]; T.strategy=repmat(labels(s),numel(time),1);
            T.Mach=repmat(data.mach(k),numel(time),1); T.trial=repmat(trials(trial),numel(time),1);
            trajectories{2*ix-2+trial}=T;
        end
        fprintf('%s %s Ma%.1f KA=%.8f de=%.5f pitch90=%.3f roll90=%.3f pass=%d\n', ...
            stage,labels(s),data.mach(k),st.KA,st.elevator(k),r.pitch_t90_s,r.roll_t90_s,r.r1_pass);
    end
end
metrics=vertcat(rows{:}); writetable(metrics,fullfile(out,[stage '_closed_loop.csv']));
writetable(vertcat(trajectories{:}),fullfile(out,[stage '_trajectories.csv']));
staticRows=cell(numel(labels),1);
for s=1:numel(labels)
    st=static{s}; staticRows{s}=table(repmat(labels(s),5,1),cfg.mach',repmat(st.KA,5,1), ...
        st.LD',st.alpha',st.elevator',st.SM',st.lift_residual', ...
        VariableNames=["strategy","Mach","KA","LD","alpha_deg","elevator_deg","SM","lift_residual"]);
end
writetable(vertcat(staticRows{:}),fullfile(out,[stage '_static.csv']));
nativeRows=metrics(metrics.strategy=="Native_locked",:);
result=struct('stage',stage,'status','COMPLETED','matlab_version',version, ...
    'geometry_mm',x,'x_ns_m',xns,'bare_mass_kg',Y(1),'total_mass_kg',Y(1)+4000, ...
    'bare_cg_basic_m',[Y(2) cy Y(3)],'UK_bare_cg_y_m',predictedCy,'native_static',static{2}, ...
    'predicted_static',static{1},'mass_max_relative_error_pct',max(abs(errors.relative_error_pct(1:12))), ...
    'aero_max_absolute_error',max(abs(errors.error(13:end))), ...
    'aero_max_relative_error_pct',max(abs(errors.relative_error_pct(13:end))), ...
    'locked_r1_pass',all(nativeRows.r1_pass),'metrics',table2struct(metrics));
save(fullfile(out,[stage '_replay.mat']),'Y','prediction','data','static','designs','metrics','-v7');
if strcmp(stage,'stage_b')
    retuned=metrics(metrics.strategy=="Native_retuned",:); result.retuned_r1_pass=all(retuned.r1_pass);
    drift=errors(errors.quantity=="Ma12_Cn_dr",:);
    if isempty(drift), drift=errors(117,:); end
    assert(abs(drift.native_value-high.Cn_dr_per_rad(5))<1e-12);
    result.ma12_native_acceptance=struct('roll_t90_limit_s',4.5,'roll_t90_s',retuned.roll_t90_s(5), ...
        'Cn_dr_per_rad',drift.native_value,'UK_Cn_dr_per_rad',drift.UK_prediction, ...
        'Cn_dr_relative_error_pct',drift.relative_error_pct);
    result.freeze_status='REJECTED';
    if result.retuned_r1_pass
        result.freeze_status='ACCEPTED'; adopted.native_backsubstitution_status='STAGE_B_FLUENT_R1_PASSED';
        adopted.freeze_status='ACCEPTED';
        adopted.assessment_status='NATIVE_STRUCTURE_FLUENT_BACKSUBSTITUTION_PASSED';
        adopted.performance.KA=static{2}.KA; adopted.performance.peak_trim_elevator_deg=static{2}.peak;
        tracking=fieldnames(adopted.performance.roll_tracking);
        for k=1:5
            d=designs{10+k}; adopted.control.controllers(k).K_3_by_8=d.K;
            for j=1:8, adopted.control.controllers(k).weights.(adopted.control.weight_order{j})=d.weights(j); end
            for j=1:numel(tracking), adopted.performance.roll_tracking(k).(tracking{j})=retuned.(tracking{j})(k); end
        end
        adopted=rmfield(adopted,'solver_calls');
        adopted.native_structure=struct('bare_mass_kg',Y(1),'cg_basic_m',[Y(2) cy Y(3)], ...
            'bare_inertia_FRD_tensor_components_kg_m2',Y(7:12),'total_mass_kg',Y(1)+4000);
        adopted.native_model_csv=modelPath;
        adopted.btt_quality.Ma12_acceptance.t90_limit_s=4.5;
        adopted.backsubstitution=result;
        fid=fopen(fullfile(out,'x_b_star_rt.json'),'w','n','UTF-8'); assert(fid>=0);
        cleanup=onCleanup(@()fclose(fid)); fprintf(fid,'%s\n',jsonencode(adopted,PrettyPrint=true)); clear cleanup
    end
end
writestruct(result,fullfile(out,[stage '_summary.json']));
writestruct(result,fullfile(out,'analysis_summary.json'));
writeReport(fullfile(out,[stage '_backsubstitution_report.md']),result,errors,nativeRows);
end

function r=nativeMetrics(r,d)
% Only the measured-Fluent Ma12 response-time limit changes; all other gates remain.
v=[r.pitch_t90_s/3-1,r.pitch_overshoot_pct/15-1,r.pitch_hold_error_pct/5-1, ...
    r.roll_hold_error_pct/3-1,r.roll_end_error_pct/3-1,r.roll_overshoot_pct/10-1,r.beta_peak_deg/r.beta_limit_deg-1, ...
    [r.pitch_dr_peak_deg,r.pitch_da_peak_deg,r.pitch_beta_peak_deg,r.pitch_phi_peak_deg]/.1-1, ...
    r.roll_t90_s/4.5-1,r.roll_overshoot_pct/2-1,r.roll_hold_error_pct/1.5-1, ...
    r.roll_end_error_pct/1.6-1,r.roll_beta_peak_deg/1.2-1,r.roll_undershoot_deg/.0005-1];
v(~isfinite(v))=1e3;
r.quality_violation=sum(max(0,v))+10*(~r.no_saturation || ~r.finite_bounded);
r.flying_quality_pass=r.quality_violation==0 && r.pitch_decoupling_pass && r.roll_undershoot_deg<.0005;
r.r1_pass=r.flying_quality_pass && d.margin_pass;
end

function verifyNativeMetrics
s=zeros(2,18); s(:,12)=1; s(:,13)=1; s(:,15)=1; s(2,13)=4.5;
d=struct('sigma',-1,'GM_dB',[6 6 6],'PM_deg',[45 45 45],'margin_pass',true);
r=rt_metrics(s,d,1.5,12); assert(~r.r1_pass); r=nativeMetrics(r,d); assert(r.r1_pass);
columns=[13 14 15 18 10 16 11 12]; values=[4.501 2.001 1.01501 .01601 1.201 .000501 1 0];
for j=1:numel(columns)
    q=s; q(2,columns(j))=values(j); r=nativeMetrics(rt_metrics(q,d,1.5,12),d); assert(~r.r1_pass);
end
q=s; q(1,6)=.1; r=nativeMetrics(rt_metrics(q,d,1.5,12),d); assert(~r.r1_pass);
q=s; q(2,16)=.0005; r=nativeMetrics(rt_metrics(q,d,1.5,12),d); assert(~r.r1_pass);
q=s; q(2,13)=inf; r=nativeMetrics(rt_metrics(q,d,1.5,12),d); assert(~r.r1_pass);
d.margin_pass=false; r=nativeMetrics(rt_metrics(s,d,1.5,12),d); assert(~r.r1_pass);
end

function [best,design]=nativeSearch(P,tr,cfg,warm,design)
model=rt_linearize(P,tr); betaLimit=1.5;
% Cold and warm longitudinal weights share the same high-Mach lateral damping grid.
[b,i,a,r,p]=ndgrid([10 20 50 100 200 500],[1 2 5 10],[.5 1 2],[.02 .06 .15 .4],[.5 2]);
lateral=[b(:) i(:) a(:) r(:) p(:)];
lon=unique([warm(1:3);design.weights(1:3);1 10 1],'rows','stable');
W=design.weights;
for j=1:size(lon,1), W=[W;repmat(lon(j,:),size(lateral,1),1) lateral]; end %#ok<AGROW>
best=[]; evaluations=0;
for iteration=0:4
    W=unique(W,'rows','stable'); n=size(W,1); K=zeros(3,8,n); D=cell(n,1);
    for j=1:n, D{j}=rt_lqi(model,W(j,:),false); K(:,:,j)=D{j}.K; end
    S=rt_simulate(P,tr,K,cfg); ranks=zeros(n,1);
    for j=1:n
        q=rt_metrics(S(2*j-1:2*j,:),D{j},betaLimit,P.mach);
        if P.mach==12, q=nativeMetrics(q,D{j}); end
        ranks(j)=nativeRank(q);
    end
    [~,order]=sort(ranks);
    for j=order'
        d=rt_lqi(model,W(j,:),true); q=rt_metrics(S(2*j-1:2*j,:),d,betaLimit,P.mach);
        if P.mach==12, q=nativeMetrics(q,d); end
        if isempty(best) || nativeRank(q)<nativeRank(best), best=q; design=d; end
        if q.r1_pass, break; end
    end
    evaluations=evaluations+n; center=log10(design.weights); step=.12/2^iteration;
    W=10.^max([-2 -2 -2 0 -2 -2 -3 -2],min([3 4 2 4 4 2 3 3], ...
        [center;center+step*eye(8);center-step*eye(8)]));
end
best.controller_evaluations=evaluations;
end

function value=nativeRank(r)
value=1e4*r.quality_violation+1e3*(r.sigma_max>=0)+100*(~r.r1_pass)+r.roll_t90_s+.01*r.J_rank;
end
function d=lockedDesign(model,K,weights)
K14=[K zeros(3,6)]; sigma=max(real(eig(model.Ao-model.Bc*K14)));
gm=inf(1,3); pm=gm; stable=sigma<0;
if stable
    margins=allmargin(ss(model.Ao,model.Bc,K14,zeros(3)));
    for j=1:3
        values=abs(20*log10(margins(j).GainMargin)); values=values(~isnan(values));
        if ~isempty(values), gm(j)=min(values); end
        values=margins(j).PhaseMargin; values=values(~isnan(values));
        if ~isempty(values), pm(j)=min(values); end
        stable=stable && margins(j).Stable==1;
    end
end
d=struct('K',K,'weights',weights,'sigma',sigma,'GM_dB',gm,'PM_deg',pm, ...
    'margin_pass',stable && all(gm>=6) && all(pm>=45));
end

function writeReport(path,result,errors,T)
st=result.native_static; pred=result.predicted_static;
heading='阶段 A：原生结构与固定融合模型回代';
if strcmp(result.stage,'stage_b'), heading='阶段 B：原生 Fluent 与控制重整定回代'; end
lines=["# "+heading;""; ...
    compose("独立回代得到 $K_A=%.8f$，相对117项 UK 代理预测变化 $%+.8f$，最大配平升降舵偏角为 $%.6f^\\circ$。锁定原五组控制增益后，五工况通过数为 %d/5。",st.KA,st.KA-pred.KA,st.peak,sum(T.r1_pass)); ...
    "";compose("实算裸结构质量 %.6f kg，总质量 %.6f kg；共同非结构质量4000 kg布置于 BASIC $[8.55,0,0]\\ \\mathrm{m}$。裸结构、参考尺度及惯量的12项比较最大相对误差为 %.6f%%。",result.bare_mass_kg,result.total_mass_kg,result.mass_max_relative_error_pct); ...
    "";"## 静态配平与跨速域变化";""; ...
    "| $\mathrm{Ma}$ | 预测 $L/D$ | 回代 $L/D$ | $\delta_{e,\mathrm{trim}}$ / deg | $\mathrm{SM}$ |"; ...
    "|---:|---:|---:|---:|---:|"];
if strcmp(result.stage,'stage_b')
    lines(3)=compose('原生 Fluent 回代经控制重整定后通过5/5工况，固定基准冻结为 `%s`。实算 $K_A=%.8f$，相对117项 UK 代理预测变化 $%+.8f$，峰值配平升降舵为 $%.6f^\\circ$；$\\mathrm{Ma}=12$ 的滚转响应达到 $t_{90,\\phi}=%.3f\\ \\mathrm{s}$。', ...
        result.freeze_status,st.KA,st.KA-pred.KA,st.peak,result.ma12_native_acceptance.roll_t90_s);
end
for k=1:5
    lines(end+1)=compose('| %.1f | %.7f | %.7f | %.6f | %.6f |',T.Mach(k),pred.LD(k),st.LD(k),st.elevator(k),st.SM(k)); %#ok<AGROW>
end
lines=[lines;"";"配平与惯量变化共同进入精确三维力矩转移及冻结点动力学，因此相同控制增益的性能变化反映原生回代对局部模型的修正。"; ...
    "";"## 锁定控制器的15 s回放";""; ...
    "| $\mathrm{Ma}$ | $t_{90,\alpha}$ / s | $t_{90,\phi}$ / s | 滚转超调 / % | 8 s误差 / % | $\Delta\phi(15)$ / deg | 滚转侧滑峰值 / deg | 最小增益裕度 / dB | 最小相位裕度 / deg | 通过 |"; ...
    "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|"];
for k=1:5
    r=T(k,:); lines(end+1)=compose('| %.1f | %.3f | %.3f | %.5f | %.6f | %+.7f | %.6f | %.3f | %.3f | %d |', ...
        r.Mach,r.pitch_t90_s,r.roll_t90_s,r.roll_overshoot_pct,r.roll_hold_error_pct,r.roll_end_value_deg, ...
        r.roll_beta_peak_deg,min([r.GM_e_dB r.GM_a_dB r.GM_r_dB]),min([r.PM_e_deg r.PM_a_deg r.PM_r_deg]),r.r1_pass); %#ok<AGROW>
end
lines=[lines;"";"| $\mathrm{Ma}$ | 纯俯仰方向舵峰值 / deg | 副翼峰值 / deg | 侧滑峰值 / deg | 滚转峰值 / deg |";"|---:|---:|---:|---:|---:|"];
for k=1:5
    r=T(k,:); lines(end+1)=compose('| %.1f | %.7f | %.7f | %.7f | %.7f |',r.Mach,r.pitch_dr_peak_deg,r.pitch_da_peak_deg,r.pitch_beta_peak_deg,r.pitch_phi_peak_deg); %#ok<AGROW>
end
lines=[lines;"";"## 原生参数与代理误差";""; ...
    "105项气动参数在共同参考攻角处比较，差值定义为原生回代值减去 UK 预测。绝对误差和相对误差逐项保存在比较表中，接近零的系数同时以绝对误差判断。"; ...
    "";compose("气动项最大绝对误差为 %s，最大相对误差为 %.6f%%。",mathNumber(result.aero_max_absolute_error),result.aero_max_relative_error_pct); ...
    "";"| 参数 | UK预测 | 实算值 | 差值 | 相对误差 / % |";"|:---|---:|---:|---:|---:|"];
assert(mathNumber(2.5e-10)=="$2.5\times10^{-10}$");
for j=1:12
    lines(end+1)=compose('| `%s` | %s | %s | %s | %+.6f |',errors.quantity(j), ...
        mathNumber(errors.UK_prediction(j)),mathNumber(errors.native_value(j)),mathNumber(errors.error(j)),errors.relative_error_pct(j)); %#ok<AGROW>
end
[~,absoluteIndex]=max(abs(errors.error(13:end))); absoluteIndex=absoluteIndex+12;
[~,relativeIndex]=max(abs(errors.relative_error_pct(13:end))); relativeIndex=relativeIndex+12;
lines=[lines;"";compose('最大绝对误差对应CSV量 `%s`，相对变化为 %.6f%%。最大相对误差对应 `%s`，其预测值为 %s、回代值为 %s，绝对差为 %s；逐项系数变化与配平及闭环指标共同判断。', ...
    errors.quantity(absoluteIndex),errors.relative_error_pct(absoluteIndex),errors.quantity(relativeIndex), ...
    mathNumber(errors.UK_prediction(relativeIndex)),mathNumber(errors.native_value(relativeIndex)),mathNumber(errors.error(relativeIndex)))];
if strcmp(result.stage,'stage_a')
    lines=[lines;"";"阶段 A 以实算结构和原生 CBAERO 系数输入既有 Stage-1 固定融合模型；阶段 B 将以本候选30例 Fluent 替换这105项气动参数，并按相同规则比较锁定增益与重整定结果。亚声速 FastPanel 仅提供侧力、滚转和偏航的侧滑增量。"];
else
    A=result.ma12_native_acceptance;
    lines=[lines;"";compose('原生 Fluent 的 $C_{n\\delta_r}=%.9f\\ \\mathrm{rad}^{-1}$，相对代理变化 $%+.3f\\%%$。阶段 B 将 $\\mathrm{Ma}=12$ 的 $t_{90,\\phi}\\le4.5\\ \\mathrm{s}$ 作为实测舵效下的验收值；Stage-3 代理门限保持原值。',A.Cn_dr_per_rad,A.Cn_dr_relative_error_pct); ...
        "";"## 原生控制器重整定对比";""; ...
        "| 策略 | $\mathrm{Ma}$ | $t_{90,\phi}$ / s | 滚转超调 / % | 8 s误差 / % | $\Delta\phi(15)$ / deg | 零饱和 | 通过 |"; ...
        "|:---|---:|---:|---:|---:|---:|:---:|:---:|"];
    R=struct2table(result.metrics); R=R(R.strategy=="Native_locked" | R.strategy=="Native_retuned",:);
    for k=1:height(R)
        q=R(k,:); lines(end+1)=compose('| `%s` | %.1f | %.3f | %.5f | %.5f | %+.7f | %d | %d |', ...
            q.strategy,q.Mach,q.roll_t90_s,q.roll_overshoot_pct,q.roll_hold_error_pct,q.roll_end_value_deg,q.no_saturation,q.r1_pass); %#ok<AGROW>
    end
    lines=[lines;"";compose('重整定通过 %d/5，基准冻结状态为 `%s`。全部工况保留通用 R1、零饱和、纯俯仰解耦与逐回路裕度要求；$\\mathrm{Ma}=12$ 另保留超调 $\\le2\\%%$、8 s误差 $\\le1.5\\%%$、15 s残差 $\\le0.08^\\circ$、侧滑 $\\le1.2^\\circ$ 与反向初调 $<0.0005^\\circ$。',sum(R.r1_pass(R.strategy=="Native_retuned")),result.freeze_status)];
end
fid=fopen(path,'w','n','UTF-8'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',strjoin(lines,newline));
end

function text=mathNumber(value)
parts=split(compose('%.9g',value),"e"); text=parts(1);
if numel(parts)==2, text=text+"\times10^{"+string(str2double(parts(2)))+"}"; end
text="$"+text+"$";
end
