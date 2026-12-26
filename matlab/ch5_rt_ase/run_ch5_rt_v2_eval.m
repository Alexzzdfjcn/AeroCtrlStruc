function summary = run_ch5_rt_v2_eval(configPath, manifestOrPath, outputJson, options)
%RUN_CH5_RT_V2_EVAL Nominal pulse tuning and frozen-controller thermal replay.
% configPath: v2 JSON, absolute or relative to current directory.
% manifestOrPath: evaluator_input.json path or decoded struct (stage, cases).
% outputJson: JSON below output/MA37B_RT_Ch5_ASE_v2; "" returns in memory.
% Appendix=true: Stage B/D5 only, replay ideal step without extra tuning.
% OptionalC5b=false: enable C5b only for Stage B/D5. ContractOnly=false:
% inspect schedules/thermal contract without native matrices or evaluation.
% ReferenceOnly=false: write offline trim records from own modal/hardware
% inputs before assembling the physical piston operator (no RFA required).
% Evaluator / ReferenceBuilder: dependency seams for offline synthetic tests;
% defaults use the existing physical ASE evaluator and v2 reference builder.
% Each tuned lineage receives 64 candidates at nominal E and zeta=0. Frozen
% weights/filter parameters replay zeta=.01, robustness, and the step appendix.
% CaseIndices=[] evaluates all input conditions; a positive integer row vector
% selects disjoint condition indices for independent local MATLAB batch processes.
% Resume=true reuses per-condition MAT checkpoints when inputs and protocol match.
% MergeExistingOutput=false: with CaseIndices and an existing outputJson, true
% replaces only selected (case_id,mach) groups; requires complete remaining groups.
% D2 normalization stays frozen; D3 rankings are rebuilt from the merged rows.
% No solver, SSH or old-study output is used here.
arguments
    configPath (1,1) string
    manifestOrPath
    outputJson (1,1) string = ""
    options.Appendix (1,1) logical = true
    options.OptionalC5b (1,1) logical = false
    options.ContractOnly (1,1) logical = false
    options.ReferenceOnly (1,1) logical = false
    options.CaseIndices (1,:) double {mustBeInteger,mustBePositive} = []
    options.Resume (1,1) logical = true
    options.MergeExistingOutput (1,1) logical = false
    options.Evaluator (1,1) function_handle = @ch5_rt_case_evaluate
    options.ReferenceBuilder (1,1) function_handle = @v2_reference
end
repo = fileparts(fileparts(fileparts(mfilename('fullpath'))));
config = jsondecode(fileread(configPath));
assert(strcmp(config.schema,'ch5_rt_ase_v2'),'Ch5V2:Schema','Require isolated v2 schema.');
expectedRoot = study_root(repo,'ch5_v2');
if strlength(outputJson)>0
    outputJson=resolve_path(repo,outputJson);
    assert_below(outputJson,expectedRoot);
end
for name = ["handoff","source_case","static_surrogate","piston_calibration"]
    config.(name) = resolve_path(repo,string(config.(name)));
end
config.ch4_root = repo;
assert(config.controllers.budget==64,'Ch5V2:Budget','Frozen budget must be 64.');
assert(strcmp(config.command.CommandShape,'pulse'),'Ch5V2:Command','Primary command must be pulse.');
assert(isequal([config.conditions.mach],[.6 1.4 4 8 12]),'Ch5V2:Mach','Five locked Mach conditions required.');
assert(isequal([config.conditions.E_nominal_GPa],[70 70 59.5 59.5 59.5]) && ...
    isequal([config.conditions.E_GPa],[70 70 59.5 59.5 59.5]) && ...
    isequal([config.conditions.E_robustness_GPa],[70 70 56 35 35]),'Ch5V2:Thermal','Thermal layers changed.');
allow = [233.333333 233.333333 198.333333 198.333333 198.333333];
assert(max(abs([config.conditions.sigma_allow_MPa]-allow))<1e-8 && ...
    max(abs([config.conditions.sigma_allow_nominal_MPa]-allow))<1e-8, ...
    'Ch5V2:Thermal','Allowable stress must remain decoupled.');
if isstruct(manifestOrPath)
    manifest = manifestOrPath;
else
    manifest = jsondecode(fileread(manifestOrPath));
end
assert(strcmp(manifest.schema,'ch5_v2_eval_input_v1'),'Ch5V2:Manifest','Invalid evaluator manifest.');
if isfield(manifest,'cases') && iscell(manifest.cases)
    manifest.cases = normalize_cases(manifest.cases);
end
stage = string(manifest.stage);
assert(any(stage==["d1-d2","d3-stage-a","d3-stage-b","d5"]),'Ch5V2:Stage','Unknown stage.');
controllers = string(config.controllers.screening(:))';
if stage=="d1-d2", controllers = string(config.controllers.inheritance(:))'; end
appendix = options.Appendix && any(stage==["d3-stage-b","d5"]);
assert(~options.OptionalC5b || any(stage==["d3-stage-b","d5"]), ...
    'Ch5V2:Controller','C5b is optional only in Stage B/D5.');
if options.OptionalC5b, controllers(end+1) = "C5b"; end
schedule = repmat(struct('mach',0,'nominal_E_GPa',0,'robustness_E_GPa',0, ...
    'sigma_allow_MPa',0,'frequency_scale',0,'wrbm_scale',0,'pulse_duration_s',0,'step_duration_s',0),1,5);
for k=1:5
    c = config.conditions(k);
    ratio = c.E_robustness_GPa/c.E_nominal_GPa;
    schedule(k) = struct('mach',c.mach,'nominal_E_GPa',c.E_nominal_GPa, ...
        'robustness_E_GPa',c.E_robustness_GPa,'sigma_allow_MPa',c.sigma_allow_nominal_MPa, ...
        'frequency_scale',sqrt(ratio),'wrbm_scale',ratio, ...
        'pulse_duration_s',15+5*double(c.mach>=8),'step_duration_s',10+5*double(c.mach>=8));
end
summary = struct('schema','ch5_v2_eval_v1','stage',stage,'command_shape','pulse', ...
    'budget',64,'controllers',controllers,'thermal_schedule',schedule, ...
    'appendix',appendix,'rows',{{}},'ranking',[],'complete',false);
if options.ContractOnly
    summary.status = 'CONTRACT_ONLY';
    return
end
if options.ReferenceOnly
    assert(~isempty(manifest.cases),'Ch5V2:Readiness','No hardware references to build.');
    refs=cell(1,numel(manifest.cases));
    for j=1:numel(manifest.cases)
        item=manifest.cases(j);
        reference=options.ReferenceBuilder(config,item);
        refs{j}=struct('mach',item.mach,'case_id',item.case_id, ...
            'trim_alpha_deg',rad2deg(reference.rigid.trim_x(1)), ...
            'trim_deg',reference.rigid.trim_deg,'K_A',reference.K_A_mach);
    end
    summary=struct('schema','ch5_v2_rigid_reference_v1','hardware',manifest.cases(1).hardware,'rows',{refs});
    write_summary(outputJson,summary);
    return
end
if stage~="d1-d2"
    normalizationPath=resolve_path(repo,string(config.m2_output_dir));
    normalization=jsondecode(fileread(fullfile(normalizationPath,'results_analysis','eval.json')));
    assert(normalization.complete && isfield(normalization,'normalization'), ...
        'Ch5V2:Normalization','Complete D2 native references required before hardware screening.');
    config.objective.w_ref_m=normalization.normalization.w_ref_m;
    config.objective.M_ref_Nm=normalization.normalization.M_ref_Nm;
end
assert(~isempty(manifest.cases),'Ch5V2:Readiness','No validated native cases.');
options.LogProgress=strlength(outputJson)>0;
checkpointDir="";
if strlength(outputJson)>0
    checkpointDir=fileparts(outputJson);
    if ~isfolder(checkpointDir), mkdir(checkpointDir); end
end
items=manifest.cases;
indices=1:numel(items);
if ~isempty(options.CaseIndices)
    indices=options.CaseIndices;
    assert(all(indices<=numel(items)) && numel(unique(indices))==numel(indices), ...
        'Ch5V2:CaseIndices','Case indices must be unique and inside the manifest.');
end
caseRows=cell(1,numel(indices));
merging=options.MergeExistingOutput && ~isempty(options.CaseIndices) && isfile(outputJson);
existing=struct();
if merging
    existing=jsondecode(fileread(outputJson));
    assert(strcmp(existing.schema,summary.schema) && strcmp(existing.stage,stage) && ...
        isequal(string(existing.controllers(:))',controllers) && existing.appendix==appendix && ...
        existing.budget==summary.budget && strcmp(existing.command_shape,summary.command_shape), ...
        'Ch5V2:Merge','Existing evaluation protocol differs.');
    if stage=="d1-d2"
        assert(isfield(existing,'normalization'),'Ch5V2:Normalization','Frozen D2 scales required for merge.');
        scales=existing.normalization;
        assert(numel(scales.w_ref_m)==5 && numel(scales.M_ref_Nm)==5 && ...
            all(isfinite([scales.w_ref_m(:);scales.M_ref_Nm(:)])) && ...
            all([scales.w_ref_m(:);scales.M_ref_Nm(:)]>0), ...
            'Ch5V2:Normalization','Five positive finite frozen D2 scales required.');
    end
end
for j=1:numel(indices)
    i=indices(j);
    caseRows{j}=evaluate_case(config,items(i),controllers,appendix,options,repo,checkpointDir,i);
end
rows=[caseRows{:}];
if merging
    rows=ch5_rt_v2_merge_rows(existing,rows,items,indices,controllers,appendix);
end
summary.complete = (merging || numel(indices)==numel(items)) && complete_stage(stage,manifest.cases);
summary.status = 'EVALUATED';
if stage=="d1-d2" && summary.complete
    if merging
        summary.normalization=existing.normalization;
    else
    data=[rows{:}];
    baseRows={};
    for mach=[config.conditions.mach]
        eligible=data(string({data.shape})=="M00_ref_S" & [data.mach]==mach & ...
            string({data.thermal_profile})=="T177_2024T3" & [data.zeta_s]==0 & ...
            string({data.command_shape})=="pulse" & [data.stable] & ...
            isfinite([data.reference_tip_rms_m]) & [data.reference_tip_rms_m]>0 & ...
            isfinite([data.reference_wrbm_rms_Nm]) & [data.reference_wrbm_rms_Nm]>0);
        assert(~isempty(eligible),'Ch5V2:Normalization','No stationary native M00 reference at Mach %g.',mach);
        % Fixed lineage order selects a finite stationary scale, independent of D3 outcomes.
        baseRows{end+1}=eligible(1); %#ok<AGROW>
    end
    baseRows=[baseRows{:}];
    summary.normalization=struct('w_ref_m',[baseRows.reference_tip_rms_m], ...
        'M_ref_Nm',[baseRows.reference_wrbm_rms_Nm],'controllers',string({baseRows.controller}), ...
        'source','D2 M00 nominal zeta=0 pulse; first stationary controller in fixed C1..C5a order');
    end
    config.objective.w_ref_m=summary.normalization.w_ref_m;
    config.objective.M_ref_Nm=summary.normalization.M_ref_Nm;
    rows=cellfun(@(record) apply_structural_objective(config,record),rows,UniformOutput=false);
elseif stage~="d1-d2" && summary.complete
    summary.ranking = aggregate_ranking(config,rows,stage);
end
summary.rows=rows;
write_summary(outputJson,summary);
end

function rows=evaluate_case(config,item,controllers,appendix,options,repo,checkpointDir,index)
checkpoint="";
checkpointKey=struct();
if strlength(checkpointDir)>0
    checkpoint=fullfile(checkpointDir,sprintf('eval_case_%03d.mat',index));
    protocol=rmfield(config,intersect(fieldnames(config),{'solver_enabled','remote','_config_path'}));
    source=dir(mfilename('fullpath')+".m");
    inputs=struct();
    for name=["packet_path","stress_path","modal_path"]
        if strlength(string(item.(name)))>0
            info=dir(resolve_path(repo,string(item.(name))));
            inputs.(name)=struct('bytes',{info.bytes},'datenum',{info.datenum});
        end
    end
    checkpointKey=struct('protocol',protocol,'item',item,'inputs',inputs, ...
        'controllers',controllers,'appendix',appendix,'source_bytes',source.bytes, ...
        'source_datenum',source.datenum,'evaluator',func2str(options.Evaluator), ...
        'reference_builder',func2str(options.ReferenceBuilder));
    if options.Resume && isfile(checkpoint)
        loaded=load(checkpoint,'checkpointKey','rows');
        if isequaln(loaded.checkpointKey,checkpointKey)
            rows=loaded.rows;
            fprintf('CH5_V2 RESUME %s Ma=%g rows=%d\n',item.case_id,item.mach,numel(rows));
            return
        end
    end
end
rows={};
k = find([config.conditions.mach]==item.mach);
assert(isscalar(k),'Ch5V2:Mach','Unknown Mach.');
c = config.conditions(k);
base = load(resolve_path(repo,string(item.packet_path)));
stress = load(resolve_path(repo,string(item.stress_path)));
reference = options.ReferenceBuilder(config,item);
assert(base.native_basis_valid && base.wrbm_native_valid,'Ch5V2:Native','Native basis and WRBM must pass.');
for label=controllers
    timer=tic;
    if options.LogProgress, fprintf('CH5_V2 START %s Ma=%g %s\n',item.case_id,item.mach,label); end
    nominal = scale_packet(base,c.E_nominal_GPa);
    ref = reference;
    ref.condition = c;
    ref.condition.E_GPa = c.E_nominal_GPa;
    weights = reshape(double(ref.weights),1,8);
    filter = [.5 -6];
    tuneCount = 0;
    if ~any(label==["C1","C2"])
        mode = controller_mode(label);
        evaluate = @(w,f,s) options.Evaluator(ref,nominal,label,w,f,0,stress, ...
            Stage=s,Full=false,FastBTT=true,CommandShape="pulse");
        tuned = ch5_rt_retune_xc(evaluate,weights,Budget=64,Filter=label~="C3",Mode=mode);
        weights = tuned.best.weights;
        filter = tuned.best.filter;
        tuneCount = tuned.budget;
    end
    for layer=["T177_2024T3","r_E_robustness"]
        modulus = c.E_nominal_GPa;
        if layer=="r_E_robustness", modulus = c.E_robustness_GPa; end
        packet = scale_packet(base,modulus);
        current = ref;
        current.condition.E_GPa = modulus;
        current.condition.sigma_allow_MPa = c.sigma_allow_nominal_MPa;
        for zeta=[0 .01]
            commands = "pulse";
            if appendix, commands = ["pulse","step"]; end
            for command=commands
                result = options.Evaluator(current,packet,label,weights,filter,zeta,stress, ...
                    Stage=3,Full=true,CommandShape=command);
                record = compact_record(config,item,current,packet,result,label,layer,zeta,command,weights,filter);
                record.tuning_candidates = tuneCount;
                record.controller_reused = layer~="T177_2024T3" || zeta~=0 || command~="pulse";
                rows{end+1} = record; %#ok<AGROW>
            end
        end
    end
    if options.LogProgress
        fprintf('CH5_V2 DONE %s Ma=%g %s rows=%d elapsed_s=%.2f\n',item.case_id,item.mach,label,numel(rows),toc(timer));
    end
end
if strlength(checkpoint)>0
    temporary=checkpoint+".tmp.mat";
    save(temporary,'checkpointKey','rows');
    movefile(temporary,checkpoint,'f');
end
end

function write_summary(outputJson,summary)
if strlength(outputJson)>0
    folder = fileparts(outputJson);
    if ~isfolder(folder), mkdir(folder); end
    encoded=jsonencode(summary,PrettyPrint=true,ConvertInfAndNaN=true);
    temporary=outputJson+".tmp";
    fid = fopen(temporary,'w','n','UTF-8');
    assert(fid>=0,'Ch5V2:Output','Cannot open output.');
    cleanup = onCleanup(@() fclose(fid));
    fprintf(fid,'%s\n',encoded);
    clear cleanup
    movefile(temporary,outputJson,'f');
end
end

function packet = scale_packet(base,modulus)
assert(isfinite(base.E_GPa) && base.E_GPa>0,'Ch5V2:Thermal','Packet E_GPa must be positive.');
packet = base;
ratio = modulus/double(base.E_GPa);
packet.E_GPa = modulus;
packet.frequency_Hz = double(base.frequency_Hz)*sqrt(ratio);
packet.wrbm_Nm = double(base.wrbm_Nm)*ratio;
end

function mode = controller_mode(label)
switch label
    case "C3", mode = "m2_legacy";
    case "C4", mode = "m3_enhanced";
    case "C4p", mode = "c4p_decoupled";
    case "C5a", mode = "c5a_2dof_mimo";
    case "C5b", mode = "c5b_kalman_lqg";
    otherwise, error('Ch5V2:Controller','Unknown controller.');
end
end

function reference = v2_reference(config,item)
handoff = jsondecode(fileread(config.handoff));
shape = string(item.shape);
key = 'M00_ref_on_S';
if shape=="PF_S_star", key='P_F_S_star_knee'; end
if startsWith(shape,"PM_"), key='P_M_S_star_knee'; end
seeds = handoff.strategies.(key).per_mach;
k = find([config.conditions.mach]==item.mach);
seed = seeds(k);
xm = [seed.x_m.m_wing_SF_deg seed.x_m.m_wing_TW_deg seed.x_m.m_wing_HL];
hardware = item.hardware;
surrogate = load(config.static_surrogate);
assert(isfield(surrogate,'symmetrized_v2') && surrogate.symmetrized_v2==1, ...
    'Ch5V2:Surrogate','Require symmetric v2 static surrogate.');
% Explicit Surrogate prevents the shared builder from loading the legacy path.
model=load(fullfile(config.ch4_root,'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat'),'model');
source="surrogate"; native=[]; configName="";
if shape~="M00_ref_S"
    nativeInput=jsondecode(fileread(fullfile(fileparts(config.piston_calibration),'step9_stage_b_matlab_input.json')));
    native=nativeInput.cases;
    source="native_fluent";
    configName=shape;
end
entries = ch5_rt_build_reference(config,Hardware=hardware,SeedEntries=seed, ...
    X_m=xm,MachIndices=k,AeroSource=source,NativeCases=native,NativeConfigName=configName, ...
    Ch3Model=model.model,TrimMode="multistart",StaticOverlay="ch4_surrogate", ...
    Surrogate=surrogate,SetupScratch=false, ...
    RequireModal=true,ModalBasisPath=resolve_path(config.ch4_root,string(item.modal_path)),RequireReferenceLD=true);
e = entries{1};
reference = struct('case_name',item.case_id,'mach',item.mach,'rigid',e.rigid, ...
    'weights',reshape(seed.weights,1,8),'K',seed.K_3_by_8,'condition',e.condition, ...
    'static_P',e.static_P,'static_metrics',e.static_metrics,'K_A_mach',e.K_A_mach);
reference.ma12_fq_opts = struct();
if isfield(config,'flight_quality_overrides') && isfield(config.flight_quality_overrides,'ma12')
    reference.ma12_fq_opts = config.flight_quality_overrides.ma12;
end
end

function record = compact_record(config,item,reference,packet,res,label,layer,zeta,command,weights,filter)
record = struct('candidate_id',item.candidate_id,'case_id',item.case_id,'shape',item.shape, ...
    'mach',item.mach,'controller',label,'thermal_profile',layer,'zeta_s',zeta, ...
    'command_shape',command,'E_GPa',packet.E_GPa,'sigma_allow_MPa',reference.condition.sigma_allow_MPa, ...
    'weights',weights,'filter_parameters',filter,'pass',logical(res.pass), ...
    'stable',false,'sigma_max',NaN,'failed_gates',{{}},'J_S_D',NaN,'J_C',NaN, ...
    'maneuver_tip_rms_m',NaN,'gm_min_dB',NaN,'pm_min_deg',NaN,'L_peak_el_dB',NaN,'stress_ratio',NaN, ...
    'qF_over_qnom',NaN,'modal_damping_min',NaN,'pitch_t90_s',NaN,'roll_t90_s',NaN, ...
    'pitch_overshoot_pct',NaN,'roll_overshoot_pct',NaN,'roll_end_error_pct',NaN, ...
    'reference_tip_rms_m',NaN,'reference_wrbm_rms_Nm',NaN, ...
    'bare_mass_kg',item.hardware.bare_mass_kg,'structure',structure_name(config,item.candidate_id), ...
    'x_w_m',item.hardware.x_w_m,'f1_Hz',min(packet.frequency_Hz), ...
    'K_A',reference.K_A_mach,'frequency_Hz',reshape(packet.frequency_Hz,1,[]));
if isfield(res,'sigma_max')
    record.sigma_max=res.sigma_max;
    record.stable=isfinite(res.sigma_max) && res.sigma_max<0;
end
if isfield(res,'failed_gates'), record.failed_gates=res.failed_gates; end
if isfield(res,'J_C'), record.J_C=res.J_C; end
if isfield(res,'pressure') && isfield(res.pressure,'qF_lower_ratio') && ~isempty(res.pressure.qF_lower_ratio)
    ratios=res.pressure.qF_lower_ratio;
    record.qF_over_qnom=ratios(min(2,numel(ratios)));
end
if isfield(res,'modal_closed') && isfield(res.modal_closed,'zeta') && ~isempty(res.modal_closed.zeta)
    record.modal_damping_min=min(res.modal_closed.zeta,[],'all');
end
if isfield(res,'flight_quality')
    for key=["pitch_t90_s","roll_t90_s","pitch_overshoot_pct","roll_overshoot_pct","roll_end_error_pct"]
        if isfield(res.flight_quality,key), record.(key)=res.flight_quality.(key); end
    end
end
if isfield(res,'GM_dB') && ~isempty(res.GM_dB), record.gm_min_dB=min(res.GM_dB,[],'all'); end
if isfield(res,'PM_deg') && ~isempty(res.PM_deg), record.pm_min_deg=min(res.PM_deg,[],'all'); end
if isfield(res,'L_peak_el_dB') && ~isempty(res.L_peak_el_dB), record.L_peak_el_dB=max(res.L_peak_el_dB,[],'all'); end
if isfield(res,'stress_ratio') && ~isempty(res.stress_ratio), record.stress_ratio=max(res.stress_ratio,[],'all'); end
if isfield(res,'maneuver') && isfield(res.maneuver,'tip_rms_m') && ~isempty(res.maneuver.tip_rms_m)
    record.maneuver_tip_rms_m=max(res.maneuver.tip_rms_m,[],'all');
end
if isfield(res,'gust')
    if isfield(res.gust,'tip_rms_m') && ~isempty(res.gust.tip_rms_m)
        record.reference_tip_rms_m=max(res.gust.tip_rms_m,[],'all');
    end
    if isfield(res.gust,'wrbm_rms_Nm') && ~isempty(res.gust.wrbm_rms_Nm)
        record.reference_wrbm_rms_Nm=max(res.gust.wrbm_rms_Nm,[],'all');
    end
    if isfield(res.gust,'stress_ratio') && ~isempty(res.gust.stress_ratio)
        record.stress_ratio=max(res.gust.stress_ratio,[],'all');
    end
end
if isfield(config.objective,'w_ref_m') && isfield(config.objective,'M_ref_Nm')
    record=apply_structural_objective(config,record);
end
end

function record=apply_structural_objective(config,record)
record.J_S_D=NaN;
values=[record.maneuver_tip_rms_m,record.reference_tip_rms_m,record.reference_wrbm_rms_Nm];
if numel(values)==3 && all(isfinite(values))
    k=find([config.conditions.mach]==record.mach);
    wref=config.objective.w_ref_m(k); mref=config.objective.M_ref_Nm(k);
    assert(isfinite(wref) && isfinite(mref) && wref>0 && mref>0, ...
        'Ch5V2:Normalization','Positive native D2 references required.');
    record.J_S_D=config.objective.omega_m*record.maneuver_tip_rms_m/wref+ ...
        config.objective.omega_g*(config.objective.gamma_M*record.reference_wrbm_rms_Nm/mref+ ...
        config.objective.gamma_w*record.reference_tip_rms_m/wref);
end
end

function name=structure_name(config,id)
idx=find(strcmp({config.hardware.candidates.id},id));
assert(isscalar(idx),'Ch5V2:Candidate','Unknown hardware candidate.');
name=config.hardware.candidates(idx).structure;
end

function ranking=aggregate_ranking(config,rows,stage)
data=[rows{:}];
ids=unique(string({data.candidate_id}),'stable');
ranking={};
for id=ids
    own=data(string({data.candidate_id})==id & string({data.controller})=="C5a" & ...
        string({data.command_shape})=="pulse");
    nom=own(string({own.thermal_profile})=="T177_2024T3" & [own.zeta_s]==0);
    rob=own(string({own.thermal_profile})=="r_E_robustness" & [own.zeta_s]==0);
    sen=own(string({own.thermal_profile})=="T177_2024T3" & [own.zeta_s]==.01);
    requireCount=5;
    if stage=="d3-stage-b", requireCount=10; end
    complete=numel(nom)==requireCount && numel(rob)==requireCount && numel(sen)==requireCount;
    feasible=zeros(1,3);
    for k=1:5
        mach=config.conditions(k).mach;
        n=nom([nom.mach]==mach); r=rob([rob.mach]==mach); s=sen([sen.mach]==mach);
        feasible=feasible+[~isempty(n)&&all([n.pass]),~isempty(r)&&all([r.pass]&[r.stable]),~isempty(s)&&all([s.pass])];
    end
    weights=config.objective.w_k(:);
    jsd=NaN; jc=NaN; ka=NaN;
    if complete
        jsd=sum(weights.*arrayfun(@(m) max([nom([nom.mach]==m).J_S_D]),[config.conditions.mach])');
        jc=sum(weights.*arrayfun(@(m) max([nom([nom.mach]==m).J_C]),[config.conditions.mach])');
        ka=sum(weights.*arrayfun(@(m) min([nom([nom.mach]==m).K_A]),[config.conditions.mach])');
    end
    byGeometry=struct();
    shapes=unique(string({nom.shape}));
    for shape=shapes
        group=nom(string({nom.shape})==shape);
        [~,order]=sort([group.mach]); group=group(order);
        if numel(group)==5, byGeometry.(shape)=sum(weights.*[group.K_A]'); end
    end
    ranking{end+1}=struct('candidate_id',id,'complete',complete, ...
        'nominal_feasible_count',feasible(1),'robustness_stable_feasible_count',feasible(2), ...
        'sensitivity_feasible_count',feasible(3),'J_S_D',jsd,'J_C',jc, ...
        'bare_mass_kg',own(1).bare_mass_kg,'K_A',ka,'K_A_by_geometry',byGeometry,'f1_Hz',min([nom.f1_Hz]), ...
        'x_w_m',own(1).x_w_m,'structure',own(1).structure); %#ok<AGROW>
end
ranking=[ranking{:}];
end

function complete=complete_stage(stage,cases)
expected=60;
if stage=="d1-d2", expected=15; end
if stage=="d3-stage-b", expected=20; end
keys=string({cases.case_id})+"@"+string([cases.mach]);
complete=numel(keys)==expected && numel(unique(keys))==expected;
if stage=="d1-d2" && complete
    machs=[.6 1.4 4 8 12];
    for k=1:5
        tag=replace(sprintf('%.1f',machs(k)),'.','p');
        names=["M00_ref_S","PF_S_star","PM_S_star_Ma"+tag];
        actual=string({cases([cases.mach]==machs(k)).shape});
        complete=complete && isequal(sort(actual),sort(names));
    end
end
end

function value=resolve_path(repo,value)
value=replace(string(value),"\","/");
if ~ispc && ~isempty(regexp(value,'^[A-Za-z]:/','once'))
    token=strfind(value,"/output/");
    assert(~isempty(token),'Ch5V2:Path','Remote rebasing requires a repository output path.');
    value=fullfile(repo,extractAfter(value,token(1)));
end
if ~ispc
    markers=["output/MA37B_RT_Ch5_ASE_v2","output/MA37B_RT_Ch4_Static_Aeroelastic_v2"];
    profiles=["ch5_v2","ch4_v2"];
    for j=1:2
        marker=markers(j); profile=profiles(j);
        token=strfind(value,marker);
        if ~isempty(token)
            relative=extractAfter(value,token(1)+strlength(marker)-1);
            relative=strip(relative,'left','/');
            value=fullfile(study_root(repo,profile),relative);
            break
        end
    end
end
if ~is_absolute_path(value), value=string(fullfile(repo,value)); end
value=canonical_path(value);
end

function root=study_root(repo,profile)
names=struct('ch5_v2','MA37B_RT_Ch5_ASE_v2','ch4_v2','MA37B_RT_Ch4_Static_Aeroelastic_v2');
localRoot=string(fullfile(repo,'output',names.(profile)));
if ispc || isfolder(localRoot)
    root=localRoot;
else
    cluster=jsondecode(fileread(fullfile(repo,'cluster_nodes.json')));
    node=cluster.nodes.(matlab.lang.makeValidName('6002'));
    root=string(node.remote_roots.(profile));
end
end

function tf=is_absolute_path(p)
p=replace(string(p),"\","/");
tf=startsWith(p,"/") || ~isempty(regexp(p,'^[A-Za-z]:(/|$)','once'));
end

function out=canonical_path(p)
p=replace(string(p),"\","/");
prefix="";
if startsWith(p,"//")
    prefix="//"; p=extractAfter(p,2);
elseif startsWith(p,"/")
    prefix="/"; p=extractAfter(p,1);
elseif ~isempty(regexp(p,'^[A-Za-z]:','once'))
    prefix=extractBefore(p,3)+"/";
    p=extractAfter(p,2);
    if startsWith(p,"/"), p=extractAfter(p,1); end
end
parts=split(p,"/");
stack=strings(0,1);
for i=1:numel(parts)
    part=parts(i);
    if part=="" || part==".", continue; end
    if part==".."
        if ~isempty(stack) && stack(end)~="..", stack(end)=[]; else, stack(end+1,1)=".."; end %#ok<AGROW>
    else
        stack(end+1,1)=part; %#ok<AGROW>
    end
end
out=prefix+strjoin(stack,"/");
if ispc, out=replace(out,"/","\"); end
end

function assert_below(value,root)
value=canonical_path(value);
root=canonical_path(root);
if endsWith(root,filesep), root=extractBefore(root,strlength(root)); end
assert(startsWith(value,root+filesep,IgnoreCase=ispc),'Ch5V2:Output','Output escapes isolated v2 root.');
end

function out = normalize_cases(cells)
if isempty(cells)
    out = struct([]);
    return
end
names = {};
for idx = 1:numel(cells)
    names = union(names, fieldnames(cells{idx}), 'stable');
end
template = cell2struct(repmat({''}, numel(names), 1), names, 1);
out = repmat(template, 1, numel(cells));
for idx = 1:numel(cells)
    entry = cells{idx};
    fn = fieldnames(entry);
    for f = 1:numel(fn)
        out(idx).(fn{f}) = entry.(fn{f});
    end
end
end
