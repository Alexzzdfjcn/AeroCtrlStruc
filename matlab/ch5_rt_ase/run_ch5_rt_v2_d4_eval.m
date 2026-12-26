function summary = run_ch5_rt_v2_d4_eval(configPath, manifestOrPath, outputJson, options)
%RUN_CH5_RT_V2_D4_EVAL Isolated D3_02 precheck / D4 physical evaluation.
% Stage d4: C1_opt (exported as C1), C3/C5a each 64 nominal candidates;
% stage d302-precheck: C4/C4p/C5a and optional pulse/step replay.
% configPath: v2 JSON; manifestOrPath: path or struct, heterogeneous cases allowed.
% outputJson="": checkpoint only; explicit output must be inside the stage root.
% CaseIndices=[]: all; Resume=true: require matching protocol/input/dependencies.
% CollectOnly=true: validate and merge existing checkpoints, never evaluate.
% MergeExistingOutput=false: with CaseIndices and an existing outputJson, true
% replaces selected (case_id,mach) groups and preserves other manifest groups.
% CollectOnly=true can collect only that subset before this lossless merge.
% ReferenceOnly=true: five-Mach offline rigid trim before SOL103, no modal dependency.
% SingleThread=true: maxNumCompThreads(1). Appendix=true applies only to precheck.
% ContractOnly=true: inspect schedule without any file writes or native inputs.
% Evaluator/ReferenceBuilder are offline dependency seams, production defaults physical.
arguments
    configPath (1,1) string
    manifestOrPath
    outputJson (1,1) string = ""
    options.Appendix (1,1) logical = true
    options.ContractOnly (1,1) logical = false
    options.ReferenceOnly (1,1) logical = false
    options.CollectOnly (1,1) logical = false
    options.SingleThread (1,1) logical = true
    options.CaseIndices (1,:) double {mustBeInteger,mustBePositive} = []
    options.Resume (1,1) logical = true
    options.MergeExistingOutput (1,1) logical = false
    options.Evaluator (1,1) function_handle = @ch5_rt_case_evaluate
    options.ReferenceBuilder (1,1) function_handle = @d4_reference
end
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
config=jsondecode(fileread(configPath));
assert(strcmp(config.schema,'ch5_rt_ase_v2'),'Ch5V2:Schema','Require v2 schema.');
if isstruct(manifestOrPath), manifest=manifestOrPath; else, manifest=jsondecode(fileread(manifestOrPath)); end
assert(strcmp(manifest.schema,'ch5_v2_eval_input_v1'),'Ch5V2:Manifest','Invalid manifest.');
if iscell(manifest.cases), manifest.cases=normalize_cases(manifest.cases); end
stage=string(manifest.stage);
assert(any(stage==["d4","d302-precheck"]),'Ch5V2:Stage','Unknown milestone stage.');
root=fullfile(repo,'output/MA37B_RT_Ch5_ASE_v2/m4_morph_coopt');
if stage=="d302-precheck", root=fullfile(repo,'output/MA37B_RT_Ch5_ASE_v2/m3_hardware_screening/stage_b_d302_precheck'); end
if strlength(outputJson)>0, outputJson=resolve_path(repo,outputJson); assert_below(outputJson,root); end
for name=["handoff","source_case","static_surrogate","piston_calibration","m2_output_dir"]
    config.(name)=resolve_path(repo,string(config.(name)));
end
config.ch4_root=repo; config.evaluation_stage=stage; config.reference_only=options.ReferenceOnly;
assert(config.controllers.budget==64 && strcmp(config.command.CommandShape,'pulse'),'Ch5V2:Budget','Frozen pulse / 64 budget required.');
assert(isequal([config.conditions.mach],[.6 1.4 4 8 12]),'Ch5V2:Mach','Five Mach conditions required.');
assert(isequal([config.conditions.E_nominal_GPa],[70 70 59.5 59.5 59.5]) && ...
    isequal([config.conditions.E_GPa],[70 70 59.5 59.5 59.5]) && ...
    isequal([config.conditions.E_robustness_GPa],[70 70 56 35 35]),'Ch5V2:Thermal','Thermal layers changed.');
assert(max(abs([config.conditions.sigma_allow_nominal_MPa]-[233.333333 233.333333 198.333333 198.333333 198.333333]))<1e-8, ...
    'Ch5V2:Thermal','Decoupled strength required.');
assert(max(abs([config.conditions.sigma_allow_MPa]-[config.conditions.sigma_allow_nominal_MPa]))<1e-8, ...
    'Ch5V2:Thermal','Allowable stress must be decoupled from extreme modulus.');
controllers=["C1","C3","C5a"];
if stage=="d302-precheck", controllers=["C4","C4p","C5a"]; end
appendix=options.Appendix && stage=="d302-precheck";
summary=struct('schema','ch5_v2_eval_v1','stage',stage,'controllers',controllers,'budget',64, ...
    'appendix',appendix,'command_shape','pulse','rows',{{}},'complete',false,'status','CONTRACT_ONLY');
if options.ContractOnly, return; end
if options.SingleThread, maxNumCompThreads(1); end
if options.ReferenceOnly
    refs=cell(1,numel(manifest.cases));
    for j=1:numel(refs)
        item=manifest.cases(j); ref=options.ReferenceBuilder(config,item);
        refs{j}=struct('mach',item.mach,'case_id',item.case_id,'trim_alpha_deg',rad2deg(ref.rigid.trim_x(1)), ...
            'trim_deg',ref.rigid.trim_deg,'K_A',ref.K_A_mach,'CL_alpha',ref.CL_alpha,'CL_de',ref.CL_de,'sref_m2',ref.sref_m2);
    end
    summary=struct('schema','ch5_v2_rigid_reference_v1','hardware',manifest.cases(1).hardware,'rows',{refs});
    write_summary(outputJson,summary); return
end
normalization=jsondecode(fileread(fullfile(config.m2_output_dir,'results_analysis/eval.json')));
assert(normalization.complete && isfield(normalization,'normalization'),'Ch5V2:Normalization','Complete D2 normalization required.');
config.objective.w_ref_m=normalization.normalization.w_ref_m;
config.objective.M_ref_Nm=normalization.normalization.M_ref_Nm;
assert(all(isfinite([config.objective.w_ref_m(:);config.objective.M_ref_Nm(:)])) && ...
    numel(config.objective.w_ref_m)==5 && numel(config.objective.M_ref_Nm)==5 && ...
    all([config.objective.w_ref_m(:);config.objective.M_ref_Nm(:)]>0),'Ch5V2:Normalization','Five positive finite D2 scales required.');
assert(~isempty(manifest.cases),'Ch5V2:Readiness','No accepted native conditions.');
indices=1:numel(manifest.cases);
if ~isempty(options.CaseIndices), indices=options.CaseIndices; end
assert(all(indices<=numel(manifest.cases)) && numel(unique(indices))==numel(indices),'Ch5V2:CaseIndices','Unique in-range indices required.');
checkpointDir=fullfile(root,'results_analysis');
if strlength(outputJson)>0, checkpointDir=fileparts(outputJson); end
assert_below(fullfile(checkpointDir,'checkpoint'),root);
if ~isfolder(checkpointDir), mkdir(checkpointDir); end
options.LogProgress=true;
options.Dependencies=dependency_key(config);
caseRows=cell(1,numel(indices));
merging=options.MergeExistingOutput && ~isempty(options.CaseIndices) && isfile(outputJson);
existing=struct();
if merging
    existing=jsondecode(fileread(outputJson));
    assert(strcmp(existing.schema,summary.schema) && strcmp(existing.stage,stage) && ...
        isequal(string(existing.controllers(:))',controllers) && existing.appendix==appendix && ...
        existing.budget==summary.budget && strcmp(existing.command_shape,summary.command_shape), ...
        'Ch5V2:Merge','Existing evaluation protocol differs.');
end
for j=1:numel(indices)
    i=indices(j);
    caseRows{j}=evaluate_case(config,manifest.cases(i),controllers,appendix,options,repo,checkpointDir,i);
end
summary.rows=[caseRows{:}];
if merging
    summary.rows=ch5_rt_v2_merge_rows(existing,summary.rows,manifest.cases,indices,controllers,appendix);
end
summary.complete=(merging || numel(indices)==numel(manifest.cases)) && complete_stage(stage,manifest.cases);
summary.normalization=normalization.normalization;
summary.status='EVALUATED';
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
    for name=["packet_path","stress_path","modal_path","static_path"]
        if isfield(item,name) && strlength(string(item.(name)))>0
            info=dir(resolve_path(repo,string(item.(name))));
            inputs.(name)=struct('bytes',{info.bytes},'datenum',{info.datenum});
        end
    end
    checkpointKey=struct('protocol',protocol,'item',item,'inputs',inputs, ...
        'controllers',controllers,'appendix',appendix,'source_bytes',source.bytes, ...
        'source_datenum',source.datenum,'evaluator',func2str(options.Evaluator), ...
        'reference_builder',func2str(options.ReferenceBuilder),'dependencies',options.Dependencies);
    if options.Resume && isfile(checkpoint)
        loaded=load(checkpoint,'checkpointKey','rows');
        if isequaln(loaded.checkpointKey,checkpointKey)
            rows=loaded.rows;
            fprintf('CH5_V2 RESUME %s Ma=%g rows=%d\n',item.case_id,item.mach,numel(rows));
            return
        end
    end
end
assert(~options.CollectOnly,'Ch5V2:Checkpoint','Missing or stale condition checkpoint %d.',index);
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
    rigid = config.evaluation_stage=="d4" && label=="C1";
    evalLabel=label;
    if rigid, evalLabel="C1_opt"; end
    if rigid
        evaluate = @(w,f,s) rigid_gates(options.Evaluator(ref,nominal,evalLabel,w,f,0,stress, ...
            Stage=s,Full=false,FastBTT=true,CommandShape="pulse"));
        tuned = ch5_rt_retune_xc(evaluate,weights,Budget=64,Filter=false,Mode="m3_enhanced");
        weights = tuned.best.weights;
        filter = tuned.best.filter;
        tuneCount = tuned.budget;
    elseif ~any(label==["C1","C2"])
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
                result = options.Evaluator(current,packet,evalLabel,weights,filter,zeta,stress, ...
                    Stage=3,Full=true,CommandShape=command);
                if rigid
                    result=rigid_gates(result);
                    result.label="C1";
                end
                record = compact_record(config,item,current,packet,result,label,layer,zeta,command,weights,filter);
                record=decorate_record(record,result,current,packet,stress,zeta,item,config);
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

function result=rigid_gates(result)
% Match ch5_rt_d4_margins' rigid exemptions in both tuning and final replay.
failed=string(result.failed_gates);
failed=failed(~startsWith(failed,["elastic_return","damping_mode_"]) & ...
    failed~="pressure" & failed~="modal_tracking");
result.failed_gates=cellstr(failed);
result.L_peak_el_dB=-40;
if ~isfield(result,'sigma_max'), return; end % Stage 1 already tests rigid closed-loop stability.
result.pass=isempty(failed) && isfinite(result.sigma_max) && result.sigma_max<0;
result.score=100*numel(failed)+max(0,result.sigma_max)+ ...
    sum(max(0,6-result.GM_dB),'all')+sum(max(0,45-result.PM_deg),'all')/5;
if isfield(result,'gust') && isfield(result.gust,'tip_rms_m') && isfield(result.gust,'wrbm_rms_Nm')
    result.score=result.score+max(result.gust.tip_rms_m,[],'all')+max(result.gust.wrbm_rms_Nm,[],'all')/1e6;
end
if isfield(result,'flight_quality') && isfield(result.flight_quality,'J_Ck') && ...
        isfield(result.flight_quality,'quality_violation')
    quality=result.flight_quality;
    if isfinite(quality.J_Ck)
        result.score=result.score+quality.J_Ck+min(50,2*log1p(max(0,quality.quality_violation)));
    else
        result.score=result.score+1e4;
    end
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

function reference=d4_reference(config,item)
repo=config.ch4_root;
handoff=jsondecode(fileread(config.handoff));
k=find([config.conditions.mach]==item.mach);
key='M00_ref_on_S';
if config.evaluation_stage=="d302-precheck" && string(item.shape)=="PF_S_star", key='P_F_S_star_knee'; end
seed=handoff.strategies.(key).per_mach(k);
surrogate=load(config.static_surrogate);
assert(isfield(surrogate,'symmetrized_v2') && surrogate.symmetrized_v2==1,'Ch5V2:Surrogate','Symmetric v2 static surrogate required.');
model=load(fullfile(repo,'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat'),'model');
source="surrogate"; native=[]; name="";
if config.evaluation_stage=="d302-precheck" && string(item.shape)=="PF_S_star"
    data=jsondecode(fileread(fullfile(fileparts(config.piston_calibration),'step9_stage_b_matlab_input.json')));
    native=data.cases; source="native_fluent"; name="PF_S_star";
end
modal="";
if isfield(item,'modal_path'), modal=resolve_path(repo,string(item.modal_path)); end
entries=ch5_rt_build_reference(config,Hardware=item.hardware,SeedEntries=seed,X_m=reshape(item.x_m,1,3), ...
    MachIndices=k,AeroSource=source,NativeCases=native,NativeConfigName=name,Ch3Model=model.model, ...
    TrimMode="multistart",StaticOverlay="ch4_surrogate",Surrogate=surrogate,SetupScratch=false, ...
    RequireModal=~config.reference_only,ModalBasisPath=modal,RequireReferenceLD=true);
e=entries{1};
reference=struct('case_name',item.case_id,'mach',item.mach,'rigid',e.rigid,'weights',reshape(seed.weights,1,8), ...
    'K',seed.K_3_by_8,'condition',e.condition,'static_P',e.static_P,'static_metrics',e.static_metrics, ...
    'eta_delta',e.eta_delta,'K_A_mach',e.K_A_mach,'CL_alpha',e.CL_alpha,'CL_de',e.CL_de,'sref_m2',e.reference(1));
reference.ma12_fq_opts = struct();
if isfield(config,'flight_quality_overrides') && isfield(config.flight_quality_overrides,'ma12')
    reference.ma12_fq_opts = config.flight_quality_overrides.ma12;
end
end

function record=decorate_record(record,res,ref,packet,stress,zeta,item,config)
k=find([config.conditions.mach]==item.mach);
if isfield(item,'static_path') && strlength(string(item.static_path))>0
    native=jsondecode(fileread(resolve_path(config.ch4_root,string(item.static_path))));
else
    native=struct('wrbm_pass',logical(packet.wrbm_native_valid), ...
        'conditions',repmat(struct('stress_p995_Pa',NaN),1,5));
    if isfield(stress,'TrimVM_by_subcase_Pa') && size(stress.TrimVM_by_subcase_Pa,2)>=k
        native.conditions(k).stress_p995_Pa=2.5*max(stress.TrimVM_by_subcase_Pa(:,k));
    end
end
margins=ch5_rt_d4_margins(res,ref,native,k);
for name=string(fieldnames(margins))', record.(name)=margins.(name); end
record.K_A_mach=ref.K_A_mach; record.GLA_percent=NaN;
record.open_loop_wrbm_rms_Nm=NaN;
if isfield(res,'open_loop_wrbm_rms_Nm')
    open=max(res.open_loop_wrbm_rms_Nm,[],'all');
else
    open=open_loop_rms(packet,ref,zeta);
end
record.open_loop_wrbm_rms_Nm=open;
if isfinite(open) && open>0 && isfinite(record.reference_wrbm_rms_Nm)
    record.GLA_percent=100*(1-record.reference_wrbm_rms_Nm/open);
end
record.x_m=reshape(item.x_m,1,3); record.split=item.split;
end

function rmsValue=open_loop_rms(packet,ref,zeta)
% Same-geometry uncontrolled elastic gust response; rigid attitude/actuators held fixed.
model=ch5_rt_parameters(packet,ref.rigid,Zeta=zeta);
keep=[model.idx.eta model.idx.etaDot model.idx.lag model.idx.gust];
A=model.A(keep,keep); Bg=model.Bg(keep,:); C=model.Cwrbm(:,keep);
rmsValue=NaN;
if max(real(eig(A)))>=0, return; end
[tA,tB,tC,tD]=ssdata(ss(tf([sqrt(3)*533.4/model.speed 1], ...
    [(533.4/model.speed)^2 2*533.4/model.speed 1])));
assert(norm(tD)==0);
Pg=lyap(tA,tB*tB'); tC=tC*ref.condition.sigma_w_m_s/sqrt(tC*Pg*tC');
n=size(A,1); AA=[A Bg*tC;zeros(2,n) tA]; BB=[zeros(n,1);tB];
[T,Ab]=balance(AA); Bb=T\BB; Pb=lyap(Ab,Bb*Bb');
residual=norm(Ab*Pb+Pb*Ab'+Bb*Bb','fro')/max(1,norm(Bb*Bb','fro'));
assert(residual<1e-8,'Ch5V2:Lyapunov','Open-loop covariance residual exceeds tolerance.');
P=T*((Pb+Pb')/2)*T'; CC=[C zeros(2,2)];
rmsValue=max(sqrt(max(0,diag(CC*P*CC'))));
end

function key=dependency_key(config)
scripts=dir(fullfile(config.ch4_root,'matlab','**','*.m'));
files=string(fullfile({scripts.folder},{scripts.name}));
files=[files, string(config.handoff),string(config.static_surrogate), ...
    fullfile(fileparts(config.piston_calibration),'step9_stage_b_matlab_input.json'), ...
    fullfile(config.ch4_root,'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat')];
key=cell(1,numel(files));
for j=1:numel(files)
    f=dir(files(j)); key{j}=struct('file',files(j),'bytes',f.bytes,'datenum',f.datenum);
end
end

function complete=complete_stage(stage,cases)
expected=150;
if stage=="d302-precheck", expected=10; end
keys=string({cases.case_id})+"@"+string([cases.mach]);
complete=numel(keys)==expected && numel(unique(keys))==expected;
if ~complete, return; end
shapes=unique(string({cases.shape}));
for shape=shapes
    own=cases(string({cases.shape})==shape);
    complete=complete && isequal(sort([own.mach]),[.6 1.4 4 8 12]);
end
if stage=="d302-precheck"
    complete=complete && isequal(sort(shapes),sort(["M00_ref_S","PF_S_star"]));
else
    train=unique(string({cases(string({cases.split})~="blind").shape}));
    blind=unique(string({cases(string({cases.split})=="blind").shape}));
    complete=complete && numel(train)==26 && numel(blind)==4 && isempty(intersect(train,blind)) && ...
        isequal(sort(blind),["M03","M31","M36","M60"]);
end
end

function value=resolve_path(repo,value)
value=replace(string(value),"\","/");
if ~ispc && ~isempty(regexp(value,'^[A-Za-z]:/','once'))
    token=strfind(value,"/output/");
    assert(~isempty(token),'Ch5V2:Path','Remote input must be repository-relative output.');
    value=extractAfter(value,token(1));
end
if ~is_absolute_path(value), value=string(fullfile(repo,value)); end
value=canonical_path(value);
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
assert(startsWith(value,root+filesep,IgnoreCase=ispc),'Ch5V2:Output','Output escapes milestone stage root.');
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
if all(isfinite([record.maneuver_tip_rms_m,record.reference_tip_rms_m,record.reference_wrbm_rms_Nm]))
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
