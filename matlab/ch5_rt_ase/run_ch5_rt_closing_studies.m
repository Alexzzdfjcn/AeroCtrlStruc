function out = run_ch5_rt_closing_studies(configPath, options)
%RUN_CH5_RT_CLOSING_STUDIES Additive Stage-1 verification on 6002 (zero Nastran re-runs).
arguments
    configPath (1,1) string
    options.Task (1,1) string {mustBeMember(options.Task,["subspace_and_c1opt","d5_c4p_fwd_z0","d5_c4p_fwd_z1","d5_c4p_mid_z0","sstar_fair64_c4","sstar_fair64_c4p","summarize"])} = "summarize"
    options.Budget (1,1) double {mustBePositive,mustBeInteger} = 64
    options.Resume (1,1) logical = true
end
info = dir(configPath);assert(isscalar(info));configPath = string(fullfile(info.folder,info.name));
config = jsondecode(fileread(configPath));
scratchRoot = strrep(char(config.local_scratch),'\','/');
if ispc
    assert(strcmpi(scratchRoot,'D:/SCRATCH/MA37B_RT_Ch5_ASE'));
else
    assert(strcmp(scratchRoot,'/tmp/panx_ch5_rt_scratch'));
end
scratch = fullfile(config.local_scratch,'tmp');if ~isfolder(scratch), mkdir(scratch);end
setenv('TEMP',scratch);setenv('TMP',scratch);setenv('TMPDIR',scratch);

root = fullfile(fileparts(configPath),'output/MA37B_RT_Ch5_ASE');
m5Root = fullfile(root,'m5_closing_studies');
m5Res = fullfile(m5Root,'results_analysis');
if ~isfolder(m5Root), mkdir(m5Root);end
if ~isfolder(m5Res), mkdir(m5Res);end

if options.Task == "subspace_and_c1opt"
    out = task_subspace_and_c1opt(configPath, config, root, m5Root, m5Res, options.Resume);
elseif options.Task == "d5_c4p_fwd_z0"
    out = task_d5_c4p(configPath, config, root, m5Root, "imu_fwd", 0.0, options.Budget, options.Resume);
elseif options.Task == "d5_c4p_fwd_z1"
    out = task_d5_c4p(configPath, config, root, m5Root, "imu_fwd", 0.01, options.Budget, options.Resume);
elseif options.Task == "d5_c4p_mid_z0"
    out = task_d5_c4p(configPath, config, root, m5Root, "imu_mid", 0.0, options.Budget, options.Resume);
elseif options.Task == "sstar_fair64_c4"
    out = task_sstar_fair64(configPath, config, root, m5Root, "C4", "m3_enhanced", options.Budget, options.Resume);
elseif options.Task == "sstar_fair64_c4p"
    out = task_sstar_fair64(configPath, config, root, m5Root, "C4p", "c4p_decoupled", options.Budget, options.Resume);
else
    out = task_summarize(config, root, m5Root, m5Res);
end
end

function pairs = load_d5_pairs(root)
plan = jsondecode(fileread(fullfile(root,'m4_morph_coopt/results_analysis/d5_backsub_plan.json')));
pairs = {};
for i = 1:numel(plan.shapes)
    s = plan.shapes(i);
    for m = s.machs(:)'
        pairs{end+1} = struct('shape_name',string(s.shape_name),'mach',m,'x_m',s.x_m); %#ok<AGROW>
    end
end
end

function [packet, folder] = load_d5_packet(m4Root, shape, mach)
tag = replace(sprintf('%.1f',mach),'.','p');
if mach <= 4
    leaf = "gaf_sub7_Ma"+tag;
else
    leaf = "piston_Ma"+tag;
end
folder = fullfile(m4Root, shape, leaf);
packet = load(fullfile(folder,'validated_hybrid_packet.mat'));
end

function out = task_subspace_and_c1opt(configPath, config, root, m5Root, m5Res, resume)
pairs = load_d5_pairs(root);
m4Root = fullfile(root,'m4_morph_coopt');
subDir = fullfile(m5Root,'d5_sub7_c4p');if ~isfolder(subDir), mkdir(subDir);end
subspaceRows = cell(numel(pairs)*2,1);idx = 0;
c1optRows = cell(numel(pairs),1);
refsMap = containers.Map();stressMap = containers.Map();nativeMap = containers.Map();
for pIdx = 1:numel(pairs)
    p = pairs{pIdx};
    shape = p.shape_name;mach = p.mach;tag = replace(sprintf('%.1f',mach),'.','p');
    key = char(shape);
    if ~isKey(refsMap,key)
        refsMap(key) = ch5_rt_d4_reference(configPath,shape);
        stressMap(key) = load(fullfile(m4Root,shape,'results_analysis/native_modal_stress.mat'));
        nativeMap(key) = jsondecode(fileread(fullfile(m4Root,shape,'results_analysis/native_static_checks.json')));
    end
    k = find(abs([config.conditions.mach]-mach)<1e-8,1);
    refs = refsMap(key);ref = refs{k};
    [packet,~] = load_d5_packet(m4Root,shape,mach);
    stress = stressMap(key);native = nativeMap(key);

    % 1) Dual-metric subspace MAC on existing C4 (zeta=0 and 1%)
    for zeta = [0 .01]
        idx = idx+1;
        ztag = sprintf('%02d',round(zeta*100));
        c4Mat = fullfile(m4Root,shape,"ase_sub7_Ma"+tag,"C4_zeta"+ztag+"_imu_fwd.mat");
        cached = load(c4Mat,'row');c4Row = cached.row;
        model = ch5_rt_parameters(packet,ref.rigid,Zeta=zeta,IMUStation="imu_fwd");
        cl0 = ch5_rt_closed_loop(model,c4Row.weights);
        [F,~] = ch5_rt_design_filter(cl0.loop,model.frequency_Hz, ...
            LowpassScale=c4Row.filter_parameters(1),NotchTriggerDB=c4Row.filter_parameters(2), ...
            ModalPoles=cl0.modal_open.pole);
        cl = ch5_rt_closed_loop(model,c4Row.weights,Filter=F,Diagnostics=true);
        diag = ch5_rt_modal_subspace_diagnostics(cl);
        diag.shape_name = shape;diag.mach = mach;diag.controller = "C4";diag.zeta_s = zeta;
        diag.original_feasible = logical(c4Row.feasible);
        diag.original_failed_gates = c4Row.failed_gates;
        diag.K_A_mach = c4Row.K_A_mach;diag.J_C = c4Row.J_C;
        diag.J_S_D_component = c4Row.J_S_D_component;diag.GLA_percent = c4Row.GLA_percent;
        diag.non_mac_gates_pass = all(~strcmp(string(c4Row.failed_gates),"modal_tracking")) || ...
            (isscalar(c4Row.failed_gates) && string(c4Row.failed_gates{1})=="modal_tracking");
        if iscell(c4Row.failed_gates)
            nonMac = string(c4Row.failed_gates);
            nonMac = nonMac(nonMac~="modal_tracking");
            diag.non_mac_gates_pass = isempty(nonMac);
        end
        subspaceRows{idx} = diag;
        fprintf('SUBSPACE %s Ma=%g z=%.2f: single=[%.4f %.4f], sub=[%.4f %.4f], cl_ol=%.4f, subPass=%d, nonMac=%d\n', ...
            shape,mach,zeta,diag.min_single_open_mac,diag.min_single_closed_mac, ...
            diag.min_subspace_open_mac,diag.min_subspace_closed_mac,diag.min_cl_ol_mac, ...
            diag.physical_subspace_tracking_pass,diag.non_mac_gates_pass);
    end

    % 2) Adapted rigid baseline C1_opt (32-eval rigid-only LQI search on D3_04)
    c1File = fullfile(subDir,shape+"_Ma"+tag+"_C1_opt_z00.mat");
    if resume && isfile(c1File)
        row = load(c1File,'row').row;
    else
        evRigid = @(x,f,s) ch5_rt_case_evaluate(ref,packet,"C1_opt",x,f,0,stress,Stage=s,FastBTT=true,IMUStation="imu_fwd",CommandShape="pulse");
        tRigid = ch5_rt_retune_xc(evRigid,ref.weights,Budget=32,Filter=false,Mode="m3_enhanced");
        res = ch5_rt_case_evaluate(ref,packet,"C1_opt",tRigid.best.weights,[1 -6],0,stress, ...
            Full=true,IMUStation="imu_fwd",EvaluateStableMetrics=true,CommandShape="pulse");
        row = decorate_d5(res,ref,native,k,config.objective,shape,mach,"C1_opt",0,"imu_fwd");
        row.seed_source = "D3_04_adapted_32";
        row = compact_row(row);
        save(c1File,'row');
    end
    c1optRows{pIdx} = compact_row(row);
    fprintf('C1_OPT %s Ma=%g: pass=%d, J_C=%.4f, J_S_D=%.4f, minPM=%.2f\n', ...
        shape,mach,row.feasible,row.J_C,row.J_S_D_component,min(row.PM_deg));
end
write_json(fullfile(m5Res,'d5_c4_subspace_mac_audit.json'),subspaceRows);
write_json(fullfile(m5Res,'d5_c1_opt_summary.json'),c1optRows);
out = struct('subspace', {subspaceRows}, 'c1_opt', {c1optRows});
end

function out = task_d5_c4p(configPath, config, root, m5Root, imuStation, zeta, budget, resume)
pairs = load_d5_pairs(root);
m4Root = fullfile(root,'m4_morph_coopt');
subDir = fullfile(m5Root,'d5_sub7_c4p');if ~isfolder(subDir), mkdir(subDir);end
c1Cache = {};
c1Json = fullfile(m5Root,'results_analysis/d5_c1_opt_summary.json');
if isfile(c1Json)
    c1Cache = jsondecode(fileread(c1Json));
end
ztag = sprintf('%02d',round(zeta*100));
rows = cell(numel(pairs),1);
refsMap = containers.Map();stressMap = containers.Map();nativeMap = containers.Map();
for pIdx = 1:numel(pairs)
    p = pairs{pIdx};shape = p.shape_name;mach = p.mach;tag = replace(sprintf('%.1f',mach),'.','p');
    key = char(shape);
    if ~isKey(refsMap,key)
        refsMap(key) = ch5_rt_d4_reference(configPath,shape);
        stressMap(key) = load(fullfile(m4Root,shape,'results_analysis/native_modal_stress.mat'));
        nativeMap(key) = jsondecode(fileread(fullfile(m4Root,shape,'results_analysis/native_static_checks.json')));
    end
    k = find(abs([config.conditions.mach]-mach)<1e-8,1);
    refs = refsMap(key);ref = refs{k};
    [packet,~] = load_d5_packet(m4Root,shape,mach);
    stress = stressMap(key);native = nativeMap(key);
    outFile = fullfile(subDir,shape+"_Ma"+tag+"_C4p_z"+ztag+"_"+imuStation+".mat");
    if resume && isfile(outFile)
        loaded = load(outFile,'row');
        if isfield(loaded.row,'c4p_revision') && string(loaded.row.c4p_revision)=="v2_decoupled_64"
            rows{pIdx} = compact_row(loaded.row);
            continue
        end
    end
    seedWeights = ref.weights;
    seedSource = "handoff_seed";
    if mach >= 8 && ~isempty(c1Cache)
        % Use D3_04-adapted rigid seed at Ma>=8 when valid to avoid stale x_w=6.849m gain trap
        for jj = 1:numel(c1Cache)
            entry = c1Cache(jj);
            if iscell(c1Cache), entry = c1Cache{jj}; end
            if string(entry.shape_name)==shape && abs(entry.mach-mach)<1e-8 && ...
                    isfield(entry,'flight_quality') && entry.flight_quality.r1_pass
                seedWeights = entry.weights(:)';
                seedSource = "C1_opt_D3_04_seed";
                break
            end
        end
    end
    ev = @(x,f,s) ch5_rt_case_evaluate(ref,packet,"C4p",x,f,zeta,stress,Stage=s,FastBTT=true,IMUStation=imuStation,CommandShape="pulse");
    tuning = ch5_rt_retune_xc(ev,seedWeights,Budget=budget,Filter=true,Mode="c4p_decoupled");
    res = ch5_rt_case_evaluate(ref,packet,"C4p",tuning.best.weights,tuning.best.filter,zeta,stress, ...
        Full=true,IMUStation=imuStation,EvaluateStableMetrics=true,CommandShape="pulse");
    row = decorate_d5(res,ref,native,k,config.objective,shape,mach,"C4p",zeta,imuStation);
    row.tuning = tuning;row.weights = tuning.best.weights;row.filter_parameters = tuning.best.filter;
    row.seed_source = seedSource;row.c4p_revision = "v2_decoupled_64";
    % Reconstruct cl briefly for dual-metric modal subspace audit
    model = ch5_rt_parameters(packet,ref.rigid,Zeta=zeta,IMUStation=imuStation);
    cl0 = ch5_rt_closed_loop(model,row.weights);
    fp = row.filter_parameters(:)';
    [F,~] = ch5_rt_design_filter(cl0.loop,model.frequency_Hz,Decoupled=true, ...
        LowpassScale=fp(1),LowpassScaleLat=fp(2),LowpassScaleRud=fp(3),NotchTriggerDB=fp(4),ModalPoles=cl0.modal_open.pole);
    cl = ch5_rt_closed_loop(model,row.weights,Filter=F,Diagnostics=true);
    diag = ch5_rt_modal_subspace_diagnostics(cl);
    row.subspace_diag = diag;
    nonMac = string(row.failed_gates);nonMac = nonMac(nonMac~="modal_tracking");
    row.feasible_subspace_mac = isempty(nonMac) && diag.physical_subspace_tracking_pass;
    row = compact_row(row);
    save(outFile,'row');
    write_json(replace(outFile,'.mat','.json'),row);
    rows{pIdx} = row;
    fprintf('C4p [%s z=%.2f] %s Ma=%g: pass=%d, subPass=%d, minPM=%.2f, Lpk=%.2f, drPitch=%.4f, rT90=%.2f, J_S_D=%.4f, GLA=%.1f%%\n', ...
        imuStation,zeta,shape,mach,row.feasible,row.feasible_subspace_mac, ...
        min(row.PM_deg),row.L_peak_el_dB,row.flight_quality.pitch_dr_peak_deg, ...
        row.flight_quality.roll_t90_s,row.J_S_D_component,row.GLA_percent);
end
stem = "d5_c4p_"+imuStation+"_z"+ztag;
write_json(fullfile(m5Root,'results_analysis',stem+".json"),rows);
out = rows;
end

function out = task_sstar_fair64(configPath, config, ~, m5Root, ctrlLabel, modeName, budget, resume)
m2Root = fullfile(fileparts(configPath),config.m2_output_dir);
refs = ch5_rt_inherited_reference(configPath);
dirOut = fullfile(m5Root,'sstar_fair64');if ~isfolder(dirOut), mkdir(dirOut);end
rows = cell(3,5);
for sIdx = 1:3
    for k = 1:5
        ref = refs{sIdx,k};
        tag = replace(sprintf('%.1f',ref.mach),'.','p');
        if ref.mach <= 4
            folder = fullfile(m2Root,ref.case_name,"gaf_sub"+config.aero.subdivision+"_Ma"+tag);
        else
            folder = fullfile(m2Root,ref.case_name,"piston_Ma"+tag);
        end
        packet = load(fullfile(folder,'validated_hybrid_packet.mat'));
        stress = load(fullfile(m2Root,ref.case_name,'results_analysis/native_modal_stress.mat'));
        outFile = fullfile(dirOut,ref.case_name+"_Ma"+tag+"_"+ctrlLabel+"_b"+budget+".mat");
        if resume && isfile(outFile)
            loaded = load(outFile,'row');
            if isfield(loaded.row,'fair64_revision') && string(loaded.row.fair64_revision)=="v1_fair64"
                rows{sIdx,k} = compact_row(loaded.row);
                continue
            end
        end
        ev = @(x,f,s) ch5_rt_case_evaluate(ref,packet,ctrlLabel,x,f,0,stress,Stage=s,FastBTT=true,IMUStation="imu_fwd",CommandShape="pulse");
        tuning = ch5_rt_retune_xc(ev,ref.weights,Budget=budget,Filter=true,Mode=modeName);
        res = ch5_rt_case_evaluate(ref,packet,ctrlLabel,tuning.best.weights,tuning.best.filter,0,stress, ...
            Full=true,IMUStation="imu_fwd",EvaluateStableMetrics=true,CommandShape="pulse");
        res.strategy = ref.strategy;res.case_name = ref.case_name;
        res.budget = budget;res.mode = modeName;
        res.weights = tuning.best.weights;res.filter_parameters = tuning.best.filter;
        res.tuning = tuning;res.fair64_revision = "v1_fair64";
        res.GLA_percent = NaN;res.J_S_D_component = NaN;
        if isfield(res,'gust') && isfield(res.gust,'wrbm_rms_Nm') && isfield(res,'maneuver')
            res.GLA_percent = 100*(1-max(res.gust.wrbm_rms_Nm)/config.objective.M_ref_Nm(k));
            res.J_S_D_component = config.objective.omega_m*res.maneuver.tip_rms_m/config.objective.w_ref_m(k)+ ...
                config.objective.omega_g*(config.objective.gamma_M*max(res.gust.wrbm_rms_Nm)/config.objective.M_ref_Nm(k)+ ...
                config.objective.gamma_w*max(res.gust.tip_rms_m)/config.objective.w_ref_m(k));
        end
        row = compact_row(res);
        save(outFile,'row');
        rows{sIdx,k} = row;
        fprintf('SSTAR_FAIR64 [%s b=%d] %s Ma=%g: pass=%d, sigma=%.4f, minPM=%.2f, Lpk=%.2f, J_C=%.4f, J_S_D=%.4f, GLA=%.1f%%\n', ...
            ctrlLabel,budget,ref.case_name,ref.mach,row.feasible,row.sigma_max,min(row.PM_deg),row.L_peak_el_dB, ...
            row.J_C,row.J_S_D_component,row.GLA_percent);
    end
end
write_json(fullfile(m5Root,'results_analysis',"sstar_fair64_"+ctrlLabel+".json"),rows);
out = rows;
end

function out = task_summarize(config, ~, ~, m5Res)
wk = config.objective.w_k(:);
subAudit = [];
if isfile(fullfile(m5Res,'d5_c4_subspace_mac_audit.json'))
    subAudit = jsondecode(fileread(fullfile(m5Res,'d5_c4_subspace_mac_audit.json')));
end
c1Opt = [];
if isfile(fullfile(m5Res,'d5_c1_opt_summary.json'))
    c1Opt = jsondecode(fileread(fullfile(m5Res,'d5_c1_opt_summary.json')));
end
c4pFwd0 = [];
if isfile(fullfile(m5Res,'d5_c4p_imu_fwd_z00.json'))
    c4pFwd0 = jsondecode(fileread(fullfile(m5Res,'d5_c4p_imu_fwd_z00.json')));
end
c4pFwd1 = [];
if isfile(fullfile(m5Res,'d5_c4p_imu_fwd_z01.json'))
    c4pFwd1 = jsondecode(fileread(fullfile(m5Res,'d5_c4p_imu_fwd_z01.json')));
end
c4pMid0 = [];
if isfile(fullfile(m5Res,'d5_c4p_imu_mid_z00.json'))
    c4pMid0 = jsondecode(fileread(fullfile(m5Res,'d5_c4p_imu_mid_z00.json')));
end
sC4 = [];
if isfile(fullfile(m5Res,'sstar_fair64_C4.json'))
    sC4 = jsondecode(fileread(fullfile(m5Res,'sstar_fair64_C4.json')));
end
sC4p = [];
if isfile(fullfile(m5Res,'sstar_fair64_C4p.json'))
    sC4p = jsondecode(fileread(fullfile(m5Res,'sstar_fair64_C4p.json')));
end

agg = struct();
if ~isempty(c4pFwd0)
    agg.d5_c4p_fwd_z00 = aggregate_d5(c4pFwd0, wk);
end
if ~isempty(c4pFwd1)
    agg.d5_c4p_fwd_z01 = aggregate_d5(c4pFwd1, wk);
end
if ~isempty(c4pMid0)
    agg.d5_c4p_mid_z00 = aggregate_d5(c4pMid0, wk);
end
if ~isempty(sC4)
    agg.sstar_fair64_C4 = aggregate_sstar(sC4, wk);
end
if ~isempty(sC4p)
    agg.sstar_fair64_C4p = aggregate_sstar(sC4p, wk);
end

out = struct('aggregates',agg,'subspace_audit_count',numel(subAudit),'c1_opt_count',numel(c1Opt));
write_json(fullfile(m5Res,'d5_c4p_and_subspace_summary.json'),out);
end

function res = aggregate_d5(rows, wk)
if iscell(rows), rows = [rows{:}]; end
pfRows = rows(arrayfun(@(r) string(r.shape_name)=="PF_D_star", rows));
pmRows = rows(arrayfun(@(r) startsWith(string(r.shape_name),"PM_D_star"), rows));
res = struct();
if numel(pfRows)==5
    [~,ord] = sort([pfRows.mach]);pfRows = pfRows(ord);
    res.PF = struct('K_A',sum(wk.*reshape([pfRows.K_A_mach],[],1)), ...
        'J_C',sum(wk.*reshape([pfRows.J_C],[],1)), ...
        'J_S_D',sum(wk.*reshape([pfRows.J_S_D_component],[],1)), ...
        'feasible_count',sum([pfRows.feasible]), ...
        'feasible_subspace_count',sum([pfRows.feasible_subspace_mac]));
end
if numel(pmRows)==5
    [~,ord] = sort([pmRows.mach]);pmRows = pmRows(ord);
    res.PM = struct('K_A',sum(wk.*reshape([pmRows.K_A_mach],[],1)), ...
        'J_C',sum(wk.*reshape([pmRows.J_C],[],1)), ...
        'J_S_D',sum(wk.*reshape([pmRows.J_S_D_component],[],1)), ...
        'feasible_count',sum([pmRows.feasible]), ...
        'feasible_subspace_count',sum([pmRows.feasible_subspace_mac]));
end
res.total_feasible = sum([rows.feasible]);
res.total_feasible_subspace = sum([rows.feasible_subspace_mac]);
res.total_evaluated = numel(rows);
end

function res = aggregate_sstar(rows, wk)
names = ["M00_ref_S","PF_S_star","PM_S_star"];
res = struct();
for s = 1:3
    sub = rows(s,:);
    if iscell(sub), sub = [sub{:}]; end
    res.(names(s)) = struct('feasible_count',sum([sub.feasible]), ...
        'stable_count',sum([sub.sigma_max]<0), ...
        'J_C',sum(wk.*reshape([sub.J_C],[],1)), ...
        'J_S_D',sum(wk.*reshape([sub.J_S_D_component],[],1)));
end
end

function row = decorate_d5(result,ref,native,k,objective,shape,mach,label,zeta,imuStation)
failed = result.failed_gates;
if ~native.wrbm_pass, failed{end+1} = 'native_wrbm';end
if ~native.conditions(k).pass_gate, failed{end+1} = 'native_2p5g_strength';end
if min(ref.eta_delta)<.6, failed{end+1} = 'static_efficiency';end
result.failed_gates = unique(failed,'stable');
result.feasible = result.pass && isempty(failed);
result.stress_p995_Pa = native.conditions(k).stress_p995_Pa;
margins = ch5_rt_d4_margins(result,ref,native,k);
names = fieldnames(margins);
for j = 1:numel(names), result.(names{j}) = margins.(names{j});end
result.GLA_percent = NaN;result.J_S_D_component = NaN;
if isfield(result,'gust') && isfield(result.gust,'wrbm_rms_Nm') && isfield(result,'maneuver')
    result.GLA_percent = 100*(1-max(result.gust.wrbm_rms_Nm)/objective.M_ref_Nm(k));
    result.J_S_D_component = objective.omega_m*result.maneuver.tip_rms_m/objective.w_ref_m(k)+ ...
        objective.omega_g*(objective.gamma_M*max(result.gust.wrbm_rms_Nm)/objective.M_ref_Nm(k)+ ...
        objective.gamma_w*max(result.gust.tip_rms_m)/objective.w_ref_m(k));
end
row = struct('shape_name',shape,'mach',mach,'controller',label,'zeta_s',zeta,'imu_station',imuStation);
fn = fieldnames(result);
for j = 1:numel(fn), row.(fn{j}) = result.(fn{j});end
row.K_A_mach = ref.K_A_mach;row.L_over_D = ref.L_over_D;
end

function row = compact_row(row)
for name = ["maneuver","discrete_gust"]
    if isfield(row,name) && isstruct(row.(name)) && isfield(row.(name),'cases')
        for k = 1:numel(row.(name).cases)
            if isfield(row.(name).cases{k},'time_s')
                row.(name).cases{k} = rmfield(row.(name).cases{k},{'time_s','state'});
            end
        end
    end
end
end

function value = json_safe(value)
if isstruct(value)
    names = fieldnames(value);
    for j = 1:numel(value)
        for k = 1:numel(names), value(j).(names{k}) = json_safe(value(j).(names{k}));end
    end
elseif iscell(value)
    value = cellfun(@json_safe,value,UniformOutput=false);
elseif isnumeric(value) && ~isreal(value)
    value = struct('real',real(value),'imag',imag(value));
end
end

function write_json(path,value)
fid = fopen(path,'w','n','UTF-8');assert(fid>=0);cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(json_safe(value),PrettyPrint=true));
end
