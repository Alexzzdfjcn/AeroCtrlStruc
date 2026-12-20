function study = run_ch5_rt_d3_screening(configPath,options)
%RUN_CH5_RT_D3_SCREENING Fair C4 hardware screening with native model gates.
arguments
    configPath (1,1) string
    options.Candidates (1,:) string = compose("D3_%02d",1:10)
    options.Geom (1,1) string {mustBeMember(options.Geom,["M00","PF_S_star"])} = "M00"
    options.Subdivision (1,1) double {mustBeMember(options.Subdivision,[4 7])} = 4
    options.Budget (1,1) double {mustBePositive,mustBeInteger} = 64
    options.Mode (1,1) string {mustBeMember(options.Mode,["m2_legacy","m3_enhanced"])} = "m3_enhanced"
    options.Resume (1,1) logical = true
    options.Dampings (1,:) double {mustBeMember(options.Dampings,[0 .01])} = [0 .01]
end
info = dir(configPath);assert(isscalar(info));configPath = string(fullfile(info.folder,info.name));
config = jsondecode(fileread(configPath));
scratchRoot = strrep(char(config.local_scratch),'\','/');
if ispc
    assert(strcmpi(scratchRoot,'D:/SCRATCH/MA37B_RT_Ch5_ASE'));
else
    assert(strcmp(scratchRoot,'/tmp/panx_ch5_rt_scratch'));
end
scratch = fullfile(config.local_scratch,'tmp');
if ~isfolder(scratch)
    mkdir(scratch);
end
setenv('TEMP',scratch);setenv('TMP',scratch);setenv('TMPDIR',scratch);
assert(string(config.objective.normalization_status)=="M2_NATIVE_REFERENCES_FROZEN", ...
    'Ch5RT:References','M2 references must be frozen.');
assert(all(isfinite(config.objective.w_ref_m) & config.objective.w_ref_m>0) && ...
       all(isfinite(config.objective.M_ref_Nm) & config.objective.M_ref_Nm>0));
assert(config.gust.x_ref_basic_m==10,'Ch5RT:Causality','Use the frozen causal gust reference.');
assert(all(ismember(options.Candidates,compose("D3_%02d",1:10))));
assert(numel(unique(options.Candidates))==numel(options.Candidates) && ...
       numel(unique(options.Dampings))==numel(options.Dampings),'Ch5RT:Fairness','Do not repeat candidates or dampings.');
root = fullfile(fileparts(configPath),'output/MA37B_RT_Ch5_ASE/m3_hardware_screening');
if isfield(config,'m3_output_dir')
    root = fullfile(fileparts(configPath),config.m3_output_dir);
end
output = fullfile(root,'results_analysis');
if ~isfolder(output)
    mkdir(output);
end
candidates = cell(1,numel(options.Candidates));
for index = 1:numel(options.Candidates)
    cid = options.Candidates(index);caseName = cid;
    if options.Geom=="PF_S_star"
        caseName = cid+"_PF_S_star";
    end
    folder = fullfile(root,caseName);
    records = cell(5,numel(options.Dampings));diagnostic = cell(5,1);
    models = false(5,1);gates = cell(5,1);packets = cell(5,1);
    for k = 1:5
        mach = config.conditions(k).mach;
        leaf = condition_leaf(mach,options.Subdivision);
        directory = fullfile(folder,leaf);
        finalFile = fullfile(directory,'rfa_final_validation.json');
        pkFile = fullfile(directory,'RFA_native_PK_validation.json');
        if mach>4
            pkFile = fullfile(directory,'piston_PK_validation.json');
        end
        if isfile(finalFile) && isfile(pkFile)
            final = jsondecode(fileread(finalFile));pk = jsondecode(fileread(pkFile));
            models(k) = string(final.status)=="PASS" && string(pk.status)=="PASS" && ...
                isfile(fullfile(directory,'validated_hybrid_packet.mat'));
            gates{k} = struct('rfa',final,'pk',pk);
        else
            gates{k} = struct('status',"MISSING_RFA_OR_PK");
        end
        packets{k} = directory;
    end
    references = {};
    if any(models)
        references = ch5_rt_hardware_reference(configPath,cid,Geom=options.Geom);
        stress = load(fullfile(folder,'results_analysis/native_modal_stress.mat'));
        native = jsondecode(fileread(fullfile(folder,'results_analysis/native_static_checks.json')));
    end
    for k = 1:5
        if ~models(k)
            for d = 1:numel(options.Dampings)
                records{k,d} = struct('evaluation_status',"BLOCKED_NATIVE_MODEL",'mach',config.conditions(k).mach, ...
                    'zeta_s',options.Dampings(d),'feasible',false,'failed_gates',{{'rfa_or_pk'}});
            end
            continue
        end
        ref = references{k};packet = load(fullfile(packets{k},'validated_hybrid_packet.mat'));
        for d = 1:numel(options.Dampings)
            zeta = options.Dampings(d);
            provenance = struct('geom',options.Geom,'subdivision',options.Subdivision,'budget',options.Budget, ...
                'mode',options.Mode,'algorithm_revision',"m3_enhanced_v3",'zeta_s',zeta,'model_gate',gates{k}, ...
                'frequency_Hz',packet.frequency_Hz,'hardware_mass',ref.rigid.mass,'hardware_I',ref.rigid.I, ...
                'cg_basic_m',packet.cg_basic_m,'rigid_A',ref.rigid.A,'rigid_B',ref.rigid.B, ...
                'seed_weights',ref.weights,'native_checks',native);
            target = fullfile(folder,"ase_sub"+options.Subdivision+"_Ma"+mach_tag(ref.mach));
            if ~isfolder(target)
                mkdir(target);
            end
            path = fullfile(target,"C4_zeta"+sprintf('%02d',zeta*100)+"_imu_fwd.mat");
            resumed = false;
            if options.Resume && isfile(path)
                cached = load(path,'result','provenance');
                if ch5_rt_provenance_equal(cached.provenance,provenance)
                    result = cached.result;resumed = true;
                end
            end
            if ~resumed
                clock = tic;
                evaluator = @(x,f,s) ch5_rt_case_evaluate(ref,packet,"C4",x,f,zeta,stress, ...
                    Stage=s,FastBTT=true,IMUStation="imu_fwd",CommandShape="pulse");
                tuning = ch5_rt_retune_xc(evaluator,ref.weights,Budget=options.Budget,Filter=true,Mode=options.Mode);
                searchElapsed = toc(clock);
                result = ch5_rt_case_evaluate(ref,packet,"C4",tuning.best.weights,tuning.best.filter,zeta,stress, ...
                    Full=options.Subdivision==7,FastBTT=true,IMUStation="imu_fwd",CommandShape="pulse");
                result.tuning = tuning;result.elapsed_s = toc(clock);
                result.search_elapsed_s = searchElapsed;
                result.runtime_target_met = result.elapsed_s<120;
                result = hardware_gates(result,native,k);
                result.GLA_percent = 100*(1-gust_value(result,'wrbm_rms_Nm')/config.objective.M_ref_Nm(k));
                maneuverRMS = NaN;
                if isfield(result,'maneuver')
                    maneuverRMS = result.maneuver.tip_rms_m;
                end
                if ~isfield(result,'J_C')
                    result.J_C = NaN;
                end
                result.J_S_D_component = config.objective.omega_m*maneuverRMS/config.objective.w_ref_m(k)+ ...
                    config.objective.omega_g*(config.objective.gamma_M*gust_value(result,'wrbm_rms_Nm')/config.objective.M_ref_Nm(k)+ ...
                    config.objective.gamma_w*gust_value(result,'tip_rms_m')/config.objective.w_ref_m(k));
                result.static_metrics = ref.static_metrics;
                save(path,'result','provenance','-v7.3');
            end
            write_json(replace(path,'.mat','.json'),compact(result));
            records{k,d} = compact(result);
        end
        if any(options.Dampings==0)
            path = fullfile(target,'C2_zeta00_imu_fwd.mat');
            provenance = struct('model_gate',gates{k},'hardware_mass',ref.rigid.mass,'hardware_I',ref.rigid.I,'K',ref.K);
            resumed = false;
            if options.Resume && isfile(path)
                cached = load(path,'result','provenance');
                if ch5_rt_provenance_equal(cached.provenance,provenance)
                    result = cached.result;resumed = true;
                end
            end
            if ~resumed
                if options.Subdivision==7
                    result = ch5_rt_case_evaluate(ref,packet,"C2",ref.weights,[1 -6],0,stress,Full=true,IMUStation="imu_fwd",CommandShape="pulse");
                else
                    result = ch5_rt_case_evaluate(ref,packet,"C2",ref.weights,[1 -6],0,stress,Stage=2,IMUStation="imu_fwd",CommandShape="pulse");
                end
                result = hardware_gates(result,native,k);save(path,'result','provenance','-v7.3');
            end
            diagnostic{k} = compact(result);write_json(replace(path,'.mat','.json'),diagnostic{k});
        end
    end
    candidate = summarize(cid,records,options.Dampings,config.objective.w_k);
    candidate.models_pass = all(models);candidate.model_gates = gates;
    candidate.records = records;candidate.C2_diagnostic = diagnostic;
    candidate.geom = options.Geom;candidate.subdivision = options.Subdivision;
    candidate.budget = options.Budget;candidate.mode = options.Mode;
    candidate.verification_level = "RAPID_LINEAR_BTT_PROXY";
    if options.Subdivision==7
        candidate.verification_level = "FULL_NONLINEAR_REPLAY";
    end
    candidates{index} = candidate;
    target = fullfile(folder,'results_analysis');
    if ~isfolder(target)
        mkdir(target);
    end
    save(fullfile(target,"D3_candidate_sub"+options.Subdivision+".mat"),'candidate','-v7.3');
    write_json(fullfile(target,"D3_candidate_sub"+options.Subdivision+".json"),candidate);
end
keys = zeros(numel(candidates),5);
for j = 1:numel(candidates)
    r = candidates{j};keys(j,:) = [-r.feasible_mach_count_zeta00,-r.feasible_mach_count_zeta01, ...
        -r.stable_count,r.J_S_D,r.J_C];
end
keys(~isfinite(keys)) = Inf;
[~,order] = sortrows(keys,1:5);candidates = candidates(order);
study = struct('candidates',{candidates},'geom',options.Geom,'subdivision',options.Subdivision, ...
    'budget',options.Budget,'mode',options.Mode,'dampings',options.Dampings, ...
    'reference_status',"M2_NATIVE_REFERENCES_FROZEN");
stem = "D3_hardware_screening_sub"+options.Subdivision+"_"+options.Geom;
save(fullfile(output,stem+".mat"),'study','-v7.3');write_json(fullfile(output,stem+".json"),study);
end

function out = hardware_gates(out,native,k)
previous = out.failed_gates;
if ~isfield(out,'gates')
    out.gates = struct('ase_screen',out.pass);
end
out.gates.native_wrbm_closure = native.wrbm_pass;
out.gates.native_2p5g_strength = native.conditions(k).pass_gate;
out.stress_p995_Pa = native.conditions(k).stress_p995_Pa;
names = fieldnames(out.gates);flags = cellfun(@(name) out.gates.(name),names);
out.failed_gates = unique([previous(:);names(~flags)],'stable');out.pass = all(flags);out.feasible = out.pass;
out.feasibility = "infeasible";
if out.pass
    out.feasibility = "feasible";
end
end

function value = gust_value(result,name)
value = NaN;
if isfield(result,'gust') && isfield(result.gust,name)
    value = max(result.gust.(name));
end
end

function row = summarize(cid,records,dampings,weights)
row = struct('candidate_id',cid,'feasible_mach_count_zeta00',0,'feasible_mach_count_zeta01',0, ...
    'stable_count',0,'J_S_D',NaN,'J_C',NaN,'min_GM_dB',Inf,'min_PM_deg',Inf, ...
    'max_L_peak_el_dB',-Inf,'min_qF_ratio',Inf,'max_stress_p995_Pa',NaN);
values = [];
for d = 1:numel(dampings)
    passed = 0;
    for k = 1:5
        r = records{k,d};passed = passed+double(r.feasible);
        if isfield(r,'sigma_max')
            row.stable_count = row.stable_count+double(r.sigma_max<0);
            row.min_GM_dB = min(row.min_GM_dB,min(r.GM_dB));
            row.min_PM_deg = min(row.min_PM_deg,min(r.PM_deg));
            row.max_L_peak_el_dB = max([row.max_L_peak_el_dB,r.L_peak_el_dB,r.L_peak_el_channels_dB]);
            if isfield(r,'pressure')
                row.min_qF_ratio = min(row.min_qF_ratio,min(r.pressure.qF_lower_ratio));
            end
            values(end+1) = r.stress_p995_Pa; %#ok<AGROW>
        end
    end
    if dampings(d)==0
        row.feasible_mach_count_zeta00 = passed;
        if all(cellfun(@(r) isfield(r,'J_S_D_component'),records(:,d)))
            row.J_S_D = sum(weights(:).*cellfun(@(r) r.J_S_D_component,records(:,d)));
            row.J_C = sum(weights(:).*cellfun(@(r) r.J_C,records(:,d)));
        end
    else
        row.feasible_mach_count_zeta01 = passed;
    end
end
if ~isempty(values)
    row.max_stress_p995_Pa = max(values);
end
end

function value = compact(value)
for name = ["maneuver","discrete_gust"]
    if isfield(value,name)
        for j = 1:numel(value.(name).cases)
            value.(name).cases{j} = rmfield(value.(name).cases{j},{'time_s','state'});
        end
    end
end
end

function name = condition_leaf(mach,subdivision)
if mach<=4
    name = "gaf_sub"+subdivision+"_Ma"+mach_tag(mach);
else
    name = "piston_Ma"+mach_tag(mach);
end
end

function text = mach_tag(mach)
text = replace(sprintf('%.1f',mach),'.','p');
end

function value = json_safe(value)
if isstruct(value)
    names = fieldnames(value);
    for j = 1:numel(value)
        for k = 1:numel(names)
            value(j).(names{k}) = json_safe(value(j).(names{k}));
        end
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
