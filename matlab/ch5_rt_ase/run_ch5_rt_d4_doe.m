function study = run_ch5_rt_d4_doe(configPath,options)
%RUN_CH5_RT_D4_DOE Fair C1--C4 shape evaluation and provenance-checked caches.
arguments
    configPath (1,1) string
    options.Shapes (1,:) string = strings(1,0)
    options.Group (1,1) string {mustBeMember(options.Group,["doe","d5"])} = "doe"
    options.Subdivision (1,1) double {mustBeMember(options.Subdivision,[4 7])} = 4
    options.Budget (1,1) double {mustBeInteger,mustBePositive} = 64
    options.Mode (1,1) string {mustBeMember(options.Mode,["m2_legacy","m3_enhanced"])} = "m3_enhanced"
    options.Controllers (1,:) string {mustBeMember(options.Controllers,["C1","C2","C3","C4"])} = ["C1","C2","C3","C4"]
    options.Dampings (1,:) double {mustBeMember(options.Dampings,[0 .01])} = [0 .01]
    options.AllControllerDampings (1,1) logical = false
    options.Resume (1,1) logical = true
    options.WriteSummary (1,1) logical = true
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
assert(string(config.objective.normalization_status)=="M2_NATIVE_REFERENCES_FROZEN" && config.gust.x_ref_basic_m==10);
assert(all(config.objective.w_ref_m>0) && all(config.objective.M_ref_Nm>0));
root = fullfile(fileparts(configPath),'output/MA37B_RT_Ch5_ASE/m4_morph_coopt');
output = fullfile(root,'results_analysis');if ~isfolder(output), mkdir(output);end
shapes = options.Shapes;
if isempty(shapes)
    listing = dir(fullfile(root,'*/shape_metadata.json'));
    for item = listing'
        meta = jsondecode(fileread(fullfile(item.folder,item.name)));
        if (options.Group=="d5")==strcmp(meta.split,'d5'), shapes(end+1) = string(meta.shape_name);end %#ok<AGROW>
    end
end
assert(numel(unique(shapes))==numel(shapes) && numel(unique(options.Controllers))==numel(options.Controllers));
assert(numel(unique(options.Dampings))==numel(options.Dampings));records = {};
for shape = shapes
    assert(~isempty(regexp(shape,'^(M00_ref|M\d{2}|PF_D_star|PM_D_star_Ma(0p6|1p4|4p0|8p0|12p0)|BND_\w+)$','once')));
    folder = fullfile(root,shape);meta = jsondecode(fileread(fullfile(folder,'shape_metadata.json')));
    assert((options.Group=="d5")==strcmp(meta.split,'d5'));
    refs = {};stress = [];native = [];
    for k = 1:5
        mach = config.conditions(k).mach;if ~ismember(mach,meta.machs), continue;end
        tag = replace(sprintf('%.1f',mach),'.','p');leaf = "gaf_sub"+options.Subdivision+"_Ma"+tag;
        pk = 'RFA_native_PK_validation.json';
        if mach>4, leaf = "piston_Ma"+tag;pk = 'piston_PK_validation.json';end
        directory = fullfile(folder,leaf);gate = model_gate(directory,pk);
        if gate.pass && isempty(refs)
            refs = ch5_rt_d4_reference(configPath,shape);
            stress = load(fullfile(folder,'results_analysis/native_modal_stress.mat'));
            native = jsondecode(fileread(fullfile(folder,'results_analysis/native_static_checks.json')));
        end
        for label = options.Controllers
            dampings = 0;
            if label=="C4" || options.AllControllerDampings, dampings = options.Dampings;end
            for zeta = dampings
                identity = struct('shape_name',shape,'x_m',meta.x_m,'split',string(meta.split), ...
                    'mach',mach,'controller',label,'zeta_s',zeta);
                if ~gate.pass
                    row = identity;row.feasible = false;row.failed_gates = {'rfa_or_pk'};
                    row.evaluation_status = "BLOCKED_NATIVE_MODEL";
                else
                    ref = refs{k};packet = load(fullfile(directory,'validated_hybrid_packet.mat'));
                    provenance = struct('revision',"m4_round1_v2",'identity',identity,'budget',options.Budget,'mode',options.Mode, ...
                        'subdivision',options.Subdivision,'packet',packet,'gate',gate,'native',native,'stress',stress_digest(stress), ...
                        'rigid_A',ref.rigid.A,'rigid_B',ref.rigid.B,'mass',ref.rigid.mass,'inertia',ref.rigid.I, ...
                        'trim',ref.rigid.trim_deg,'seed',ref.weights,'gain',ref.K,'objective',config.objective, ...
                        'condition',ref.condition,'K_A_mach',ref.K_A_mach,'L_over_D',ref.L_over_D, ...
                        'static_P',ref.static_P,'eta_delta',ref.eta_delta);
                    target = fullfile(folder,"ase_sub"+options.Subdivision+"_Ma"+tag);
                    if ~isfolder(target), mkdir(target);end
                    file = fullfile(target,label+"_zeta"+sprintf('%02d',zeta*100)+"_imu_fwd.mat");
                    resumed = false;
                    if options.Resume && isfile(file)
                        cached = load(file,'row','provenance');
                        if ch5_rt_provenance_equal(cached.provenance,provenance), row = cached.row;resumed = true;end
                    end
                    if ~resumed
                        weights = ref.weights;filter = [1 -6];tuning = [];
                        if label=="C3" || label=="C4"
                            evaluator = @(x,f,s) ch5_rt_case_evaluate(ref,packet,label,x,f,zeta,stress,Stage=s,FastBTT=true,IMUStation="imu_fwd",CommandShape="pulse");
                            tuning = ch5_rt_retune_xc(evaluator,weights,Budget=options.Budget,Mode=options.Mode,Filter=label=="C4");
                            weights = tuning.best.weights;filter = tuning.best.filter;
                        end
                        result = ch5_rt_case_evaluate(ref,packet,label,weights,filter,zeta,stress, ...
                            FastBTT=true,Full=options.Subdivision==7,IMUStation="imu_fwd",EvaluateStableMetrics=true,CommandShape="pulse");
                        result = decorate(result,ref,native,k,config.objective);
                        row = identity;names = fieldnames(result);
                        for field = 1:numel(names), row.(names{field}) = result.(names{field});end
                        row.tuning = tuning;row.K_A_mach = ref.K_A_mach;row.L_over_D = ref.L_over_D;
                        row.weights = weights;row.filter_parameters = filter;save(file,'row','provenance','-v7.3');
                    end
                    write_json(replace(file,'.mat','.json'),compact(row));
                end
                records{end+1} = compact(row); %#ok<AGROW>
            end
        end
    end
end
stem = "D4_doe_evaluation_sub"+options.Subdivision;
if options.Group=="d5", stem = "D5_backsub_evaluation_sub"+options.Subdivision;end
study = struct('records',{records},'group',options.Group,'budget',options.Budget,'mode',options.Mode, ...
    'subdivision',options.Subdivision,'reference_status',"M2_NATIVE_REFERENCES_FROZEN");
if options.WriteSummary
    save(fullfile(output,stem+".mat"),'study','-v7.3');write_json(fullfile(output,stem+".json"),study);
end
end

function digest = stress_digest(stress)
names = sort(fieldnames(stress));
parts = {};
for i = 1:numel(names)
    value = stress.(names{i});
    if isnumeric(value) && ~isempty(value)
        flat = double(value(:));
        lanes = sum(double(reshape(typecast(flat,'uint16'),4,[])),2)';
        parts{end+1} = [numel(flat) flat(1) flat(end) min(flat) max(flat) lanes]; %#ok<AGROW>
    end
end
digest = [parts{:}];
end

function gate = model_gate(folder,pk)
gate = struct('pass',false);
if isfile(fullfile(folder,'rfa_final_validation.json')) && isfile(fullfile(folder,pk)) && isfile(fullfile(folder,'validated_hybrid_packet.mat'))
    gate.rfa = jsondecode(fileread(fullfile(folder,'rfa_final_validation.json')));
    gate.pk = jsondecode(fileread(fullfile(folder,pk)));
    gate.pass = string(gate.rfa.status)=="PASS" && string(gate.pk.status)=="PASS";
end
end

function result = decorate(result,ref,native,k,objective)
failed = result.failed_gates;
if ~native.wrbm_pass, failed{end+1} = 'native_wrbm';end
if ~native.conditions(k).pass_gate, failed{end+1} = 'native_2p5g_strength';end
if min(ref.eta_delta)<.6, failed{end+1} = 'static_efficiency';end
result.failed_gates = unique(failed,'stable');result.feasible = result.pass && isempty(failed);
result.stress_p995_Pa = native.conditions(k).stress_p995_Pa;
margins = ch5_rt_d4_margins(result,ref,native,k);names = fieldnames(margins);
for j = 1:numel(names), result.(names{j}) = margins.(names{j});end
result.J_C = value_or(result,'J_C');result.GLA_percent = NaN;result.J_S_D_component = NaN;
if isfield(result,'gust') && isfield(result.gust,'wrbm_rms_Nm')
    result.GLA_percent = 100*(1-max(result.gust.wrbm_rms_Nm)/objective.M_ref_Nm(k));
    if isfield(result,'maneuver')
        result.J_S_D_component = objective.omega_m*result.maneuver.tip_rms_m/objective.w_ref_m(k)+ ...
            objective.omega_g*(objective.gamma_M*max(result.gust.wrbm_rms_Nm)/objective.M_ref_Nm(k)+ ...
            objective.gamma_w*max(result.gust.tip_rms_m)/objective.w_ref_m(k));
    end
end
end

function value = value_or(record,name)
value = NaN;if isfield(record,name), value = record.(name);end
end

function row = compact(row)
for name = ["maneuver","discrete_gust"]
    if isfield(row,name)
        for k = 1:numel(row.(name).cases)
            row.(name).cases{k} = rmfield(row.(name).cases{k},{'time_s','state'});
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
