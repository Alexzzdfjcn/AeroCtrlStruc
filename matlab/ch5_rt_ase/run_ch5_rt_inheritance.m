function study = run_ch5_rt_inheritance(configPath, options)
%RUN_CH5_RT_INHERITANCE Native-model-gated fifteen-condition C1--C4 study.
arguments
    configPath (1,1) string
    options.Budget (1,1) double {mustBePositive,mustBeInteger} = 48
    options.Resume (1,1) logical = false
end
config = jsondecode(fileread(configPath));
workspaceRoot = fileparts(configPath);
root = fullfile(workspaceRoot,config.m2_output_dir);
output = fullfile(root,'results_analysis');
references = ch5_rt_inherited_reference(configPath);
for strategy = 1:3
    for k = 1:5
        ref = references{strategy,k};
        folder = condition_directory(root,ref,config.aero.subdivision);
        gate = jsondecode(fileread(fullfile(folder,'rfa_final_validation.json')));
        assert(gate.status == "PASS",'Ch5RT:Readiness','Final blind failed at %s.',folder);
        if ref.mach <= 4
            pk = jsondecode(fileread(fullfile(folder,'RFA_native_PK_validation.json')));
        else
            pk = jsondecode(fileread(fullfile(folder,'piston_PK_validation.json')));
        end
        assert(pk.status == "PASS",'Ch5RT:Readiness','Native/analytic PK closure failed at %s.',folder);
    end
end
mesh = jsondecode(fileread(fullfile(output,'round3_mesh_validation.json')));
assert(mesh.pass,'Ch5RT:Readiness','Last two mesh levels must pass all gates.');
records = cell(3,5,2,4);
for strategy = 1:3
    for k = 1:5
        ref = references{strategy,k};
        folder = condition_directory(root,ref,config.aero.subdivision);
        packet = load(fullfile(folder,'validated_hybrid_packet.mat'));
        stress = load(fullfile(root,ref.case_name,'results_analysis/native_modal_stress.mat'));
        expectedRevision = sprintf("R3_ALIGNED_SUB%d_DECOUPLED_CAUSAL_XREF%.1f", ...
            config.aero.subdivision, config.gust.x_ref_basic_m);
        target = fullfile(root,ref.case_name,"ase_Ma"+replace(string(ref.mach),".","p"));
        for damping = 1:2
            zeta = [0 .01];zeta = zeta(damping);
            if options.Resume && can_resume_block(target,zeta,expectedRevision,options.Budget)
                for control = 1:4
                    label = "C"+control;
                    stem = label+"_zeta"+sprintf('%02d',zeta*100)+"_imu_fwd";
                    loaded = load(fullfile(target,stem+".mat"),'result');
                    records{strategy,k,damping,control} = compact_result(loaded.result);
                end
                fprintf('CH5_INHERIT_RESUME %s Ma=%g zeta=%g C1..C4\n',ref.case_name,ref.mach,zeta);
                continue
            end
            adapters = struct('native_basis_valid',true,'native_wrbm_valid',true, ...
                'shared_hardware',handoff_hardware(config), ...
                'evaluate',@(label,x,f,s) ch5_rt_case_evaluate(ref,packet,label,x,f,zeta,stress,Stage=s,CommandShape="pulse"));
            tuned = run_ch5_rt_pilot_study(adapters,ref.weights,Budget=options.Budget);
            settings = {ref.weights,ref.weights,tuned.C3.best.weights,tuned.C4.best.weights};
            filters = {[.5 -6],[.5 -6],[.5 -6],tuned.C4.best.filter};
            for control = 1:4
                label = "C"+control;
                fprintf('CH5_INHERIT %s Ma=%g zeta=%g %s\n',ref.case_name,ref.mach,zeta,label);
                result = ch5_rt_case_evaluate(ref,packet,label,settings{control},filters{control},zeta,stress,Full=true,CommandShape="pulse");
                result.case_name = ref.case_name;
                result.strategy = ref.strategy;
                result.shared_search_budget = options.Budget;
                result.model_revision = expectedRevision;
                if ~isfolder(target)
                    mkdir(target);
                end
                stem = label+"_zeta"+sprintf('%02d',zeta*100)+"_imu_fwd";
                save(fullfile(target,stem+".mat"),'result','-v7.3');
                compact = compact_result(result);
                write_json(fullfile(target,stem+".json"),compact);
                records{strategy,k,damping,control} = compact;
            end
        end
    end
end
imu = cell(5,2,3);
for k = 1:5
    ref = references{1,k};folder = condition_directory(root,ref,config.aero.subdivision);
    packet = load(fullfile(folder,'validated_hybrid_packet.mat'));
    stress = load(fullfile(root,ref.case_name,'results_analysis/native_modal_stress.mat'));
    stations = ["imu_fwd","imu_mid","imu_aft"];
    for damping = 1:2
        zeta = [0 .01];zeta = zeta(damping);
        primary = records{1,k,damping,4};
        for station = 1:3
            if station == 1
                imu{k,damping,station} = primary;
            else
                r = ch5_rt_case_evaluate(ref,packet,"C4",primary.weights,primary.filter_parameters,zeta,stress, ...
                    Full=true,IMUStation=stations(station),CommandShape="pulse");
                imu{k,damping,station} = compact_result(r);
            end
        end
    end
end
baseline = cell(5,1);wref = nan(5,1);mref = nan(5,1);
wref_c4 = nan(5,1);mref_fixed_rigid = nan(5,1);
for k = 1:5
    ref = references{1,k};folder = condition_directory(root,ref,config.aero.subdivision);
    packet = load(fullfile(folder,'validated_hybrid_packet.mat'));
    model = ch5_rt_parameters(packet,ref.rigid,IMUStation="imu_fwd");
    openAbscissa = max(real(eig(model.A)));
    elIdx = [model.idx.eta, model.idx.etaDot, model.idx.lag, model.idx.gust];
    elOpen = struct('A',model.A(elIdx,elIdx),'Bg',model.Bg(elIdx,:), ...
        'Cwrbm',model.Cwrbm(:,elIdx),'Ctip',model.Ctip(:,elIdx), ...
        'Cacc',model.Cacc(:,elIdx),'DaccGust',model.Dacc(:,4),'model',model, ...
        'Cact',zeros(3,numel(elIdx)),'Crate',zeros(3,numel(elIdx)));
    elGust = struct('status',"NONSTATIONARY_ELASTIC_SUBSYSTEM",'spectral_abscissa',max(real(eig(elOpen.A))));
    if max(real(eig(elOpen.A))) < 0
        eg = ch5_rt_gust_lyapunov(elOpen,ref.condition.sigma_w_m_s);
        mref_fixed_rigid(k) = max(eg.wrbm_rms_Nm);
        elGust = rmfield(eg,{'A','B','C','P'});
    end
    c1 = records{1,k,1,1};
    c4 = records{1,k,1,4};
    if isfield(c1.gust,'wrbm_rms_Nm') && all(isfinite(c1.gust.wrbm_rms_Nm))
        mref(k) = max(c1.gust.wrbm_rms_Nm);
    end
    if c1.maneuver.finite && isfinite(c1.maneuver.tip_rms_m) && c1.maneuver.tip_rms_m > 0
        wref(k) = c1.maneuver.tip_rms_m;
    end
    if c4.maneuver.finite && isfinite(c4.maneuver.tip_rms_m) && c4.maneuver.tip_rms_m > 0
        wref_c4(k) = c4.maneuver.tip_rms_m;
    end
    baseline{k} = struct('mach',ref.mach,'open_loop_full_spectral_abscissa',openAbscissa, ...
        'fixed_rigid_elastic_open_loop',elGust, ...
        'c1_baseline_wrbm_rms_Nm',mref(k),'c1_baseline_tip_rms_m',wref(k), ...
        'c4_maneuver_tip_rms_m',wref_c4(k));
end
frozen = struct('status',"NOT_FROZEN_BASELINE_REFERENCE_INVALID",'w_ref_m',wref,'M_ref_Nm',mref, ...
    'M_ref_fixed_rigid_open_Nm',mref_fixed_rigid,'w_ref_c4_rms_m',wref_c4, ...
    'baseline_diagnostics',{baseline}, ...
    'source',"M00_ref_S inherited C1 rigid-stabilized baseline (zero elastic feedback) at zeta_s=0; free-flying open-loop rigid plant is unstable across all five Mach points");
if all(isfinite(wref) & wref>0 & isfinite(mref) & mref>0)
    frozen.status = "M2_NATIVE_REFERENCES_FROZEN";
    config.objective.w_ref_m = wref;
    config.objective.M_ref_Nm = mref;
    config.objective.normalization_status = frozen.status;
    write_json(configPath,config);
end
for strategy = 1:3
    for damping = 1:2
        for control = 1:4
            score = 0;
            for k = 1:5
                r = records{strategy,k,damping,control};
                if isfield(r.gust,'wrbm_rms_Nm') && isfinite(r.maneuver.tip_rms_m)
                    score = score+.2*(.4*r.maneuver.tip_rms_m/wref(k)+.6*( ...
                        .5*max(r.gust.wrbm_rms_Nm)/mref(k)+.5*max(r.gust.tip_rms_m)/wref(k)));
                    records{strategy,k,damping,control}.GLA_percent = 100*(1-max(r.gust.wrbm_rms_Nm)/mref(k));
                else
                    score = NaN;
                end
            end
            for k = 1:5
                records{strategy,k,damping,control}.J_S_D = score;
            end
        end
    end
end
study = struct('records',{records},'imu_sensitivity',{imu},'references',frozen,'search_budget',options.Budget);
save(fullfile(output,'D1_D2_C1_C4_full_results.mat'),'study','-v7.3');
write_json(fullfile(output,'D1_D2_C1_C4_evaluation_status.json'),records);
write_json(fullfile(output,'imu_station_sensitivity.json'),imu);
write_json(fullfile(output,'frozen_jsd_references.json'),frozen);
end

function folder = condition_directory(root,ref,level)
if ref.mach <= 4
    label = "gaf_sub"+level+"_Ma"+replace(string(ref.mach),".","p");
else
    label = "piston_Ma"+replace(string(ref.mach),".","p");
end
if mod(ref.mach,1)==0
    label = label+"p0";
end
folder = fullfile(root,ref.case_name,label);
end

function ok = can_resume_block(target,zeta,expectedRevision,budget)
ok = false;
if ~isfolder(target)
    return
end
for control = 1:4
    stem = "C"+control+"_zeta"+sprintf('%02d',zeta*100)+"_imu_fwd";
    matPath = fullfile(target,stem+".mat");
    if ~isfile(matPath)
        return
    end
    loaded = load(matPath,'result');
    if ~isfield(loaded,'result') || ~isfield(loaded.result,'model_revision') || ...
            string(loaded.result.model_revision) ~= expectedRevision || ...
            ~isfield(loaded.result,'shared_search_budget') || ...
            loaded.result.shared_search_budget ~= budget
        return
    end
end
ok = true;
end

function out = compact_result(out)
for name = ["maneuver","discrete_gust"]
    if isfield(out,name)
        sim = out.(name);
        for j = 1:numel(sim.cases)
            sim.cases{j} = rmfield(sim.cases{j},{'state','time_s'});
        end
        out.(name) = sim;
    end
end
end

function value = handoff_hardware(config)
data = jsondecode(fileread(config.handoff));
value = data.adopted_shared_hardware;
end

function write_json(path,value)
fid = fopen(path,'w','n','UTF-8');
assert(fid>=0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s\n',jsonencode(json_safe(value),PrettyPrint=true));
end

function out = json_safe(value)
if isstruct(value)
    names = fieldnames(value);
    out = value;
    for ii = 1:numel(value)
        for jj = 1:numel(names)
            out(ii).(names{jj}) = json_safe(value(ii).(names{jj}));
        end
    end
elseif iscell(value)
    out = cellfun(@json_safe,value,UniformOutput=false);
elseif isnumeric(value) && ~isreal(value)
    out = struct('real',real(value),'imag',imag(value));
else
    out = value;
end
end
