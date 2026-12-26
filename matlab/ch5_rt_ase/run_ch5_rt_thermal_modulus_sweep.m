function out = run_ch5_rt_thermal_modulus_sweep(configPath, options)
%RUN_CH5_RT_THERMAL_MODULUS_SWEEP Sweep 0%-50% elastic modulus reduction for PM_D_star at Ma4/8/12.
% Uses existing sub7 native GAF/modal packets (zero Nastran re-runs).
arguments
    configPath (1,1) string
    options.Machs (1,:) double = [4 8 12]
    options.ReductionPct (1,:) double = [0 10 20 30 40 50]
    options.DecoupleSigmaAllow (1,1) logical = true
    options.SigmaAllowMPa (1,1) double = NaN
    options.Budget (1,1) double {mustBePositive,mustBeInteger} = 64
    options.Resume (1,1) logical = true
end

info = dir(configPath);
assert(isscalar(info), 'Ch5RT:Config', 'Config file not found: %s', configPath);
configPath = string(fullfile(info.folder, info.name));
config = jsondecode(fileread(configPath));

scratchRoot = strrep(char(config.local_scratch), '\', '/');
if ispc
    assert(strcmpi(scratchRoot, 'D:/SCRATCH/MA37B_RT_Ch5_ASE'));
else
    assert(strcmp(scratchRoot, '/tmp/panx_ch5_rt_scratch'));
end
scratch = fullfile(config.local_scratch, 'tmp_thermal_sweep');
if ~isfolder(scratch), mkdir(scratch); end
setenv('TEMP', scratch);
setenv('TMP', scratch);
setenv('TMPDIR', scratch);

root = fullfile(fileparts(configPath), 'output/MA37B_RT_Ch5_ASE');
m4Root = fullfile(root, 'm4_morph_coopt');
m5Root = fullfile(root, 'm5_closing_studies');
sweepDir = fullfile(m5Root, 'thermal_modulus_sweep');
resDir = fullfile(sweepDir, 'results_analysis');
if ~isfolder(sweepDir), mkdir(sweepDir); end
if ~isfolder(resDir), mkdir(resDir); end

c1Cache = {};
c1Json = fullfile(m5Root, 'results_analysis/d5_c1_opt_summary.json');
if isfile(c1Json)
    c1Cache = jsondecode(fileread(c1Json));
end

machToShape = containers.Map({4, 8, 12}, {'PM_D_star_Ma4p0', 'PM_D_star_Ma8p0', 'PM_D_star_Ma12p0'});
allSummaries = {};
allCurves = {};

for mIdx = 1:numel(options.Machs)
    mach = options.Machs(mIdx);
    assert(isKey(machToShape, mach), 'Ch5RT:Mach', 'Unsupported Mach %g.', mach);
    shape = string(machToShape(mach));
    tag = replace(sprintf('%.1f', mach), '.', 'p');
    kCond = find(abs([config.conditions.mach] - mach) < 1e-8, 1);
    assert(~isempty(kCond), 'Ch5RT:Cond', 'Mach %g missing from config.conditions.', mach);

    refs = ch5_rt_d4_reference(configPath, shape);
    refBase = refs{kCond};
    basePacket = load_d5_packet(m4Root, shape, mach);
    stress = load(fullfile(m4Root, shape, 'results_analysis/native_modal_stress.mat'));
    native = jsondecode(fileread(fullfile(m4Root, shape, 'results_analysis/native_static_checks.json')));

    c1Weights = find_c1_opt_weights(c1Cache, shape, mach, refBase.weights);
    c4Seed = c1Weights;
    c4SeedSource = "C1_opt_D3_04_seed";
    if mach < 8
        c4Seed = refBase.weights;
        c4SeedSource = "handoff_seed";
    end

    machRows = {};
    machCurves = {};

    for rIdx = 1:numel(options.ReductionPct)
        redPct = double(options.ReductionPct(rIdx));
        E_new = 70.0 * (1.0 - redPct / 100.0);
        assert(E_new > 0, 'Ch5RT:Modulus', 'E_new must stay positive.');
        baseE = double(basePacket.E_GPa);
        scaleFromOrig = E_new / baseE;

        packet = basePacket;
        packet.frequency_Hz = double(basePacket.frequency_Hz) * sqrt(scaleFromOrig);
        packet.wrbm_Nm = double(basePacket.wrbm_Nm) * scaleFromOrig;
        packet.E_GPa = E_new;

        refScaled = refBase;
        refScaled.condition.E_GPa = E_new;
        if isfinite(options.SigmaAllowMPa)
            refScaled.condition.sigma_allow_MPa = double(options.SigmaAllowMPa);
        elseif options.DecoupleSigmaAllow
            if isfield(refBase.condition, 'sigma_allow_nominal_MPa')
                refScaled.condition.sigma_allow_MPa = double(refBase.condition.sigma_allow_nominal_MPa);
            end
        else
            refScaled.condition.sigma_allow_MPa = (350.0 / 1.5) * (E_new / 70.0);
        end

        cacheMat = fullfile(sweepDir, sprintf('%s_Ma%s_red%02d.mat', shape, tag, round(redPct)));
        if options.Resume && isfile(cacheMat)
            loaded = load(cacheMat, 'pointSummary', 'pointCurves');
            if isfield(loaded, 'pointSummary') && isfield(loaded, 'pointCurves')
                for jj = 1:numel(loaded.pointSummary)
                    machRows{end+1} = loaded.pointSummary{jj}; %#ok<AGROW>
                    machCurves{end+1} = loaded.pointCurves{jj}; %#ok<AGROW>
                end
                fprintf('RESUME %s Ma=%g red=%g%% loaded from cache.\n', shape, mach, redPct);
                continue
            end
        end

        % Prevent persistent cache collisions across E_new changes.
        clear ch5_rt_case_evaluate;

        modelBase = ch5_rt_parameters(packet, refScaled.rigid, Zeta=0, IMUStation="imu_fwd");
        actIdx = modelBase.idx.act([1 3 5]);

        pointSummary = cell(1, 3);
        pointCurves = cell(1, 3);

        % 1) C1_opt (fixed adapted rigid LQI weights)
        resC1 = ch5_rt_case_evaluate(refScaled, packet, "C1_opt", c1Weights, [1 -6], 0, stress, ...
            Full=true, IMUStation="imu_fwd", EvaluateStableMetrics=true, CommandShape="pulse");
        clC1 = build_cl_for_subspace(modelBase, resC1.K, [], false, []);
        [rowC1, curveC1] = summarize_point(resC1, clC1, refScaled, native, kCond, config.objective, ...
            shape, mach, redPct, E_new, "C1_opt", "C1_opt_D3_04_seed", actIdx);
        pointSummary{1} = rowC1;
        pointCurves{1} = curveC1;

        % 2) C4 (64-step m3_enhanced retune)
        evC4 = @(x, f, s) ch5_rt_case_evaluate(refScaled, packet, "C4", x, f, 0, stress, ...
            Stage=s, FastBTT=true, IMUStation="imu_fwd", CommandShape="pulse");
        tuneC4 = ch5_rt_retune_xc(evC4, c4Seed, Budget=options.Budget, Filter=true, Mode="m3_enhanced");
        clear ch5_rt_case_evaluate;
        resC4 = ch5_rt_case_evaluate(refScaled, packet, "C4", tuneC4.best.weights, tuneC4.best.filter, 0, stress, ...
            Full=true, IMUStation="imu_fwd", EvaluateStableMetrics=true, CommandShape="pulse");
        clC4 = build_cl_for_subspace(modelBase, resC4.K, tuneC4.best.filter, false, []);
        [rowC4, curveC4] = summarize_point(resC4, clC4, refScaled, native, kCond, config.objective, ...
            shape, mach, redPct, E_new, "C4", c4SeedSource, actIdx);
        rowC4.weights = tuneC4.best.weights;
        rowC4.filter_parameters = tuneC4.best.filter;
        rowC4.best_stage = tuneC4.best_stage;
        pointSummary{2} = rowC4;
        pointCurves{2} = curveC4;

        % 3) C4p (64-step c4p_decoupled retune)
        evC4p = @(x, f, s) ch5_rt_case_evaluate(refScaled, packet, "C4p", x, f, 0, stress, ...
            Stage=s, FastBTT=true, IMUStation="imu_fwd", CommandShape="pulse");
        tuneC4p = ch5_rt_retune_xc(evC4p, c4Seed, Budget=options.Budget, Filter=true, Mode="c4p_decoupled");
        clear ch5_rt_case_evaluate;
        resC4p = ch5_rt_case_evaluate(refScaled, packet, "C4p", tuneC4p.best.weights, tuneC4p.best.filter, 0, stress, ...
            Full=true, IMUStation="imu_fwd", EvaluateStableMetrics=true, CommandShape="pulse");
        clC4p = build_cl_for_subspace(modelBase, resC4p.K, tuneC4p.best.filter, true, []);
        [rowC4p, curveC4p] = summarize_point(resC4p, clC4p, refScaled, native, kCond, config.objective, ...
            shape, mach, redPct, E_new, "C4p", c4SeedSource, actIdx);
        rowC4p.weights = tuneC4p.best.weights;
        rowC4p.filter_parameters = tuneC4p.best.filter;
        rowC4p.best_stage = tuneC4p.best_stage;
        pointSummary{3} = rowC4p;
        pointCurves{3} = curveC4p;

        save(cacheMat, 'pointSummary', 'pointCurves');
        for jj = 1:3
            machRows{end+1} = pointSummary{jj}; %#ok<AGROW>
            machCurves{end+1} = pointCurves{jj}; %#ok<AGROW>
            r = pointSummary{jj};
            fprintf('SWEEP Ma=%g red=%2g%% (E=%.1f GPa) %-6s: ase=%d sub=%d PM=%.2f GM=%.2f Lpk=%.2f qF=%.2f J_C=%.4f GLA=%.1f%% stressR=%.4f fail=[%s]\n', ...
                mach, redPct, E_new, r.controller, r.ase_pass, r.subspace_ase_pass, ...
                r.PM_min_deg, r.GM_min_dB, r.L_peak_el_dB, r.min_qF_ratio, r.J_C, r.GLA_percent, ...
                r.gust_stress_ratio, strjoin(string(r.failed_gates), ','));
        end
    end

    write_json(fullfile(sweepDir, "thermal_sweep_Ma" + tag + ".json"), machRows);
    write_json(fullfile(sweepDir, "thermal_sweep_curves_Ma" + tag + ".json"), machCurves);
    allSummaries = [allSummaries, machRows]; %#ok<AGROW>
    allCurves = [allCurves, machCurves]; %#ok<AGROW>
end

if numel(options.Machs) == 3
    write_json(fullfile(resDir, 'thermal_sweep_raw_all.json'), allSummaries);
    write_json(fullfile(resDir, 'thermal_sweep_curves_all.json'), allCurves);
end
out = struct('summaries', {allSummaries}, 'curves', {allCurves});
end

function packet = load_d5_packet(m4Root, shape, mach)
tag = replace(sprintf('%.1f', mach), '.', 'p');
if mach <= 4
    leaf = "gaf_sub7_Ma" + tag;
else
    leaf = "piston_Ma" + tag;
end
packet = load(fullfile(m4Root, shape, leaf, 'validated_hybrid_packet.mat'));
end

function w = find_c1_opt_weights(c1Cache, shape, mach, fallbackWeights)
w = fallbackWeights;
if isempty(c1Cache), return; end
for jj = 1:numel(c1Cache)
    entry = c1Cache(jj);
    if iscell(c1Cache), entry = c1Cache{jj}; end
    if string(entry.shape_name) == shape && abs(entry.mach - mach) < 1e-8
        w = entry.weights(:)';
        return
    end
end
end

function cl = build_cl_for_subspace(model, K, filterParams, decoupled, ~)
cl0 = ch5_rt_closed_loop(model, ones(1, 8), K=K, Diagnostics=true);
if isempty(filterParams)
    cl = cl0;
    return
end
if decoupled
    fp = filterParams(:)';
    if numel(fp) == 2, fp = [fp(1) fp(1) fp(1) fp(2)]; end
    [F, ~] = ch5_rt_design_filter(cl0.loop, model.frequency_Hz, Decoupled=true, ...
        LowpassScale=fp(1), LowpassScaleLat=fp(2), LowpassScaleRud=fp(3), ...
        NotchTriggerDB=fp(4), ModalPoles=cl0.modal_open.pole);
else
    [F, ~] = ch5_rt_design_filter(cl0.loop, model.frequency_Hz, ...
        LowpassScale=filterParams(1), NotchTriggerDB=filterParams(2), ModalPoles=cl0.modal_open.pole);
end
cl = ch5_rt_closed_loop(model, ones(1, 8), K=K, Filter=F, Diagnostics=true);
end

function [row, curves] = summarize_point(res, cl, ref, native, kCond, objective, shape, mach, redPct, E_new, ctrlLabel, seedSource, actIdx)
subDiag = ch5_rt_modal_subspace_diagnostics(cl);
aseFailed = string(res.failed_gates);
nonMacAse = aseFailed(aseFailed ~= "modal_tracking");
asePass = logical(res.pass);
subAsePass = isempty(nonMacAse) && logical(subDiag.physical_subspace_tracking_pass);

staticGateScaled = (native.conditions(kCond).stress_p995_Pa / (ref.condition.sigma_allow_MPa * 1e6)) <= 1.0;
nativeStaticPass = logical(native.wrbm_pass) && staticGateScaled && (min(ref.eta_delta) >= 0.6);

qF_ratio = NaN;
if isfield(res, 'pressure') && isfield(res.pressure, 'qF_lower_ratio')
    qF_ratio = res.pressure.qF_lower_ratio;
end
gustStressRatio = NaN;
wrbmRms = NaN;
tipRms = NaN;
glaPct = NaN;
jsdComp = NaN;
if isfield(res, 'gust') && isfield(res.gust, 'wrbm_rms_Nm')
    gustStressRatio = res.gust.stress_ratio;
    wrbmRms = max(res.gust.wrbm_rms_Nm);
    tipRms = max(res.gust.tip_rms_m);
    glaPct = 100 * (1 - wrbmRms / objective.M_ref_Nm(kCond));
    if isfield(res, 'maneuver') && isfinite(res.maneuver.tip_rms_m)
        jsdComp = objective.omega_m * res.maneuver.tip_rms_m / objective.w_ref_m(kCond) + ...
            objective.omega_g * (objective.gamma_M * wrbmRms / objective.M_ref_Nm(kCond) + ...
            objective.gamma_w * tipRms / objective.w_ref_m(kCond));
    end
end

fq = struct();
if isfield(res, 'flight_quality')
    fq = res.flight_quality;
end

row = struct( ...
    'shape_name', shape, ...
    'mach', mach, ...
    'reduction_pct', redPct, ...
    'E_GPa', E_new, ...
    'sigma_allow_MPa', ref.condition.sigma_allow_MPa, ...
    'f_scale', sqrt(E_new / 70.0), ...
    'f1_Hz', cl.model.frequency_Hz(1), ...
    'frequency_Hz', cl.model.frequency_Hz(:)', ...
    'controller', ctrlLabel, ...
    'seed_source', seedSource, ...
    'zeta_s', 0.0, ...
    'imu_station', "imu_fwd", ...
    'ase_pass', asePass, ...
    'subspace_ase_pass', subAsePass, ...
    'native_static_scaled_pass', nativeStaticPass, ...
    'sigma_max', res.sigma_max, ...
    'GM_dB', res.GM_dB(:)', ...
    'GM_min_dB', min(res.GM_dB), ...
    'PM_deg', res.PM_deg(:)', ...
    'PM_min_deg', min(res.PM_deg), ...
    'L_peak_el_dB', res.L_peak_el_dB, ...
    'L_peak_el_channels_dB', res.L_peak_el_channels_dB(:)', ...
    'min_elastic_zeta', min(res.modal_closed.zeta), ...
    'min_qF_ratio', qF_ratio, ...
    'min_single_closed_mac', subDiag.min_single_closed_mac, ...
    'min_subspace_closed_mac', subDiag.min_subspace_closed_mac, ...
    'J_C', get_field_or(res, 'J_C', NaN), ...
    'J_S_D_component', jsdComp, ...
    'GLA_percent', glaPct, ...
    'wrbm_rms_Nm', wrbmRms, ...
    'tip_rms_m', tipRms, ...
    'gust_stress_ratio', gustStressRatio, ...
    'static_2p5g_stress_ratio_scaled', native.conditions(kCond).stress_p995_Pa / (ref.condition.sigma_allow_MPa * 1e6), ...
    'K_A_mach', ref.K_A_mach, ...
    'weights', res.weights(:)', ...
    'filter_parameters', res.filter_parameters(:)', ...
    'best_stage', 3, ...
    'failed_gates', {cellstr(aseFailed)}, ...
    'flight_quality', fq);

curves = struct( ...
    'shape_name', shape, ...
    'mach', mach, ...
    'reduction_pct', redPct, ...
    'E_GPa', E_new, ...
    'controller', ctrlLabel, ...
    'ase_pass', asePass, ...
    'subspace_ase_pass', subAsePass, ...
    'trim_deg', ref.rigid.trim_deg(:)', ...
    'pitch_step', extract_case_curve(res, 1, actIdx), ...
    'roll_step', extract_case_curve(res, 2, actIdx));
end

function c = extract_case_curve(res, trialIdx, actIdx)
c = struct('valid', false);
if ~isfield(res, 'maneuver') || ~isfield(res.maneuver, 'cases') || numel(res.maneuver.cases) < trialIdx
    return
end
h = res.maneuver.cases{trialIdx};
t = h.time_s(:)';
x = h.state;
if numel(t) < 2 || any(~isfinite(t))
    return
end
tEnd = t(end);
tGrid = unique([0:0.05:tEnd, tEnd]);
yInterp = @(rowIdx) interp1(t, rad2deg(x(rowIdx, :)), tGrid, 'linear', 'extrap');
c = struct( ...
    'valid', true, ...
    'finite', logical(h.finite), ...
    'no_saturation', logical(h.no_saturation), ...
    'time_s', tGrid, ...
    'alpha_deg', yInterp(1), ...
    'beta_deg', yInterp(2), ...
    'phi_deg', yInterp(6), ...
    'de_deg', yInterp(actIdx(1)), ...
    'da_deg', yInterp(actIdx(2)), ...
    'dr_deg', yInterp(actIdx(3)));
end

function v = get_field_or(s, name, defaultVal)
if isfield(s, name)
    v = s.(name);
else
    v = defaultVal;
end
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
    value = cellfun(@json_safe, value, UniformOutput=false);
elseif isnumeric(value) && ~isreal(value)
    value = struct('real', real(value), 'imag', imag(value));
end
end

function write_json(path, value)
fid = fopen(path, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Failed to open %s', path);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(json_safe(value), PrettyPrint=true));
end
