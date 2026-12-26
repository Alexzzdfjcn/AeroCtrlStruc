function summary = export_ch5_v2_d6_time_histories(configPath, manifestPath, evalJsonPath, outputJsonPath, caseIndex)
%EXPORT_CH5_V2_D6_TIME_HISTORIES Replay already-tuned C5a D5 native curves (zero search).
arguments
    configPath (1,1) string
    manifestPath (1,1) string
    evalJsonPath (1,1) string
    outputJsonPath (1,1) string
    caseIndex (1,1) double {mustBeInteger, mustBeNonnegative} = 0
end

config = jsondecode(fileread(configPath));
repo = string(config.ch4_root);
for name = ["handoff", "source_case", "static_surrogate", "piston_calibration", "m2_output_dir"]
    config.(name) = resolve_path(repo, string(config.(name)));
end
manifest = jsondecode(fileread(manifestPath));
evalData = jsondecode(fileread(evalJsonPath));
nativeAero = jsondecode(fileread(config.d5_native_input));
handoff = jsondecode(fileread(config.handoff));
surrogate = load(config.static_surrogate);
ch3 = load(fullfile(repo, 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat'), 'model');

% 24 exact finalized & comparison operating points:
%   1-5:   D3_02 PM_D*,cal (nominal T177_2024T3, z=0, pulse)
%   6-9:   D3_02 PF_D* Ma 0.6/1.4/4/8 (nominal, z=0; Ma 12 shared with #5)
%   10-14: D3_12 PF_D* Ma 0.6..12 (nominal, z=0)
%   15-19: D3_02 PM_D*,cal (extreme thermal r_E_robustness, z=0, pulse)
%   20-24: D3_02 PM_D*,cal (nominal T177_2024T3, z=0.01 realistic damping, pulse)
targets = { ...
    'D3_02', 'PM_D_star_Ma0p6', 0.6, 'T177_2024T3',    0.00, 'D3_02_reconciled_nom'; ...
    'D3_02', 'PM_D_star_Ma1p4', 1.4, 'T177_2024T3',    0.00, 'D3_02_reconciled_nom'; ...
    'D3_02', 'PM_D_star_Ma4p0', 4.0, 'T177_2024T3',    0.00, 'D3_02_reconciled_nom'; ...
    'D3_02', 'PM_D_star_Ma8p0', 8.0, 'T177_2024T3',    0.00, 'D3_02_reconciled_nom'; ...
    'D3_02', 'PF_D_star',      12.0, 'T177_2024T3',    0.00, 'D3_02_reconciled_nom'; ...
    'D3_02', 'PF_D_star',       0.6, 'T177_2024T3',    0.00, 'D3_02_PF_nom'; ...
    'D3_02', 'PF_D_star',       1.4, 'T177_2024T3',    0.00, 'D3_02_PF_nom'; ...
    'D3_02', 'PF_D_star',       4.0, 'T177_2024T3',    0.00, 'D3_02_PF_nom'; ...
    'D3_02', 'PF_D_star',       8.0, 'T177_2024T3',    0.00, 'D3_02_PF_nom'; ...
    'D3_12', 'PF_D_star',       0.6, 'T177_2024T3',    0.00, 'D3_12_PF_nom'; ...
    'D3_12', 'PF_D_star',       1.4, 'T177_2024T3',    0.00, 'D3_12_PF_nom'; ...
    'D3_12', 'PF_D_star',       4.0, 'T177_2024T3',    0.00, 'D3_12_PF_nom'; ...
    'D3_12', 'PF_D_star',       8.0, 'T177_2024T3',    0.00, 'D3_12_PF_nom'; ...
    'D3_12', 'PF_D_star',      12.0, 'T177_2024T3',    0.00, 'D3_12_PF_nom'; ...
    'D3_02', 'PM_D_star_Ma0p6', 0.6, 'r_E_robustness', 0.00, 'D3_02_reconciled_rob'; ...
    'D3_02', 'PM_D_star_Ma1p4', 1.4, 'r_E_robustness', 0.00, 'D3_02_reconciled_rob'; ...
    'D3_02', 'PM_D_star_Ma4p0', 4.0, 'r_E_robustness', 0.00, 'D3_02_reconciled_rob'; ...
    'D3_02', 'PM_D_star_Ma8p0', 8.0, 'r_E_robustness', 0.00, 'D3_02_reconciled_rob'; ...
    'D3_02', 'PF_D_star',      12.0, 'r_E_robustness', 0.00, 'D3_02_reconciled_rob'; ...
    'D3_02', 'PM_D_star_Ma0p6', 0.6, 'T177_2024T3',    0.01, 'D3_02_reconciled_z01'; ...
    'D3_02', 'PM_D_star_Ma1p4', 1.4, 'T177_2024T3',    0.01, 'D3_02_reconciled_z01'; ...
    'D3_02', 'PM_D_star_Ma4p0', 4.0, 'T177_2024T3',    0.01, 'D3_02_reconciled_z01'; ...
    'D3_02', 'PM_D_star_Ma8p0', 8.0, 'T177_2024T3',    0.01, 'D3_02_reconciled_z01'; ...
    'D3_02', 'PF_D_star',      12.0, 'T177_2024T3',    0.01, 'D3_02_reconciled_z01' ...
};

if caseIndex > 0
    assert(caseIndex <= size(targets, 1), 'Ch5D6TH:Index', 'CaseIndex out of range.');
    runIndices = caseIndex;
else
    runIndices = 1:size(targets, 1);
end

casesOut = cell(1, numel(runIndices));
maxReplayDiff = 0;

for posIdx = 1:numel(runIndices)
    idx = runIndices(posIdx);
    hw = string(targets{idx, 1});
    shape = string(targets{idx, 2});
    mach = double(targets{idx, 3});
    layer = string(targets{idx, 4});
    zetaS = double(targets{idx, 5});
    groupTag = string(targets{idx, 6});

    item = find_manifest_case(manifest.cases, hw, shape, mach);
    row = find_eval_row(evalData.rows, hw, shape, mach, layer, zetaS);
    k = find([config.conditions.mach] == mach, 1);
    cond = config.conditions(k);
    seed = handoff.strategies.M00_ref_on_S.per_mach(k);

    modalPath = resolve_path(repo, string(item.modal_path));
    entries = ch5_rt_build_reference(config, Hardware=item.hardware, SeedEntries=seed, ...
        X_m=reshape(item.x_m, 1, 3), MachIndices=k, AeroSource="native_fluent", ...
        NativeCases=nativeAero.cases, NativeConfigName=shape, Ch3Model=ch3.model, ...
        TrimMode="multistart", StaticOverlay="ch4_surrogate", Surrogate=surrogate, ...
        SetupScratch=false, RequireModal=true, ModalBasisPath=modalPath, RequireReferenceLD=true);
    e = entries{1};

    basePkt = load(resolve_path(repo, string(item.packet_path)));
    modulus = cond.E_nominal_GPa;
    if layer == "r_E_robustness"
        modulus = cond.E_robustness_GPa;
    end
    ratio = modulus / double(basePkt.E_GPa);
    pkt = basePkt;
    pkt.E_GPa = modulus;
    pkt.frequency_Hz = double(basePkt.frequency_Hz) * sqrt(ratio);
    pkt.wrbm_Nm = double(basePkt.wrbm_Nm) * ratio;

    xc = reshape(double(row.weights), 1, 8);
    fp = reshape(double(row.filter_parameters), 1, 7);
    model = ch5_rt_parameters(pkt, e.rigid, Zeta=zetaS, IMUStation="imu_fwd");
    cl0 = ch5_rt_closed_loop(model, xc, Diagnostics=true);
    [F, ~] = ch5_rt_design_filter(cl0.loop, model.frequency_Hz, Decoupled=true, RowNormMIMO=true, ...
        LowpassScale=fp(1), LowpassScaleLat=fp(2), LowpassScaleRud=fp(3), ...
        NotchTriggerDB=fp(4), NotchDenominatorZeta=fp(5), NotchPasses=2, ModalPoles=cl0.modal_open.pole);
    Kff = [fp(6) * cl0.K(:, 1), fp(7) * cl0.K(:, 6)];
    cl = ch5_rt_closed_loop(model, xc, Filter=F, FeedforwardGain=Kff, Diagnostics=true);

    btt = ch5_rt_simulate(cl, Mode="btt", CommandShape="pulse");
    gust = ch5_rt_simulate(cl, Mode="gust", Uref=e.condition.U_ref_m_s);

    diffTip = abs(max(btt.tip_rms_m, [], 'all') - double(row.maneuver_tip_rms_m));
    assert(diffTip < 1e-6, 'Ch5D6TH:Mismatch', 'Replay maneuver_tip_rms mismatch %.3e on %s Ma=%g.', diffTip, shape, mach);
    maxReplayDiff = max(maxReplayDiff, diffTip);

    pCase = btt.cases{1};
    rCase = btt.cases{2};
    [~, worstIdx] = max(cellfun(@(c) c.wrbm_peak_Nm, gust.cases));
    gCase = gust.cases{worstIdx};

    % Compact decimation (every 2nd sample ~0.02 s, always keeping end)
    ip = decimate_idx(numel(pCase.time_s), 2);
    ir = decimate_idx(numel(rCase.time_s), 2);
    ig = decimate_idx(numel(gCase.time_s), 2);

    pTipMm = 1000.0 * (cl.Ctip * pCase.state);
    gTipMm = 1000.0 * (cl.Ctip * gCase.state);
    gWrbmKNm = 1e-3 * (cl.Cwrbm * gCase.state);

    rec = struct();
    rec.group = groupTag;
    rec.candidate_id = hw;
    rec.shape = shape;
    rec.mach = mach;
    rec.thermal_profile = layer;
    rec.zeta_s = zetaS;
    rec.pass = logical(row.pass);
    rec.K_A = double(row.K_A);
    rec.J_C = double(row.J_C);
    rec.J_S_D = double(row.J_S_D);
    rec.gm_min_dB = double(row.gm_min_dB);
    rec.pm_min_deg = double(row.pm_min_deg);
    rec.L_peak_el_dB = double(row.L_peak_el_dB);
    rec.pitch_t90_s = double(row.pitch_t90_s);
    rec.roll_t90_s = double(row.roll_t90_s);
    rec.profile_s = btt.profile_s;
    rec.trim_deg = reshape(pCase.trim_deg, 1, 3);
    rec.pitch = struct( ...
        't_s', pCase.time_s(ip), ...
        'd_alpha_deg', rad2deg(pCase.state(1, ip)), ...
        'beta_deg', rad2deg(pCase.state(2, ip)), ...
        'delta_deg', pCase.actuator_deg(:, ip), ...
        'tip_left_mm', pTipMm(1, ip), ...
        'act_peak_deg', reshape(pCase.actuator_peak_deg, 1, 3), ...
        'act_rate_peak_deg_s', reshape(pCase.actuator_rate_peak_deg_s, 1, 3));
    rec.roll = struct( ...
        't_s', rCase.time_s(ir), ...
        'd_phi_deg', rad2deg(rCase.state(6, ir)), ...
        'beta_deg', rad2deg(rCase.state(2, ir)), ...
        'delta_deg', rCase.actuator_deg(:, ir), ...
        'act_peak_deg', reshape(rCase.actuator_peak_deg, 1, 3), ...
        'act_rate_peak_deg_s', reshape(rCase.actuator_rate_peak_deg_s, 1, 3));
    rec.gust = struct( ...
        't_s', gCase.time_s(ig), ...
        'gradient_m', double(gCase.gradient_m), ...
        'Uref_m_s', double(e.condition.U_ref_m_s), ...
        'tip_left_mm', gTipMm(1, ig), ...
        'wrbm_left_kNm', gWrbmKNm(1, ig), ...
        'delta_deg', gCase.actuator_deg(:, ig), ...
        'tip_peak_mm', 1000.0 * double(gCase.tip_peak_m), ...
        'wrbm_peak_kNm', 1e-3 * double(gCase.wrbm_peak_Nm), ...
        'act_peak_deg', reshape(gCase.actuator_peak_deg, 1, 3), ...
        'act_rate_peak_deg_s', reshape(gCase.actuator_rate_peak_deg_s, 1, 3));

    casesOut{posIdx} = rec;
    fprintf('TH_OK [%02d/%02d] %s %s Ma=%g (%s) diff=%.2e\n', ...
        idx, size(targets, 1), groupTag, shape, mach, layer, diffTip);
end

summary = struct('schema', 'ch5_v2_d6_time_histories_v1', 'count', numel(casesOut), ...
    'max_replay_tip_rms_diff_m', maxReplayDiff, 'cases', {casesOut});
outFile = resolve_path(repo, outputJsonPath);
outDir = fileparts(outFile);
if ~isfolder(outDir), mkdir(outDir); end
fid = fopen(outFile, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Ch5D6TH:Write', 'Failed to open output JSON.');
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(summary, ConvertInfAndNaN=true));
clear cleanup
fprintf('TH_DONE count=%d max_diff=%.3e\n', numel(casesOut), maxReplayDiff);
end

function idx = decimate_idx(n, step)
idx = 1:step:n;
if idx(end) ~= n
    idx(end + 1) = n;
end
end

function item = find_manifest_case(cases, hw, shape, mach)
for j = 1:numel(cases)
    if iscell(cases), c = cases{j}; else, c = cases(j); end
    if string(c.candidate_id) == hw && string(c.shape) == shape && abs(double(c.mach) - mach) < 1e-9
        item = c;
        return
    end
end
error('Ch5D6TH:Manifest', 'Missing manifest case %s %s Ma=%g.', hw, shape, mach);
end

function row = find_eval_row(rows, hw, shape, mach, layer, zetaS)
for j = 1:numel(rows)
    if iscell(rows), r = rows{j}; else, r = rows(j); end
    if string(r.candidate_id) == hw && string(r.shape) == shape && abs(double(r.mach) - mach) < 1e-9 && ...
            string(r.controller) == "C5a" && string(r.thermal_profile) == layer && ...
            abs(double(r.zeta_s) - zetaS) < 1e-9 && string(r.command_shape) == "pulse"
        row = r;
        return
    end
end
error('Ch5D6TH:EvalRow', 'Missing eval row %s %s Ma=%g %s z=%g.', hw, shape, mach, layer, zetaS);
end

function value = resolve_path(repo, value)
value = replace(string(value), "\", "/");
if ~ispc && ~isempty(regexp(value, '^[A-Za-z]:/', 'once'))
    token = strfind(value, "/output/");
    assert(~isempty(token), 'Ch5D6TH:Path', 'Remote input must be repository-relative output.');
    value = extractAfter(value, token(1));
end
if ~(startsWith(value, "/") || ~isempty(regexp(value, '^[A-Za-z]:(/|$)', 'once')))
    value = string(fullfile(repo, value));
end
end
