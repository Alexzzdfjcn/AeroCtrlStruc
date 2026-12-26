function summary = run_ch5_rt_m6_c5_eval(configPath, m6Dir, outJsonPath, options)
%RUN_CH5_RT_M6_C5_EVAL Evaluate symmetric m6 cases across C4, C4p, C5a, C5b and zeta_s in {0, 0.01}.
arguments
    configPath (1,1) string
    m6Dir (1,1) string
    outJsonPath (1,1) string
    options.Cases (1,:) string = ["PM_D_star_Ma8p0@8", "PM_D_star_Ma12p0@12", "PF_D_star@8", "PF_D_star@12"]
    options.Controllers (1,:) string = ["C4", "C4p", "C5a", "C5b"]
    options.Zetas (1,:) double = [0, 0.01]
    options.Budget (1,1) double {mustBeInteger,mustBePositive} = 64
    options.ThermalReductionPct (1,:) double = []
    options.DecoupleSigmaAllow (1,1) logical = true
    options.SigmaAllowMPa (1,1) double = NaN
    options.SaveTimeHistoryDir (1,1) string = ""
    options.CommandShape (1,1) string {mustBeMember(options.CommandShape,["step","pulse"])} = "step"
    options.ReplaySummaryJson (1,1) string = ""
end

config = jsondecode(fileread(configPath));
scratch = fullfile(config.local_scratch, 'tmp');
if ~isfolder(scratch), mkdir(scratch); end
setenv('TMP', scratch); setenv('TEMP', scratch); setenv('TMPDIR', scratch);
ch5Root = fileparts(configPath);
pathCandidates = { ...
    fullfile(m6Dir, 'matlab_src'), ...
    fullfile(ch5Root, 'matlab/ch5_rt_ase'), ...
    fullfile(ch5Root, 'matlab/rt_morph_coopt'), ...
    fullfile(ch5Root, 'matlab/rigid6dof'), ...
    fullfile(config.ch4_root, 'matlab/ch4_static')};
for ip = 1:numel(pathCandidates)
    if isfolder(pathCandidates{ip})
        addpath(pathCandidates{ip});
    end
end

if strlength(options.SaveTimeHistoryDir) > 0 && ~isfolder(options.SaveTimeHistoryDir)
    mkdir(options.SaveTimeHistoryDir);
end
replayRows = [];
if strlength(options.ReplaySummaryJson) > 0
    replayData = jsondecode(fileread(options.ReplaySummaryJson));
    replayRows = replayData.rows;
end

rows = {};
for ic = 1:numel(options.Cases)
    parts = split(options.Cases(ic), "@");
    shape = parts(1);
    mach = str2double(parts(2));
    kIdx = find(abs([config.conditions.mach] - mach) < 1e-8);
    assert(isscalar(kIdx), 'Unknown Mach %g', mach);

    refs = ch5_rt_m6_reference(configPath, m6Dir, shape, RequireModal=true);
    ref = refs{kIdx};
    caseDir = fullfile(m6Dir, shape);
    if mach <= 4.0
        tag = strrep(sprintf('%.1f', mach), '.', 'p');
        rfaPath = fullfile(caseDir, "gaf_sub7_Ma" + tag, 'validated_hybrid_packet.mat');
    else
        tag = strrep(sprintf('%.1f', mach), '.', 'p');
        rfaPath = fullfile(caseDir, "piston_Ma" + tag, 'validated_hybrid_packet.mat');
    end
    basePacket = load(rfaPath);
    stress = load(fullfile(caseDir, 'results_analysis/native_modal_stress.mat'));

    redList = options.ThermalReductionPct;
    if isempty(redList)
        redList = round((1 - double(basePacket.E_GPa) / 70.0) * 100);
    end

    for ir = 1:numel(redList)
        redPct = redList(ir);
        packet = scale_packet_modulus(basePacket, redPct);
        refCur = ref;
        refCur.condition.E_GPa = 70.0 * (1.0 - redPct / 100.0);
        if isfinite(options.SigmaAllowMPa)
            refCur.condition.sigma_allow_MPa = double(options.SigmaAllowMPa);
        elseif options.DecoupleSigmaAllow
            if isfield(ref.condition, 'sigma_allow_nominal_MPa')
                refCur.condition.sigma_allow_MPa = double(ref.condition.sigma_allow_nominal_MPa);
            end
        else
            refCur.condition.sigma_allow_MPa = (350.0 / 1.5) * (1.0 - redPct / 100.0);
        end

        for iz = 1:numel(options.Zetas)
            zeta = options.Zetas(iz);
            for il = 1:numel(options.Controllers)
                label = options.Controllers(il);
                t0 = tic;
                mode = mode_for_label(label);
                if ~isempty(replayRows)
                    rowMatch = find_replay_row(replayRows, shape, mach, zeta, label);
                    w = double(rowMatch.weights(:))';
                    fp = double(rowMatch.filter_parameters(:))';
                    opt = struct('best', struct('weights', w, 'filter', fp));
                    fullRes = ch5_rt_case_evaluate(refCur, packet, label, w, fp, zeta, stress, ...
                        Stage=3, Full=true, IMUStation="imu_fwd", CommandShape=options.CommandShape);
                else
                    evaluator = @(xc, fp, st) ch5_rt_case_evaluate(refCur, packet, label, xc, fp, zeta, stress, ...
                        Stage=st, Full=false, FastBTT=true, IMUStation="imu_fwd", CommandShape=options.CommandShape);
                    opt = ch5_rt_retune_xc(evaluator, refCur.weights, Budget=options.Budget, Filter=true, Mode=mode);
                    fullRes = ch5_rt_case_evaluate(refCur, packet, label, opt.best.weights, opt.best.filter, zeta, stress, ...
                        Stage=3, Full=true, IMUStation="imu_fwd", CommandShape=options.CommandShape);
                end
                if ~fullRes.pass && isfield(opt, 'top_candidates') && ~isempty(opt.top_candidates)
                    bestRank = full_rank(fullRes);
                    tried = 0;
                    for it = 1:numel(opt.top_candidates)
                        cand = opt.top_candidates(it);
                        if norm(log10(cand.weights) - log10(opt.best.weights), inf) < 1e-6 && ...
                                norm(cand.filter - opt.best.filter, inf) < 1e-6
                            continue
                        end
                        candFull = ch5_rt_case_evaluate(refCur, packet, label, cand.weights, cand.filter, zeta, stress, ...
                            Stage=3, Full=true, IMUStation="imu_fwd", CommandShape=options.CommandShape);
                        tried = tried + 1;
                        candRank = full_rank(candFull);
                        if candFull.pass || (candRank < bestRank)
                            fullRes = candFull;
                            opt.best.weights = cand.weights;
                            opt.best.filter = cand.filter;
                            opt.best.pass = candFull.pass;
                            bestRank = candRank;
                        end
                        if fullRes.pass || tried >= 2
                            break
                        end
                    end
                end
                elapsed = toc(t0);
                rec = summarize_result(shape, mach, redPct, zeta, label, opt, fullRes, elapsed, options.CommandShape, refCur.condition.sigma_allow_MPa);
                rows{end+1} = rec; %#ok<AGROW>
                if rec.pass
                    fprintf('M6 %-18s Ma=%-4.1f red=%2d%% z=%.2f %-3s pass=1 sig=%+.3f Lpk=%+.2f GM=%.1f PM=%.1f pt90=%.2f rt90=%.2f dr=%.3f qF=%.2f JC=%.3f (%.1fs)\n', ...
                        shape, mach, round(redPct), zeta, label, rec.sigma_max, rec.L_peak_el_dB, ...
                        rec.min_GM_dB, rec.min_PM_deg, rec.pitch_t90_s, rec.roll_t90_s, rec.pitch_dr_peak_deg, ...
                        rec.qF_over_qnom, rec.J_C, elapsed);
                else
                    fprintf('M6 %-18s Ma=%-4.1f red=%2d%% z=%.2f %-3s pass=0 sig=%+.3f Lpk=%+.2f GM=%.1f PM=%.1f pt90=%.2f rt90=%.2f pOS=%.1f rOS=%.1f rU=%.4f dr=%.3f qF=%.2f qV=%.2f fail=%s (%.1fs)\n', ...
                        shape, mach, round(redPct), zeta, label, rec.sigma_max, rec.L_peak_el_dB, ...
                        rec.min_GM_dB, rec.min_PM_deg, rec.pitch_t90_s, rec.roll_t90_s, ...
                        rec.pitch_os_pct, rec.roll_os_pct, rec.roll_undershoot_deg, rec.pitch_dr_peak_deg, ...
                        rec.qF_over_qnom, rec.quality_violation, strjoin(string(rec.failed_gates), ','), elapsed);
                end
                if strlength(options.SaveTimeHistoryDir) > 0
                    save_name = sprintf('th_%s_Ma%s_red%02d_z%02d_%s.mat', ...
                        shape, strrep(sprintf('%.1f', mach), '.', 'p'), round(redPct), round(zeta*100), label);
                    th = extract_time_history(fullRes, rec);
                    save(fullfile(options.SaveTimeHistoryDir, save_name), '-struct', 'th');
                end
            end
        end
    end
end

summary = struct('schema', 'm6_c5_eval_v1', 'command_shape', char(options.CommandShape), 'rows', {rows});
outDir = fileparts(outJsonPath);
if ~isempty(outDir) && ~isfolder(outDir), mkdir(outDir); end
fid = fopen(outJsonPath, 'w', 'n', 'UTF-8');
assert(fid >= 0); cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(summary, PrettyPrint=true));
end

function matched = find_replay_row(replayRows, shape, mach, zeta, label)
for k = 1:numel(replayRows)
    if iscell(replayRows), r = replayRows{k}; else, r = replayRows(k); end
    if strcmp(char(r.shape), char(shape)) && abs(double(r.mach) - mach) < 1e-6 && ...
            abs(double(r.zeta_s) - zeta) < 1e-9 && strcmp(char(r.label), char(label))
        matched = r;
        return
    end
end
error('Ch5RT:ReplayMissing', 'Missing replay row for %s Ma=%g zeta=%.2f %s', char(shape), mach, zeta, char(label));
end

function r = full_rank(res)
qv = 0;
if isfield(res, 'flight_quality') && isfield(res.flight_quality, 'quality_violation') && isfinite(res.flight_quality.quality_violation)
    qv = double(res.flight_quality.quality_violation);
end
r = double(res.score) + qv;
if ~res.pass
    r = r + 1e3 * numel(res.failed_gates);
end
end

function mode = mode_for_label(label)
switch label
    case "C4"
        mode = "m3_enhanced";
    case "C4p"
        mode = "c4p_decoupled";
    case "C5a"
        mode = "c5a_2dof_mimo";
    case "C5b"
        mode = "c5b_kalman_lqg";
    otherwise
        error('Unsupported controller label: %s', label);
end
end

function packet = scale_packet_modulus(basePacket, redPct)
packet = basePacket;
eBase = double(basePacket.E_GPa);
eNew = 70.0 * (1.0 - double(redPct) / 100.0);
packet.E_GPa = eNew;
if abs(eNew - eBase) > 1e-9
    ratio = eNew / eBase;
    packet.frequency_Hz = double(basePacket.frequency_Hz) * sqrt(ratio);
    packet.wrbm_Nm = double(basePacket.wrbm_Nm) * ratio;
end
end

function rec = summarize_result(shape, mach, redPct, zeta, label, opt, res, elapsed, commandShape, sigmaAllowMPa)
fq = struct();
if isfield(res, 'flight_quality'), fq = res.flight_quality; end
pt90 = NaN; rt90 = NaN; pOS = NaN; rOS = NaN; pBeta = NaN; rBeta = NaN;
pDr = NaN; rDr = NaN; rUnder = NaN; rHoldErr = NaN; rEndErr = NaN;
jc = NaN; qViol = NaN; r1Pass = false; pDecPass = false;
if isfield(fq, 'J_Ck'), jc = double(fq.J_Ck); end
if isfield(fq, 'r1_pass'), r1Pass = logical(fq.r1_pass); end
if isfield(fq, 'pitch_decoupling_pass'), pDecPass = logical(fq.pitch_decoupling_pass); end
if isfield(fq, 'quality_violation'), qViol = double(fq.quality_violation); end
if isfield(fq, 'pitch_t90_s'), pt90 = double(fq.pitch_t90_s); end
if isfield(fq, 'roll_t90_s'), rt90 = double(fq.roll_t90_s); end
if isfield(fq, 'pitch_overshoot_pct'), pOS = double(fq.pitch_overshoot_pct); end
if isfield(fq, 'roll_overshoot_pct'), rOS = double(fq.roll_overshoot_pct); end
if isfield(fq, 'pitch_beta_peak_deg'), pBeta = double(fq.pitch_beta_peak_deg); end
if isfield(fq, 'roll_beta_peak_deg'), rBeta = double(fq.roll_beta_peak_deg); end
if isfield(fq, 'pitch_dr_peak_deg'), pDr = double(fq.pitch_dr_peak_deg); end
if isfield(fq, 'roll_undershoot_deg'), rUnder = double(fq.roll_undershoot_deg); end
if isfield(fq, 'roll_hold_error_pct'), rHoldErr = double(fq.roll_hold_error_pct); end
if isfield(fq, 'roll_end_error_pct'), rEndErr = double(fq.roll_end_error_pct); end
if isfield(res, 'maneuver') && isfield(res.maneuver, 'cases') && numel(res.maneuver.cases) >= 2
    if isnan(pDr), pDr = max(abs(res.maneuver.cases{1}.actuator_peak_deg(3)), 0); end
    rDr = max(abs(res.maneuver.cases{2}.actuator_peak_deg(3)), 0);
end
qF = NaN; qFopen = NaN;
if isfield(res, 'pressure') && isfield(res.pressure, 'qF_lower_ratio')
    qvec = double(res.pressure.qF_lower_ratio);
    if numel(qvec) >= 1, qFopen = qvec(1); end
    if numel(qvec) >= 2, qF = qvec(2); end
end
tipRmsGust = NaN; wrbmRmsGust = NaN; stressRatio = NaN;
if isfield(res, 'gust') && isfield(res.gust, 'tip_rms_m')
    tipRmsGust = max(double(res.gust.tip_rms_m));
    wrbmRmsGust = max(double(res.gust.wrbm_rms_Nm));
    stressRatio = double(res.gust.stress_ratio);
end
tipPeakBtt = NaN; wrbmPeakBtt = NaN;
if isfield(res, 'maneuver') && isfield(res.maneuver, 'tip_peak_m')
    tipPeakBtt = double(res.maneuver.tip_peak_m);
    wrbmPeakBtt = double(res.maneuver.wrbm_peak_Nm);
end
tipPeakGust = NaN; wrbmPeakGust = NaN;
if isfield(res, 'discrete_gust') && isfield(res.discrete_gust, 'tip_peak_m')
    tipPeakGust = double(res.discrete_gust.tip_peak_m);
    wrbmPeakGust = double(res.discrete_gust.wrbm_peak_Nm);
end
failed = res.failed_gates;
if ischar(failed), failed = {failed}; end
if isempty(failed), failed = {}; end
sigmaMax = NaN;
if isfield(res, 'sigma_max'), sigmaMax = double(res.sigma_max); end
gmVec = NaN(1, 3); pmVec = NaN(1, 3);
if isfield(res, 'GM_dB'), gmVec = double(res.GM_dB(:))'; end
if isfield(res, 'PM_deg'), pmVec = double(res.PM_deg(:))'; end
lPeakEl = NaN; lPeakCh = NaN(1, 3);
if isfield(res, 'L_peak_el_dB'), lPeakEl = double(res.L_peak_el_dB); end
if isfield(res, 'L_peak_el_channels_dB'), lPeakCh = double(res.L_peak_el_channels_dB(:))'; end
minCz = NaN; minOm = NaN; minCm = NaN;
if isfield(res, 'modal_closed') && isfield(res.modal_closed, 'zeta') && ~isempty(res.modal_closed.zeta)
    minCz = min(double(res.modal_closed.zeta));
end
if isfield(res, 'modal_open') && isfield(res.modal_open, 'mac') && ~isempty(res.modal_open.mac)
    minOm = min(double(res.modal_open.mac));
end
if isfield(res, 'modal_closed') && isfield(res.modal_closed, 'mac') && ~isempty(res.modal_closed.mac)
    minCm = min(double(res.modal_closed.mac));
end
rec = struct( ...
    'shape', char(shape), 'mach', double(mach), 'reduction_pct', double(redPct), 'E_GPa', 70.0*(1-redPct/100.0), ...
    'sigma_allow_MPa', double(sigmaAllowMPa), ...
    'command_shape', char(commandShape), ...
    'zeta_s', double(zeta), 'label', char(label), 'pass', logical(res.pass), 'r1_pass', r1Pass, ...
    'sigma_max', sigmaMax, ...
    'GM_dB', gmVec, 'PM_deg', pmVec, ...
    'min_GM_dB', min(gmVec), 'min_PM_deg', min(pmVec), ...
    'L_peak_el_dB', lPeakEl, 'L_peak_el_channels_dB', lPeakCh, ...
    'min_closed_zeta', minCz, ...
    'min_open_mac', minOm, 'min_closed_mac', minCm, ...
    'qF_over_qnom', qF, 'qF_open_over_qnom', qFopen, 'J_C', jc, ...
    'pitch_t90_s', pt90, 'roll_t90_s', rt90, 'pitch_os_pct', pOS, 'roll_os_pct', rOS, ...
    'pitch_beta_peak_deg', pBeta, 'roll_beta_peak_deg', rBeta, ...
    'pitch_dr_peak_deg', pDr, 'roll_dr_peak_deg', rDr, ...
    'roll_undershoot_deg', rUnder, 'roll_hold_error_pct', rHoldErr, 'roll_end_error_pct', rEndErr, ...
    'quality_violation', qViol, 'pitch_decoupling_pass', pDecPass, ...
    'btt_tip_peak_m', tipPeakBtt, 'btt_wrbm_peak_Nm', wrbmPeakBtt, ...
    'gust_tip_rms_m', tipRmsGust, 'gust_wrbm_rms_Nm', wrbmRmsGust, ...
    'gust_tip_peak_m', tipPeakGust, 'gust_wrbm_peak_Nm', wrbmPeakGust, ...
    'stress_ratio', stressRatio, ...
    'weights', double(opt.best.weights(:))', 'filter_parameters', double(opt.best.filter(:))', ...
    'failed_gates', {failed}, 'elapsed_s', double(elapsed));
end

function th = extract_time_history(res, rec)
th = struct('meta', rec, 'command_shape', rec.command_shape);
if isfield(res, 'maneuver') && isfield(res.maneuver, 'cases') && numel(res.maneuver.cases) >= 2
    p = res.maneuver.cases{1}; r = res.maneuver.cases{2};
    th.btt_pitch_t = p.time_s; th.btt_pitch_x = p.state(1:6, :);
    th.btt_roll_t = r.time_s; th.btt_roll_x = r.state(1:6, :);
    th.btt_pitch_act_deg = p.actuator_peak_deg; th.btt_roll_act_deg = r.actuator_peak_deg;
    if isfield(p, 'actuator_deg'), th.btt_pitch_delta_deg = p.actuator_deg; end
    if isfield(r, 'actuator_deg'), th.btt_roll_delta_deg = r.actuator_deg; end
    if isfield(p, 'trim_deg'), th.trim_deg = p.trim_deg; end
end
if isfield(res, 'discrete_gust') && isfield(res.discrete_gust, 'cases') && ~isempty(res.discrete_gust.cases)
    [~, worst] = max(cellfun(@(c) c.tip_peak_m, res.discrete_gust.cases));
    g = res.discrete_gust.cases{worst};
    th.gust_t = g.time_s; th.gust_gradient_m = g.gradient_m;
    th.gust_tip_peak_m = g.tip_peak_m; th.gust_wrbm_peak_Nm = g.wrbm_peak_Nm;
end
end
