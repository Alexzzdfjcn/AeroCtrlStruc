function test_ch5_rt_c5_units(configPath)
%TEST_CH5_RT_C5_UNITS Verify C4/C4p non-regression, C5a 2-DOF invariance, and C5b loop closure.
config = jsondecode(fileread(configPath));
root = fileparts(configPath);
mainRoot = fullfile(fileparts(config.ch4_root), 'AeroCtrlStruc');
addpath(fullfile(root, 'matlab/ch5_rt_ase'), fullfile(mainRoot, 'matlab/rt_morph_coopt'), fullfile(mainRoot, 'matlab/rigid6dof'));
if isfield(config, 'ch4_root')
    addpath(fullfile(config.ch4_root, 'matlab/ch4_static'));
end
refs = ch5_rt_d4_reference(configPath, 'PM_D_star_Ma12p0', RequireModal=true);
ref = refs{5};
caseDir = fullfile(root, 'output/MA37B_RT_Ch5_ASE/m4_morph_coopt/PM_D_star_Ma12p0');
rfaFile = fullfile(caseDir, 'piston_Ma12p0/validated_rfa_packet.mat');
if ~isfile(rfaFile)
    rfaFile = fullfile(caseDir, 'piston_Ma12p0/validated_rfa_Ma12p0.mat');
end
if ~isfile(rfaFile)
    rfaFile = '/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE/m6_symmetric_c5_closing/_unit/validated_rfa_packet.mat';
end
packet = load(rfaFile);
model = ch5_rt_parameters(packet, ref.rigid, Zeta=0.01, IMUStation="imu_fwd");

% 1. C4p non-regression check
cl0 = ch5_rt_closed_loop(model, ref.weights, Diagnostics=true);
[F4p, ~] = ch5_rt_design_filter(cl0.loop, model.frequency_Hz, Decoupled=true, ...
    LowpassScale=1.0, LowpassScaleLat=1.2, LowpassScaleRud=0.6, NotchTriggerDB=-8.5, ModalPoles=cl0.modal_open.pole);
assert(norm(dcgain(F4p) - eye(3), 'fro') < 1e-8, 'C4p dcgain failed');

% 2. C5a 2-DOF feedforward leaves Acl, GM, PM, L_peak_el_dB invariant
[F5a, ~] = ch5_rt_design_filter(cl0.loop, model.frequency_Hz, Decoupled=true, RowNormMIMO=true, ...
    LowpassScale=1.8, LowpassScaleLat=2.0, LowpassScaleRud=1.0, NotchTriggerDB=-9.5, ...
    NotchDenominatorZeta=0.10, NotchPasses=3, ModalPoles=cl0.modal_open.pole);
cr = freqresp(F5a, 1.0);
assert(norm(cr(1, 2:3), 'fro') < 1e-10 && norm(cr(2:3, 1), 'fro') < 1e-10, 'C5a cross-leakage!');
cl5_0 = ch5_rt_closed_loop(model, ref.weights, Filter=F5a, FeedforwardGain=zeros(3, 2));
Kff = [0.9 * cl0.K(:, 1), 0.9 * cl0.K(:, 6)];
cl5_f = ch5_rt_closed_loop(model, ref.weights, Filter=F5a, FeedforwardGain=Kff);
assert(max(abs(cl5_0.sigma_max - cl5_f.sigma_max)) < 1e-12, 'C5a altered sigma_max!');
assert(max(abs(cl5_0.GM_dB - cl5_f.GM_dB)) < 1e-10, 'C5a altered GM!');
assert(max(abs(cl5_0.PM_deg - cl5_f.PM_deg)) < 1e-10, 'C5a altered PM!');
assert(abs(cl5_0.L_peak_el_dB - cl5_f.L_peak_el_dB) < 1e-10, 'C5a altered L_peak_el_dB!');
fprintf('UNIT_C5A_PASS L_peak=%.2f dB (inv diff=%.2e)\n', cl5_f.L_peak_el_dB, abs(cl5_0.L_peak_el_dB - cl5_f.L_peak_el_dB));

% 3. C5b Kalman LQG loop closure identity: pole(feedback(L, I)) == eig(Acl)
lqgP = [0.0, -1.0, -1.0, -9.0, 2.5, 0.5, 0.5];
clb = ch5_rt_lqg_observer(model, ref.weights, lqgP, SigmaW=ref.condition.sigma_w_m_s, Diagnostics=true);
if ~clb.valid
    error('Ch5RT:C5b', 'C5b failed to construct valid observer: %s', char(string(clb.reason)));
end
keep = setdiff(1:size(clb.A, 1), model.idx.gust);
eAcl = sort(eig(clb.A(keep, keep)));
eFb = sort(pole(feedback(clb.loop, eye(3))));
assert(numel(eAcl) == numel(eFb), 'C5b pole count mismatch!');
eigErr = max(abs(eAcl - eFb)) / max(1, max(abs(eAcl)));
assert(eigErr < 1e-5, 'C5b feedback(L, I) != Acl (rel err %.3e)', eigErr);
fprintf('UNIT_C5B_PASS eigErr=%.3e sigma=%.4f L_peak=%.2f dB GM=[%.1f %.1f %.1f]\n', ...
    eigErr, clb.sigma_max, clb.L_peak_el_dB, clb.GM_dB(1), clb.GM_dB(2), clb.GM_dB(3));

% 4. Schur elastic_peaks equivalence & minimal 2-state notch checks + single-eval timings
tPk = tic;
pk = ch5_rt_elastic_peaks(cl5_f.loop, model.frequency_Hz, [cl5_f.modal_open.pole; cl5_f.modal_closed.pole]);
dtPk = toc(tPk);
refResp = freqresp(cl5_f.loop, pk.sample_rad_s);
refVals = zeros(numel(pk.sample_rad_s), 4);
others = [2 3; 1 3; 1 2];
for k = 1:numel(pk.sample_rad_s)
    R = refResp(:, :, k);
    refVals(k, 1) = max(svd(R));
    for ch = 1:3
        o = others(ch, :);
        M = eye(2) + R(o, o);
        refVals(k, ch + 1) = abs(R(ch, ch) - R(ch, o) * (M \ R(o, ch)));
    end
end
schurDiff = max(abs(pk.sample_values - refVals), [], 'all');
schurRelDiff = schurDiff / max(1, max(abs(refVals), [], 'all'));
assert(schurDiff < 1e-9, 'Schur elastic_peaks mismatch: abs=%.3e rel=%.3e', schurDiff, schurRelDiff);
dcErr = norm(dcgain(F5a) - eye(3), 'fro');
assert(dcErr < 1e-10, 'Minimal notch DC gain mismatch: %.3e', dcErr);
crossErr = max(norm(cr(1, 2:3), 'fro'), norm(cr(2:3, 1), 'fro'));
assert(crossErr < 1e-12, 'Minimal notch cross-leakage: %.3e', crossErr);
fprintf('UNIT_FAST_PEAKS_PASS states=%d schurDiff=%.2e rel=%.2e dcErr=%.2e crossErr=%.2e t_peaks=%.3fs\n', ...
    size(F5a.A, 1), schurDiff, schurRelDiff, dcErr, crossErr, dtPk);

stress = struct('TrimVM_by_subcase_Pa', zeros(1, 5), 'StressTensorMap_E0', zeros(1, 3, 12));
t5a = tic;
ch5_rt_case_evaluate(ref, packet, "C5a", ref.weights, [1.5 1.8 1.0 -9.0 0.10 0.8 0.8], 0.01, stress, Stage=3, Full=false, FastBTT=true, IMUStation="imu_fwd");
dt5a = toc(t5a);
t5b = tic;
ch5_rt_case_evaluate(ref, packet, "C5b", ref.weights, lqgP, 0.01, stress, Stage=3, Full=false, FastBTT=true, IMUStation="imu_fwd");
dt5b = toc(t5b);
fprintf('UNIT_TIMING C5a_single=%.3fs C5b_single=%.3fs\n', dt5a, dt5b);

% 5. Ideal single step vs pulse behavior & actuator_deg history (reuse verified stable clb)
assert(clb.sigma_max < 0, 'Expected stable test closed-loop for step/pulse check (sigma=%.3f)', clb.sigma_max);
simStep = ch5_rt_simulate(clb, Mode="btt", CommandShape="step", Dt=0.05);
assert(simStep.command_shape == "step", 'Expected default step command_shape');
assert(simStep.cases{1}.time_s(end) == 15, 'Expected 15 s step window at Ma=12');
assert(isequal(size(simStep.cases{1}.actuator_deg), [3, numel(simStep.cases{1}.time_s)]), 'actuator_deg must be 3xN');
tPre = simStep.cases{1}.time_s <= 1.0 + 1e-12;
assert(max(abs(simStep.cases{1}.state(1:6, tPre)), [], 'all') < 1e-12, 'Step response must be ~0 for t <= 1.0 s');
yEndStep = simStep.cases{2}.state(6, end) / deg2rad(5);
assert(yEndStep > 0.70 && yEndStep < 1.15, 'Ideal step roll should hold near target at 15 s (got %.4f)', yEndStep);
simPulse = ch5_rt_simulate(clb, Mode="btt", CommandShape="pulse", Dt=0.05);
assert(simPulse.cases{1}.time_s(end) == 20, 'Expected 20 s pulse window at Ma=12');
yEndPulse = simPulse.cases{2}.state(6, end) / deg2rad(5);
assert(abs(yEndPulse) < 0.15, 'Pulse roll should return near 0.0 at window end (got %.4f)', yEndPulse);
evStep = ch5_rt_case_evaluate(ref, packet, "C5b", ref.weights, lqgP, 0.01, stress, ...
    Stage=3, Full=false, FastBTT=true, EvaluateStableMetrics=true, IMUStation="imu_fwd", CommandShape="step");
assert(evStep.flight_quality.command_shape == "step", 'flight_quality command_shape mismatch');
yr = evStep.maneuver.cases{2}.state(6, end) / deg2rad(5);
expectedEndErr = abs(yr - 1.0) * 100;
assert(abs(evStep.flight_quality.roll_end_error_pct - expectedEndErr) < 1e-8, 'Step roll_end_error_pct mismatch');
assert(isequal(size(evStep.maneuver.cases{1}.actuator_deg), [3, numel(evStep.maneuver.cases{1}.time_s)]), 'Proxy actuator_deg must be 3xN');
fprintf('UNIT_STEP_VS_PULSE_PASS yEndStep=%.4f yEndPulse=%.4f rollEndErrPct=%.4f%%\n', yEndStep, yEndPulse, expectedEndErr);
end
