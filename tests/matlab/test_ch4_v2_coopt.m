function tests = test_ch4_v2_coopt
%TEST_CH4_V2_COOPT Unit & smoke regressions for Ch4 v2 MATLAB co-optimization.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
testCase.TestData.oldPath = path;
addpath(fullfile(root, 'matlab', 'ch4_static'), ...
    fullfile(root, 'matlab', 'rt_morph_coopt'), ...
    fullfile(root, 'matlab', 'rigid6dof'));
testCase.TestData.root = root;
testCase.TestData.tmpDir = tempname;
mkdir(testCase.TestData.tmpDir);

surrPath = fullfile(root, 'output', 'MA37B_RT_Ch4_Static_Aeroelastic', 'step5_doe_7d', 'ch4_static_surrogate.mat');
ch3Mat = fullfile(root, 'output', 'MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt', 'results_analysis', 'chapter3_rt_coopt_results.mat');
testCase.TestData.surr = load(surrPath);
S3 = load(ch3Mat, 'model');
testCase.TestData.ch3Model = S3.model;
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
if isfield(testCase.TestData, 'tmpDir') && isfolder(testCase.TestData.tmpDir)
    assert(startsWith(string(testCase.TestData.tmpDir), string(tempdir)));
    rmdir(testCase.TestData.tmpDir, 's');
end
end

function testCheckcodeZeroWarnings(testCase)
root = testCase.TestData.root;
files = dir(fullfile(root, 'matlab', 'ch4_static', '*.m'));
verifyGreaterThanOrEqual(testCase, numel(files), 8);
for i = 1:numel(files)
    fpath = fullfile(files(i).folder, files(i).name);
    msgs = checkcode(fpath, '-id');
    verifyEmpty(testCase, msgs, sprintf('checkcode issues in %s', files(i).name));
end
end

function testConvexHullContainmentAndProjection(testCase)
surr = testCase.TestData.surr;
ch3Model = testCase.TestData.ch3Model;
hull61 = ch4_build_hull(surr, ch3Model, "surr_61");

verifyEqual(testCase, hull61.n_sites, 61);
[inSites, sdSites] = ch4_check_hull(hull61, hull61.sites_xm);
verifyTrue(testCase, all(inSites));
verifyLessThanOrEqual(testCase, max(sdSites), 1e-9);

% M00_ref = [0, 0, 0] sits on the HL=0 boundary face and must be accepted.
[in0, sd0] = ch4_check_hull(hull61, [0 0 0]);
verifyTrue(testCase, in0);
verifyLessThanOrEqual(testCase, sd0, 1e-9);

% Legacy extrapolated subsonic shape and box corner must be rejected by 61-hull.
outsidePts = [-35.7, 14.52, 2348.8; 40.0, 15.0, 2500.0; -40.0, -15.0, 2500.0];
[inOut, sdOut, projPts] = ch4_check_hull(hull61, outsidePts);
verifyTrue(testCase, all(~inOut));
verifyTrue(testCase, all(sdOut > 1e-3));

% Radial projection must pull outside points strictly inside 61-config hull
% and agree with Delaunay pointLocation.
[inProj, sdProj] = ch4_check_hull(hull61, projPts);
verifyTrue(testCase, all(inProj));
verifyTrue(testCase, all(sdProj <= 0));
uProj = 2.0 .* (projPts - hull61.morph_lo) ./ (hull61.morph_hi - hull61.morph_lo) - 1.0;
verifyTrue(testCase, all(~isnan(pointLocation(hull61.DT, uProj))));
end

function testParameterizedSafetyMarginsAndThermalSoak(testCase)
surr = testCase.TestData.surr;
ch3Model = testCase.TestData.ch3Model;
hull61 = ch4_build_hull(surr, ch3Model, "surr_61");

% Evaluate M00_ref at Ma=0.6 (k=1) with default margins
pre0 = struct('hull61', hull61);
rBase = ch4_static_eval_point(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 1, "static", [], 1.0, pre0);
verifyTrue(testCase, rBase.inside_61_hull);
verifyTrue(testCase, rBase.inside_ch3_hull);
verifyTrue(testCase, rBase.ch4_static_feasible);
verifyTrue(testCase, rBase.margin_feasible);

% Tighten stress_ratio_limit below actual ratio -> margin fails, hard gate stays true
mStress = struct('stress_ratio_limit', max(1e-3, rBase.stress_ratio * 0.5), ...
    'trim_elevator_limit_deg', 19.0, 'sm_min_ma0p6', -0.14, 'require_convex_hull', true);
rTightS = ch4_static_eval_point(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 1, "static", [], 1.0, pre0, mStress);
verifyTrue(testCase, rTightS.ch4_static_feasible);
verifyFalse(testCase, rTightS.stress_margin_ok);
verifyFalse(testCase, rTightS.margin_feasible);

% Tighten trim_elevator_limit_deg below actual |de| -> elevator margin fails
mElev = struct('stress_ratio_limit', 0.94, ...
    'trim_elevator_limit_deg', max(0.1, abs(rBase.trim_elevator_deg) * 0.5), ...
    'sm_min_ma0p6', -0.14, 'require_convex_hull', true);
rTightE = ch4_static_eval_point(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 1, "static", [], 1.0, pre0, mElev);
verifyFalse(testCase, rTightE.trim_elevator_margin_ok);
verifyFalse(testCase, rTightE.margin_feasible);

% Raise sm_min_ma0p6 above actual SM -> SM margin fails at k=1, untouched at k=2
mSm = struct('stress_ratio_limit', 0.94, 'trim_elevator_limit_deg', 19.0, ...
    'sm_min_ma0p6', rBase.SM + 0.05, 'require_convex_hull', true);
rTightSm1 = ch4_static_eval_point(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 1, "static", [], 1.0, pre0, mSm);
verifyFalse(testCase, rTightSm1.sm_margin_ok);
verifyFalse(testCase, rTightSm1.margin_feasible);
rTightSm2 = ch4_static_eval_point(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 2, "static", [], 1.0, pre0, mSm);
verifyTrue(testCase, rTightSm2.sm_margin_ok);

% Outside-61-hull check toggles cleanly with require_convex_hull
extXm = [-35.7, 14.52, 2348.8];
rHullOn = ch4_static_eval_point(ch3Model, surr, extXm, [1 1 1 1], 8.4574, 1, "static", [], 1.0, pre0, ...
    struct('require_convex_hull', true));
rHullOff = ch4_static_eval_point(ch3Model, surr, extXm, [1 1 1 1], 8.4574, 1, "static", [], 1.0, pre0, ...
    struct('require_convex_hull', false));
verifyFalse(testCase, rHullOn.inside_61_hull);
verifyFalse(testCase, rHullOn.hull_ok);
verifyFalse(testCase, rHullOn.margin_feasible);
verifyTrue(testCase, rHullOff.hull_ok);

% Thermal-soak scaling verification at Ma=0.6 (rE: 1.0 -> 0.85, sigma_allow: 700/3 -> 0.85*700/3)
sigSoak = (700.0 / 3.0) * 0.85;
preSoak = struct('hull61', hull61, 'thermal_rE_target', 0.85, 'thermal_sigma_allow_mpa', sigSoak);
[~, ~, ~, infoNom] = ch4_static_query(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 1, 1.0, pre0);
[~, ~, ~, infoSoak] = ch4_static_query(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 1, 1.0, preSoak);
rSoak = ch4_static_eval_point(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 1, "static", [], 1.0, preSoak);
verifyLessThan(testCase, abs(infoSoak.thermal_gamma_E - 0.85), 1e-12);
verifyLessThan(testCase, abs(infoSoak.sigma_allow_mpa - sigSoak), 1e-12);
verifyLessThan(testCase, abs(rSoak.stress_ratio / rBase.stress_ratio - 1.0 / 0.85), 1e-12);
if infoNom.q_over_qdiv > 1e-12
    verifyLessThan(testCase, abs(infoSoak.q_over_qdiv / infoNom.q_over_qdiv - 1.0 / 0.85), 1e-12);
end
expectedAmp = (1.0 - infoNom.q_over_qdiv) / (0.85 - infoNom.q_over_qdiv);
verifyLessThan(testCase, abs(infoSoak.effective_elastic_scale - expectedAmp), 1e-12);
verifyLessThan(testCase, abs(infoSoak.w_tip_per_alpha - expectedAmp * infoNom.w_tip_per_alpha), 1e-12);

% Identity thermal override (target == nominal) reproduces nominal bit-for-bit
preId = struct('hull61', hull61, 'thermal_rE_target', surr.e_ratios(1), ...
    'thermal_sigma_allow_mpa', surr.sigma_allow_mpa(1));
rId = ch4_static_eval_point(ch3Model, surr, [0 0 0], [1 1 1 1], 8.4574, 1, "static", [], 1.0, preId);
verifyLessThan(testCase, abs(rId.LD_ratio - rBase.LD_ratio), 1e-14);
verifyLessThan(testCase, abs(rId.stress_ratio - rBase.stress_ratio), 1e-14);
end

function testSmokeV2CooptUnbiased2DParetoDiscreteFramesFactorialAndSoak(testCase)
% Create a temporary T177_2024T3 surrogate copy in tempdir (legacy dir untouched).
surrV2 = testCase.TestData.surr;
surrV2.e_ratios = [1.0, 1.0, 0.85, 0.85, 0.85];
surrV2.sigma_allow_mpa = (700.0 / 3.0) * [1.0, 1.0, 0.85, 0.85, 0.85];
tmpSurrFile = fullfile(testCase.TestData.tmpDir, 't177_smoke_surrogate.mat');
save(tmpSurrFile, '-struct', 'surrV2');

stations = [6.6136, 7.5395, 8.4574, 9.3681, 10.2722, 11.1705];
outDir = fullfile(testCase.TestData.tmpDir, 'smoke_coopt_v2');
opts = struct( ...
    'smoke_mode', true, ...
    'output_dir', outDir, ...
    'surr_file', tmpSurrFile, ...
    'xns_discrete_stations', stations, ...
    'stress_ratio_limit', 0.94, ...
    'trim_elevator_limit_deg', 19.0, ...
    'sm_min_ma0p6', -0.14, ...
    'require_convex_hull', true, ...
    'run_decomp_retune', true, ...
    'run_thermal_soak_check', true ...
);
summary = run_ch4_coopt(opts);

verifyEqual(testCase, summary.schema_version, "ch4_coopt_v2");
verifyEqual(testCase, summary.external_solver_calls, 0);
verifyTrue(testCase, isfile(fullfile(outDir, 'ch4_coopt_summary.json')));
verifyTrue(testCase, isfile(fullfile(outDir, 'ch4_coopt_results.mat')));

% 1. Unbiased sampling + lightweight corner [0.5, 0.8]^4 coverage
hw = summary.hardware_joint;
verifyGreaterThan(testCase, hw.feasible_count, 0);
allXs = vertcat(hw.all_records.x_s);
inLightCorner = all(allXs >= 0.5 - 1e-12 & allXs <= 0.8 + 1e-12, 2);
verifyGreaterThanOrEqual(testCase, sum(inLightCorner), 2, 'Lightweight corner [0.5, 0.8]^4 must be sampled.');
% Verify wr is NOT forced into [1.3, 1.5]
verifyTrue(testCase, any(allXs(:, 4) < 0.9), 'wr must not be biased into [1.3, 1.5].');

% 2. Discrete real fuselage frame stations enforced on ALL joint candidates
allXns = [hw.all_records.x_ns];
for i = 1:numel(allXns)
    verifyLessThan(testCase, min(abs(stations - allXns(i))), 1e-12);
end
verifyLessThan(testCase, min(abs(stations - hw.knee.x_ns)), 1e-12);

% 3. 2D Pareto (K_A up, bare_mass_kg down) + pre-registered endpoints & knee
p = hw.pareto;
verifyEqual(testCase, hw.selection_rule, "2d_pareto_normalized_utopia_knee_KA_vs_neg_bare_mass");
masses = [p.bare_mass_kg];
kas = [p.K_A];
verifyTrue(testCase, all(diff(masses) >= -1e-9), '2D Pareto must be sorted by ascending bare_mass_kg.');
verifyLessThan(testCase, abs(hw.min_mass.bare_mass_kg - min(masses)), 1e-12);
verifyLessThan(testCase, abs(hw.max_KA.K_A - max(kas)), 1e-12);
for i = 1:numel(p)
    dom = (kas >= kas(i) - 1e-12) & (masses <= masses(i) + 1e-12) & ...
          ((kas > kas(i) + 1e-12) | (masses < masses(i) - 1e-12));
    dom(i) = false;
    verifyFalse(testCase, any(dom), 'Hardware Pareto front must be strictly 2D non-dominated.');
end

% 4. Active safety margins & 61-config convex hull on hardware & locked co-opt
verifyLessThanOrEqual(testCase, hw.knee.max_stress_ratio, 0.94 + 1e-12);
verifyLessThanOrEqual(testCase, hw.knee.max_abs_trim_elevator_deg, 19.0 + 1e-12);
verifyGreaterThanOrEqual(testCase, hw.knee.min_SM_ma0p6, -0.14 - 1e-12);
verifyTrue(testCase, hw.knee.all_inside_61_hull);

for sk = ["PF_knee", "PM_knee"]
    st = summary.coopt_joint.(sk);
    verifyTrue(testCase, st.all_inside_61_hull);
    verifyTrue(testCase, st.all_inside_ch3_hull);
    verifyLessThanOrEqual(testCase, st.max_stress_ratio, 0.94 + 1e-12);
    verifyLessThanOrEqual(testCase, st.max_abs_trim_elevator_deg, 19.0 + 1e-12);
    verifyGreaterThanOrEqual(testCase, st.min_SM_ma0p6, -0.14 - 1e-12);
end

% 5. 2x2 Factorial Mechanism Decomposition algebraic identity + independent retuning
dec = summary.decomposition;
verifyTrue(testCase, dec.independent_retune);
for variant = ["retuned", "inherited"]
    fx = dec.factorial_2x2.(variant);
    for fn = ["K_A", "J_S", "J_C", "bare_mass_kg", "max_stress_ratio"]
        m = fx.(fn);
        if all(isfinite([m.Delta_int, m.Delta_joint, m.Delta_xs, m.Delta_xw]))
            verifyLessThan(testCase, abs(m.Delta_int - (m.Delta_joint - m.Delta_xs - m.Delta_xw)), 1e-11);
        end
    end
end
% Confirm independent retuning ran actual controller evaluations on elastic legs
evalsElast = [dec.retuned.elast_xs0_xns0.per_mach.controller_evaluations];
verifyTrue(testCase, any(evalsElast > 1));

% 6. All-Mach 177 C thermal-soak sensitivity check
ts = summary.thermal_soak_all_mach_177C;
verifyTrue(testCase, ts.enabled);
verifyLessThan(testCase, abs(ts.sigma_allow_soak_mpa - (700.0 / 3.0) * 0.85), 1e-10);
for sn = ["P_F_S_star_knee", "P_M_S_star_knee", "M00_ref_on_S"]
    ev = ts.strategies.(sn);
    gammas = [ev.inherited_xc.per_mach.thermal_gamma_E];
    verifyLessThan(testCase, max(abs(gammas - [0.85, 0.85, 1.0, 1.0, 1.0])), 1e-12);
end
end

function testScaleInvariantSurrogateParityGate(testCase)
surr = testCase.TestData.surr;
xm = [0 0 0; -12.5 1.2 2400];
xs = [1 1 1 1; 0.8 0.7 1.1 1.4];
xns = [8.4574; 7.5395];
Y = ch4_eval_surrogate(surr, xm, xs, xns);

% Simulate 4e-9 float64 ULP drift on a ~1e6-scale q_div_ratio column: rel < 1e-10 must PASS.
YpyPass = Y;
[~, bigIdx] = max(abs(Y), [], 'all', 'linear');
YpyPass(bigIdx) = Y(bigIdx) + 4e-9 * max(1.0, abs(Y(bigIdx)) / 1e6);
inPass = fullfile(testCase.TestData.tmpDir, 'parity_in_pass.json');
outPass = fullfile(testCase.TestData.tmpDir, 'parity_out_pass.json');
fid = fopen(inPass, 'w', 'n', 'UTF-8');
fprintf(fid, '%s', jsonencode(struct('X_m', xm, 'X_s', xs, 'x_ns', xns, 'Y_py', YpyPass)));
fclose(fid);
rPass = ch4_verify_native_backsub('check_surrogate', inPass, outPass);
verifyTrue(testCase, rPass.passed);
verifyLessThan(testCase, rPass.max_rel_Y_err, 1e-10);

% Simulate 1e-8 relative error: must FAIL closed.
YpyFail = Y;
YpyFail(1, 1) = Y(1, 1) + 1e-8 * max(1.0, abs(Y(1, 1)));
inFail = fullfile(testCase.TestData.tmpDir, 'parity_in_fail.json');
outFail = fullfile(testCase.TestData.tmpDir, 'parity_out_fail.json');
fid = fopen(inFail, 'w', 'n', 'UTF-8');
fprintf(fid, '%s', jsonencode(struct('X_m', xm, 'X_s', xs, 'x_ns', xns, 'Y_py', YpyFail)));
fclose(fid);
rFail = ch4_verify_native_backsub('check_surrogate', inFail, outFail);
verifyFalse(testCase, rFail.passed);
verifyGreaterThan(testCase, rFail.max_rel_Y_err, 1e-9);
end

function testStep9V2EvalHullDirectHfAndThermalSoak(testCase)
ch3Model = testCase.TestData.ch3Model;
surr = testCase.TestData.surr;
d = ch3Model.data;
h = jsondecode(fileread(fullfile(testCase.TestData.root, ...
    'output', 'MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt', 'results_analysis', ...
    'chapter3_rt_adopted_morph_strategies.json')));

% Build realistic Stage A & Stage B entries using PF in-hull shape [-3.2, -5.48, 1348.8]
xmIn = [-3.2, -5.48, 1348.8];
xmOut = [-35.7, 14.52, 2348.8];
xs = [0.7893, 0.5138, 0.6306, 0.7882];
xns = 6.6136;
[Y3In, ~, cyIn] = rtm_predict(ch3Model, xmIn, "smooth");
[YelIn, miIn] = ch4_eval_surrogate(surr, xmIn, xs, xns);
uIn = 2.0 .* (xmIn - d.lower) ./ (d.upper - d.lower) - 1.0;

% Stage A: feed exact low-fidelity predictions at xmIn -> must match rtm_predict across ALL 21 channels
% (verifying direct_hf branches are NOT double-added!).
stageACases = cell(1, 2);
machIdxList = [1, 4];  % Ma=0.6 and Ma=8.0
for ci = 1:2
    k = machIdxList(ci);
    cLf = zeros(1, 21);
    for j = 1:21
        colIdx = (k - 1) * 21 + j;
        cLf(j) = universal_kriging_predict(ch3Model.low{colIdx}, uIn);
    end
    v = YelIn(1, (k - 1) * 45 + (1:45));
    wRow = reshape(h.strategies.P_F_R_star_knee.per_mach(k).weights, 1, 8);
    stageACases{ci} = struct( ...
        'geometry_id', ci, 'config_name', sprintf('PF_S_star_Ma%g', d.machs(k)), ...
        'strategy_key', 'P_F_S_star_knee', 'Mach', d.machs(k), 'x_m', xmIn, ...
        'weights', wRow, 'native_aero', cLf, 'alpha_ref_deg', rad2deg(d.alpha(k)), ...
        'sref_m2', Y3In(4), 'cref_m', Y3In(5), 'bref_m', Y3In(6), ...
        'bare_mass_kg', miIn.bare_mass_kg, 'total_mass_kg', miIn.total_mass_kg, ...
        'moment_origin_basic_m', [Y3In(2), cyIn, Y3In(3)], ...
        'cg_total_basic_m', miIn.cg_total_basic', 'I_total_frd', miIn.I_total_frd, ...
        'q_pa', d.q(k), 'velocity_m_s', d.speed(k), ...
        'dC_el_alpha', v(1:6), 'dC_el_beta', v(7:12), 'dC_el_de', v(13:18), ...
        'dC_el_da', v(19:24), 'dC_el_dr', [0, v(25), 0, v(26), 0, v(27)], ...
        'eta_dr_caero', max(0, min(1.5, v(39))), 'eta_dr_roll_caero', max(0, min(1.5, v(39))), ...
        'q_over_qdiv', max(0, v(36)), 'sigma_max_2p5g_mpa', 95.0 ...
    );
end
inA = fullfile(testCase.TestData.tmpDir, 'step9_a_in.json');
outA = fullfile(testCase.TestData.tmpDir, 'step9_a_out.json');
fid = fopen(inA, 'w', 'n', 'UTF-8');
fprintf(fid, '%s', jsonencode(struct('x_ns_star_m', xns, 'smoke_mode', true, ...
    'skip_retune', true, 'thermal_profile', 'T177_2024T3', 'cases', {[stageACases{:}]})));
fclose(fid);
resA = ch4_step9_aero_backsub_eval('stage_a', inA, outA);
verifyEqual(testCase, resA.thermal_profile, "T177_2024T3");
verifyFalse(testCase, resA.thermal_soak_all_mach_177C.enabled);
for ci = 1:2
    rc = resA.cases{ci};
    verifyLessThan(testCase, max(abs(rc.rigid_aero_diff)), 1e-11, ...
        'Stage A direct_hf/mf_correction branch must match rtm_predict exactly.');
    verifyTrue(testCase, rc.inside_61_hull);
    verifyLessThan(testCase, rc.hull_signed_dist, 0);
end

% Stage B with run_thermal_soak=true + outside-61-hull probe
stageBCases = stageACases;
for ci = 1:2
    k = machIdxList(ci);
    stageBCases{ci}.native_aero = Y3In(1, 12 + (k - 1) * 21 + (1:21));
end
[Y3Out, ~, cyOut] = rtm_predict(ch3Model, xmOut, "smooth");
[YelOut, miOut] = ch4_eval_surrogate(surr, xmOut, xs, xns);
vOut = YelOut(1, 1:45);
stageBCases{3} = struct( ...
    'geometry_id', 3, 'config_name', 'OUTSIDE_61_HULL_PROBE', ...
    'strategy_key', 'P_M_S_star_knee', 'Mach', d.machs(1), 'x_m', xmOut, ...
    'weights', reshape(h.strategies.P_M_R_star_knee.per_mach(1).weights, 1, 8), ...
    'native_aero', Y3Out(1, 13:33), 'alpha_ref_deg', rad2deg(d.alpha(1)), ...
    'sref_m2', Y3Out(4), 'cref_m', Y3Out(5), 'bref_m', Y3Out(6), ...
    'bare_mass_kg', miOut.bare_mass_kg, 'total_mass_kg', miOut.total_mass_kg, ...
    'moment_origin_basic_m', [Y3Out(2), cyOut, Y3Out(3)], ...
    'cg_total_basic_m', miOut.cg_total_basic', 'I_total_frd', miOut.I_total_frd, ...
    'q_pa', d.q(1), 'velocity_m_s', d.speed(1), ...
    'dC_el_alpha', vOut(1:6), 'dC_el_beta', vOut(7:12), 'dC_el_de', vOut(13:18), ...
    'dC_el_da', vOut(19:24), 'dC_el_dr', [0, vOut(25), 0, vOut(26), 0, vOut(27)], ...
    'eta_dr_caero', max(0, min(1.5, vOut(39))), 'eta_dr_roll_caero', max(0, min(1.5, vOut(39))), ...
    'q_over_qdiv', max(0, vOut(36)), 'sigma_max_2p5g_mpa', 80.0 ...
);
inB = fullfile(testCase.TestData.tmpDir, 'step9_b_in.json');
outB = fullfile(testCase.TestData.tmpDir, 'step9_b_out.json');
fid = fopen(inB, 'w', 'n', 'UTF-8');
fprintf(fid, '%s', jsonencode(struct('x_ns_star_m', xns, 'smoke_mode', true, ...
    'skip_retune', false, 'thermal_profile', 'T177_2024T3', ...
    'run_thermal_soak', true, 'thermal_soak_rE', 0.85, 'thermal_soak_rSigma', 0.85, ...
    'cases', {[stageBCases{:}]})));
fclose(fid);
resB = ch4_step9_aero_backsub_eval('stage_b', inB, outB);
verifyTrue(testCase, resB.cases{1}.inside_61_hull);
verifyFalse(testCase, resB.cases{3}.inside_61_hull);
verifyGreaterThan(testCase, resB.cases{3}.hull_signed_dist, 0);
verifyTrue(testCase, resB.strategies.P_F_S_star_knee.all_inside_61_hull);
verifyFalse(testCase, resB.strategies.P_M_S_star_knee.all_inside_61_hull);

ts = resB.thermal_soak_all_mach_177C;
verifyTrue(testCase, ts.enabled);
verifyLessThan(testCase, abs(ts.sigma_allow_soak_mpa - (700.0 / 3.0) * 0.85), 1e-10);
% Ma=0.6 scaled from rE=1.0 -> 0.85
c06 = ts.cases{1};
verifyEqual(testCase, c06.soak_source, "uniform_modulus_compliance_scaling");
verifyLessThan(testCase, abs(c06.thermal_gamma_E - 0.85), 1e-12);
lam06 = stageBCases{1}.q_over_qdiv;
expScale = (1.0 - lam06) / (0.85 - lam06);
verifyLessThan(testCase, abs(c06.effective_elastic_scale - expScale), 1e-12);
verifyLessThan(testCase, abs((c06.eta_da - 1.0) - expScale * (resB.cases{1}.eta_da - 1.0)), 1e-12);
verifyLessThan(testCase, abs(c06.stress_ratio_soak / resB.cases{1}.stress_ratio_nominal - 1.0 / 0.85), 1e-12);
% Ma=8.0 already at rE=0.85 -> exact zero-cost identity
c08 = ts.cases{2};
verifyEqual(testCase, c08.soak_source, "identity_already_at_target_rE");
verifyLessThan(testCase, abs(c08.thermal_gamma_E - 1.0), 1e-12);
verifyEqual(testCase, c08.delta_LD_ratio, 0);
verifyEqual(testCase, c08.delta_inherited_J_Ck, 0);
verifyEqual(testCase, c08.delta_retuned_J_Ck, 0);
end
