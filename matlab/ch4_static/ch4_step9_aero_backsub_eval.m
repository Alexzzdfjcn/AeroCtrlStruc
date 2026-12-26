function out = ch4_step9_aero_backsub_eval(stage, inputJsonPath, outJsonPath, trajCsvPath)
%CH4_STEP9_AERO_BACKSUB_EVAL Ch4 Step 9 native CBAERO/Fluent + native Nastran replay.
% Required positional arguments:
%   stage          'stage_a' (native CBAERO/FastPanel + Ch3 Stage-1 correction + native Nastran)
%                  or 'stage_b' (native 60-case Fluent + native Nastran).
%   inputJsonPath  UTF-8 JSON payload with cases, x_ns_star_m, and optional v2 fields:
%                  ch3_mat, surr_file, smoke_mode (false), skip_retune (false),
%                  thermal_profile ("T177_2024T3" | "ALL_MACH_T177" | "LEGACY_RE05"),
%                  e_ratios (1x5), sigma_allow_mpa (1x5), run_thermal_soak (false),
%                  thermal_soak_rE (0.85), thermal_soak_rSigma (0.85),
%                  sigma_allow_room_mpa (700/3).
%   outJsonPath    UTF-8 JSON output path (overwritten on repeat runs).
%   trajCsvPath    optional trajectory CSV path (default '' skips CSV output).
%
% Evaluates BOTH locked Step 8 adopted weights (Native_inherited) and frozen-geometry
% Ch3 RT 8D LQI retuning (Native_retuned) on 14-state 3-input nonlinear BTT (15s/20s).
% Supports Ch3 selected_branch ("direct_hf" vs "mf_correction") in stage_a,
% strict 61-config convex hull auditing (inside_61_hull, hull_signed_dist), and
% optional zero-cost all-Mach 177 C thermal-soak native replay (rE=rSigma=0.85).
% No external solver calls.
if nargin < 4, trajCsvPath = ''; end
assert(any(strcmp(stage, {'stage_a', 'stage_b'})), 'Ch4Step9:BadStage', 'Unknown stage: %s', stage);

worktreeDir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
mainRepoDir = worktreeDir;
if ~exist(fullfile(mainRepoDir, 'matlab/rt_morph_coopt'), 'dir')
    mainRepoDir = 'E:/Project/PanxDissertation/AeroCtrlStruc';
end
addpath(fullfile(worktreeDir, 'matlab/ch4_static'));
addpath(fullfile(mainRepoDir, 'matlab/rt_morph_coopt'));
addpath(fullfile(mainRepoDir, 'matlab/rigid6dof'));

inp = jsondecode(fileread(inputJsonPath));
ch3Mat = fullfile(mainRepoDir, 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat');
if isfield(inp, 'ch3_mat') && ~isempty(inp.ch3_mat), ch3Mat = char(string(inp.ch3_mat)); end
S3 = load(ch3Mat, 'model');
ch3Model = S3.model;
d = ch3Model.data;

surrOpt = struct();
if isfield(inp, 'surr_file') && ~isempty(inp.surr_file)
    surrOpt = load(char(string(inp.surr_file)));
end
hull61 = ch4_build_hull(surrOpt, ch3Model, "surr_61");

thermalCfg = resolveThermalCfg(inp);

coefNames = ["CX0","CZ0","Cm0","CX_alpha","CZ_alpha","Cm_alpha", ...
    "CY_beta","Cl_beta","Cn_beta","CX_delta_e","CZ_delta_e","Cm_delta_e", ...
    "CY_delta_a","Cl_delta_a","Cn_delta_a","CX_dr","CY_dr","CZ_dr","Cl_dr","Cm_dr","Cn_dr"];

entries = inp.cases;
if isstruct(entries)
    nCases = numel(entries);
    getEntry = @(i) entries(i);
else
    nCases = numel(entries);
    getEntry = @(i) entries{i};
end

smokeMode = false;
if isfield(inp, 'smoke_mode') && ~isempty(inp.smoke_mode), smokeMode = logical(inp.smoke_mode); end
skipRetune = false;
if isfield(inp, 'skip_retune') && ~isempty(inp.skip_retune), skipRetune = logical(inp.skip_retune); end

records = cell(1, nCases);
soakCases = cell(1, nCases);
pieces = cell(0, 1);

for idx = 1:nCases
    e = getEntry(idx);
    k = find(abs(d.machs - double(e.Mach)) < 1e-6, 1);
    assert(~isempty(k), 'Ch4Step9:BadMach', 'Unsupported Mach: %g', double(e.Mach));

    xm = reshape(double(e.x_m), 1, 3);
    weights = reshape(double(e.weights), 1, []);
    validateattributes(weights, {'double'}, {'numel', 8, 'positive', 'finite'});

    cRaw = reshape(double(e.native_aero), 1, 21);
    assert(all(isfinite(cRaw)), 'Ch4Step9:NonFiniteAero', 'Non-finite native_aero for %s', string(e.config_name));

    [Y3, cov3, ~] = rtm_predict(ch3Model, xm, "smooth");
    [in61, sd61] = ch4_check_hull(hull61, xm);
    cSurr = Y3(1, 12 + (k - 1) * 21 + (1:21));
    uCoord = 2.0 * (xm - d.lower) ./ (d.upper - d.lower) - 1.0;

    directHfCount = 0;
    if strcmp(stage, 'stage_a')
        a0 = d.alpha(k);
        dAlpha = a0 - deg2rad(double(e.alpha_ref_deg));
        cLf = cRaw;
        cLf(1:3) = cRaw(1:3) + cRaw(4:6) * dAlpha;
        cRig = zeros(1, 21);
        hasBranches = isfield(ch3Model, 'selected_branch') && ~isempty(ch3Model.selected_branch);
        for j = 1:21
            colIdx = (k - 1) * 21 + j;
            if hasBranches && string(ch3Model.selected_branch(colIdx)) == "direct_hf"
                cRig(j) = rtm_regression("predict", ch3Model.correction{colIdx}, uCoord, []);
                directHfCount = directHfCount + 1;
            else
                cRig(j) = cLf(j) + rtm_regression("predict", ch3Model.correction{colIdx}, uCoord, cLf(j));
            end
        end
    else
        a0 = deg2rad(double(e.alpha_ref_deg));
        cRig = cRaw;
    end

    % Exact moment transfer from native moment_origin_basic_m (bare CG) to native total CG
    sref = double(e.sref_m2);
    cref = double(e.cref_m);
    bref = double(e.bref_m);
    cgTot = reshape(double(e.cg_total_basic_m), 3, 1);
    momOrig = reshape(double(e.moment_origin_basic_m), 3, 1);
    Yscale = [double(e.bare_mass_kg), momOrig(1), momOrig(3), sref, cref, bref, zeros(1, 6)];
    [A_rig, even] = rtm_aero(cRig, Yscale, (cgTot - momOrig)');
    A_rig = reshape(A_rig, 6, 6);
    even = even(:);

    qPa = double(e.q_pa);
    speedMs = double(e.velocity_m_s);
    assert(abs(qPa / d.q(k) - 1) < 1e-8 && abs(speedMs / d.speed(k) - 1) < 1e-8, ...
        'Ch4Step9:FlightMismatch', 'Dynamic pressure or speed mismatch at Ma=%g', double(e.Mach));

    xnsVal = double(inp.x_ns_star_m);
    if isfield(e, 'x_ns_m') && ~isempty(e.x_ns_m), xnsVal = double(e.x_ns_m); end

    D_raw = [double(e.dC_el_alpha(:)), double(e.dC_el_beta(:)), double(e.dC_el_de(:)), ...
             double(e.dC_el_da(:)), double(e.dC_el_dr(:))];
    etaDr = max(0.0, min(1.5, double(e.eta_dr_caero)));
    etaDrRoll = etaDr;
    if isfield(e, 'eta_dr_roll_caero') && ~isempty(e.eta_dr_roll_caero)
        etaDrRoll = max(0.0, min(1.5, double(e.eta_dr_roll_caero)));
    end

    [P, tr, st] = buildCoupledPlantAndTrim(A_rig, even, D_raw, etaDr, etaDrRoll, a0, ...
        double(e.total_mass_kg), double(e.I_total_frd), cgTot, xnsVal, ...
        qPa, sref, cref, bref, speedMs, d, k);

    rENom = thermalCfg.e_ratios(k);
    if isfield(e, 'e_ratio_nominal') && ~isempty(e.e_ratio_nominal)
        rENom = double(e.e_ratio_nominal);
    end
    sigAllowNom = thermalCfg.sigma_allow_mpa(k);

    rec = struct('geometry_id', int32(e.geometry_id), 'config_name', string(e.config_name), ...
        'strategy_key', string(e.strategy_key), 'Mach', d.machs(k), 'x_m', xm, ...
        'nearest_sample_id', int32(cov3.nearest_sample_id(1)), ...
        'nearest_distance_u', double(cov3.nearest_distance_u(1)), ...
        'inside_training_hull', logical(cov3.inside_training_hull(1)), ...
        'inside_ch3_hull', logical(cov3.inside_training_hull(1)), ...
        'inside_61_hull', logical(in61(1)), ...
        'hull_signed_dist', double(sd61(1)), ...
        'e_ratio_nominal', rENom, ...
        'sigma_allow_mpa', sigAllowNom, ...
        'stage_a_direct_hf_count', int32(directHfCount), ...
        'alpha_ref_deg', double(e.alpha_ref_deg), 'expansion_alpha_deg', rad2deg(a0), ...
        'trim_status', tr.status, 'rhs_residual', tr.rhs_residual, ...
        'LD', st.LD, 'LD_ratio', st.LD_ratio, 'SM', st.SM, ...
        'Cn_beta_dynamic', st.Cn_beta_dynamic, 'LCDP', st.LCDP, 'detLN', st.detLN, ...
        'trim_alpha_deg', st.trim_alpha_deg, 'trim_elevator_deg', st.trim_elevator_deg, ...
        'trim_aileron_deg', st.trim_aileron_deg, 'trim_rudder_deg', st.trim_rudder_deg, ...
        'eta_de', st.eta_de, 'eta_da', st.eta_da, 'eta_dr', st.eta_dr, 'eta_dr_roll', st.eta_dr_roll, ...
        'static_feasible', logical(st.static_feasible), ...
        'rigid_aero_native', cRig, 'rigid_aero_surrogate', cSurr, ...
        'rigid_aero_diff', cRig - cSurr);
    if isfield(e, 'sigma_max_2p5g_mpa') && ~isempty(e.sigma_max_2p5g_mpa)
        rec.sigma_max_2p5g_mpa = double(e.sigma_max_2p5g_mpa);
        rec.stress_ratio_nominal = double(e.sigma_max_2p5g_mpa) / sigAllowNom;
    end

    cfg = rtm_profile(d.options, d.machs(k));
    cfg.smoke_mode = smokeMode;
    betaLimit = 1.5;
    if k == 1, betaLimit = 0.99; end

    % 1) Native_inherited (locked Step 8 adopted weights)
    [inhRes, inhHist] = evalLockedController(P, tr, weights, cfg, betaLimit);
    rec.inherited = inhRes;
    if ~isempty(trajCsvPath) && ~isempty(inhHist)
        for trial = 1:2
            pieces{end+1, 1} = buildTrajTable(inhHist(:, :, trial), cfg, tr, string(e.strategy_key), "Native_inherited", d.machs(k), trial); %#ok<AGROW>
        end
    end

    % 2) Native_retuned (frozen-geometry Ch3 RT 8D LQI two-stage rank -> JC polish)
    if skipRetune || tr.status ~= "CONVERGED"
        rec.retuned = inhRes;
        rec.retuned.controller_evaluations = 0;
    else
        [retRes, retHist] = evalRetunedController(P, tr, weights, d, k, cfg, betaLimit);
        rec.retuned = retRes;
        if ~isempty(trajCsvPath) && ~isempty(retHist)
            for trial = 1:2
                pieces{end+1, 1} = buildTrajTable(retHist(:, :, trial), cfg, tr, string(e.strategy_key), "Native_retuned", d.machs(k), trial); %#ok<AGROW>
            end
        end
    end

    records{idx} = rec;

    % 3) Optional zero-cost All-Mach 177 C thermal-soak native replay (rE=rSigma=0.85)
    if thermalCfg.run_thermal_soak
        soakCases{idx} = evalThermalSoakCase(e, rec, A_rig, even, D_raw, etaDr, etaDrRoll, a0, ...
            double(e.total_mass_kg), double(e.I_total_frd), cgTot, xnsVal, ...
            qPa, sref, cref, bref, speedMs, d, k, weights, cfg, betaLimit, skipRetune, rENom, thermalCfg);
    end
end

if ~isempty(trajCsvPath) && ~isempty(pieces)
    writetable(vertcat(pieces{:}), trajCsvPath);
end

agg = aggregateStrategies(records);
hullInfo = struct('source', hull61.source, 'n_sites', hull61.n_sites, 'n_facets', size(hull61.normals, 1));

if thermalCfg.run_thermal_soak
    soakOut = struct( ...
        'enabled', true, ...
        'thermal_soak_rE', thermalCfg.thermal_soak_rE, ...
        'thermal_soak_rSigma', thermalCfg.thermal_soak_rSigma, ...
        'sigma_allow_soak_mpa', thermalCfg.sigma_allow_soak_mpa, ...
        'strategies', aggregateStrategies(soakCases), ...
        'cases', {soakCases} ...
    );
else
    soakOut = struct('enabled', false);
end

out = struct('stage', string(stage), 'coef_names', {cellstr(coefNames)}, ...
    'duration_s', [15 15 15 20 20], ...
    'thermal_profile', thermalCfg.thermal_profile, ...
    'e_ratios', thermalCfg.e_ratios, ...
    'sigma_allow_mpa', thermalCfg.sigma_allow_mpa, ...
    'hull_info', hullInfo, ...
    'strategies', agg, 'cases', {records}, ...
    'thermal_soak_all_mach_177C', soakOut);

fid = fopen(outJsonPath, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Ch4Step9:WriteFailed', 'Cannot open output JSON: %s', outJsonPath);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s', jsonencode(out, 'PrettyPrint', true));
clear cleanup;
end

function thermalCfg = resolveThermalCfg(inp)
prof = "T177_2024T3";
if isfield(inp, 'thermal_profile') && ~isempty(inp.thermal_profile)
    prof = string(inp.thermal_profile);
end
sigRoom = 700.0 / 3.0;
if isfield(inp, 'sigma_allow_room_mpa') && ~isempty(inp.sigma_allow_room_mpa)
    sigRoom = double(inp.sigma_allow_room_mpa);
end
switch prof
    case "T177_2024T3"
        eDef = [1.0, 1.0, 0.85, 0.85, 0.85];
        sDef = sigRoom * [1.0, 1.0, 0.85, 0.85, 0.85];
    case "ALL_MACH_T177"
        eDef = [0.85, 0.85, 0.85, 0.85, 0.85];
        sDef = sigRoom * [0.85, 0.85, 0.85, 0.85, 0.85];
    case "LEGACY_RE05"
        eDef = [1.0, 1.0, 0.80, 0.50, 0.50];
        sDef = sigRoom * [1.0, 1.0, 0.80, 0.50, 0.50];
    otherwise
        error('Ch4Step9:BadThermalProfile', 'Unsupported thermal_profile: %s', prof);
end
if isfield(inp, 'e_ratios') && ~isempty(inp.e_ratios)
    eDef = reshape(double(inp.e_ratios), 1, []);
end
if isfield(inp, 'sigma_allow_mpa') && ~isempty(inp.sigma_allow_mpa)
    sDef = reshape(double(inp.sigma_allow_mpa), 1, []);
end
validateattributes(eDef, {'double'}, {'numel', 5, 'real', 'finite', '>', 0, '<=', 1.0});
validateattributes(sDef, {'double'}, {'numel', 5, 'real', 'finite', '>', 0});

runSoak = false;
if isfield(inp, 'run_thermal_soak') && ~isempty(inp.run_thermal_soak)
    runSoak = logical(inp.run_thermal_soak);
end
soakRE = 0.85;
if isfield(inp, 'thermal_soak_rE') && ~isempty(inp.thermal_soak_rE)
    soakRE = double(inp.thermal_soak_rE);
end
soakRSig = 0.85;
if isfield(inp, 'thermal_soak_rSigma') && ~isempty(inp.thermal_soak_rSigma)
    soakRSig = double(inp.thermal_soak_rSigma);
end
validateattributes(soakRE, {'double'}, {'scalar', 'real', 'finite', '>', 0, '<=', 1.0});
validateattributes(soakRSig, {'double'}, {'scalar', 'real', 'finite', '>', 0, '<=', 1.0});

thermalCfg = struct( ...
    'thermal_profile', prof, ...
    'e_ratios', eDef, ...
    'sigma_allow_mpa', sDef, ...
    'sigma_allow_room_mpa', sigRoom, ...
    'run_thermal_soak', runSoak, ...
    'thermal_soak_rE', soakRE, ...
    'thermal_soak_rSigma', soakRSig, ...
    'sigma_allow_soak_mpa', sigRoom * soakRSig ...
);
end

function [P, tr, st] = buildCoupledPlantAndTrim(A_rig, even, D_in, etaDr, etaDrRoll, a0, ...
    totalMass, I, cgTot, xnsVal, qPa, sref, cref, bref, speedMs, d, k)
D = D_in;
D(:, 5) = [0; (etaDr - 1.0) * A_rig(2, 6); 0; (etaDrRoll - 1.0) * A_rig(4, 6); 0; (etaDr - 1.0) * A_rig(6, 6)];
D([2 4 6], [1 3]) = 0;
D([1 3 5], [2 4 5]) = 0;

A = A_rig;
A(:, 1) = A(:, 1) + D(:, 1) * a0;
A(:, 2:6) = A(:, 2:6) + D;

scale = [bref; cref; bref];
P = struct('mass', totalMass, 'g', 9.80665, 'nz', d.nz(k), 'speed', speedMs, ...
    'qS', qPa * sref, 'scale', scale, 'I', I, 'invI', I \ eye(3), ...
    'C0', A(:, 1) - A(:, 2) * a0, 'angleGain', A(:, 2:3), 'controlGain', A(:, 4:6), ...
    'rudderEvenGain', even, 'mach', d.machs(k), 'cgBasic', cgTot', 'x_ns_m', xnsVal);

tr = struct('x', nan(6, 1), 'u', nan(3, 1), 'rhs_residual', inf, 'status', "FAILED");
try
    [aTrim, uTrim] = solveCoupledTrim(A, even, a0, P.nz * P.mass * P.g / P.qS);
    [~, cTrim] = rtm_rhs([aTrim; zeros(5, 1)], uTrim, P);
    phiTrim = asin(max(-1, min(1, -P.qS * cTrim(2) / (P.mass * P.nz * P.g * cos(aTrim)))));
    candTr = struct('x', [aTrim; 0; 0; 0; 0; phiTrim], 'u', uTrim);
    resMax = max(abs(rtm_rhs(candTr.x, uTrim, P)));
    if all(isfinite([candTr.x; uTrim])) && isfinite(resMax) && resMax < 1e-8
        tr = candTr;
        tr.rhs_residual = resMax;
        tr.status = "CONVERGED";
    end
catch
    tr.status = "FAILED";
end

a = tr.x(1);
u = tr.u;
[~, C] = rtm_rhs(tr.x, u, P);
CL = C(1) * sin(a) - C(3) * cos(a);
CD = -C(1) * cos(a) - C(3) * sin(a);
cla = A(1, 2) * sin(a) + C(1) * cos(a) - A(3, 2) * cos(a) + C(3) * sin(a);
SM = -A(5, 2) / cla;
dyn = A(6, 3) * cos(a) - I(3, 3) / I(1, 1) * A(4, 3) * sin(a);
lcdp = A(6, 3) - A(4, 3) * A(6, 5) / A(4, 5);
drGain = A(:, 6) + even * (2 * u(3) / deg2rad(15));
detLN = A(4, 5) * drGain(6) - drGain(4) * A(6, 5);
LD = CL / CD;
ratio = LD / d.referenceLD(k);
smMin = [-0.15, 0.02, 0.02, 0.02, 0.0];
valid = tr.status == "CONVERGED" && all(isfinite([LD, SM, dyn, lcdp, detLN])) && CL > 0 && CD > 0 && all(eig(I) > 0);
staticOk = valid && abs(rad2deg(u(1))) <= 20 && SM >= smMin(k) && ratio >= 0.95 && dyn > 1e-10 && detLN > 1e-10;
if k <= 2, staticOk = staticOk && lcdp > 1e-10; end

st = struct( ...
    'LD', LD, 'LD_ratio', ratio, 'SM', SM, ...
    'Cn_beta_dynamic', dyn, 'LCDP', lcdp, 'detLN', detLN, ...
    'trim_alpha_deg', rad2deg(a), 'trim_elevator_deg', rad2deg(u(1)), ...
    'trim_aileron_deg', rad2deg(u(2)), 'trim_rudder_deg', rad2deg(u(3)), ...
    'eta_de', 1.0 + D(5, 3) / A_rig(5, 4), ...
    'eta_da', 1.0 + D(4, 4) / A_rig(4, 5), ...
    'eta_dr', 1.0 + D(6, 5) / A_rig(6, 6), ...
    'eta_dr_roll', 1.0 + D(4, 5) / A_rig(4, 6), ...
    'static_feasible', logical(staticOk) ...
);
end

function srec = evalThermalSoakCase(e, recNom, A_rig, even, D_nom, etaDrNom, etaDrRollNom, a0, ...
    totalMass, I, cgTot, xnsVal, qPa, sref, cref, bref, speedMs, d, k, weights, cfg, betaLimit, ...
    skipRetune, rENom, thermalCfg)
gammaE = thermalCfg.thermal_soak_rE / max(rENom, 1e-12);
lam0 = 0.0;
if isfield(e, 'q_over_qdiv') && ~isempty(e.q_over_qdiv) && isfinite(double(e.q_over_qdiv))
    lam0 = max(0.0, double(e.q_over_qdiv));
end

hasNativeSoak = isfield(e, 'dC_el_alpha_soak') && isfield(e, 'dC_el_beta_soak') ...
    && isfield(e, 'dC_el_de_soak') && isfield(e, 'dC_el_da_soak') && isfield(e, 'dC_el_dr_soak');

if hasNativeSoak
    soakSource = "native_soak_increments";
    effScale = 1.0 / max(gammaE, 1e-12);
    D_soak = [double(e.dC_el_alpha_soak(:)), double(e.dC_el_beta_soak(:)), double(e.dC_el_de_soak(:)), ...
              double(e.dC_el_da_soak(:)), double(e.dC_el_dr_soak(:))];
    etaDrSoak = etaDrNom;
    if isfield(e, 'eta_dr_caero_soak') && ~isempty(e.eta_dr_caero_soak)
        etaDrSoak = max(0.0, min(1.5, double(e.eta_dr_caero_soak)));
    end
    etaDrRollSoak = etaDrSoak;
    if isfield(e, 'eta_dr_roll_caero_soak') && ~isempty(e.eta_dr_roll_caero_soak)
        etaDrRollSoak = max(0.0, min(1.5, double(e.eta_dr_roll_caero_soak)));
    end
elseif abs(gammaE - 1.0) <= 1e-12
    soakSource = "identity_already_at_target_rE";
    effScale = 1.0;
    D_soak = D_nom;
    etaDrSoak = etaDrNom;
    etaDrRollSoak = etaDrRollNom;
else
    soakSource = "uniform_modulus_compliance_scaling";
    if lam0 >= 0.99 * gammaE
        effScale = 100.0 / max(gammaE, 1e-12);
    else
        effScale = (1.0 - lam0) / (gammaE - lam0);
    end
    D_soak = D_nom;
    D_soak(:, 1:4) = effScale * D_nom(:, 1:4);
    etaDrSoak = max(0.0, min(1.5, 1.0 + effScale * (etaDrNom - 1.0)));
    etaDrRollSoak = max(0.0, min(1.5, 1.0 + effScale * (etaDrRollNom - 1.0)));
end

if soakSource == "identity_already_at_target_rE"
    trS = struct('status', recNom.trim_status, 'rhs_residual', recNom.rhs_residual);
    stS = struct('LD', recNom.LD, 'LD_ratio', recNom.LD_ratio, 'SM', recNom.SM, ...
        'Cn_beta_dynamic', recNom.Cn_beta_dynamic, 'LCDP', recNom.LCDP, 'detLN', recNom.detLN, ...
        'trim_alpha_deg', recNom.trim_alpha_deg, 'trim_elevator_deg', recNom.trim_elevator_deg, ...
        'trim_aileron_deg', recNom.trim_aileron_deg, 'trim_rudder_deg', recNom.trim_rudder_deg, ...
        'eta_de', recNom.eta_de, 'eta_da', recNom.eta_da, 'eta_dr', recNom.eta_dr, ...
        'eta_dr_roll', recNom.eta_dr_roll, 'static_feasible', recNom.static_feasible);
    inhS = recNom.inherited;
    retS = recNom.retuned;
else
    [P_soak, trS, stS] = buildCoupledPlantAndTrim(A_rig, even, D_soak, etaDrSoak, etaDrRollSoak, a0, ...
        totalMass, I, cgTot, xnsVal, qPa, sref, cref, bref, speedMs, d, k);
    [inhS, ~] = evalLockedController(P_soak, trS, weights, cfg, betaLimit);
    if skipRetune || trS.status ~= "CONVERGED"
        retS = inhS;
        retS.controller_evaluations = 0;
    else
        warmSeed = weights;
        if isfield(recNom, 'retuned') && isfield(recNom.retuned, 'weights') ...
                && numel(recNom.retuned.weights) == 8 && all(isfinite(recNom.retuned.weights) & recNom.retuned.weights > 0)
            warmSeed = [reshape(recNom.retuned.weights, 1, 8); weights];
        end
        [retS, ~] = evalRetunedController(P_soak, trS, warmSeed, d, k, cfg, betaLimit);
    end
end

srec = struct( ...
    'geometry_id', recNom.geometry_id, 'config_name', recNom.config_name, ...
    'strategy_key', recNom.strategy_key, 'Mach', recNom.Mach, 'x_m', recNom.x_m, ...
    'inside_61_hull', recNom.inside_61_hull, 'inside_ch3_hull', recNom.inside_ch3_hull, ...
    'hull_signed_dist', recNom.hull_signed_dist, ...
    'soak_source', soakSource, 'thermal_gamma_E', gammaE, ...
    'effective_elastic_scale', effScale, 'sigma_allow_mpa', thermalCfg.sigma_allow_soak_mpa, ...
    'trim_status', trS.status, 'rhs_residual', trS.rhs_residual, ...
    'LD', stS.LD, 'LD_ratio', stS.LD_ratio, 'SM', stS.SM, ...
    'Cn_beta_dynamic', stS.Cn_beta_dynamic, 'LCDP', stS.LCDP, 'detLN', stS.detLN, ...
    'trim_alpha_deg', stS.trim_alpha_deg, 'trim_elevator_deg', stS.trim_elevator_deg, ...
    'trim_aileron_deg', stS.trim_aileron_deg, 'trim_rudder_deg', stS.trim_rudder_deg, ...
    'eta_de', stS.eta_de, 'eta_da', stS.eta_da, 'eta_dr', stS.eta_dr, 'eta_dr_roll', stS.eta_dr_roll, ...
    'static_feasible', logical(stS.static_feasible), ...
    'inherited', inhS, 'retuned', retS, ...
    'delta_LD_ratio', stS.LD_ratio - recNom.LD_ratio, ...
    'delta_inherited_J_Ck', inhS.J_Ck - recNom.inherited.J_Ck, ...
    'delta_retuned_J_Ck', retS.J_Ck - recNom.retuned.J_Ck ...
);
if isfield(e, 'sigma_max_2p5g_mpa') && ~isempty(e.sigma_max_2p5g_mpa)
    srec.sigma_max_2p5g_mpa = double(e.sigma_max_2p5g_mpa);
    srec.stress_ratio_soak = double(e.sigma_max_2p5g_mpa) / thermalCfg.sigma_allow_soak_mpa;
end
end

function agg = aggregateStrategies(records)
stratKeys = ["P_F_S_star_knee", "P_M_S_star_knee"];
agg = struct;
for sk = stratKeys
    part = cellfun(@(r) r.strategy_key == sk, records);
    sub = records(part);
    if isempty(sub), continue; end
    sm06 = NaN;
    idx06 = find(cellfun(@(r) abs(r.Mach - 0.6) < 1e-6, sub), 1);
    if ~isempty(idx06), sm06 = sub{idx06}.SM; end
    agg.(char(sk)) = struct( ...
        'K_A', mean(cellfun(@(r) r.LD_ratio, sub)), ...
        'static_all_ok', all(cellfun(@(r) r.static_feasible, sub)), ...
        'all_inside_61_hull', all(cellfun(@(r) r.inside_61_hull, sub)), ...
        'all_inside_ch3_hull', all(cellfun(@(r) r.inside_ch3_hull, sub)), ...
        'max_abs_trim_elevator_deg', max(cellfun(@(r) abs(r.trim_elevator_deg), sub)), ...
        'min_SM_ma0p6', sm06, ...
        'inherited_J_C', mean(cellfun(@(r) r.inherited.J_Ck, sub)), ...
        'inherited_R1_all_ok', all(cellfun(@(r) r.inherited.R1_feasible, sub)), ...
        'inherited_R1_pass_count', sum(cellfun(@(r) double(r.inherited.R1_feasible), sub)), ...
        'inherited_min_GM_db', min(cellfun(@(r) r.inherited.GM_min_db, sub)), ...
        'inherited_min_PM_deg', min(cellfun(@(r) r.inherited.PM_min_deg, sub)), ...
        'retuned_J_C', mean(cellfun(@(r) r.retuned.J_Ck, sub)), ...
        'retuned_R1_all_ok', all(cellfun(@(r) r.retuned.R1_feasible, sub)), ...
        'retuned_R1_pass_count', sum(cellfun(@(r) double(r.retuned.R1_feasible), sub)), ...
        'retuned_min_GM_db', min(cellfun(@(r) r.retuned.GM_min_db, sub)), ...
        'retuned_min_PM_deg', min(cellfun(@(r) r.retuned.PM_min_deg, sub)));
end
end

function [res, history] = evalLockedController(P, tr, weights, cfg, betaLimit)
res = struct('weights', weights, 'K_3_by_8', nan(3, 8), 'R1_feasible', false, ...
    'J_Ck', NaN, 'GM_min_db', NaN, 'PM_min_deg', NaN, 'control_failure', "", 'controller_evaluations', 1);
history = [];
if tr.status ~= "CONVERGED"
    res.control_failure = "Ch4Step9:TrimFailed";
    return;
end
try
    lin = rtm_linearize(P, tr);
    design = rtm_lqi(lin, weights, true);
    [stats, history] = rtm_simulate(P, tr, design.K, cfg, "matlab");
    r = rtm_metrics(stats, design, betaLimit, P.mach);
    fn = fieldnames(r);
    for j = 1:numel(fn), res.(fn{j}) = r.(fn{j}); end
    res.K_3_by_8 = design.K;
    res.R1_feasible = logical(r.r1_pass);
    res.GM_min_db = min(design.GM_dB);
    res.PM_min_deg = min(design.PM_deg);
catch exc
    res.control_failure = string(exc.identifier) + ": " + string(exc.message);
end
end

function [res, history] = evalRetunedController(P, tr, warmWeights, d, k, cfg, betaLimit)
res = struct('weights', warmWeights(1, :), 'K_3_by_8', nan(3, 8), 'R1_feasible', false, ...
    'J_Ck', NaN, 'GM_min_db', NaN, 'PM_min_deg', NaN, 'control_failure', "", 'controller_evaluations', 0);
history = [];
try
    ctrl = d.baseline.control.controllers(k);
    wNames = string(d.baseline.control.weight_order);
    wBase = zeros(1, 8);
    for j = 1:8, wBase(j) = ctrl.weights.(wNames(j)); end
    warm = [warmWeights; wBase];
    [r1, d1, a1] = rtm_control_search(P, tr, cfg, warm, "rank");
    evals = height(a1);
    if ~r1.r1_pass && ~cfg.smoke_mode
        % Deterministic lateral-authority fallback seeds when default warm-start sits in rudder saturation
        extraWarm = [d1.weights; warm; ...
            d1.weights .* [1 1 1 1 1 0.1 1 10]; d1.weights .* [1 1 1 1 1 0.05 2 20]; ...
            0.1 10 0.05 50 100 0.05 2 10; 0.1 10 0.05 200 500 0.02 5 50; ...
            0.05 5 0.05 100 200 0.01 1 20; 0.05 5 0.05 500 1000 0.01 3 100];
        [r1b, d1b, a1b] = rtm_control_search(P, tr, cfg, extraWarm, "rank");
        evals = evals + height(a1b);
        if (r1b.r1_pass && (~r1.r1_pass || r1b.J_Ck <= r1.J_Ck)) ...
                || (~r1.r1_pass && ~r1b.r1_pass && r1b.quality_violation < r1.quality_violation)
            r1 = r1b;
            d1 = d1b;
        end
    end
    chosen = d1;
    if ~cfg.smoke_mode || r1.r1_pass
        [r2, d2, a2] = rtm_control_search(P, tr, cfg, [d1.weights; warm], "JC");
        evals = evals + height(a2);
        if (r2.r1_pass && (~r1.r1_pass || r2.J_Ck <= r1.J_Ck)) ...
                || (~r1.r1_pass && ~r2.r1_pass && r2.quality_violation < r1.quality_violation)
            chosen = d2;
        end
    end
    % Final authoritative verification strictly on MATLAB RK4 backend
    lin = rtm_linearize(P, tr);
    design = rtm_lqi(lin, chosen.weights, true);
    [stats, history] = rtm_simulate(P, tr, design.K, cfg, "matlab");
    r = rtm_metrics(stats, design, betaLimit, P.mach);
    fn = fieldnames(r);
    for j = 1:numel(fn), res.(fn{j}) = r.(fn{j}); end
    res.weights = design.weights;
    res.K_3_by_8 = design.K;
    res.R1_feasible = logical(r.r1_pass);
    res.GM_min_db = min(design.GM_dB);
    res.PM_min_deg = min(design.PM_deg);
    res.controller_evaluations = evals;
catch exc
    res.control_failure = string(exc.identifier) + ": " + string(exc.message);
end
end

function [a, u] = solveCoupledTrim(A, even, a0, target)
detLN = A(4, 5) * A(6, 6) - A(4, 6) * A(6, 5);
cols = [1 2 4];
da = (-A(4, cols) * A(6, 6) + A(4, 6) * A(6, cols)) / detLN;
dr = (-A(4, 5) * A(6, cols) + A(4, cols) * A(6, 5)) / detLN;
E = A([1 3 5], cols) + A([1 3 5], 5) * da + A([1 3 5], 6) * dr;
de0 = -(E(3, 1) - E(3, 2) * a0) / E(3, 3);
dea = -E(3, 2) / E(3, 3);
bx = E(1, 1) - E(1, 2) * a0 + E(1, 3) * de0;
ax = E(1, 2) + E(1, 3) * dea;
bz = E(2, 1) - E(2, 2) * a0 + E(2, 3) * de0;
az = E(2, 2) + E(2, 3) * dea;
grid = deg2rad(-30:.25:70);
f = (bx + ax * grid) .* sin(grid) - (bz + az * grid) .* cos(grid) - target;
ci = find(f(1:end-1) .* f(2:end) <= 0);
assert(~isempty(ci), 'Ch4Step9:Trim', 'No lift root found.');
lo = grid(ci); hi = grid(ci + 1); flo = f(ci);
for it = 1:48
    mid = (lo + hi) / 2;
    fm = (bx + ax * mid) .* sin(mid) - (bz + az * mid) .* cos(mid) - target;
    same = flo .* fm > 0;
    lo(same) = mid(same); flo(same) = fm(same); hi(~same) = mid(~same);
end
roots = (lo + hi) / 2;
[~, idx] = min(abs(roots - a0));
a = roots(idx);
de = de0 + dea * a;
u = [de; da * [1; a - a0; de]; dr * [1; a - a0; de]];
for it = 1:4
    C = A(:, 1) + A(:, 2) * (a - a0) + A(:, 4:6) * u + even * (u(3)^2 / deg2rad(15));
    residual = [C(1) * sin(a) - C(3) * cos(a) - target; C(4:6)];
    gain = A(:, [2 4 5 6]);
    gain(:, 4) = gain(:, 4) + even * (2 * u(3) / deg2rad(15));
    jac = [gain(1, :) * sin(a) - gain(3, :) * cos(a); gain(4:6, :)];
    jac(1, 1) = jac(1, 1) + C(1) * cos(a) + C(3) * sin(a);
    assert(all(isfinite(jac), 'all') && rcond(jac) > eps, 'Ch4Step9:Trim', 'Singular trim Jacobian.');
    step = jac \ residual;
    a = a - step(1);
    u = u - step(2:4);
end
end

function T = buildTrajTable(history, cfg, tr, strategyKey, modeLabel, mach, trial)
n = size(history, 1);
stride = max(1, floor(.01 / cfg.dt));
ix = unique([1:stride:n, n]);
t = (ix(:) - 1) * cfg.dt;
T = array2table([t history(ix, :)], VariableNames=["time_s","alpha_rad","beta_rad", ...
    "p_rad_s","q_rad_s","r_rad_s","phi_rad","elevator_rad","elevator_rate_rad_s", ...
    "aileron_rad","aileron_rate_rad_s","rudder_rad","rudder_rate_rad_s", ...
    "integral_alpha_rad_s","integral_phi_rad_s"]);
T.command_fraction = rtm_command(t, cfg.profile);
T.trim_alpha_rad = repmat(tr.x(1), numel(t), 1);
T.trim_phi_rad = repmat(tr.x(6), numel(t), 1);
T.strategy = repmat(strategyKey, numel(t), 1);
T.model = repmat(modeLabel, numel(t), 1);
T.Mach = repmat(mach, numel(t), 1);
trials = ["pitch", "roll"];
T.trial = repmat(trials(trial), numel(t), 1);
end
