function out = ch4_step9_aero_backsub_eval(stage, inputJsonPath, outJsonPath, trajCsvPath)
%CH4_STEP9_AERO_BACKSUB_EVAL Ch4 Step 9 native CBAERO/Fluent + native Nastran replay.
% stage: 'stage_a' (native CBAERO/FastPanel + Ch3 Stage-1 correction + native Nastran)
%     or 'stage_b' (native 60-case Fluent + native Nastran).
% Evaluates BOTH locked Step 8 adopted weights (Native_inherited) and frozen-geometry
% Ch3 RT 8D LQI retuning (Native_retuned) on 14-state 3-input nonlinear BTT (15s/20s).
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
if isfield(inp, 'ch3_mat') && ~isempty(inp.ch3_mat), ch3Mat = inp.ch3_mat; end
S3 = load(ch3Mat, 'model');
ch3Model = S3.model;
d = ch3Model.data;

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
if isfield(inp, 'smoke_mode'), smokeMode = logical(inp.smoke_mode); end
skipRetune = false;
if isfield(inp, 'skip_retune'), skipRetune = logical(inp.skip_retune); end

records = cell(1, nCases);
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

    % Build rigid 21-coefficient vector at expansion angle a0 referenced to moment_origin_basic_m
    [Y3, cov3, ~] = rtm_predict(ch3Model, xm, "smooth");
    cSurr = Y3(1, 12 + (k - 1) * 21 + (1:21));
    uCoord = 2 * (xm - d.lower) ./ (d.upper - d.lower) - 1;

    if strcmp(stage, 'stage_a')
        a0 = d.alpha(k);
        dAlpha = a0 - deg2rad(double(e.alpha_ref_deg));
        cLf = cRaw;
        cLf(1:3) = cRaw(1:3) + cRaw(4:6) * dAlpha;
        cRig = zeros(1, 21);
        for j = 1:21
            colIdx = (k - 1) * 21 + j;
            cRig(j) = cLf(j) + rtm_regression("predict", ch3Model.correction{colIdx}, uCoord, cLf(j));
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

    % Superpose exact Step 8 native Nastran elastic increments (already at cg_total_basic_m)
    D = [double(e.dC_el_alpha(:)), double(e.dC_el_beta(:)), double(e.dC_el_de(:)), ...
         double(e.dC_el_da(:)), double(e.dC_el_dr(:))];
    etaDr = max(0, min(1.5, double(e.eta_dr_caero)));
    etaDrRoll = etaDr;
    if isfield(e, 'eta_dr_roll_caero')
        etaDrRoll = max(0, min(1.5, double(e.eta_dr_roll_caero)));
    end
    D(:, 5) = [0; (etaDr - 1) * A_rig(2, 6); 0; (etaDrRoll - 1) * A_rig(4, 6); 0; (etaDr - 1) * A_rig(6, 6)];
    % XZ symmetry projection
    D([2 4 6], [1 3]) = 0;
    D([1 3 5], [2 4 5]) = 0;

    A = A_rig;
    A(:, 1) = A(:, 1) + D(:, 1) * a0;
    A(:, 2:6) = A(:, 2:6) + D;

    I = double(e.I_total_frd);
    scale = [bref; cref; bref];
    qPa = double(e.q_pa);
    speedMs = double(e.velocity_m_s);
    assert(abs(qPa / d.q(k) - 1) < 1e-8 && abs(speedMs / d.speed(k) - 1) < 1e-8, ...
        'Ch4Step9:FlightMismatch', 'Dynamic pressure or speed mismatch at Ma=%g', double(e.Mach));

    P = struct('mass', double(e.total_mass_kg), 'g', 9.80665, 'nz', d.nz(k), 'speed', speedMs, ...
        'qS', qPa * sref, 'scale', scale, 'I', I, 'invI', I \ eye(3), ...
        'C0', A(:, 1) - A(:, 2) * a0, 'angleGain', A(:, 2:3), 'controlGain', A(:, 4:6), ...
        'rudderEvenGain', even, 'mach', d.machs(k), 'cgBasic', cgTot', 'x_ns_m', double(inp.x_ns_star_m));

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
    smMin = [-.15 .02 .02 .02 0];
    valid = tr.status == "CONVERGED" && all(isfinite([LD SM dyn lcdp detLN])) && CL > 0 && CD > 0 && all(eig(I) > 0);
    staticOk = valid && abs(rad2deg(u(1))) <= 20 && SM >= smMin(k) && ratio >= .95 && dyn > 1e-10 && detLN > 1e-10;
    if k <= 2, staticOk = staticOk && lcdp > 1e-10; end

    etaDe = 1 + D(5, 3) / A_rig(5, 4);
    etaDa = 1 + D(4, 4) / A_rig(4, 5);
    etaDrOut = 1 + D(6, 5) / A_rig(6, 6);
    etaDrRollOut = 1 + D(4, 5) / A_rig(4, 6);

    rec = struct('geometry_id', int32(e.geometry_id), 'config_name', string(e.config_name), ...
        'strategy_key', string(e.strategy_key), 'Mach', d.machs(k), 'x_m', xm, ...
        'nearest_sample_id', int32(cov3.nearest_sample_id(1)), ...
        'nearest_distance_u', double(cov3.nearest_distance_u(1)), ...
        'inside_training_hull', logical(cov3.inside_training_hull(1)), ...
        'alpha_ref_deg', double(e.alpha_ref_deg), 'expansion_alpha_deg', rad2deg(a0), ...
        'trim_status', tr.status, 'rhs_residual', tr.rhs_residual, ...
        'LD', LD, 'LD_ratio', ratio, 'SM', SM, 'Cn_beta_dynamic', dyn, 'LCDP', lcdp, 'detLN', detLN, ...
        'trim_alpha_deg', rad2deg(a), 'trim_elevator_deg', rad2deg(u(1)), ...
        'trim_aileron_deg', rad2deg(u(2)), 'trim_rudder_deg', rad2deg(u(3)), ...
        'eta_de', etaDe, 'eta_da', etaDa, 'eta_dr', etaDrOut, 'eta_dr_roll', etaDrRollOut, ...
        'static_feasible', logical(staticOk), ...
        'rigid_aero_native', cRig, 'rigid_aero_surrogate', cSurr, ...
        'rigid_aero_diff', cRig - cSurr);

    cfg = rtm_profile(d.options, d.machs(k));
    cfg.smoke_mode = smokeMode;
    betaLimit = 1.5;
    if k == 1, betaLimit = .99; end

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
end

if ~isempty(trajCsvPath) && ~isempty(pieces)
    writetable(vertcat(pieces{:}), trajCsvPath);
end

% Strategy-level summary aggregates
stratKeys = ["P_F_S_star_knee", "P_M_S_star_knee"];
agg = struct;
for sk = stratKeys
    part = cellfun(@(r) r.strategy_key == sk, records);
    sub = records(part);
    if isempty(sub), continue; end
    agg.(char(sk)) = struct( ...
        'K_A', mean(cellfun(@(r) r.LD_ratio, sub)), ...
        'static_all_ok', all(cellfun(@(r) r.static_feasible, sub)), ...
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

out = struct('stage', string(stage), 'coef_names', {cellstr(coefNames)}, ...
    'duration_s', [15 15 15 20 20], 'strategies', agg, 'cases', {records});

fid = fopen(outJsonPath, 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Ch4Step9:WriteFailed', 'Cannot open output JSON: %s', outJsonPath);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s', jsonencode(out, 'PrettyPrint', true));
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
res = struct('weights', warmWeights, 'K_3_by_8', nan(3, 8), 'R1_feasible', false, ...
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
