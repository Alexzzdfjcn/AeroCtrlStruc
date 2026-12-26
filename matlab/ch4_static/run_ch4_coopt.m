function summary = run_ch4_coopt(options)
%RUN_CH4_COOPT Ch4 v2 Route A inheritance, bi-level hardware and 3-obj search.
% No-argument call uses Ch4 v2 defaults; no interactive menu or solver calls.
%
% options (scalar struct, all fields optional, no aliases or env overrides):
%   output_dir              char/string, default output/MA37B_RT_Ch4_Static_Aeroelastic_v2/step6_7_coopt.
%                           Repeated runs overwrite ch4_coopt_results.mat (-v7.3) and ch4_coopt_summary.json.
%   surr_file               char/string MAT path, default legacy step5_doe_7d/ch4_static_surrogate.mat
%                           (read-only; pass v2 step5_doe_7d/ch4_static_surrogate.mat for Ch4 v2 production).
%   ch3_mat                 char/string MAT containing Ch3 model (default RT chapter3_rt_coopt_results.mat).
%   ch3_json                char/string handoff JSON (default RT chapter3_rt_adopted_morph_strategies.json).
%                           Relative custom paths resolve from pwd.
%   smoke_mode              logical, default false. Budgets (full / smoke):
%                           n_outer_joint=180/24, n_outer_only_xs=100/16,
%                           n_inner_pool=60/36, n_coopt_pf=36/6, n_coopt_pm=36/6.
%   n_outer_joint           positive integer, overrides joint outer budget.
%   n_outer_only_xs         positive integer, overrides structure-only outer budget.
%   n_inner_pool            positive integer, overrides inner morphing candidate pool size.
%   n_coopt_pf              positive integer, overrides locked P_F^S control candidates.
%   n_coopt_pm              positive integer, overrides locked P_M^S control candidates per Mach.
%   stress_ratio_limit      scalar double in (0, 1], default 0.94 (active safety margin inside 1.0 gate).
%   trim_elevator_limit_deg scalar double in (0, 20], default 19.0 deg (1 deg margin inside +/-20 deg gate).
%   sm_min_ma0p6            scalar double >= -0.15, default -0.14 (0.01 margin inside -0.15 gate at Ma=0.6).
%   require_convex_hull     logical, default true (enforces strict morphing convex hull containment).
%   convex_hull_source      "surr_61" (default, 61-config morph DOE) or "ch3_all" (all ch3Model.data.u).
%   xns_discrete_stations   double vector of real fuselage frame stations in [6.0, 11.5] m;
%                           default [6.6136 7.5395 8.4574 9.3681 10.2722 11.1705].
%                           Pass [] to enable continuous x_ns in [6.0, 11.5] m.
%   xns_only_xs_station     scalar double in [6.0, 11.5] m or [], default [] (uses Ch3 x_w^R* = 8.55 m,
%                           or snaps to nearest discrete station when snap_only_xs_to_frame=true).
%   snap_only_xs_to_frame   logical, default false. When true and xns_only_xs_station is empty,
%                           locks structure-only ablation to nearest discrete frame station to x_w^R*.
%   run_decomp_retune       logical, default true (independently retunes x_c under same budget on all
%                           6 legs of the 2x2 factorial decomposition while also logging inherited x_c).
%   run_thermal_soak_check  logical, default true (all-Mach 177 C thermal-soak sensitivity check).
%   thermal_soak_rE         scalar double in (0, 1], default 0.85 (2024-T3 @ 177 C modulus retention).
%   thermal_soak_rSigma     scalar double in (0, 1], default 0.85 (2024-T3 @ 177 C strength retention).
%   sigma_allow_room_mpa    scalar double > 0, default 700/3 (233.3333 MPa 2024-T3 room allowable).
%
% Fixed model domains (not CLI options): morph box [-40,-15,0]..[40,15,2500],
% sizing [0.5,1.5]^4, fuselage mass-mount range [6.0,11.5] m. Outer hardware
% Pareto optimizes 2D (max K_A, min bare_mass_kg) with J_S <= 0.05 hard gate
% and pre-registered normalized utopia knee selection.
%
% Examples:
%   run_ch4_coopt(struct('surr_file','output/MA37B_RT_Ch4_Static_Aeroelastic_v2/step5_doe_7d/ch4_static_surrogate.mat'))
%   run_ch4_coopt(struct('smoke_mode',true,'output_dir',fullfile(tempdir,'ch4_v2_smoke')))
if nargin < 1, options = struct(); end
worktreeDir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
mainRepoDir = worktreeDir;
if ~exist(fullfile(mainRepoDir, 'matlab/rt_morph_coopt'), 'dir')
    mainRepoDir = 'E:/Project/PanxDissertation/AeroCtrlStruc';
end
addpath(fullfile(worktreeDir, 'matlab/ch4_static'));
addpath(fullfile(mainRepoDir, 'matlab/rigid6dof'));
addpath(fullfile(mainRepoDir, 'matlab/rt_morph_coopt'));

cfg = resolveRunOptions(options, worktreeDir, mainRepoDir);
if ~exist(cfg.output_dir, 'dir'), mkdir(cfg.output_dir); end

fprintf('[CH4] Loading Ch3 multi-fidelity model & Ch4 7D static surrogate...\n');
S3 = load(cfg.ch3_mat, 'model');
ch3Model = S3.model;
surr = load(cfg.surr_file);
ch3Handoff = jsondecode(fileread(cfg.ch3_json));

ch3Model.data.options.smoke_mode = cfg.smoke_mode;
hull = ch4_build_hull(surr, ch3Model, cfg.convex_hull_source);

m_base = double(surr.bare_mass_base_kg);
ch3BareMass = double(ch3Handoff.hardware.bare_mass_kg);
assert(abs(ch3BareMass - m_base) < 1.0, 'Ch4:BaselineMismatch', ...
    'Ch3 handoff bare_mass_kg (%.2f kg) does not match Ch4 surrogate baseline (%.2f kg).', ch3BareMass, m_base);
xns0 = double(ch3Handoff.hardware.x_ns_basic_m(1));

xnsOnly = resolveOnlyXsStation(cfg, xns0);

%% Pre-generate deterministic in-hull 3D morphing pool for inner bi-level adaptation
mLo = double(ch3Model.data.lower(:)');
mHi = double(ch3Model.data.upper(:)');
ch3Anchors = extractCh3Anchors(ch3Handoff);
xmPool = buildMorphPool(cfg.n_inner_pool, mLo, mHi, ch3Anchors, hull, cfg.margin_cfg.require_convex_hull, false);
[in61Inner, sd61Inner] = ch4_check_hull(hull, xmPool);

%% 1. Step 4 Closed-Loop Unretuned Inheritance Replay of Ch3 Strategies
fprintf('[CH4-1] Replaying unretuned Ch3 strategies in static-aeroelastic BTT closed loop (x_w^R*=%.4f m, m_s0=%.2f kg)...\n', xns0, m_base);
xs0 = [1 1 1 1];
inherit = struct();
for sname = ["P_F_A_R_star_default", "P_F_A_R_star_retuned", "P_F_R_star_knee", "P_M_R_star_knee"]
    st = ch3Handoff.strategies.(sname);
    recsRigid = cell(1, 5);
    recsElast = cell(1, 5);
    for k = 1:5
        pm = st.per_mach(k);
        xm = [pm.x_m.m_wing_SF_deg, pm.x_m.m_wing_TW_deg, pm.x_m.m_wing_HL];
        xc = reshape(pm.weights, 1, 8);
        preH = struct('hull61', hull, 'margin_cfg', cfg.margin_cfg);
        recsRigid{k} = ch4_static_eval_point(ch3Model, surr, xm, xs0, xns0, k, "fixed_xc", xc, 0.0, preH, cfg.margin_cfg);
        recsElast{k} = ch4_static_eval_point(ch3Model, surr, xm, xs0, xns0, k, "fixed_xc", xc, 1.0, preH, cfg.margin_cfg);
    end
    inherit.(sname) = struct('rigid', summarize5(recsRigid), 'elastic', summarize5(recsElast));
end

% Same-budget opt_xc baseline replay on Ch3 P_M^R* (rigid & elastic)
stPM = ch3Handoff.strategies.P_M_R_star_knee;
stPF = ch3Handoff.strategies.P_F_R_star_knee;
stBaseline = ch3Handoff.strategies.P_F_A_R_star_retuned;
ch3Model.data.ch4_warm = cell(1, 5);
for k = 1:5
    ch3Model.data.ch4_warm{k} = [reshape(stBaseline.per_mach(k).weights, 1, 8); ...
        reshape(stPF.per_mach(k).weights, 1, 8); ...
        reshape(stPM.per_mach(k).weights, 1, 8)];
end
rrPMRigOpt = cell(1, 5);
rrPMElOpt = cell(1, 5);
for k = 1:5
    pm = stPM.per_mach(k);
    xm = [pm.x_m.m_wing_SF_deg, pm.x_m.m_wing_TW_deg, pm.x_m.m_wing_HL];
    preH = struct('hull61', hull, 'margin_cfg', cfg.margin_cfg);
    rrPMRigOpt{k} = ch4_static_eval_point(ch3Model, surr, xm, xs0, xns0, k, "opt_xc", ch3Model.data.ch4_warm{k}, 0.0, preH, cfg.margin_cfg);
    rrPMElOpt{k}  = ch4_static_eval_point(ch3Model, surr, xm, xs0, xns0, k, "opt_xc", ch3Model.data.ch4_warm{k}, 1.0, preH, cfg.margin_cfg);
end
inherit.P_M_R_star_same_budget_xc = struct('rigid', summarize5(rrPMRigOpt), 'elastic', summarize5(rrPMElOpt));

%% 2. Step 6: Unbiased Morphing-Aware Nested Bi-Level Hardware Optimization (2D Pareto: min m_struct, max K_A)
[ch3ValsInner, ch3CovInner, cyInner] = rtm_predict(ch3Model, xmPool, "smooth");
innerPre = struct('vals', ch3ValsInner, 'cov', ch3CovInner, 'cy', cyInner, ...
    'in61', in61Inner, 'sd61', sd61Inner, 'hull', hull);

fprintf('[CH4-2A] Running nested bi-level JOINT (x_s, x_ns) 2D Pareto optimization (%d outer evals)...\n', cfg.n_outer_joint);
hwJoint = runBiLevelHardware(ch3Model, surr, xmPool, innerPre, cfg.n_outer_joint, false, xnsOnly, cfg);

fprintf('[CH4-2B] Running nested bi-level STRUCTURE-ONLY (x_s, fixed x_ns=%.4fm) ablation (%d outer evals)...\n', xnsOnly, cfg.n_outer_only_xs);
hwOnlyXs = runBiLevelHardware(ch3Model, surr, xmPool, innerPre, cfg.n_outer_only_xs, true, xnsOnly, cfg);

xs_star  = hwJoint.knee.x_s;
xns_star = hwJoint.knee.x_ns;
xs_only  = hwOnlyXs.knee.x_s;
xns_only = xnsOnly;
fprintf('  -> Adopted Joint Hardware (x_s^S*, x_w^S*): xs=[%.4f %.4f %.4f %.4f], x_ns=%.4f m, bare=%.1f kg (dM=%.1f kg), KA=%.5f, JS=%.5f\n', ...
    xs_star, xns_star, hwJoint.knee.bare_mass_kg, hwJoint.knee.bare_mass_kg - m_base, hwJoint.knee.K_A, hwJoint.knee.J_S);
fprintf('  -> Joint 2D Endpoints: min_mass=%.1f kg (KA=%.5f) | max_KA=%.5f (bare=%.1f kg)\n', ...
    hwJoint.min_mass.bare_mass_kg, hwJoint.min_mass.K_A, hwJoint.max_KA.K_A, hwJoint.max_KA.bare_mass_kg);
fprintf('  -> Structure-Only Ablation (x_s^S,only*):   xs=[%.4f %.4f %.4f %.4f], x_ns=%.4f m, bare=%.1f kg (dM=%.1f kg), KA=%.5f, JS=%.5f\n', ...
    xs_only, xns_only, hwOnlyXs.knee.bare_mass_kg, hwOnlyXs.knee.bare_mass_kg - m_base, hwOnlyXs.knee.K_A, hwOnlyXs.knee.J_S);

%% 3. Step 7: Locked-Hardware 3-Objective (K_A up, J_S down, J_C down) Aero-Structure-Control Co-Opt
fprintf('[CH4-3A] Running locked-hardware (x_s^S*, x_w^S*) Fixed P_F^S* & Morphing P_M^S* 3-obj co-opt...\n');
cooptJoint = runLockedCoopt(ch3Model, surr, xs_star, xns_star, cfg.n_coopt_pf, cfg.n_coopt_pm, ch3Anchors, hull, cfg);

fprintf('[CH4-3B] Running locked-hardware Structure-Only (x_s^S,only*, x_w=%.4fm) P_F & P_M ablation co-opt...\n', xns_only);
nOnly = max(12, round(cfg.n_coopt_pf * 0.6));
if cfg.smoke_mode, nOnly = 4; end
cooptOnlyXs = runLockedCoopt(ch3Model, surr, xs_only, xns_only, nOnly, nOnly, ch3Anchors, hull, cfg);

%% 4. Evaluate fixed reference M00_ref under adopted hardware (x_s^S*, x_w^S*)
rr_m00_S = cell(1, 5);
for k = 1:5
    preM00 = struct('hull61', hull, 'margin_cfg', cfg.margin_cfg);
    rr_m00_S{k} = ch4_static_eval_point(ch3Model, surr, [0 0 0], xs_star, xns_star, k, "opt_xc", ch3Model.data.ch4_warm{k}, 1.0, preM00, cfg.margin_cfg);
end
m00_on_S = summarize5(rr_m00_S);

%% 5. 2x2 Factorial Mechanism Decomposition (independent retuning + inherited weights on all 6 legs)
fprintf('[CH4-4] Running 2x2 factorial mechanism decomposition (retuned + inherited x_c)...\n');
decomp = runMechanismDecomposition(ch3Model, surr, cooptJoint.PM_knee.per_mach, xs0, xns_only, xs_only, xs_star, xns_star, hull, cfg);

%% 6. All-Mach 177 C Thermal-Soak Sensitivity Check (all 5 Machs at rE=0.85, rSigma=0.85)
thermalSoak = struct('enabled', false);
if cfg.run_thermal_soak_check
    fprintf('[CH4-5] Running all-Mach 177 C thermal-soak sensitivity (rE=%.2f, rSigma=%.2f)...\n', ...
        cfg.thermal_soak_rE, cfg.thermal_soak_rSigma);
    thermalSoak = runThermalSoakSensitivity(ch3Model, surr, xs_star, xns_star, ...
        cooptJoint.PF_knee, cooptJoint.PM_knee, m00_on_S, hull, cfg);
end

hullSummary = struct( ...
    'source', hull.source, ...
    'n_sites', hull.n_sites, ...
    'n_facets', size(hull.normals, 1), ...
    'require_convex_hull', cfg.margin_cfg.require_convex_hull ...
);

summary = struct( ...
    'schema_version', "ch4_coopt_v2", ...
    'smoke_mode', cfg.smoke_mode, ...
    'external_solver_calls', 0, ...
    'options', options, ...
    'resolved_config', cfg, ...
    'hull_info', hullSummary, ...
    'inheritance', inherit, ...
    'hardware_joint', hwJoint, ...
    'hardware_only_xs', hwOnlyXs, ...
    'coopt_joint', cooptJoint, ...
    'coopt_only_xs', cooptOnlyXs, ...
    'm00_on_S_hardware', m00_on_S, ...
    'decomposition', decomp, ...
    'thermal_soak_all_mach_177C', thermalSoak ...
);

save(fullfile(cfg.output_dir, 'ch4_coopt_results.mat'), 'summary', '-v7.3');
fid = fopen(fullfile(cfg.output_dir, 'ch4_coopt_summary.json'), 'w', 'n', 'UTF-8');
assert(fid >= 0, 'Ch4:WriteSummary', 'Cannot open %s for writing.', fullfile(cfg.output_dir, 'ch4_coopt_summary.json'));
cleanupFid = onCleanup(@() fclose(fid));
fwrite(fid, jsonencode(summary, 'PrettyPrint', true), 'char');
clear cleanupFid;
fprintf('[CH4] Complete! Saved results to %s\n', cfg.output_dir);
end

%% ===== Option Resolution =====
function cfg = resolveRunOptions(options, worktreeDir, mainRepoDir)
validateattributes(options, {'struct'}, {'scalar'});
smoke = isfield(options, 'smoke_mode') && ~isempty(options.smoke_mode) && logical(options.smoke_mode);

cfg = struct( ...
    'output_dir', fullfile(worktreeDir, 'output/MA37B_RT_Ch4_Static_Aeroelastic_v2/step6_7_coopt'), ...
    'surr_file', fullfile(worktreeDir, 'output/MA37B_RT_Ch4_Static_Aeroelastic/step5_doe_7d/ch4_static_surrogate.mat'), ...
    'ch3_mat', fullfile(mainRepoDir, 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat'), ...
    'ch3_json', fullfile(mainRepoDir, 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_adopted_morph_strategies.json'), ...
    'smoke_mode', smoke, ...
    'n_outer_joint', 180, ...
    'n_outer_only_xs', 100, ...
    'n_inner_pool', 60, ...
    'n_coopt_pf', 36, ...
    'n_coopt_pm', 36, ...
    'stress_ratio_limit', 0.94, ...
    'trim_elevator_limit_deg', 19.0, ...
    'sm_min_ma0p6', -0.14, ...
    'require_convex_hull', true, ...
    'convex_hull_source', "surr_61", ...
    'xns_discrete_stations', [6.6136, 7.5395, 8.4574, 9.3681, 10.2722, 11.1705], ...
    'xns_only_xs_station', [], ...
    'snap_only_xs_to_frame', false, ...
    'run_decomp_retune', true, ...
    'run_thermal_soak_check', true, ...
    'thermal_soak_rE', 0.85, ...
    'thermal_soak_rSigma', 0.85, ...
    'sigma_allow_room_mpa', 700.0 / 3.0 ...
);
if smoke
    cfg.n_outer_joint = 24;
    cfg.n_outer_only_xs = 16;
    cfg.n_inner_pool = 36;
    cfg.n_coopt_pf = 6;
    cfg.n_coopt_pm = 6;
end

strFields = {'output_dir', 'surr_file', 'ch3_mat', 'ch3_json'};
for i = 1:numel(strFields)
    fn = strFields{i};
    if isfield(options, fn) && ~isempty(options.(fn))
        cfg.(fn) = char(string(options.(fn)));
    end
end
if isfield(options, 'convex_hull_source') && ~isempty(options.convex_hull_source)
    cfg.convex_hull_source = string(options.convex_hull_source);
end
numFields = {'n_outer_joint', 'n_outer_only_xs', 'n_inner_pool', 'n_coopt_pf', 'n_coopt_pm', ...
    'stress_ratio_limit', 'trim_elevator_limit_deg', 'sm_min_ma0p6', ...
    'thermal_soak_rE', 'thermal_soak_rSigma', 'sigma_allow_room_mpa'};
for i = 1:numel(numFields)
    fn = numFields{i};
    if isfield(options, fn) && ~isempty(options.(fn))
        cfg.(fn) = double(options.(fn));
    end
end
boolFields = {'require_convex_hull', 'snap_only_xs_to_frame', 'run_decomp_retune', 'run_thermal_soak_check'};
for i = 1:numel(boolFields)
    fn = boolFields{i};
    if isfield(options, fn) && ~isempty(options.(fn))
        cfg.(fn) = logical(options.(fn));
    end
end
if isfield(options, 'xns_discrete_stations')
    if isempty(options.xns_discrete_stations)
        cfg.xns_discrete_stations = [];
    else
        st = sort(unique(double(options.xns_discrete_stations(:)')));
        validateattributes(st, {'double'}, {'vector', 'real', 'finite', '>=', 6.0, '<=', 11.5});
        cfg.xns_discrete_stations = st;
    end
end
if isfield(options, 'xns_only_xs_station') && ~isempty(options.xns_only_xs_station)
    val = double(options.xns_only_xs_station);
    validateattributes(val, {'double'}, {'scalar', 'real', 'finite', '>=', 6.0, '<=', 11.5});
    cfg.xns_only_xs_station = val;
end

validateattributes(cfg.stress_ratio_limit, {'double'}, {'scalar', 'real', 'finite', '>', 0, '<=', 1.0});
validateattributes(cfg.trim_elevator_limit_deg, {'double'}, {'scalar', 'real', 'finite', '>', 0, '<=', 20.0});
validateattributes(cfg.sm_min_ma0p6, {'double'}, {'scalar', 'real', 'finite', '>=', -0.15, '<=', 0.5});
validateattributes(cfg.thermal_soak_rE, {'double'}, {'scalar', 'real', 'finite', '>', 0, '<=', 1.0});
validateattributes(cfg.thermal_soak_rSigma, {'double'}, {'scalar', 'real', 'finite', '>', 0, '<=', 1.0});
validateattributes(cfg.sigma_allow_room_mpa, {'double'}, {'scalar', 'real', 'finite', '>', 0});

cfg.margin_cfg = struct( ...
    'stress_ratio_limit', cfg.stress_ratio_limit, ...
    'trim_elevator_limit_deg', cfg.trim_elevator_limit_deg, ...
    'sm_min_ma0p6', cfg.sm_min_ma0p6, ...
    'require_convex_hull', cfg.require_convex_hull ...
);
end

function xnsOnly = resolveOnlyXsStation(cfg, xns0)
if ~isempty(cfg.xns_only_xs_station)
    xnsOnly = cfg.xns_only_xs_station;
elseif cfg.snap_only_xs_to_frame && ~isempty(cfg.xns_discrete_stations)
    [~, idx] = min(abs(cfg.xns_discrete_stations - xns0));
    xnsOnly = cfg.xns_discrete_stations(idx);
else
    xnsOnly = xns0;
end
end

%% ===== Morphing Candidate Pool (strictly inside convex hull when required) =====
function xmPool = buildMorphPool(nTarget, mLo, mHi, ch3Anchors, hull, requireHull, includeHullSites)
seeds = [0 0 0];
if ~isempty(ch3Anchors)
    if requireHull
        [inAnc, ~, projAnc] = ch4_check_hull(hull, ch3Anchors);
        seeds = [seeds; ch3Anchors(inAnc, :); projAnc(~inAnc, :)];
    else
        seeds = [seeds; ch3Anchors];
    end
end
if includeHullSites
    seeds = [seeds; hull.sites_xm];
end
seeds = max(mLo, min(mHi, seeds));
seeds = unique(round(seeds, 6), 'rows', 'stable');

if requireHull
    nDraw = max(nTarget * 3, 256);
    H = haltonND(nDraw, 3);
    cand = mLo + H .* (mHi - mLo);
    inH = ch4_check_hull(hull, cand);
    cand = cand(inH, :);
    while size(cand, 1) < nTarget
        nDraw = nDraw * 2;
        H = haltonND(nDraw, 3);
        candAll = mLo + H .* (mHi - mLo);
        cand = candAll(ch4_check_hull(hull, candAll), :);
    end
    cand = cand(1:nTarget, :);
else
    H = haltonND(nTarget, 3);
    cand = mLo + H .* (mHi - mLo);
end
xmPool = [seeds; cand];
% Guarantee row 1 is M00_ref = [0 0 0]
xmPool(1, :) = [0 0 0];
end

%% ===== Unbiased Nested Bi-Level Hardware Optimizer (2D Pareto: min m_struct, max K_A) =====
function hw = runBiLevelHardware(ch3Model, surr, xmPool, innerPre, nOuter, lockXns, fixedXns, cfg)
lo4 = double(surr.sizing_lo(:)');
hi4 = double(surr.sizing_hi(:)');
m_base = double(surr.bare_mass_base_kg);
g_m = double(surr.G_mass(:)');  % [fixed, wi, wo, tail, wr]
stations = cfg.xns_discrete_stations;

% Stage 1: Unbiased space-filling Halton across full [0.5, 1.5]^4 + symmetric lightweight corner [0.5, 0.8]^4
nInit = max(4, round(0.60 * nOuter));
nLight = max(2, round(0.20 * nInit));
nUniform = max(1, nInit - 1 - nLight);

% Exact uniform rejection sampling over {x_s in [0.5, 1.5]^4 : m_bare(x_s) <= m_base}
nRaw = max(nOuter * 20, 600);
Hfull = haltonND(nRaw, 5);
xsFull = lo4 + Hfull(:, 1:4) .* (hi4 - lo4);
bareFull = g_m(1) + xsFull * g_m(2:5)';
keepFull = bareFull <= m_base + 1e-6;
xsFull = xsFull(keepFull, :);
u5Full = Hfull(keepFull, 5);
assert(size(xsFull, 1) >= nUniform, 'Ch4:InitPool', 'Insufficient uniform zero-mass-growth hardware samples.');
xsFull = xsFull(1:nUniform, :);
xnsFull = mapXnsFromUnit(u5Full(1:nUniform), stations, lockXns, fixedXns);

% Dedicated symmetric lightweight-corner [0.5, 0.8]^4 Halton coverage (unbiased across all 4 groups)
lightHi = min(hi4, lo4 + 0.30 * (hi4 - lo4));
Hlight = haltonND(nLight, 5);
xsLight = lo4 + Hlight(:, 1:4) .* (lightHi - lo4);
xnsLight = mapXnsFromUnit(Hlight(:, 5), stations, lockXns, fixedXns);

if lockXns || isempty(stations)
    xnsAnchor = fixedXns;
else
    [~, idxNear] = min(abs(stations - fixedXns));
    xnsAnchor = stations(idxNear);
end

candList = [[1 1 1 1 xnsAnchor]; [xsLight, xnsLight]; [xsFull, xnsFull]];
nCand1 = size(candList, 1);
recCell = cell(nCand1, 1);
for i = 1:nCand1
    recCell{i} = evalOneHardware(ch3Model, surr, xmPool, innerPre, candList(i, 1:4), candList(i, 5), cfg);
end
records = vertcat(recCell{:});

% Stage 2: Unbiased 2D Pareto (max K_A, min bare_mass_kg) evolutionary refinement
nRef = max(0, nOuter - numel(records));
previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
rng(20261207);
for r = 1:nRef
    feasIdx = find([records.all_static_feasible]);
    useFsd = false;
    rTarget = 0.92 * cfg.stress_ratio_limit;
    if isempty(feasIdx)
        [~, ord] = sort([records.total_violation]);
        if mod(r, 2) == 1
            parent = records(ord(1));
        else
            parent = records(ord(min(numel(ord), randi(min(4, numel(ord))))));
        end
        useFsd = true;
    else
        p2 = pareto2Mask([[records(feasIdx).K_A]', -[records(feasIdx).bare_mass_kg]']);
        paretoIdx = feasIdx(p2);
        if mod(r, 4) == 1
            [~, iMinM] = min([records(paretoIdx).bare_mass_kg]);
            parent = records(paretoIdx(iMinM));
            useFsd = true;
            rTarget = 0.96 * cfg.stress_ratio_limit;
        elseif mod(r, 4) == 2
            [~, iMaxA] = max([records(paretoIdx).K_A]);
            parent = records(paretoIdx(iMaxA));
        else
            parent = records(paretoIdx(randi(numel(paretoIdx))));
        end
    end
    decay = 1.0 - 0.6 * (r / max(nRef, 1));
    if useFsd && isfield(parent, 'group_stress_ratios') && all(isfinite(parent.group_stress_ratios))
        % Group-symmetric Fully Stressed Design (FSD) update: zero prior group bias.
        ratioVec = max(0.05, parent.group_stress_ratios);
        base4 = parent.x_s .* ((ratioVec ./ rTarget) .^ 0.70);
        jitter4 = 0.04 * (hi4 - lo4) * decay .* randn(1, 4);
        child4 = projectHardwareUnbiased(base4 + jitter4, lo4, hi4, surr);
    else
        step4 = 0.10 * (hi4 - lo4) * decay;
        child4 = projectHardwareUnbiased(parent.x_s + step4 .* randn(1, 4), lo4, hi4, surr);
    end
    childXns = mutateXns(parent.x_ns, stations, lockXns, fixedXns, decay);
    records = [records; evalOneHardware(ch3Model, surr, xmPool, innerPre, child4, childXns, cfg)]; %#ok<AGROW>
end
clear restoreRng;

feas = records([records.all_static_feasible]);
if isempty(feas)
    disp(struct2table(records));
end
assert(~isempty(feas), 'Ch4:HardwareInfeasible', 'No feasible Route A hardware in the stated budget.');

pMask = pareto2Mask([[feas.K_A]', -[feas.bare_mass_kg]']);
pareto = feas(pMask);
[~, pOrd] = sortrows([[pareto.bare_mass_kg]', -[pareto.K_A]']);
pareto = pareto(pOrd);
minMass = pareto(1);
[~, iMaxKA] = max([pareto.K_A]);
maxKA = pareto(iMaxKA);
knee = selectKneeND(pareto, [1, -1], {'K_A', 'bare_mass_kg'});

hw = struct( ...
    'selection_rule', "2d_pareto_normalized_utopia_knee_KA_vs_neg_bare_mass", ...
    'xns_mode', ternaryStr(lockXns, "locked", ternaryStr(isempty(stations), "continuous", "discrete_frames")), ...
    'xns_discrete_stations', stations, ...
    'all_count', numel(records), ...
    'feasible_count', numel(feas), ...
    'pareto_count', numel(pareto), ...
    'pareto', pareto, ...
    'knee', knee, ...
    'min_mass', minMass, ...
    'max_KA', maxKA, ...
    'all_records', records ...
);
end

function out = evalOneHardware(ch3Model, surr, xmPool, innerPre, xs, xns, cfg)
% Decoupled inner 5-Mach optimal morphing adaptation for given shared hardware (xs, xns).
% Maximizes pure aerodynamic K_A under hard J_S <= 0.05 gate and active safety margins (no artificial J_S bias).
[YelPool, mInfoPool] = ch4_eval_surrogate(surr, xmPool, xs, xns);
mCfg = cfg.margin_cfg;
hull = innerPre.hull;
bestRecs = cell(1, 5);

for k = 1:5
    bestScore = -1e9;
    bestR = [];
    for j = 1:size(xmPool, 1)
        pre = struct('Y3', innerPre.vals(j, :), 'cov3', innerPre.cov(j, :), 'cy3', innerPre.cy(j), ...
            'Yel', YelPool(j, :), 'mInfo', mInfoPool(j), ...
            'in61', innerPre.in61(j), 'sd61', innerPre.sd61(j), 'margin_cfg', mCfg);
        r = ch4_static_eval_point(ch3Model, surr, xmPool(j, :), xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, pre, mCfg);
        if r.margin_feasible
            sc = r.LD_ratio;
        else
            sc = -100.0 - r.margin_violation;
        end
        if sc > bestScore
            bestScore = sc;
            bestR = r;
        end
    end
    % Fast 2-round in-hull coordinate refinement around best inner morphing point
    step = [6.0, 2.0, 200.0];
    rounds = 2;
    if cfg.smoke_mode, rounds = 0; end
    for rd = 1:rounds
        for ax = 1:3
            for sgn = [-1, 1]
                xmTry = bestR.x_m;
                xmTry(ax) = max(ch3Model.data.lower(ax), min(ch3Model.data.upper(ax), xmTry(ax) + sgn * step(ax)));
                if mCfg.require_convex_hull && ~ch4_check_hull(hull, xmTry)
                    continue;
                end
                preTry = struct('hull61', hull, 'margin_cfg', mCfg);
                r = ch4_static_eval_point(ch3Model, surr, xmTry, xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, preTry, mCfg);
                if r.margin_feasible
                    sc = r.LD_ratio;
                else
                    sc = -100.0 - r.margin_violation;
                end
                if sc > bestScore
                    bestScore = sc;
                    bestR = r;
                end
            end
        end
        step = step * 0.4;
    end
    bestRecs{k} = bestR;
end

bm = bestRecs{1}.bare_mass_kg;
KA = mean(cellfun(@(r) r.LD_ratio, bestRecs));
JS = max(cellfun(@(r) r.J_Sk, bestRecs));

% Route A envelope closure: enforce active margins on fixed baseline M00_ref (row 1) AND all 5 adapted states
m00StressMax = 0.0;
m00GroupRatio = zeros(1, 4);
m00MarginOk = true;
m00HardOk = true;
m00Viol = 0.0;
m00Eta = inf;
m00MaxElev = 0.0;
m00Sm0p6 = inf;
preM00 = struct('Y3', innerPre.vals(1, :), 'cov3', innerPre.cov(1, :), 'cy3', innerPre.cy(1), ...
    'Yel', YelPool(1, :), 'mInfo', mInfoPool(1), ...
    'in61', innerPre.in61(1), 'sd61', innerPre.sd61(1), 'margin_cfg', mCfg);
for k = 1:5
    rm0 = ch4_static_eval_point(ch3Model, surr, xmPool(1, :), xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, preM00, mCfg);
    m00StressMax = max(m00StressMax, rm0.stress_ratio);
    m00GroupRatio = max(m00GroupRatio, reshape(rm0.sigma_2p5g_mpa, 1, 4) ./ rm0.sigma_allow_mpa);
    m00MarginOk = m00MarginOk && rm0.margin_feasible;
    m00HardOk = m00HardOk && rm0.ch4_static_feasible;
    m00Viol = m00Viol + rm0.margin_violation;
    m00Eta = min(m00Eta, min([rm0.eta_de, rm0.eta_da, rm0.eta_dr]));
    m00MaxElev = max(m00MaxElev, abs(rm0.trim_elevator_deg));
    if k == 1, m00Sm0p6 = rm0.SM; end
end

adaptGroupRatio = zeros(1, 4);
for k = 1:5
    adaptGroupRatio = max(adaptGroupRatio, reshape(bestRecs{k}.sigma_2p5g_mpa, 1, 4) ./ bestRecs{k}.sigma_allow_mpa);
end
groupStressRatios = max(adaptGroupRatio, m00GroupRatio);
maxSigAdapt = max(cellfun(@(r) r.stress_ratio, bestRecs));
maxSigR = max(maxSigAdapt, m00StressMax);
maxElevAdapt = max(cellfun(@(r) abs(r.trim_elevator_deg), bestRecs));
minSm0p6 = min(bestRecs{1}.SM, m00Sm0p6);
allIn61 = all(cellfun(@(r) r.inside_61_hull, bestRecs)) && logical(innerPre.in61(1));
allMarginOk = all(cellfun(@(r) r.margin_feasible, bestRecs)) && m00MarginOk;
allHardOk = all(cellfun(@(r) r.ch4_static_feasible, bestRecs)) && m00HardOk;
totV = sum(cellfun(@(r) r.margin_violation, bestRecs)) + m00Viol;
minEta = min(cellfun(@(r) min([r.eta_de, r.eta_da, r.eta_dr]), bestRecs));

out = struct( ...
    'x_s', xs, ...
    'x_ns', xns, ...
    'bare_mass_kg', bm, ...
    'K_A', KA, ...
    'J_S', JS, ...
    'max_stress_ratio', maxSigR, ...
    'group_stress_ratios', groupStressRatios, ...
    'min_eta', min(minEta, m00Eta), ...
    'max_abs_trim_elevator_deg', max(maxElevAdapt, m00MaxElev), ...
    'min_SM_ma0p6', minSm0p6, ...
    'all_inside_61_hull', logical(allIn61), ...
    'all_hard_feasible', logical(allHardOk), ...
    'all_static_feasible', logical(allMarginOk), ...
    'total_violation', totV, ...
    'adapted_xm', vertcat(bestRecs{1}.x_m, bestRecs{2}.x_m, bestRecs{3}.x_m, bestRecs{4}.x_m, bestRecs{5}.x_m) ...
);
end

%% ===== Locked-Hardware 3-Objective (K_A, J_S, J_C) Co-Optimization =====
function res = runLockedCoopt(ch3Model, surr, xs, xns, nPF, nPM, ch3Anchors, hull, cfg)
mLo = double(ch3Model.data.lower(:)');
mHi = double(ch3Model.data.upper(:)');
mCfg = cfg.margin_cfg;
nPool = 1200;
if cfg.smoke_mode, nPool = 72; end
Xpool = buildMorphPool(nPool, mLo, mHi, ch3Anchors, hull, mCfg.require_convex_hull, ~cfg.smoke_mode);
[in61P, sd61P] = ch4_check_hull(hull, Xpool);
[ch3ValsP, ch3CovP, cyP] = rtm_predict(ch3Model, Xpool, "smooth");
[YelP, mInfoP] = ch4_eval_surrogate(surr, Xpool, xs, xns);

% --- A. Fixed-Morphing P_F^S (shared x_m across all 5 Machs) ---
pfScores = zeros(size(Xpool, 1), 4);  % [ok, KA, JS, viol]
for j = 1:size(Xpool, 1)
    pre = struct('Y3', ch3ValsP(j, :), 'cov3', ch3CovP(j, :), 'cy3', cyP(j), ...
        'Yel', YelP(j, :), 'mInfo', mInfoP(j), 'in61', in61P(j), 'sd61', sd61P(j), 'margin_cfg', mCfg);
    ok = true; ka = 0; js = 0; vl = 0;
    for k = 1:5
        r = ch4_static_eval_point(ch3Model, surr, Xpool(j, :), xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, pre, mCfg);
        ok = ok && r.margin_feasible;
        ka = ka + r.LD_ratio / 5.0;
        js = max(js, r.J_Sk);
        vl = vl + r.margin_violation;
    end
    pfScores(j, :) = [ok, ka, js, vl];
end
pfIdx = selectDiverseCandidates(pfScores, nPF);
nPfRun = numel(pfIdx);
pfCell = cell(nPfRun, 1);
for ii = 1:nPfRun
    idx = pfIdx(ii);
    pre = struct('Y3', ch3ValsP(idx, :), 'cov3', ch3CovP(idx, :), 'cy3', cyP(idx), ...
        'Yel', YelP(idx, :), 'mInfo', mInfoP(idx), 'in61', in61P(idx), 'sd61', sd61P(idx), 'margin_cfg', mCfg);
    rr = cell(1, 5);
    for k = 1:5
        rr{k} = ch4_static_eval_point(ch3Model, surr, Xpool(idx, :), xs, xns, k, "opt_xc", ch3Model.data.ch4_warm{k}, 1.0, pre, mCfg);
    end
    pfCell{ii} = summarize5(rr);
end
pfList = vertcat(pfCell{:});
pfFeas = pfList([pfList.margin_all_feasible]);
pfStatus = "FEASIBLE";
if isempty(pfFeas), pfStatus = "NO_FEASIBLE_CANDIDATE"; pfFeas = pfList; end
pfMask = pareto3Mask([[pfFeas.K_A]', -[pfFeas.J_S]', -[pfFeas.J_C]']);
pfPareto = pfFeas(pfMask);
pfKnee = selectKneeND(pfPareto, [1, -1, -1], {'K_A', 'J_S', 'J_C'});

% --- B. Adaptive-Morphing P_M^S (per-Mach x_m,k, decoupled 3D Pareto then combined) ---
perMachPareto = cell(1, 5);
pmStatus = "FEASIBLE";
for k = 1:5
    scK = zeros(size(Xpool, 1), 4);
    for j = 1:size(Xpool, 1)
        pre = struct('Y3', ch3ValsP(j, :), 'cov3', ch3CovP(j, :), 'cy3', cyP(j), ...
            'Yel', YelP(j, :), 'mInfo', mInfoP(j), 'in61', in61P(j), 'sd61', sd61P(j), 'margin_cfg', mCfg);
        r = ch4_static_eval_point(ch3Model, surr, Xpool(j, :), xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, pre, mCfg);
        scK(j, :) = [r.margin_feasible, r.LD_ratio, r.J_Sk, r.margin_violation];
    end
    pick = selectDiverseCandidates(scK, nPM);
    nPmRun = numel(pick);
    cellK = cell(nPmRun, 1);
    for ii = 1:nPmRun
        idx = pick(ii);
        pre = struct('Y3', ch3ValsP(idx, :), 'cov3', ch3CovP(idx, :), 'cy3', cyP(idx), ...
            'Yel', YelP(idx, :), 'mInfo', mInfoP(idx), 'in61', in61P(idx), 'sd61', sd61P(idx), 'margin_cfg', mCfg);
        cellK{ii} = ch4_static_eval_point(ch3Model, surr, Xpool(idx, :), xs, xns, k, "opt_xc", ch3Model.data.ch4_warm{k}, 1.0, pre, mCfg);
    end
    listK = vertcat(cellK{:});
    fK = listK([listK.margin_all_feasible]);
    if isempty(fK), pmStatus = "NO_FEASIBLE_CANDIDATE"; fK = listK; end
    mK = pareto3Mask([[fK.LD_ratio]', -[fK.J_Sk]', -[fK.J_Ck]']);
    perMachPareto{k} = fK(mK);
end

pmCombos = combinePerMachPareto(perMachPareto);
pmMask = pareto3Mask([[pmCombos.K_A]', -[pmCombos.J_S]', -[pmCombos.J_C]']);
pmPareto = pmCombos(pmMask);
pmKnee = selectKneeND(pmPareto, [1, -1, -1], {'K_A', 'J_S', 'J_C'});
[~, iKA] = max([pmPareto.K_A]);
[~, iJS] = min([pmPareto.J_S]);
[~, iJC] = min([pmPareto.J_C]);
pmMax = pmPareto(iKA);
pmMinS = pmPareto(iJS);
pmMinC = pmPareto(iJC);

if pfStatus ~= "FEASIBLE", pfPareto = pfPareto([]); end
if pmStatus ~= "FEASIBLE", pmPareto = pmPareto([]); end
res = struct( ...
    'x_s', xs, 'x_ns', xns, 'PF_status', pfStatus, 'PM_status', pmStatus, ...
    'finite_budget_frontier', true, ...
    'PF_pareto', pfPareto, 'PF_knee', pfKnee, ...
    'PM_pareto', pmPareto, 'PM_knee', pmKnee, ...
    'PM_max_KA', pmMax, 'PM_min_JS', pmMinS, 'PM_min_JC', pmMinC ...
);
end

%% ===== 2x2 Factorial Mechanism Decomposition =====
function decomp = runMechanismDecomposition(ch3Model, surr, pmS, xs0, xnsRef, xs_only, xs_star, xns_star, hull, cfg)
modes = ["rigid_xs0_xns0", "elast_xs0_xns0", "elast_xsonly_xns0", ...
         "elast_xsstar_xns0", "elast_xs0_xnsstar", "elast_xsstar_xnsstar"];
retuned = struct();
inherited = struct();
preH = struct('hull61', hull, 'margin_cfg', cfg.margin_cfg);

for modeTag = modes
    switch modeTag
        case "rigid_xs0_xns0",       xs_d = xs0;     xns_d = xnsRef;   es = 0.0;
        case "elast_xs0_xns0",       xs_d = xs0;     xns_d = xnsRef;   es = 1.0;
        case "elast_xsonly_xns0",    xs_d = xs_only; xns_d = xnsRef;   es = 1.0;
        case "elast_xsstar_xns0",    xs_d = xs_star; xns_d = xnsRef;   es = 1.0;
        case "elast_xs0_xnsstar",    xs_d = xs0;     xns_d = xns_star; es = 1.0;
        case "elast_xsstar_xnsstar", xs_d = xs_star; xns_d = xns_star; es = 1.0;
    end
    rrInh = cell(1, 5);
    rrRet = cell(1, 5);
    for k = 1:5
        rrInh{k} = ch4_static_eval_point(ch3Model, surr, pmS(k).x_m, xs_d, xns_d, k, "fixed_xc", pmS(k).xc, es, preH, cfg.margin_cfg);
        if cfg.run_decomp_retune
            rrRet{k} = ch4_static_eval_point(ch3Model, surr, pmS(k).x_m, xs_d, xns_d, k, "opt_xc", ch3Model.data.ch4_warm{k}, es, preH, cfg.margin_cfg);
        else
            rrRet{k} = rrInh{k};
        end
    end
    inherited.(modeTag) = summarize5(rrInh);
    retuned.(modeTag) = summarize5(rrRet);
end

decomp = struct('xns_ref_m', xnsRef, 'independent_retune', cfg.run_decomp_retune);
for modeTag = modes
    % Top-level legs carry independently retuned metrics for true hardware capability
    decomp.(modeTag) = retuned.(modeTag);
end
decomp.retuned = retuned;
decomp.inherited = inherited;
decomp.factorial_2x2 = struct( ...
    'retuned', computeFactorial2x2(retuned), ...
    'inherited', computeFactorial2x2(inherited) ...
);
end

function fx = computeFactorial2x2(legs)
metrics = {'K_A', 'J_S', 'J_C', 'bare_mass_kg', 'max_stress_ratio', ...
    'min_eta_de', 'min_eta_da', 'min_eta_dr', 'max_abs_trim_elevator_deg', ...
    'min_GM_db', 'min_PM_deg', 'R1_pass_count'};
fx = struct();
for i = 1:numel(metrics)
    f = metrics{i};
    vRig = double(legs.rigid_xs0_xns0.(f));
    v00  = double(legs.elast_xs0_xns0.(f));
    v10  = double(legs.elast_xsstar_xns0.(f));
    v01  = double(legs.elast_xs0_xnsstar.(f));
    v11  = double(legs.elast_xsstar_xnsstar.(f));
    vOnly = double(legs.elast_xsonly_xns0.(f));
    dAero = v00 - vRig;
    dXs = v10 - v00;
    dXw = v01 - v00;
    dJoint = v11 - v00;
    dInt = dJoint - dXs - dXw;
    dOnly = vOnly - v00;
    fx.(f) = struct( ...
        'rigid_baseline', vRig, ...
        'elastic_00', v00, ...
        'elastic_xs_10', v10, ...
        'elastic_xw_01', v01, ...
        'elastic_joint_11', v11, ...
        'structure_only', vOnly, ...
        'Delta_aeroelastic', dAero, ...
        'Delta_xs', dXs, ...
        'Delta_xw', dXw, ...
        'Delta_joint', dJoint, ...
        'Delta_int', dInt, ...
        'Delta_only_xs', dOnly ...
    );
end
end

%% ===== All-Mach 177 C Thermal-Soak Sensitivity =====
function out = runThermalSoakSensitivity(ch3Model, surr, xs_star, xns_star, pfNom, pmNom, m00Nom, hull, cfg)
sigAllowSoak = cfg.sigma_allow_room_mpa * cfg.thermal_soak_rSigma;
preSoak = struct( ...
    'hull61', hull, ...
    'margin_cfg', cfg.margin_cfg, ...
    'thermal_rE_target', cfg.thermal_soak_rE, ...
    'thermal_sigma_allow_mpa', sigAllowSoak ...
);
strats = struct('P_F_S_star_knee', pfNom, 'P_M_S_star_knee', pmNom, 'M00_ref_on_S', m00Nom);
names = fieldnames(strats);
evals = struct();
for i = 1:numel(names)
    sn = names{i};
    nom = strats.(sn);
    rrInh = cell(1, 5);
    rrRet = cell(1, 5);
    for k = 1:5
        pmk = nom.per_mach(k);
        rrInh{k} = ch4_static_eval_point(ch3Model, surr, pmk.x_m, xs_star, xns_star, k, "fixed_xc", pmk.xc, 1.0, preSoak, cfg.margin_cfg);
        xcRow = reshape(pmk.xc, 1, []);
        if numel(xcRow) == 8 && all(isfinite(xcRow) & xcRow > 0)
            warmSoak = [xcRow; ch3Model.data.ch4_warm{k}];
        else
            warmSoak = ch3Model.data.ch4_warm{k};
        end
        rrRet{k} = ch4_static_eval_point(ch3Model, surr, pmk.x_m, xs_star, xns_star, k, "opt_xc", warmSoak, 1.0, preSoak, cfg.margin_cfg);
    end
    sInh = summarize5(rrInh);
    sRet = summarize5(rrRet);
    evals.(sn) = struct( ...
        'nominal_K_A', nom.K_A, ...
        'nominal_J_S', nom.J_S, ...
        'nominal_J_C', nom.J_C, ...
        'nominal_max_stress_ratio', nom.max_stress_ratio, ...
        'inherited_xc', sInh, ...
        'retuned_xc', sRet, ...
        'delta_inherited', struct( ...
            'K_A', sInh.K_A - nom.K_A, ...
            'J_S', sInh.J_S - nom.J_S, ...
            'J_C', sInh.J_C - nom.J_C, ...
            'max_stress_ratio', sInh.max_stress_ratio - nom.max_stress_ratio, ...
            'all_hard_feasible', sInh.all_feasible, ...
            'all_margin_feasible', sInh.margin_all_feasible, ...
            'R1_all_ok', sInh.R1_feasible ...
        ), ...
        'delta_retuned', struct( ...
            'K_A', sRet.K_A - nom.K_A, ...
            'J_S', sRet.J_S - nom.J_S, ...
            'J_C', sRet.J_C - nom.J_C, ...
            'max_stress_ratio', sRet.max_stress_ratio - nom.max_stress_ratio, ...
            'all_hard_feasible', sRet.all_feasible, ...
            'all_margin_feasible', sRet.margin_all_feasible, ...
            'R1_all_ok', sRet.R1_feasible ...
        ) ...
    );
end
out = struct( ...
    'enabled', true, ...
    'thermal_soak_rE', cfg.thermal_soak_rE, ...
    'thermal_soak_rSigma', cfg.thermal_soak_rSigma, ...
    'sigma_allow_soak_mpa', sigAllowSoak, ...
    'strategies', evals ...
);
end

%% ===== Utility Functions =====
function xnsVec = mapXnsFromUnit(u5, stations, lockXns, fixedXns)
n = numel(u5);
if lockXns
    xnsVec = repmat(fixedXns, n, 1);
elseif ~isempty(stations)
    nS = numel(stations);
    idx = min(nS, floor(u5(:) * nS) + 1);
    xnsVec = stations(idx)';
else
    xnsVec = 6.0 + u5(:) * (11.5 - 6.0);
end
end

function childXns = mutateXns(parentXns, stations, lockXns, fixedXns, decay)
if lockXns
    childXns = fixedXns;
elseif ~isempty(stations)
    span = max(stations) - min(stations);
    if span <= 0
        childXns = stations(1);
    else
        cand = parentXns + 0.22 * span * decay * randn();
        [~, si] = min(abs(stations - cand));
        childXns = stations(si);
    end
else
    childXns = max(6.0, min(11.5, parentXns + 0.08 * 5.5 * decay * randn()));
end
end

function child4 = projectHardwareUnbiased(child4, lo4, hi4, surr)
% Symmetric proportional projection onto m_bare(x_s) <= bare_mass_base_kg (no group priority bias).
child4 = max(lo4, min(hi4, child4));
gm = double(surr.G_mass(:)');
budget = double(surr.bare_mass_base_kg);
mChild = gm(1) + child4 * gm(2:5)';
if mChild > budget
    mMin = gm(1) + lo4 * gm(2:5)';
    alpha = (budget - mMin) / max(mChild - mMin, 1e-12);
    alpha = max(0.0, min(1.0, alpha));
    child4 = lo4 + alpha * (child4 - lo4);
    child4 = max(lo4, min(hi4, child4));
end
excess = gm(1) + child4 * gm(2:5)' - budget;
assert(all(child4 >= lo4 - 1e-12 & child4 <= hi4 + 1e-12) && excess <= 1e-6, ...
    'Ch4:HardwareProjection', 'Unbiased hardware mass projection failed.');
end

function idx = selectDiverseCandidates(sc, nKeep)
feas = find(sc(:, 1) > 0.5);
if numel(feas) <= nKeep
    [~, ord] = sortrows([-sc(:, 1), sc(:, 4), -sc(:, 2), sc(:, 3)]);
    idx = ord(1:min(nKeep, size(sc, 1)));
    return;
end
ka = sc(feas, 2);
js = sc(feas, 3);
p2 = pareto2Mask([ka, -js]);
chosen = feas(p2);
if numel(chosen) < nKeep
    rem = setdiff(feas, chosen);
    [~, o1] = sort(sc(rem, 2), 'descend');
    [~, o2] = sort(sc(rem, 3), 'ascend');
    [~, o3] = sort(sc(rem, 2) - 4.0 * sc(rem, 3), 'descend');
    pool = unique([rem(o1(1:min(end, nKeep))); rem(o2(1:min(end, nKeep))); rem(o3(1:min(end, nKeep)))], 'stable');
    chosen = [chosen; pool(1:min(numel(pool), nKeep - numel(chosen)))];
elseif numel(chosen) > nKeep
    [~, ord] = sort(sc(chosen, 2));
    chosen = chosen(ord(round(linspace(1, numel(chosen), nKeep))));
end
idx = chosen;
end

function combos = combinePerMachPareto(fronts)
capped = cell(1, 5);
for k = 1:5
    f = fronts{k};
    if numel(f) <= 10
        capped{k} = f;
    else
        [~, i1] = max([f.LD_ratio]);
        [~, i2] = min([f.J_Sk]);
        [~, i3] = min([f.J_Ck]);
        kn = selectKneeND(f, [1, -1, -1], {'LD_ratio', 'J_Sk', 'J_Ck'});
        ik = find([f.LD_ratio] == kn.LD_ratio & [f.J_Ck] == kn.J_Ck, 1);
        baseI = unique([i1 i2 i3 ik]);
        rem = setdiff(1:numel(f), baseI);
        pick = rem(round(linspace(1, numel(rem), min(numel(rem), 10 - numel(baseI)))));
        capped{k} = f(unique([baseI, pick]));
    end
end
W = haltonND(300, 3);
W = W ./ sum(W, 2);
W = [1 0 0; 0 1 0; 0 0 1; 1/3 1/3 1/3; 0.5 0.25 0.25; 0.25 0.5 0.25; 0.25 0.25 0.5; W];
seenKey = containers.Map('KeyType', 'char', 'ValueType', 'logical');
combos = [];
for wi = 1:size(W, 1)
    w = W(wi, :);
    rr = cell(1, 5);
    keyParts = zeros(1, 5);
    for k = 1:5
        f = capped{k};
        ka = [f.LD_ratio]'; js = [f.J_Sk]'; jc = [f.J_Ck]';
        nKA = (ka - min(ka)) / max(max(ka) - min(ka), 1e-12);
        nJS = (max(js) - js) / max(max(js) - min(js), 1e-12);
        nJC = (max(jc) - jc) / max(max(jc) - min(jc), 1e-12);
        [~, bestJ] = max(w(1) * nKA + w(2) * nJS + w(3) * nJC);
        rr{k} = f(bestJ);
        keyParts(k) = bestJ;
    end
    key = sprintf('%d_', keyParts);
    if ~isKey(seenKey, key)
        seenKey(key) = true;
        combos = [combos; summarize5(rr)]; %#ok<AGROW>
    end
end
end

function s = summarize5(recs)
arr = [recs{:}];
s = struct( ...
    'K_A', mean([arr.LD_ratio]), ...
    'J_S', max([arr.J_Sk]), ...
    'J_C', mean([arr.J_Ck]), ...
    'bare_mass_kg', arr(1).bare_mass_kg, ...
    'total_mass_kg', arr(1).total_mass_kg, ...
    'x_s', arr(1).x_s, 'x_ns', arr(1).x_ns, ...
    'min_eta_de', min([arr.eta_de]), 'min_eta_da', min([arr.eta_da]), 'min_eta_dr', min([arr.eta_dr]), ...
    'max_rudder_peak_deg', max([arr.rudder_peak_deg]), ...
    'max_w_tip_mm', 1000.0 * max(abs([arr.w_tip_m])), ...
    'max_twist_deg', max(abs([arr.twist_tip_deg])), ...
    'max_stress_ratio', max([arr.stress_ratio]), ...
    'max_abs_trim_elevator_deg', max(abs([arr.trim_elevator_deg])), ...
    'min_SM_ma0p6', arr(1).SM, ...
    'all_inside_61_hull', all([arr.inside_61_hull]), ...
    'all_inside_ch3_hull', all([arr.inside_ch3_hull]), ...
    'min_GM_db', min([arr.GM_min_db]), 'min_PM_deg', min([arr.PM_min_deg]), ...
    'ch4_static_feasible', all([arr.ch4_static_feasible]), ...
    'margin_feasible', all([arr.margin_feasible]), ...
    'R1_feasible', all([arr.R1_feasible]), ...
    'R1_pass_count', sum(double([arr.R1_feasible])), ...
    'all_feasible', all([arr.all_feasible]), ...
    'margin_all_feasible', all([arr.margin_all_feasible]), ...
    'per_mach', arr ...
);
end

function mask = pareto2Mask(M)
% Maximize both columns of M (N x 2).
N = size(M, 1);
mask = true(N, 1);
for i = 1:N
    if ~mask(i), continue; end
    dom = all(M >= M(i, :) - 1e-12, 2) & any(M > M(i, :) + 1e-12, 2);
    dom(i) = false;
    if any(dom), mask(i) = false; end
end
end

function mask = pareto3Mask(M)
% Maximize all columns of M (N x 3).
N = size(M, 1);
mask = true(N, 1);
for i = 1:N
    if ~mask(i), continue; end
    dom = all(M >= M(i, :) - 1e-12, 2) & any(M > M(i, :) + 1e-12, 2);
    dom(i) = false;
    if any(dom), mask(i) = false; end
end
end

function knee = selectKneeND(arr, signs, fields)
N = numel(arr);
if N == 1, knee = arr(1); return; end
D = numel(fields);
M = zeros(N, D);
for c = 1:D
    v = [arr.(fields{c})]';
    if signs(c) > 0
        M(:, c) = (v - min(v)) / max(max(v) - min(v), 1e-12);
    else
        M(:, c) = (max(v) - v) / max(max(v) - min(v), 1e-12);
    end
end
dist = sqrt(sum((1.0 - M).^2, 2));
tieKey = [dist, -M(:, 1)];
if D >= 2, tieKey = [dist, -M(:, 2), -M(:, 1)]; end
[~, ord] = sortrows(tieKey);
knee = arr(ord(1));
end

function anchors = extractCh3Anchors(ch3Handoff)
%EXTRACTCH3ANCHORS Collect [0 0 0] plus dynamic P_F^R* and P_M^R* morphing states from Ch3 handoff JSON.
anchors = [0 0 0];
pf = ch3Handoff.strategies.P_F_R_star_knee.per_mach(1).x_m;
anchors = [anchors; pf.m_wing_SF_deg, pf.m_wing_TW_deg, pf.m_wing_HL];
pm = ch3Handoff.strategies.P_M_R_star_knee.per_mach;
for k = 1:numel(pm)
    x = pm(k).x_m;
    anchors = [anchors; x.m_wing_SF_deg, x.m_wing_TW_deg, x.m_wing_HL]; %#ok<AGROW>
end
end

function u = haltonND(n, d)
%HALTONND Deterministic d-dimensional Halton sequence in (0, 1)^d, no toolbox required.
primesList = [2 3 5 7 11 13 17 19];
u = zeros(n, d);
for j = 1:d
    p = primesList(j);
    idx = (1:n)';
    f = 1.0 / p;
    while any(idx > 0)
        u(:, j) = u(:, j) + f * mod(idx, p);
        idx = floor(idx / p);
        f = f / p;
    end
end
end

function s = ternaryStr(cond, a, b)
if cond, s = string(a); else, s = string(b); end
end
