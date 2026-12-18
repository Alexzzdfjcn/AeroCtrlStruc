function summary = run_ch4_coopt(options)
%RUN_CH4_COOPT RT Route A inheritance, hardware and three-objective search.
% No-argument call uses the absolute RT production defaults below; no menu.
% options (scalar struct, all optional, no aliases or environment overrides):
% output_dir: char/string directory, default RT step6_7_coopt; repeated runs
% overwrite ch4_coopt_results.mat (-v7.3) and ch4_coopt_summary.json there.
% smoke_mode: logical, default false. Hardware budgets joint/only=180/100
% (smoke 24/16); fixed/adaptive candidates=36/36 (smoke 6/6); only-xs=60%
% with minimum 12 (smoke 4). Control uses RT rank then JC with baseline and
% PM-knee warm rows; smoke uses four seeds and polishes rank R1 passes only.
% Full mode runs both searches for every opt_xc case. Integration inherits Ch3.
% surr_file: MAT file (default RT step5_doe_7d/ch4_static_surrogate.mat).
% ch3_mat: MAT containing model (default RT Ch3 chapter3_rt_coopt_results.mat).
% ch3_json: handoff JSON (default RT Ch3 adopted strategies). Relative custom
% paths resolve from pwd. Morph bounds [-40,-15,0]..[40,15,2500], sizing
% [.5,1.5]^4 and station [6,11.5] m are fixed model domains, not options.
% Examples: run_ch4_coopt(); run_ch4_coopt(struct('smoke_mode',true, ...
% 'output_dir',fullfile(tempdir,'ch4_rt_smoke'))). No external solver calls.
% Infeasible hardware raises Ch4:HardwareInfeasible; no native acceptance is
% implied by surrogate feasibility. Fixed production outputs are untouched
% when output_dir is supplied. No retry/archive/resume/solver flags exist.
if nargin < 1, options = struct(); end
worktreeDir = fileparts(fileparts(fileparts(mfilename('fullpath'))));
mainRepoDir = worktreeDir;
if ~exist(fullfile(mainRepoDir, 'matlab/rt_morph_coopt'), 'dir')
    mainRepoDir = 'E:/Project/PanxDissertation/AeroCtrlStruc';
end
addpath(fullfile(worktreeDir, 'matlab/ch4_static'));
addpath(fullfile(mainRepoDir, 'matlab/rigid6dof'));
addpath(fullfile(mainRepoDir, 'matlab/rt_morph_coopt'));

outDir = fullfile(worktreeDir, 'output/MA37B_RT_Ch4_Static_Aeroelastic/step6_7_coopt');
if isfield(options, 'output_dir') && ~isempty(options.output_dir), outDir = options.output_dir; end
if ~exist(outDir, 'dir'), mkdir(outDir); end

surrFile = fullfile(worktreeDir, 'output/MA37B_RT_Ch4_Static_Aeroelastic/step5_doe_7d/ch4_static_surrogate.mat');
ch3Mat   = fullfile(mainRepoDir, 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat');
ch3Json  = fullfile(mainRepoDir, 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_adopted_morph_strategies.json');

if isfield(options,'surr_file'), surrFile=options.surr_file; end
if isfield(options,'ch3_mat'), ch3Mat=options.ch3_mat; end
if isfield(options,'ch3_json'), ch3Json=options.ch3_json; end

fprintf('[CH4] Loading Ch3 multi-fidelity model & Ch4 7D static surrogate...\n');
S3 = load(ch3Mat, 'model');
ch3Model = S3.model;
surr = load(surrFile);
ch3Handoff = jsondecode(fileread(ch3Json));

smoke = isfield(options, 'smoke_mode') && logical(options.smoke_mode);
ch3Model.data.options.smoke_mode=smoke;
nOuterJoint = 180; nOuterOnlyXs = 100; nInnerPool = 60; nCooptPF = 36; nCooptPM = 36;
if smoke, nOuterJoint = 24; nOuterOnlyXs = 16; nInnerPool = 36; nCooptPF = 6; nCooptPM = 6; end

%% Pre-generate deterministic Halton 3D morphing pool in ch3Model bounds [-40,40]x[-15,15]x[0,2500]
m_base = double(surr.bare_mass_base_kg);
ch3BareMass = double(ch3Handoff.hardware.bare_mass_kg);
assert(abs(ch3BareMass - m_base) < 1.0, 'Ch4:BaselineMismatch', ...
    'Ch3 handoff bare_mass_kg (%.2f kg) does not match Ch4 surrogate baseline (%.2f kg).', ch3BareMass, m_base);
xns0 = double(ch3Handoff.hardware.x_ns_basic_m(1));

mLo = ch3Model.data.lower; mHi = ch3Model.data.upper;
H3 = haltonND(nInnerPool, 3);
xmPool = mLo + H3 .* (mHi - mLo);
% Always include M00_ref and Ch3 P_F^R* / P_M^R* morphing states dynamically in the inner candidate pool!
ch3Anchors = extractCh3Anchors(ch3Handoff);
xmPool = max(mLo, min(mHi, [ch3Anchors; xmPool]));

%% 1. Step 4 Closed-Loop Unretuned Inheritance Replay of Ch3 Strategies (P_F,A^R*, P_F^R*, P_M^R*)
fprintf('[CH4-1] Replaying unretuned Ch3 strategies in static-aeroelastic BTT closed loop (x_w^R*=%.4f m, m_s0=%.2f kg)...\n', xns0, m_base);
xs0 = [1 1 1 1];
inherit = struct();
for sname = ["P_F_A_R_star_default", "P_F_A_R_star_retuned", "P_F_R_star_knee", "P_M_R_star_knee"]
    st = ch3Handoff.strategies.(sname);
    recsRigid = cell(1, 5); recsElast = cell(1, 5);
    for k = 1:5
        pm = st.per_mach(k);
        xm = [pm.x_m.m_wing_SF_deg, pm.x_m.m_wing_TW_deg, pm.x_m.m_wing_HL];
        xc = reshape(pm.weights,1,8);
        recsRigid{k} = ch4_static_eval_point(ch3Model, surr, xm, xs0, xns0, k, "fixed_xc", xc, 0.0);
        recsElast{k} = ch4_static_eval_point(ch3Model, surr, xm, xs0, xns0, k, "fixed_xc", xc, 1.0);
    end
    inherit.(sname) = struct('rigid', summarize5(recsRigid), 'elastic', summarize5(recsElast));
end
% Same-budget opt_xc baseline replay on Ch3 P_M^R* (rigid & elastic) for strict apple-to-apple J_C comparison
stPM = ch3Handoff.strategies.P_M_R_star_knee;
stBaseline=ch3Handoff.strategies.P_F_A_R_star_retuned;
ch3Model.data.ch4_warm=cell(1,5);
for k=1:5
    ch3Model.data.ch4_warm{k}=[reshape(stBaseline.per_mach(k).weights,1,8); ...
        reshape(stPM.per_mach(k).weights,1,8)];
end
rrPMRigOpt = cell(1, 5); rrPMElOpt = cell(1, 5);
for k = 1:5
    pm = stPM.per_mach(k);
    xm = [pm.x_m.m_wing_SF_deg, pm.x_m.m_wing_TW_deg, pm.x_m.m_wing_HL];
    rrPMRigOpt{k} = ch4_static_eval_point(ch3Model, surr, xm, xs0, xns0, k, "opt_xc", ch3Model.data.ch4_warm{k}, 0.0);
    rrPMElOpt{k}  = ch4_static_eval_point(ch3Model, surr, xm, xs0, xns0, k, "opt_xc", ch3Model.data.ch4_warm{k}, 1.0);
end
inherit.P_M_R_star_same_budget_xc = struct('rigid', summarize5(rrPMRigOpt), 'elastic', summarize5(rrPMElOpt));

%% 2. Step 6: Morphing-Aware Nested Bi-Level Hardware Optimization
% Precompute Ch3 predictions across xmPool ONCE for ~15x faster bi-level inner adaptation!
[ch3ValsInner, ch3CovInner, cyInner] = rtm_predict(ch3Model, xmPool, "smooth");
innerPre = struct('vals', ch3ValsInner, 'cov', ch3CovInner, 'cy', cyInner);

% Track 6A: Joint (x_s, x_ns) — 5D Halton + NSGA-style local evolutionary refinement
fprintf('[CH4-2A] Running nested bi-level JOINT (x_s, x_ns) hardware optimization (%d outer evals)...\n', nOuterJoint);
hwJoint = runBiLevelHardware(ch3Model, surr, xmPool, innerPre, nOuterJoint, false, xns0);

% Track 6B: Ablation — Structure-only x_s (locking x_ns = x_w^R*)
fprintf('[CH4-2B] Running nested bi-level STRUCTURE-ONLY (x_s, fixed x_ns=%.4fm) ablation (%d outer evals)...\n', xns0, nOuterOnlyXs);
hwOnlyXs = runBiLevelHardware(ch3Model, surr, xmPool, innerPre, nOuterOnlyXs, true, xns0);

xs_star  = hwJoint.knee.x_s;  xns_star = hwJoint.knee.x_ns;
xs_only  = hwOnlyXs.knee.x_s; xns_only = xns0;
fprintf('  -> Adopted Joint Hardware (x_s^S*, x_w^S*): xs=[%.4f %.4f %.4f %.4f], x_ns=%.4f m, bare=%.1f kg (dM=%.1f kg), KA=%.5f, JS=%.5f\n', ...
    xs_star, xns_star, hwJoint.knee.bare_mass_kg, hwJoint.knee.bare_mass_kg - m_base, hwJoint.knee.K_A, hwJoint.knee.J_S);
fprintf('  -> Structure-Only Ablation (x_s^S,only*):   xs=[%.4f %.4f %.4f %.4f], x_ns=%.4f m, bare=%.1f kg (dM=%.1f kg), KA=%.5f, JS=%.5f\n', ...
    xs_only, xns_only, hwOnlyXs.knee.bare_mass_kg, hwOnlyXs.knee.bare_mass_kg - m_base, hwOnlyXs.knee.K_A, hwOnlyXs.knee.J_S);

%% 3. Step 7: Locked-Hardware 3-Objective (K_A up, J_S down, J_C down) Aero-Structure-Control Co-Opt
fprintf('[CH4-3A] Running locked-hardware (x_s^S*, x_w^S*) Fixed P_F^S* & Morphing P_M^S* 3-obj co-opt...\n');
cooptJoint = runLockedCoopt(ch3Model, surr, xs_star, xns_star, nCooptPF, nCooptPM, ch3Anchors);

fprintf('[CH4-3B] Running locked-hardware Structure-Only (x_s^S,only*, x_w^R*) P_F & P_M ablation co-opt...\n');
nOnly=max(12,round(nCooptPF*.6)); if smoke, nOnly=4; end
cooptOnlyXs = runLockedCoopt(ch3Model, surr, xs_only, xns_only, nOnly, nOnly, ch3Anchors);

%% 4. Mechanism Decomposition on identical (x_m, x_c) of P_M^S* (Knee)
fprintf('[CH4-4] Running pairwise mechanism decomposition...\n');
decomp = struct();
pmS = cooptJoint.PM_knee.per_mach;
for modeTag = ["rigid_xs0_xns0", "elast_xs0_xns0", "elast_xsonly_xns0", "elast_xsstar_xns0", "elast_xs0_xnsstar", "elast_xsstar_xnsstar"]
    switch modeTag
        case "rigid_xs0_xns0",       xs_d = xs0;     xns_d = xns0;     es = 0.0;
        case "elast_xs0_xns0",       xs_d = xs0;     xns_d = xns0;     es = 1.0;
        case "elast_xsonly_xns0",    xs_d = xs_only; xns_d = xns0;     es = 1.0;
        case "elast_xsstar_xns0",    xs_d = xs_star; xns_d = xns0;     es = 1.0;
        case "elast_xs0_xnsstar",    xs_d = xs0;     xns_d = xns_star; es = 1.0;
        case "elast_xsstar_xnsstar", xs_d = xs_star; xns_d = xns_star; es = 1.0;
    end
    rr = cell(1, 5);
    for k = 1:5
        rr{k} = ch4_static_eval_point(ch3Model, surr, pmS(k).x_m, xs_d, xns_d, k, "fixed_xc", pmS(k).xc, es);
    end
    decomp.(modeTag) = summarize5(rr);
end

% Also evaluate fixed reference M00_ref under adopted hardware (x_s^S*, x_w^S*)
rr_m00_S = cell(1, 5);
for k = 1:5
    rr_m00_S{k} = ch4_static_eval_point(ch3Model, surr, [0 0 0], xs_star, xns_star, k, "opt_xc", ch3Model.data.ch4_warm{k}, 1.0);
end
m00_on_S = summarize5(rr_m00_S);

summary = struct( ...
    'smoke_mode',smoke,'external_solver_calls',0,'options',options, ...
    'inheritance', inherit, ...
    'hardware_joint', hwJoint, ...
    'hardware_only_xs', hwOnlyXs, ...
    'coopt_joint', cooptJoint, ...
    'coopt_only_xs', cooptOnlyXs, ...
    'm00_on_S_hardware', m00_on_S, ...
    'decomposition', decomp ...
);

save(fullfile(outDir, 'ch4_coopt_results.mat'), 'summary', '-v7.3');
fid = fopen(fullfile(outDir, 'ch4_coopt_summary.json'), 'w', 'n', 'UTF-8');
fwrite(fid, jsonencode(summary, 'PrettyPrint', true), 'char');
fclose(fid);
fprintf('[CH4] Complete! Saved results to %s\n', outDir);
end

%% ===== Nested Bi-Level Hardware Optimizer =====
function hw = runBiLevelHardware(ch3Model, surr, xmPool, innerPre, nOuter, lockXns, fixedXns)
lo = [surr.sizing_lo, 6.0]; hi = [surr.sizing_hi, 11.5];
m_base = double(surr.bare_mass_base_kg);

% Stage 1: Space-filling Halton candidates satisfying zero-weight-growth budget m_struct(x_s) <= m_s0
H5 = haltonND(nOuter * 3, 5);
rawCand = lo + H5 .* (hi - lo);
biased=rawCand;
biased(:,1)=.95+.25*H5(:,1); biased(:,2)=.5+.4*H5(:,2);
biased(:,3)=.95+.45*H5(:,3); biased(:,4)=1.3+.2*H5(:,4);
rawCand=reshape([biased';rawCand'],5,[])';
for j=1:size(rawCand,1), rawCand(j,:)=projectHardware(rawCand(j,:),lo,hi,surr); end
if lockXns, rawCand(:, 5) = fixedXns; end
% Exact analytical bare mass filter
g_m = surr.G_mass(:)';  % [fixed, wi, wo, tail, wr]
bareM = g_m(1) + rawCand(:, 1:4) * g_m(2:5)';
validCand = rawCand(bareM <= m_base + 1e-6, :);
nInit = min(size(validCand, 1), round(0.70 * nOuter));
candList = [[1 1 1 1 fixedXns]; validCand(1:nInit, :)];

nCand1 = size(candList, 1);
recCell = cell(nCand1, 1);
for i = 1:nCand1
    recCell{i} = evalOneHardware(ch3Model, surr, xmPool, innerPre, candList(i, 1:4), candList(i, 5));
end
records = vertcat(recCell{:});

% Stage 2: Multi-objective evolutionary / local Pareto refinement around top feasible hardware designs
nRef = max(0, nOuter - numel(records));
previousRng=rng; restoreRng=onCleanup(@()rng(previousRng));
rng(20261207);
for r = 1:nRef
    feasIdx = find([records.all_static_feasible]);
    if isempty(feasIdx)
        [~, ord] = sort([records.total_violation]);
        parent = records(ord(min(numel(ord), randi(min(6, numel(ord))))));
    else
        paretoIdx = feasIdx(pareto3Mask([[records(feasIdx).K_A]', -[records(feasIdx).J_S]', -[records(feasIdx).bare_mass_kg]']));
        parent = records(paretoIdx(randi(numel(paretoIdx))));
    end
    step = 0.08 * (hi - lo) * (1 - 0.6 * r / nRef);
    child = max(lo, min(hi, [parent.x_s, parent.x_ns] + step .* randn(1, 5)));
    if lockXns, child(5) = fixedXns; end
    child=projectHardware(child,lo,hi,surr);
    records = [records; evalOneHardware(ch3Model, surr, xmPool, innerPre, child(1:4), child(5))]; %#ok<AGROW>
end

feas = records([records.all_static_feasible]);
if isempty(feas)
    [~, bestI] = min([records.total_violation]);
    knee = records(bestI);
    pareto = knee;
else
    pMask = pareto3Mask([[feas.K_A]', -[feas.J_S]', -[feas.bare_mass_kg]']);
    pareto = feas(pMask);
    knee = selectKnee3(pareto, [1 -1 -1], {'K_A', 'J_S', 'bare_mass_kg'});
end
if isempty(feas), disp(struct2table(records)); end
assert(~isempty(feas),'Ch4:HardwareInfeasible','No feasible Route A hardware in the stated budget.');
hw = struct('all_count', numel(records), 'feasible_count', numel(feas), ...
    'pareto', pareto, 'knee', knee);
end

function out = evalOneHardware(ch3Model, surr, xmPool, innerPre, xs, xns)
% Decoupled inner 5-Mach optimal morphing adaptation for given shared hardware (xs, xns)
% Batch-evaluate 7D surrogate & 5-group Steiner mass ONCE across entire xmPool
[YelPool, mInfoPool] = ch4_eval_surrogate(surr, xmPool, xs, xns);
bestRecs = cell(1, 5);
for k = 1:5
    bestScore = -1e9; bestR = [];
    for j = 1:size(xmPool, 1)
        pre = struct('Y3', innerPre.vals(j, :), 'cov3', innerPre.cov(j, :), 'cy3', innerPre.cy(j), ...
                     'Yel', YelPool(j, :), 'mInfo', mInfoPool(j));
        r = ch4_static_eval_point(ch3Model, surr, xmPool(j, :), xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, pre);
        if r.ch4_static_feasible && r.stress_ratio<=.94
            sc = r.LD_ratio - 4.0 * r.J_Sk;  % balanced aerodynamic + static stiffness score
        else
            sc = -100.0 - r.ch4_violation - 5*max(0,r.stress_ratio-.94);
        end
        if sc > bestScore
            bestScore = sc; bestR = r;
        end
    end
    % Fast 2-round coordinate refinement around best inner morphing point
    step = [6.0, 2.0, 200.0];
    rounds=2; if ch3Model.data.options.smoke_mode, rounds=0; end
    for rd = 1:rounds
        for ax = 1:3
            for sgn = [-1, 1]
                xmTry = bestR.x_m;
                xmTry(ax) = max(ch3Model.data.lower(ax), min(ch3Model.data.upper(ax), xmTry(ax) + sgn * step(ax)));
                r = ch4_static_eval_point(ch3Model, surr, xmTry, xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0);
                sc = r.LD_ratio - 4.0 * r.J_Sk;
                if ~r.ch4_static_feasible || r.stress_ratio>.94, sc = -100.0 - r.ch4_violation - 5*max(0,r.stress_ratio-.94); end
                if sc > bestScore, bestScore = sc; bestR = r; end
            end
        end
        step = step * 0.4;
    end
    bestRecs{k} = bestR;
end
bm = bestRecs{1}.bare_mass_kg;
KA = mean(cellfun(@(r) r.LD_ratio, bestRecs));
JS = max(cellfun(@(r) r.J_Sk, bestRecs));
% Route A envelope closure: ALSO enforce 2.5g thermal strength margin (<= 0.94) on fixed baseline M00_ref (row 1 of xmPool)
% AND on all 5 adapted states. Native backsubstitution remains an independent check.
m00StressMax = 0.0; m00Ok=true; m00Violation=0; m00Eta=inf;
preM00 = struct('Y3', innerPre.vals(1, :), 'cov3', innerPre.cov(1, :), 'cy3', innerPre.cy(1), 'Yel', YelPool(1, :), 'mInfo', mInfoPool(1));
for k = 1:5
    rm0 = ch4_static_eval_point(ch3Model, surr, xmPool(1, :), xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, preM00);
    m00StressMax = max(m00StressMax, rm0.stress_ratio);
    m00Ok=m00Ok && rm0.ch4_static_feasible;
    m00Violation=m00Violation+rm0.ch4_violation;
    m00Eta=min(m00Eta,min([rm0.eta_de rm0.eta_da rm0.eta_dr]));
end
maxSigAdapt = max(cellfun(@(r) r.stress_ratio, bestRecs));
maxSigR = max(maxSigAdapt, m00StressMax);
sigMarginOk = (maxSigR <= 0.94);
allOk = all(cellfun(@(r) r.ch4_static_feasible, bestRecs)) && sigMarginOk && m00Ok;
totV = sum(cellfun(@(r) r.ch4_violation, bestRecs)) + m00Violation + 5.0 * max(0.0, maxSigR - 0.94);
minEta = min(cellfun(@(r) min([r.eta_de, r.eta_da, r.eta_dr]), bestRecs));
out = struct('x_s', xs, 'x_ns', xns, 'bare_mass_kg', bm, 'K_A', KA, 'J_S', JS, ...
    'max_stress_ratio', maxSigR, 'min_eta', min(minEta,m00Eta), ...
    'all_static_feasible', allOk, 'total_violation', totV, ...
    'adapted_xm', vertcat(bestRecs{1}.x_m, bestRecs{2}.x_m, bestRecs{3}.x_m, bestRecs{4}.x_m, bestRecs{5}.x_m));
end

%% ===== Locked-Hardware 3-Objective (K_A, J_S, J_C) Co-Optimization =====
function res = runLockedCoopt(ch3Model, surr, xs, xns, nPF, nPM, ch3Anchors)
% Pre-screen dense 1200-point Halton morphing pool statically, then run full Ch3 BTT-LQI budget on top diverse candidates!
mLo = ch3Model.data.lower; mHi = ch3Model.data.upper;
nPool=1200; if ch3Model.data.options.smoke_mode, nPool=72; end
H = haltonND(nPool, 3);
Xpool = mLo + H .* (mHi - mLo);
Xpool = max(mLo, min(mHi, [ch3Anchors; Xpool]));
[ch3ValsP, ch3CovP, cyP] = rtm_predict(ch3Model, Xpool, "smooth");
[YelP, mInfoP] = ch4_eval_surrogate(surr, Xpool, xs, xns);

% --- A. Fixed-Morphing P_F^S (shared x_m across all 5 Machs) ---
pfScores = zeros(size(Xpool, 1), 4);  % [ok, KA, JS, viol]
for j = 1:size(Xpool, 1)
    pre = struct('Y3', ch3ValsP(j, :), 'cov3', ch3CovP(j, :), 'cy3', cyP(j), 'Yel', YelP(j, :), 'mInfo', mInfoP(j));
    ok = true; ka = 0; js = 0; vl = 0;
    for k = 1:5
        r = ch4_static_eval_point(ch3Model, surr, Xpool(j, :), xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, pre);
        ok = ok && r.ch4_static_feasible && r.stress_ratio<=.94; ka = ka + r.LD_ratio/5; js = max(js, r.J_Sk); vl = vl + r.ch4_violation;
    end
    pfScores(j, :) = [ok, ka, js, vl];
end
pfIdx = selectDiverseCandidates(pfScores, nPF);
nPfRun = numel(pfIdx);
pfCell = cell(nPfRun, 1);
for ii = 1:nPfRun
    idx = pfIdx(ii);
    pre = struct('Y3', ch3ValsP(idx, :), 'cov3', ch3CovP(idx, :), 'cy3', cyP(idx), 'Yel', YelP(idx, :), 'mInfo', mInfoP(idx));
    rr = cell(1, 5);
    for k = 1:5
        rr{k} = ch4_static_eval_point(ch3Model, surr, Xpool(idx, :), xs, xns, k, "opt_xc", ch3Model.data.ch4_warm{k}, 1.0, pre);
    end
    pfCell{ii} = summarize5(rr);
end
pfList = vertcat(pfCell{:});
pfFeas = pfList([pfList.all_feasible]);
pfStatus="FEASIBLE";
if isempty(pfFeas), pfStatus="NO_FEASIBLE_CANDIDATE"; pfFeas = pfList; end
pfMask = pareto3Mask([[pfFeas.K_A]', -[pfFeas.J_S]', -[pfFeas.J_C]']);
pfPareto = pfFeas(pfMask);
pfKnee = selectKnee3(pfPareto, [1 -1 -1], {'K_A', 'J_S', 'J_C'});

% --- B. Adaptive-Morphing P_M^S (per-Mach x_m,k, decoupled Pareto then combined!) ---
perMachPareto = cell(1, 5); pmStatus="FEASIBLE";
for k = 1:5
    scK = zeros(size(Xpool, 1), 4);
    for j = 1:size(Xpool, 1)
        pre = struct('Y3', ch3ValsP(j, :), 'cov3', ch3CovP(j, :), 'cy3', cyP(j), 'Yel', YelP(j, :), 'mInfo', mInfoP(j));
        r = ch4_static_eval_point(ch3Model, surr, Xpool(j, :), xs, xns, k, "static", ch3Model.data.ch4_warm{k}, 1.0, pre);
        scK(j, :) = [r.ch4_static_feasible && r.stress_ratio<=.94, r.LD_ratio, r.J_Sk, r.ch4_violation];
    end
    pick = selectDiverseCandidates(scK, nPM);
    nPmRun = numel(pick);
    cellK = cell(nPmRun, 1);
    for ii = 1:nPmRun
        idx = pick(ii);
        pre = struct('Y3', ch3ValsP(idx, :), 'cov3', ch3CovP(idx, :), 'cy3', cyP(idx), 'Yel', YelP(idx, :), 'mInfo', mInfoP(idx));
        cellK{ii} = ch4_static_eval_point(ch3Model, surr, Xpool(idx, :), xs, xns, k, "opt_xc", ch3Model.data.ch4_warm{k}, 1.0, pre);
    end
    listK = vertcat(cellK{:});
    fK = listK([listK.all_feasible]);
    if isempty(fK), pmStatus="NO_FEASIBLE_CANDIDATE"; fK = listK; end
    mK = pareto3Mask([[fK.LD_ratio]', -[fK.J_Sk]', -[fK.J_Ck]']);
    perMachPareto{k} = fK(mK);
end

% Combine per-Mach 3D Pareto fronts into global 5-Mach 3D Pareto (K_A up, J_S down, J_C down)
% Select representative balanced + anchor combinations across the 5 Machs via Cartesian sampling of Pareto fronts
pmCombos = combinePerMachPareto(perMachPareto);
pmMask = pareto3Mask([[pmCombos.K_A]', -[pmCombos.J_S]', -[pmCombos.J_C]']);
pmPareto = pmCombos(pmMask);
pmKnee  = selectKnee3(pmPareto, [1 -1 -1], {'K_A', 'J_S', 'J_C'});
[~, iKA] = max([pmPareto.K_A]);
[~, iJS] = min([pmPareto.J_S]);
[~, iJC] = min([pmPareto.J_C]);

pmMax=pmPareto(iKA); pmMinS=pmPareto(iJS); pmMinC=pmPareto(iJC);
if pfStatus~="FEASIBLE", pfPareto=pfPareto([]); end
if pmStatus~="FEASIBLE", pmPareto=pmPareto([]); end
res = struct( ...
    'x_s', xs, 'x_ns', xns, 'PF_status',pfStatus,'PM_status',pmStatus, ...
    'finite_budget_frontier',true, ...
    'PF_pareto', pfPareto, 'PF_knee', pfKnee, ...
    'PM_pareto', pmPareto, 'PM_knee', pmKnee, ...
    'PM_max_KA', pmMax, 'PM_min_JS', pmMinS, 'PM_min_JC', pmMinC ...
);
end

function idx = selectDiverseCandidates(sc, nKeep)
feas = find(sc(:, 1) > 0.5);
if numel(feas) <= nKeep
    [~, ord] = sortrows([-sc(:, 1), sc(:, 4), -sc(:, 2), sc(:, 3)]);
    idx = ord(1:min(nKeep, size(sc, 1)));
    return;
end
% Keep static 2D Pareto (KA up, JS down) + evenly spaced KA & JS quantile anchors
ka = sc(feas, 2); js = sc(feas, 3);
p2 = pareto3Mask([ka, -js, zeros(size(ka))]);
chosen = feas(p2);
if numel(chosen) < nKeep
    rem = setdiff(feas, chosen);
    [~, o1] = sort(sc(rem, 2), 'descend');
    [~, o2] = sort(sc(rem, 3), 'ascend');
    [~, o3] = sort(sc(rem, 2) - 4*sc(rem, 3), 'descend');
    pool = unique([rem(o1(1:min(end, nKeep))); rem(o2(1:min(end, nKeep))); rem(o3(1:min(end, nKeep)))], 'stable');
    chosen = [chosen; pool(1:min(numel(pool), nKeep - numel(chosen)))];
elseif numel(chosen) > nKeep
    [~, ord] = sort(sc(chosen, 2));
    chosen = chosen(ord(round(linspace(1, numel(chosen), nKeep))));
end
idx = chosen;
end

function combos = combinePerMachPareto(fronts)
% Cap each finite-budget Mach front at 10 points, preserving extremes and knee.
capped = cell(1, 5);
for k = 1:5
    f = fronts{k};
    if numel(f) <= 10
        capped{k} = f;
    else
        [~, i1] = max([f.LD_ratio]); [~, i2] = min([f.J_Sk]); [~, i3] = min([f.J_Ck]);
        kn = selectKnee3(f, [1 -1 -1], {'LD_ratio', 'J_Sk', 'J_Ck'});
        ik = find([f.LD_ratio] == kn.LD_ratio & [f.J_Ck] == kn.J_Ck, 1);
        baseI = unique([i1 i2 i3 ik]);
        rem = setdiff(1:numel(f), baseI);
        pick = rem(round(linspace(1, numel(rem), min(numel(rem), 10 - numel(baseI)))));
        capped{k} = f(unique([baseI, pick]));
    end
end
% Finite weighted-scalarization combinations (300 weight vectors plus extremes).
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
        [~, bestJ] = max(w(1)*nKA + w(2)*nJS + w(3)*nJC);
        rr{k} = f(bestJ); keyParts(k) = bestJ;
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
    'min_GM_db', min([arr.GM_min_db]), 'min_PM_deg', min([arr.PM_min_deg]), ...
    'ch4_static_feasible', all([arr.ch4_static_feasible]), ...
    'R1_feasible', all([arr.R1_feasible]), ...
    'all_feasible', all([arr.all_feasible]), ...
    'per_mach', arr ...
);
end

function mask = pareto3Mask(M)
% Maximize all columns of M (N x 3)
N = size(M, 1); mask = true(N, 1);
for i = 1:N
    if ~mask(i), continue; end
    dom = all(M >= M(i, :) - 1e-12, 2) & any(M > M(i, :) + 1e-12, 2);
    dom(i) = false;
    if any(dom), mask(i) = false; end
end
end

function knee = selectKnee3(arr, signs, fields)
N = numel(arr);
if N == 1, knee = arr(1); return; end
M = zeros(N, 3);
for c = 1:3
    v = [arr.(fields{c})]';
    if signs(c) > 0
        M(:, c) = (v - min(v)) / max(max(v) - min(v), 1e-12);
    else
        M(:, c) = (max(v) - v) / max(max(v) - min(v), 1e-12);
    end
end
% Minimum Euclidean distance to normalized utopia point [1, 1, 1]
dist = sqrt(sum((1 - M).^2, 2));
[~, idx] = min(dist);
knee = arr(idx);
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

function child=projectHardware(child,lo,hi,surr)
child=max(lo,min(hi,child)); gm=surr.G_mass(:)'; budget=surr.bare_mass_base_kg;
excess=gm(1)+child(1:4)*gm(2:5)'-budget;
% Spend the lightly stressed wo material first, preserving wr where possible.
for j=[2 3 1 4]
    reduction=min(child(j)-lo(j),max(0,excess)/gm(j+1));
    child(j)=child(j)-reduction; excess=gm(1)+child(1:4)*gm(2:5)'-budget;
end
assert(all(child>=lo-1e-12 & child<=hi+1e-12) && excess<=1e-6);
end
