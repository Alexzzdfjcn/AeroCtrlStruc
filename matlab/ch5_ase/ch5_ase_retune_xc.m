function out = ch5_ase_retune_xc(model, varargin)
%CH5_ASE_RETUNE_XC Bounded Ch3 xc search for unfiltered or filtered ASE.
%   out = CH5_ASE_RETUNE_XC(model, Name, Value, ...)
%   Searches xc = [attitude, integral, input] over the exact Chapter 3
%   bounded domain ([0.0625..16, 0.015625..4, 0.25..1024]) using a fast
%   linear closed-loop stability/margin pre-screen before running nonlinear
%   RK4 simulations on promising candidates.
p = inputParser;
addRequired(p, 'model', @isstruct);
addParameter(p, 'Filter', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'FilterBuilder', [], @(x) isempty(x) || isa(x, 'function_handle'));
addParameter(p, 'SeedXc', [1 1 1], @(x) isnumeric(x) && numel(x) == 3 && all(x > 0));
addParameter(p, 'TopSimulateCount', 8, @(x) isnumeric(x) && isscalar(x) && x >= 1);
addParameter(p, 'LocalRounds', 4, @(x) isnumeric(x) && isscalar(x) && x >= 0);
parse(p, model, varargin{:});
opts = p.Results;

% Exact Chapter 3 45-point coarse grid + seed
[a, b, c] = ndgrid([0.25 1 4], [0.0625 0.25 1], [1 4 16 64 256]);
grid = [a(:), b(:), c(:)];
if ~any(all(abs(grid - opts.SeedXc(:)') < 1e-12, 2))
    grid = [opts.SeedXc(:)'; grid];
end

% Stage 1: fast linear closed-loop screen on all coarse candidates
nGrid = size(grid, 1);
linRecs = cell(nGrid, 1);
for i = 1:nGrid
    linRecs{i} = evalLinearCandidate(model, grid(i, :), opts.Filter, opts.FilterBuilder);
end
linTbl = struct2table(vertcat(linRecs{:}));

% Rank linearly: stable & marginPass first, then lowest violation, then highest input bandwidth (lower xc_input)
linOrder = rankLinear(linTbl);
topN = min(opts.TopSimulateCount, nGrid);
simIdx = linOrder(1:topN);

% Stage 2: run full nonlinear BTT-ASE RK4 on topN coarse candidates
fullRecs = cell(topN, 1);
for k = 1:topN
    i = simIdx(k);
    fullRecs{k} = evalFullCandidate(model, grid(i, :), opts.Filter, opts.FilterBuilder, "coarse");
end
evalTbl = struct2table(vertcat(fullRecs{:}));

% Stage 3: bounded coordinate-pattern local search around top 2 seeds
lower = log([0.0625, 0.015625, 0.25]);
upper = log([16.0, 4.0, 1024.0]);
ord = rankFull(evalTbl);
nSeeds = min(2, height(evalTbl));
best = evalTbl(ord(1:nSeeds), :);
centres = log(best{:, {'xc_attitude', 'xc_integral', 'xc_input'}});
widths = log(2) * ones(nSeeds, 3);

for rnd = 1:opts.LocalRounds
    axis = mod(rnd - 1, 3) + 1;
    for j = 1:nSeeds
        cands = zeros(2, 3);
        for d = 1:2
            z = centres(j, :);
            z(axis) = z(axis) + (2 * d - 3) * widths(j, axis);
            cands(d, :) = exp(max(lower, min(upper, z)));
        end
        locRecs = cell(2, 1);
        for d = 1:2
            locRecs{d} = evalFullCandidate(model, cands(d, :), opts.Filter, opts.FilterBuilder, "local");
        end
        locTbl = struct2table(vertcat(locRecs{:}));
        evalTbl = [evalTbl; locTbl]; %#ok<AGROW>
        pool = [best(j, :); locTbl];
        pOrd = rankFull(pool);
        if pOrd(1) == 1
            widths(j, axis) = widths(j, axis) / 2;
        else
            best(j, :) = pool(pOrd(1), :);
            centres(j, :) = log(best{j, {'xc_attitude', 'xc_integral', 'xc_input'}});
        end
    end
end

finalOrd = rankFull(evalTbl);
bestRow = evalTbl(finalOrd(1), :);
bestXc = bestRow{1, {'xc_attitude', 'xc_integral', 'xc_input'}};
bestF = resolveFilter(model, bestXc, opts.Filter, opts.FilterBuilder);
bestCl = ch5_ase_closed_loop(model, bestXc, 'Filter', bestF, 'ComputeReturnPeaks', true);
bestSim = ch5_ase_simulate(model, bestCl, 'RecordHistory', true);

out = struct( ...
    'best_xc', bestXc, ...
    'best_row', bestRow, ...
    'best_filter', bestF, ...
    'best_cl', bestCl, ...
    'best_sim', bestSim, ...
    'linear_screen', linTbl, ...
    'evaluations', evalTbl, ...
    'feasible_found', logical(bestRow.ase_feasible));
end

function F = resolveFilter(model, xc, fixedFilter, builder)
if ~isempty(builder)
    F = builder(model, xc);
else
    F = fixedFilter;
end
end

function r = evalLinearCandidate(model, xc, fixedFilter, builder)
F = resolveFilter(model, xc, fixedFilter, builder);
cl = ch5_ase_closed_loop(model, xc, 'Filter', F, 'ComputeReturnPeaks', false);
gm = cl.GM_min_dB; pm = cl.PM_min_deg;
linViol = max(0, cl.sigmaMaxCl) * 10 + max(0, (6 - gm) / 6) + max(0, (45 - pm) / 45);
r = struct('xc_attitude', xc(1), 'xc_integral', xc(2), 'xc_input', xc(3), ...
    'sigma_max_per_s', cl.sigmaMaxCl, 'GM_min_dB', gm, 'PM_min_deg', pm, ...
    'min_elastic_damp', cl.minElasticDampingCl, 'margin_pass', cl.marginPass, ...
    'lin_violation', linViol);
end

function r = evalFullCandidate(model, xc, fixedFilter, builder, stageName)
F = resolveFilter(model, xc, fixedFilter, builder);
cl = ch5_ase_closed_loop(model, xc, 'Filter', F, 'ComputeReturnPeaks', false);
if cl.sigmaMaxCl > 2.0
    % Skip wasting RK4 time on violently diverging linear poles
    r = struct('stage', string(stageName), 'xc_attitude', xc(1), 'xc_integral', xc(2), 'xc_input', xc(3), ...
        'sigma_max_per_s', cl.sigmaMaxCl, 'GM_min_dB', cl.GM_min_dB, 'PM_min_deg', cl.PM_min_deg, ...
        'margin_pass', false, 'J_C', 1e3, 'J_S_D_rms_mm', 1e3, ...
        'elevator_peak_deg', 20, 'aileron_peak_deg', 10, ...
        'no_saturation', false, 'finite', false, 'bounded', false, ...
        'ase_feasible', false, 'violation', 10 + cl.sigmaMaxCl);
    return;
end
sim = ch5_ase_simulate(model, cl, 'RecordHistory', false);
ok = cl.marginPass && sim.no_saturation && sim.bounded && sim.finite;
viol = max(0, cl.sigmaMaxCl) * 10 + max(0, (6 - cl.GM_min_dB) / 6) + max(0, (45 - cl.PM_min_deg) / 45) ...
    + double(~sim.no_saturation) + double(~sim.bounded) + double(~sim.finite);
r = struct('stage', string(stageName), 'xc_attitude', xc(1), 'xc_integral', xc(2), 'xc_input', xc(3), ...
    'sigma_max_per_s', cl.sigmaMaxCl, 'GM_min_dB', cl.GM_min_dB, 'PM_min_deg', cl.PM_min_deg, ...
    'margin_pass', cl.marginPass, 'J_C', sim.J_C, 'J_S_D_rms_mm', sim.J_S_D_rms_mm, ...
    'elevator_peak_deg', sim.elevator_peak_deg, 'aileron_peak_deg', sim.aileron_peak_deg, ...
    'no_saturation', sim.no_saturation, 'finite', sim.finite, 'bounded', sim.bounded, ...
    'ase_feasible', ok, 'violation', viol);
end

function ord = rankLinear(tbl)
[~, ord] = sortrows([~tbl.margin_pass, tbl.lin_violation, tbl.xc_input, -tbl.min_elastic_damp], [1 2 3 4]);
end

function ord = rankFull(tbl)
obj = tbl.J_C;
obj(~isfinite(obj)) = 1e6;
[~, ord] = sortrows([~tbl.ase_feasible, tbl.violation, obj], [1 2 3]);
end
