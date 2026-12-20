function result = ch5_rt_retune_xc(evaluator, inherited, options)
%CH5_RT_RETUNE_XC Deterministic bounded 8-weight/filter search with 3-stage funnel.
% evaluator(xc,filterParameters,stage) returns pass and score for stages 1..3.
arguments
    evaluator (1,1) function_handle
    inherited (1,8) double {mustBePositive}
    options.Budget (1,1) double {mustBeInteger,mustBePositive} = 48
    options.Filter (1,1) logical = false
    options.Mode (1,1) string {mustBeMember(options.Mode,["m2_legacy","m3_enhanced","c4p_decoupled","c5a_2dof_mimo","c5b_kalman_lqg"])} = "m2_legacy"
end
lo = [-2 -2 -2 0 -2 -2 -3 -2];
hi = [3 4 2 4 4 2 3 3];
seed = log10(inherited);
assert(all(seed >= lo & seed <= hi), 'Ch5RT:Weights', 'Inherited weights exceed frozen log box.');
defaultFilter = [.5 -6];
if options.Mode == "c4p_decoupled"
    defaultFilter = [1.0 1.2 .6 -8.5];
elseif options.Mode == "c5a_2dof_mimo"
    defaultFilter = [1.0 1.2 0.8 -9.0 .15 0.0 0.0];
elseif options.Mode == "c5b_kalman_lqg"
    defaultFilter = [0.0 0.0 -1.0 -9.0 2.5 .6 .6];
end
best = struct('pass',false,'score',Inf,'weights',inherited,'filter',defaultFilter);
bestStage = 0;
bestP1Ok = false;
topCands = struct('weights',{},'filter',{},'pass',{},'p1_margins_ok',{},'score',{});
history = repmat(struct('stage',0,'passed',false,'score',Inf),options.Budget,1);
parameters = zeros(options.Budget,8+numel(defaultFilter));
searchClock = tic;phaseTimes = nan(1,3);
for j = 1:options.Budget
    if options.Mode == "c5a_2dof_mimo"
        [candidate,filter] = c5a_candidate(j,best,inherited,lo,hi,options.Budget);
    elseif options.Mode == "c5b_kalman_lqg"
        [candidate,filter] = c5b_candidate(j,best,inherited,lo,hi,options.Budget);
    elseif options.Mode == "c4p_decoupled"
        [candidate,filter] = c4p_candidate(j,best,inherited,lo,hi,options.Filter,options.Budget);
    elseif options.Mode=="m3_enhanced"
        [candidate,filter] = enhanced_candidate(j,best,inherited,lo,hi,options.Filter);
    elseif j == 1
        candidate = inherited;
        filter = [1.0 -6];
    else
        radius = 1.5/sqrt(1+floor((j-2)/16));
        direction = sin(j*(1:8)*sqrt(2));
        candidate = 10.^max(lo,min(hi,log10(best.weights)+radius*direction));
        filter = [1.0 -6];
        if options.Filter
            filter = [max(.25,min(2.0,1.0+.85*sin(j*sqrt(3)))), -7.5+3.5*cos(j*sqrt(5))];
        end
    end
    final = struct('pass',false,'score',Inf);
    for stage = 1:3
        final = evaluator(candidate,filter,stage);
        eligible = any(options.Mode==["m3_enhanced","c4p_decoupled","c5a_2dof_mimo","c5b_kalman_lqg"]) && stage==2 && ...
            isfield(final,'fast_btt_eligible') && final.fast_btt_eligible;
        if ~final.pass && ~eligible
            break
        end
    end
    history(j) = struct('stage',stage,'passed',final.pass,'score',final.score);
    parameters(j,:) = [candidate filter];
    p1Ok = stage == 3 && isfield(final,'L_peak_el_dB') && isfield(final,'GM_dB') && ...
        isfield(final,'PM_deg') && isfield(final,'sigma_max') && ...
        final.sigma_max < 0 && final.L_peak_el_dB <= -6 && all(final.GM_dB >= 6) && all(final.PM_deg >= 45);
    if stage == 3
        topCands = update_top_candidates(topCands,candidate,filter,logical(final.pass),p1Ok,double(final.score),3);
    end
    better = false;
    if stage == 3 && final.pass
        better = ~best.pass || final.score < best.score;
    elseif ~best.pass
        if stage > bestStage
            better = true;
        elseif stage == bestStage
            if p1Ok && ~bestP1Ok
                better = true;
            elseif p1Ok == bestP1Ok && final.score < best.score
                better = true;
            end
        end
    end
    if better
        best = struct('pass',stage==3 && final.pass,'score',final.score,'weights',candidate,'filter',filter);
        bestStage = stage;
        bestP1Ok = p1Ok;
    end
    phaseTimes(j==[min(12,options.Budget) min(48,options.Budget) options.Budget]) = toc(searchClock);
end
result = struct('best',best,'best_stage',bestStage,'history',history,'budget',options.Budget,'top_candidates',topCands);
if any(options.Mode==["m3_enhanced","c4p_decoupled","c5a_2dof_mimo","c5b_kalman_lqg"])
    result.mode = options.Mode;
    result.parameters = parameters;
    result.phase_elapsed_s = phaseTimes;
end
end

function top = update_top_candidates(top, weights, filter, isPass, p1Ok, score, kMax)
for i = 1:numel(top)
    if norm(log10(top(i).weights) - log10(weights), inf) < 1e-6 && norm(top(i).filter - filter, inf) < 1e-6
        return
    end
end
entry = struct('weights',weights,'filter',filter,'pass',isPass,'p1_margins_ok',p1Ok,'score',score);
top = [top, entry];
rankMat = zeros(numel(top), 3);
for i = 1:numel(top)
    rankMat(i,:) = [-double(top(i).pass), -double(top(i).p1_margins_ok), top(i).score];
end
[~, ord] = sortrows(rankMat, [1 2 3]);
top = top(ord(1:min(kMax, numel(ord))));
end

function [candidate,filter] = c5a_candidate(j,best,inherited,lo,hi,budget)
candidate = best.weights;
filter = best.filter;
fLo = [.25 .25 .25 -12.0 .06 0.0 0.0];
fHi = [3.5 3.5 3.0 -5.5 .25 1.2 0.8];
polishStart = max(37,budget-15);
if j <= 6
    % Match & dominate C4p across low/mid/high Machs with zero feedforward first.
    candidate = inherited;
    lpGrid = [0.25 0.45 0.70 1.0 1.4 2.0];
    lp = lpGrid(j);
    zp = 0.20;
    if lp >= 1.0, zp = 0.10; end
    filter = [lp, lp, lp, -10.5, zp, 0.0, 0.0];
elseif j <= 12
    % C4p-style bandwidth de-scaling ladder with paired zero / gentle pitch feedforward.
    idx = j-6;
    pair = 1+floor((idx-1)/2);
    lpTable = [0.25 0.45 0.25; 0.35 0.55 0.30; 0.45 0.65 0.35];
    lps = lpTable(pair, :);
    ga = 0.30 * double(mod(idx,2)==0);
    delta = zeros(1,8);
    if pair == 2
        delta([1 2]) = -0.5; delta(3) = 0.6;
    elseif pair == 3
        delta([1 2]) = -0.8; delta(3) = 1.0; delta([5 8]) = -0.4; delta([6 7]) = 0.5;
    end
    candidate = 10.^max(lo,min(hi,log10(inherited)+delta));
    filter = [lps(1), lps(2), lps(3), -10.5, 0.20, ga, 0.0];
elseif j <= 24
    % Structured aft-CG high-Mach overdamped & agile low/mid-Mach anchor bank.
    idx = j-12;
    anchors = {
        [0.04, 7.0, 80.0, 25.0, 0.70, 9.0, 6.00, 0.18], [0.25, 0.45, 0.25, -10.5, 0.20, 0.35, 0.00];
        [0.04, 7.0, 80.0, 25.0, 0.70, 9.0, 6.00, 0.18], [0.35, 0.55, 0.30, -10.5, 0.20, 0.00, 0.00];
        [0.05, 3.0, 2.50,  1.0, 0.90, 2.0, 0.55, 0.01], [0.45, 0.55, 0.35, -10.5, 0.20, 0.00, 0.00];
        [0.05, 3.0, 2.50,  1.0, 1.20, 2.5, 0.60, 0.01], [0.45, 0.55, 0.35, -10.5, 0.20, 0.00, 0.00];
        [0.05, 3.0, 2.50,  1.0, 1.50, 2.5, 0.60, 0.01], [0.45, 0.55, 0.35, -10.5, 0.20, 0.20, 0.00];
        [0.05, 3.0, 2.50,  2.0, 0.90, 2.0, 0.60, 0.01], [0.45, 0.55, 0.35, -10.5, 0.20, 0.00, 0.00];
        [0.05, 3.0, 2.50,  2.0, 1.20, 2.5, 0.75, 0.02], [0.45, 0.55, 0.35, -10.5, 0.20, 0.00, 0.00];
        [0.05, 3.0, 2.50,  4.0, 1.20, 2.5, 0.45, 0.01], [0.45, 0.55, 0.35, -10.5, 0.20, 0.25, 0.00];
        [0.05, 3.0, 2.50,  1.0, 1.20, 2.0, 0.45, 0.01], [0.45, 0.55, 0.35, -10.5, 0.20, 0.00, 0.00];
        [0.05, 3.0, 2.50,  4.0, 1.50, 2.5, 0.75, 0.02], [0.35, 0.50, 0.30, -10.5, 0.20, 0.25, 0.00];
        10.^max(lo,min(hi,log10(inherited)+[-0.4, -0.4, 0.5, 0.0, 0.0, 0.3, 0.3, -0.2])), [0.55, 0.75, 0.45, -10.0, 0.20, 0.00, 0.00];
        10.^max(lo,min(hi,log10(inherited)+[-0.8, -0.8, 0.9, 0.0, -0.3, 0.5, 0.5, -0.4])), [0.35, 0.50, 0.30, -10.5, 0.20, 0.25, 0.00];
    };
    candidate = 10.^max(lo,min(hi,log10(anchors{idx,1})));
    filter = anchors{idx,2};
elseif j < polishStart
    bases = [2 3 5 7 11 13 17 19 23 29 31 37 41 43 47];
    pt = zeros(1,15);
    for d = 1:15
        idx = j-24; fac = 1/bases(d);
        while idx > 0
            pt(d) = pt(d)+fac*mod(idx,bases(d));
            idx = floor(idx/bases(d)); fac = fac/bases(d);
        end
    end
    rad = 1.0/sqrt(1+(j-25)/8);
    candidate = 10.^max(lo,min(hi,log10(best.weights)+rad*(2*pt(1:8)-1)));
    span = [1.0 1.0 0.8 2.0 0.07 0.35 0.25];
    filter = best.filter + rad*span.*(2*pt(9:15)-1);
else
    coords = [14 5 7 4 8 6 2 3 9 10 11 12 13 1 15 14];
    stepIdx = j-polishStart;
    at = coords(1+mod(stepIdx,numel(coords)));
    dir = 1-2*mod(floor(stepIdx/4),2);
    rad = .18*exp(-.7*stepIdx/15);
    if at <= 8
        vals = log10(best.weights); vals(at) = vals(at)+dir*rad;
        candidate = 10.^max(lo,min(hi,vals));
    else
        step = [.25 .25 .20 1.0 .03 .15 .12];
        filter(at-8) = filter(at-8)+dir*step(at-8)*rad/.18;
    end
end
filter = max(fLo,min(fHi,filter));
end

function [candidate,filter] = c5b_candidate(j,best,inherited,lo,hi,budget)
candidate = best.weights;
filter = best.filter;
% [log10_w_u, log10_w_el, log10_r_meas, log10_q_etadot, lp_out, gamma_alpha, gamma_phi]
fLo = [-2.0 -3.0 -3.0 -9.0 0.6 0.0 0.0];
fHi = [ 2.0  2.0  1.0  3.0 4.0 1.2 0.8];
polishStart = max(33,budget-12);
if j <= 6
    candidate = inherited;
    wuSet = [-1.0 0.0 0.5 -0.5 0.0 1.0];
    rmSet = [-2.0 -1.5 -1.0 -0.5 0.0 -1.0];
    wel = -1.0 + 1.0*(j > 3);
    qe = -9.0 + 10.0*(mod(j-1,2)==1);
    filter = [wuSet(j), wel, rmSet(j), qe, 2.0, 0.0, 0.0];
elseif j <= 12
    candidate = inherited;
    wuSet = [-1.0 0.0 1.0];
    rmSet = [-2.0 -1.0 0.0];
    idx = j-6;
    wu = wuSet(1+mod(idx-1,3));
    rm = rmSet(1+mod(floor((idx-1)/3),3));
    qe = -9.0 + 10.0*(mod(idx-1,2)==1);
    filter = [wu, -0.5, rm, qe, 2.2, 0.35, 0.0];
elseif j <= 16
    % 4 aft-CG overdamped high-Mach anchors with zero feedforward to avoid roll undershoot.
    idx = j-12;
    anchors = {
        [0.04, 7.0, 80.0, 25.0, 0.70, 9.0, 6.00, 0.18], [0.0, -1.0, -1.0, -9.0, 1.5, 0.0, 0.0];
        [0.05, 3.0, 2.50,  1.0, 1.20, 2.5, 0.60, 0.01], [0.0, -1.0, -1.0, -9.0, 1.5, 0.0, 0.0];
        [0.05, 3.0, 2.50,  2.0, 1.20, 2.5, 0.60, 0.01], [0.5, -0.5, -0.5, -9.0, 1.2, 0.0, 0.0];
        [0.05, 3.0, 2.50,  1.0, 1.50, 2.5, 0.75, 0.02], [-0.5, -1.0, -1.5, 1.0, 1.8, 0.0, 0.0];
    };
    candidate = 10.^max(lo,min(hi,log10(anchors{idx,1})));
    filter = anchors{idx,2};
elseif j <= 20
    idx = j-16;
    delta = zeros(1,8);
    qShift = [0.0 0.5 -0.5 -1.0];
    rShift = [0.0 -0.4 0.5 1.0];
    delta([1 2 5 8]) = qShift(idx);
    delta([3 6 7]) = rShift(idx);
    candidate = 10.^max(lo,min(hi,log10(inherited)+delta));
    if mod(idx,2)==1
        filter = [0.0, -1.0, -1.5, 1.0, 2.2, 0.25, 0.0];
    else
        filter = [0.5, 0.0, -0.5, -9.0, 1.5, 0.0, 0.0];
    end
elseif j < polishStart
    bases = [2 3 5 7 11 13 17 19 23 29 31 37 41 43 47];
    pt = zeros(1,15);
    for d = 1:15
        idx = j-20; fac = 1/bases(d);
        while idx > 0
            pt(d) = pt(d)+fac*mod(idx,bases(d));
            idx = floor(idx/bases(d)); fac = fac/bases(d);
        end
    end
    rad = 1.0/sqrt(1+(j-21)/8);
    candidate = 10.^max(lo,min(hi,log10(best.weights)+rad*(2*pt(1:8)-1)));
    span = [1.5 1.5 1.2 4.0 1.2 0.5 0.5];
    filter = best.filter + rad*span.*(2*pt(9:15)-1);
else
    coords = [14 15 11 12 9 10 13 8 5 6 7 1 2 3 4];
    stepIdx = j-polishStart;
    at = coords(1+mod(stepIdx,numel(coords)));
    dir = 1-2*mod(floor(stepIdx/4),2);
    rad = .18*exp(-.7*stepIdx/12);
    if at <= 8
        vals = log10(best.weights); vals(at) = vals(at)+dir*rad;
        candidate = 10.^max(lo,min(hi,vals));
    else
        step = [.5 .5 .4 1.2 .4 .2 .2];
        filter(at-8) = filter(at-8)+dir*step(at-8)*rad/.18;
    end
end
filter = max(fLo,min(fHi,filter));
end

function [candidate,filter] = c4p_candidate(j,best,inherited,lo,hi,filterEnabled,budget)
candidate = best.weights;
filter = best.filter;
fLo = [.25 .25 .25 -11.5];
fHi = [2.2 2.2 2.0 -5.0];
polishStart = max(31,budget-15);
if j <= 8
    % Steps 1..8 preserve matched lowpass anchors from inherited C4 across low/mid/high Machs.
    candidate = inherited;
    lpGrid = [.45 .85 1.15 1.45];
    trigGrid = [-9.5 -7.0];
    sVal = lpGrid(1+mod(j-1,4));
    tVal = trigGrid(1+floor((j-1)/4));
    filter = [sVal, sVal, sVal, tVal];
elseif j <= 20
    % Steps 9..20 match m3_enhanced bandwidth de-scaling ladder (ensuring C4+ never underperforms C4 at low Machs)
    % while adding selective lateral roll bandwidth opening (higher lpA relative to lpR).
    idx = j-8;
    level = 1+floor((idx-1)/3);
    lpPick = 1+mod(idx-1,3);
    rBoost = [.8 1.5 1.2 2.0];
    qDrop = [.6 1.2 .8 1.5];
    latFrac = [.15 .25 .8 1.0];
    lpE = [.25 .45 .85];
    lpA = [.45 .95 1.15];
    lpR = [.25 .45 .65];
    trig = [-10.0 -9.0 -7.5];
    delta = zeros(1,8);
    delta([1 2]) = -qDrop(level);
    delta(3) = rBoost(level);
    delta([5 8]) = -latFrac(level)*qDrop(level);
    delta([6 7]) = latFrac(level)*rBoost(level);
    candidate = 10.^max(lo,min(hi,log10(inherited)+delta));
    filter = [lpE(lpPick), lpA(lpPick), lpR(lpPick), trig(lpPick)];
elseif j <= 30
    % Steps 21..30 explore high-Mach decoupled roll/pitch speed boost with higher aileron cutoff.
    idx = j-20;
    delta = zeros(1,8);
    level = 1+floor((idx-1)/2);
    fastSet = mod(idx-1,2)==0;
    latBoost = [.5 1.0 1.4 .6 1.2];
    lonBoost = [0 .4 .8 -.4 .6];
    rDaDrop = [-.5 -.9 -1.1 -.4 -.8];
    rDrBump = [.3 .6 .9 .5 .7];
    delta([5 8]) = latBoost(level);
    delta(6) = rDaDrop(level);
    delta(7) = rDrBump(level);
    delta([1 2]) = lonBoost(level);
    delta(3) = -.35*lonBoost(level);
    candidate = 10.^max(lo,min(hi,log10(inherited)+delta));
    if fastSet
        filter = [1.2 1.7 .50 -8.5];
    else
        filter = [.75 1.35 .45 -9.5];
    end
elseif j < polishStart
    bases = [2 3 5 7 11 13 17 19 23 29 31 37];
    point = zeros(1,12);
    for dimension = 1:12
        index = j-30;factor = 1/bases(dimension);
        while index > 0
            point(dimension) = point(dimension)+factor*mod(index,bases(dimension));
            index = floor(index/bases(dimension));factor = factor/bases(dimension);
        end
    end
    radius = 1.5/sqrt(1+(j-31)/8);
    candidate = 10.^max(lo,min(hi,log10(best.weights)+radius*(2*point(1:8)-1)));
    filter = best.filter+radius*[.65*(2*point(9)-1), .65*(2*point(10)-1), ...
        .50*(2*point(11)-1), 2.5*(2*point(12)-1)];
else
    coords = [9 10 11 12 8 5 6 7 1 2 3 4 10 12 8 6];
    stepIdx = j-polishStart;
    at = coords(1+mod(stepIdx,numel(coords)));
    direction = 1-2*mod(floor(stepIdx/4),2);
    radius = .18*exp(-.7*stepIdx/15);
    if at <= 8
        values = log10(best.weights);values(at) = values(at)+direction*radius;
        candidate = 10.^max(lo,min(hi,values));
    else
        step = [.25 .25 .20 1.0];
        filter(at-8) = filter(at-8)+direction*step(at-8)*radius/.18;
    end
end
filter = max(fLo,min(fHi,filter));
if ~filterEnabled
    filter = [1 1 1 -6];
end
end

function [candidate,filter] = enhanced_candidate(j,best,inherited,lo,hi,filterEnabled)
candidate = best.weights;
filter = best.filter;
if j<=12
    candidate = inherited;
    lowpass = [.45 .75 1.05 1.45];trigger = [-10.5 -8 -5.5];
    filter = [lowpass(1+floor((j-1)/3)),trigger(1+mod(j-1,3))];
elseif j<=24
    % Structured physical bandwidth de-scaling ladder: levels 1-2 focus on longitudinal spillover
    % while preserving lateral roll tracking; levels 3-4 de-scale all channels jointly.
    idx = j-12;
    level = 1+floor((idx-1)/3);
    lpIdx = 1+mod(idx-1,3);
    rBoost = [0.8 1.5 1.2 2.0];
    qDrop = [0.6 1.2 0.8 1.5];
    latFrac = [0.15 0.25 0.8 1.0];
    lpGrid = [0.25 0.45 0.85];
    trigGrid = [-10.0 -9.0 -7.5];
    delta = zeros(1,8);
    delta([1 2]) = -qDrop(level);
    delta(3) = rBoost(level);
    delta([5 8]) = -latFrac(level)*qDrop(level);
    delta([6 7]) = latFrac(level)*rBoost(level);
    candidate = 10.^max(lo,min(hi,log10(inherited)+delta));
    filter = [lpGrid(lpIdx),trigGrid(lpIdx)];
elseif j<=48
    bases = [2 3 5 7 11 13 17 19 23 29];
    point = zeros(1,10);
    for dimension = 1:10
        index = j-24;factor = 1/bases(dimension);
        while index>0
            point(dimension) = point(dimension)+factor*mod(index,bases(dimension));
            index = floor(index/bases(dimension));factor = factor/bases(dimension);
        end
    end
    radius = 1.6/sqrt(1+(j-25)/8);
    candidate = 10.^max(lo,min(hi,log10(best.weights)+radius*(2*point(1:8)-1)));
    filter = best.filter+radius*[.6*(2*point(9)-1),2.5*(2*point(10)-1)];
else
    coordinates = [9 1 10 2 9 3 10 8 9 5 10 6 9 7 10 1];
    at = coordinates(1+mod(j-49,numel(coordinates)));
    direction = 1-2*mod(floor((j-49)/4),2);radius = .18*exp(-.7*(j-49)/15);
    if at<=8
        values = log10(best.weights);values(at) = values(at)+direction*radius;
        candidate = 10.^max(lo,min(hi,values));
    else
        step = [.2 1.0];filter(at-8) = filter(at-8)+direction*step(at-8)*radius/.18;
    end
end
filter = max([.25 -11.5],min([2.0 -4.0],filter));
if ~filterEnabled
    filter = [1 -6];
end
end
