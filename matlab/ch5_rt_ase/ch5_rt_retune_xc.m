function result = ch5_rt_retune_xc(evaluator, inherited, options)
%CH5_RT_RETUNE_XC Deterministic bounded 8-weight/filter search with 3-stage funnel.
% evaluator(xc,filterParameters,stage) returns pass and score for stages 1..3.
arguments
    evaluator (1,1) function_handle
    inherited (1,8) double {mustBePositive}
    options.Budget (1,1) double {mustBeInteger,mustBePositive} = 48
    options.Filter (1,1) logical = false
    options.Mode (1,1) string {mustBeMember(options.Mode,["m2_legacy","m3_enhanced","c4p_decoupled"])} = "m2_legacy"
end
lo = [-2 -2 -2 0 -2 -2 -3 -2];
hi = [3 4 2 4 4 2 3 3];
seed = log10(inherited);
assert(all(seed >= lo & seed <= hi), 'Ch5RT:Weights', 'Inherited weights exceed frozen log box.');
defaultFilter = [.5 -6];
if options.Mode == "c4p_decoupled"
    defaultFilter = [1.0 1.2 .6 -8.5];
end
best = struct('pass',false,'score',Inf,'weights',inherited,'filter',defaultFilter);
bestStage = 0;
history = repmat(struct('stage',0,'passed',false,'score',Inf),options.Budget,1);
parameters = zeros(options.Budget,8+numel(defaultFilter));
searchClock = tic;phaseTimes = nan(1,3);
for j = 1:options.Budget
    if options.Mode == "c4p_decoupled"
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
        eligible = (options.Mode=="m3_enhanced" || options.Mode=="c4p_decoupled") && stage==2 && ...
            isfield(final,'fast_btt_eligible') && final.fast_btt_eligible;
        if ~final.pass && ~eligible
            break
        end
    end
    history(j) = struct('stage',stage,'passed',final.pass,'score',final.score);
    parameters(j,:) = [candidate filter];
    if (stage == 3 && final.pass && (~best.pass || final.score < best.score)) || ...
            (~best.pass && (stage>bestStage || (stage==bestStage && final.score<best.score)))
        best = struct('pass',stage==3 && final.pass,'score',final.score,'weights',candidate,'filter',filter);
        bestStage = stage;
    end
    phaseTimes(j==[min(12,options.Budget) min(48,options.Budget) options.Budget]) = toc(searchClock);
end
result = struct('best',best,'best_stage',bestStage,'history',history,'budget',options.Budget);
if options.Mode=="m3_enhanced" || options.Mode=="c4p_decoupled"
    result.mode = options.Mode;
    result.parameters = parameters;
    result.phase_elapsed_s = phaseTimes;
end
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
