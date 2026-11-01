function r = ase_speed_scan(models, options)
%ASE_SPEED_SCAN Track supplied models in a common state basis. No V scaling.
% Boundary velocities are interpolated bracket estimates, not solved roots.
if nargin < 2, options = struct; end
o = ase_options(options); o.computeGramians = false; count = numel(models);
assert(count>0,'ASE:EmptyScan','Provide at least one actual state-space model.');
speed = arrayfun(@(m)m.velocity,models);
pressure = nan(size(speed));
if isfield(models,'dynamicPressure'), pressure = arrayfun(@(m)m.dynamicPressure,models); end
assert(all(isfinite(speed) & speed>0),'ASE:SpeedOrder','Physical velocities must be positive and finite.');
coordinate = speed;
assert(ismember(string(o.scanParameter),["velocity","dynamicPressure"]), ...
    'ASE:ScanParameter','Choose velocity or dynamicPressure.');
if string(o.scanParameter)=="dynamicPressure", coordinate = pressure; end
assert(all(isfinite(coordinate) & coordinate>0) && (count==1 || all(diff(coordinate)>0)), ...
    'ASE:SpeedOrder','Supply distinct increasing values of the selected scan parameter.');
if count>1
    ids = string({models.basisID});
    assert(all(strlength(ids)>0) && all(ids==ids(1)), ...
        'ASE:CommonBasis','Root tracking requires a declared common state basis.');
end
rows = table; point = table; boundaries = table; previous = [];
pathOK = []; lastNegative = []; branch = [];
for p = 1:count
    [s,d] = ase_spectrum(models(p),o);
    select = d.kind~="AUXILIARY";
    lambda = d.lambda(select); vectors = d.right(:,select); kinds = d.kind(select);
    if isfield(models(p),'trackingIndices'), vectors = vectors(models(p).trackingIndices,:); end
    vectors = vectors./vecnorm(vectors); this = find(select);
    if p==1
        branch = (1:numel(lambda)).'; pathOK = true(size(branch));
        lastNegative = nan(size(branch));
    else
        assert(size(previous.vectors,1)==size(vectors,1) && numel(lambda)==numel(branch), ...
            'ASE:TrackingSize','Physical pole count/state coordinates changed.');
        overlap = abs(previous.vectors'*vectors).^2;
        distance = abs(previous.lambda-lambda.')./(1+abs(previous.lambda)+abs(lambda.'));
        cost = distance+1-overlap;
        pairs = sortrows(matchpairs(cost,max(cost,[],'all')+1),1);
        order = pairs(:,2); lambda = lambda(order); vectors = vectors(:,order); kinds = kinds(order); this = this(order);
        chosen = cost(sub2ind(size(cost),(1:numel(branch)).',order));
        cost(sub2ind(size(cost),(1:numel(branch)).',order)) = Inf;
        unique = min(cost,[],2)-chosen >= o.trackingMinimumGap;
        aligned = overlap(sub2ind(size(overlap),(1:numel(branch)).',order)) >= o.trackingMinimumOverlap;
        pathOK = pathOK & unique & aligned & kinds==previous.kinds;
    end
    for k = 1:numel(branch)
        sigma = real(lambda(k));
        if sigma < -o.stabilityTolerance
            lastNegative(k) = p; %#ok<AGROW>
        elseif sigma > o.stabilityTolerance && isfinite(lastNegative(k))
            a = lastNegative(k); prior = rows(rows.BranchID==k & rows.PointID==a,:);
            fraction = -prior.SigmaPerS/(sigma-prior.SigmaPerS);
            parameter = coordinate(a)+fraction*(coordinate(p)-coordinate(a));
            v = NaN; q = NaN;
            if string(o.scanParameter)=="velocity", v = parameter; end
            if all(isfinite(pressure([a p]))), q = pressure(a)+fraction*(pressure(p)-pressure(a)); end
            w = prior.OmegaRadS+fraction*(imag(lambda(k))-prior.OmegaRadS);
            physical = kinds(k)=="ELASTIC" || kinds(k)=="COUPLED";
            type = "UNCLASSIFIED_CROSSING";
            if kinds(k)=="RIGID"
                type = "RIGID_INSTABILITY";
            elseif physical && abs(w)>o.imaginaryTolerance
                type = "FLUTTER_CANDIDATE";
            elseif physical
                type = "DIVERGENCE_CANDIDATE";
            end
            status = "UNRESOLVED_IDENTITY";
            if pathOK(k) && physical, status = "BRACKET_ESTIMATE"; end
            if pathOK(k) && ~physical, status = "NONELASTIC_OR_UNCLASSIFIED_CROSSING"; end
            if w >= -o.imaginaryTolerance
                boundaries = [boundaries;table(k,type,status,string(o.scanParameter),coordinate(a),coordinate(p),parameter,v,q,abs(w)/(2*pi), ...
                    'VariableNames',{'BranchID','Type','Status','ScanParameter','LowerParameter','UpperParameter','ParameterEstimate','VelocityEstimate','DynamicPressureEstimate','FrequencyHz'})]; %#ok<AGROW>
            end
            lastNegative(k) = NaN; %#ok<AGROW>
        end
    end
    m = numel(branch); identity = repmat("CONFIRMED",m,1); identity(~pathOK) = "UNRESOLVED";
    t = table(repmat(p,m,1),branch,repmat(speed(p),m,1),repmat(coordinate(p),m,1),real(lambda),imag(lambda), ...
        abs(imag(lambda))/(2*pi),kinds,identity,this, ...
        'VariableNames',{'PointID','BranchID','Velocity','ParameterValue','SigmaPerS','OmegaRadS','FrequencyHz','Kind','Identity','PoleID'});
    rows = [rows;t]; %#ok<AGROW>
    point = [point;table(p,speed(p),pressure(p),coordinate(p),string(o.scanParameter),s.sigmaMax,s.absoluteDampingMargin,s.sigmaMaxElastic,s.zetaMinElastic, ...
        s.stabilityStatus,'VariableNames',{'PointID','Velocity','DynamicPressure','ParameterValue','ScanParameter','SigmaMax','AbsoluteDampingMargin','SigmaMaxElastic','ZetaMinElastic','Stability'})]; %#ok<AGROW>
    previous = struct('lambda',lambda,'vectors',vectors,'kinds',kinds);
end
r = struct('points',point,'branches',rows,'boundaries',boundaries, ...
    'flutterVelocity',NaN,'flutterFrequencyHz',NaN,'divergenceVelocity',NaN, ...
    'flutterDynamicPressure',NaN,'divergenceDynamicPressure',NaN,'scanParameter',string(o.scanParameter), ...
    'boundaryStatus',"NO_CONFIRMED_CROSSING_WITHIN_SUPPLIED_POINTS", ...
    'initialStability',point.Stability(1));
if count==1, r.boundaryStatus = "NOT_IDENTIFIED_SINGLE_POINT"; end
if ~isempty(boundaries)
    valid = boundaries.Status=="BRACKET_ESTIMATE";
    flutter = boundaries(valid & boundaries.Type=="FLUTTER_CANDIDATE",:);
    divergence = boundaries(valid & boundaries.Type=="DIVERGENCE_CANDIDATE",:);
    if ~isempty(flutter)
        [~,k] = min(flutter.ParameterEstimate);
        r.flutterVelocity = flutter.VelocityEstimate(k); r.flutterDynamicPressure = flutter.DynamicPressureEstimate(k);
        r.flutterFrequencyHz = flutter.FrequencyHz(k);
        r.boundaryStatus = "CANDIDATE_BRACKET_NOT_A_VERIFIED_BOUNDARY";
    end
    if ~isempty(divergence)
        [~,k] = min(divergence.ParameterEstimate);
        r.divergenceVelocity = divergence.VelocityEstimate(k); r.divergenceDynamicPressure = divergence.DynamicPressureEstimate(k);
        r.boundaryStatus = "CANDIDATE_BRACKET_NOT_A_VERIFIED_BOUNDARY";
    end
end
end
