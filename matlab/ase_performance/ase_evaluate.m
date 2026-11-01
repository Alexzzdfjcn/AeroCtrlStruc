function r = ase_evaluate(models, options, controller, measuredOutputs, gust)
%ASE_EVALUATE Four ASE analysis modules and explicit optimization constraints.
% Only supplied models are analyzed; no solver, tuning or speed extrapolation.
if nargin<2, options = struct; end
if nargin<3, controller = []; end
if nargin<4, measuredOutputs = 1:size(models(1).C,1); end
if nargin<5, gust = []; end
o = ase_options(options); k = o.designPoint;
assert(k>=1 && k<=numel(models) && k==fix(k),'ASE:DesignPoint','Invalid design point index.');
r.spectrum = ase_spectrum(models(k),o);
r.openScan = ase_speed_scan(models,o);
r.loop = ase_loop_metrics(models(k),controller,measuredOutputs,o);
r.gustOpen = ase_gust_metrics(models(k),gust,o);
r.gustClosed = struct('status',"NOT_RUN_CONTROLLER_MISSING",'controlActivityProxy',NaN, ...
    'H2Normalized',NaN,'deflectionConstraint',[],'rateConstraint',[]);
r.closedScan = []; r.gustReductionPercent = []; r.gustComparisonStatus = "NOT_COMPARABLE";
chosen = r.openScan; activity = r.gustOpen;
if ~isempty(controller)
    closed = models;
    for j = 1:numel(models)
        closedModel = ase_feedback(models(j),controller,measuredOutputs);
        if j==1, closed = repmat(closedModel,size(models)); end
        closed(j) = closedModel;
    end
    r.closedScan = ase_speed_scan(closed,o); chosen = r.closedScan;
    r.gustClosed = ase_gust_metrics(closed(k),gust,o); activity = r.gustClosed;
    if r.gustOpen.status=="PASS" && r.gustClosed.status=="PASS"
        r.gustReductionPercent = 100*(1-r.gustClosed.outputRMS./r.gustOpen.outputRMS);
        r.gustReductionPercent(r.gustOpen.outputRMS==0) = NaN;
        r.gustComparisonStatus = "COMPARABLE_STATIONARY_RESPONSES";
    end
end
names = ["spectral_abscissa";"minimum_elastic_damping";"gain_margin"; ...
    "phase_margin";"sensitivity_peak";"elastic_band_gain"; ...
    "deflection_3sigma";"rate_3sigma";"flutter_improvement"];
values = nan(9,1);
values(1) = max(chosen.points.SigmaMax)+o.sigmaRequired;
if all(isfinite(chosen.points.ZetaMinElastic))
    values(2) = o.zetaRequired-min(chosen.points.ZetaMinElastic);
end
values(3:5) = [o.gainMarginDB-r.loop.gainMarginDB; ...
    o.phaseMarginDeg-r.loop.phaseMarginDeg;r.loop.Ms-o.sensitivityPeak];
% Keep g<=0 consistent with the strict Ms target at the floating-point boundary.
if isfinite(r.loop.Ms) && r.loop.Ms==o.sensitivityPeak, values(5) = eps(o.sensitivityPeak); end
if ~isempty(r.loop.elasticPeaks), values(6) = max(r.loop.elasticPeaks.PeakGainDB)-o.elasticPeakDB; end
if ~isempty(activity.deflectionConstraint), values(7) = max(activity.deflectionConstraint); end
if ~isempty(activity.rateConstraint), values(8) = max(activity.rateConstraint); end
if ~isempty(r.closedScan) && isfinite(r.openScan.flutterVelocity) && ...
        isfinite(r.closedScan.flutterVelocity) && r.openScan.flutterVelocity>0
    values(9) = o.flutterImprovement-(r.closedScan.flutterVelocity/r.openScan.flutterVelocity-1);
end
available = ~isnan(values); passed = available & values<=0;
r.optimization.constraints = table(names,values,available,passed, ...
    'VariableNames',{'Constraint','ValueLEZero','Available','Satisfied'});
r.optimization.g = values;
r.optimization.objectives = struct('controlActivityProxy',activity.controlActivityProxy, ...
    'normalizedH2',activity.H2Normalized);
r.optimization.status = "INCOMPLETE_MISSING_INPUTS_OR_IDENTITIES";
if any(available & ~passed)
    r.optimization.status = "INFEASIBLE_EVALUATED_CONSTRAINTS";
elseif all(available)
    r.optimization.status = "TARGETS_MET_FOR_SUPPLIED_MODELS_ONLY";
end
r.status = "COMPUTED_WITH_SCOPE_LIMITATIONS";
end
