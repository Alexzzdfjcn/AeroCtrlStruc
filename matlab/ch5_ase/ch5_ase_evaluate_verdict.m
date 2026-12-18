function verdict = ch5_ase_evaluate_verdict(model, cl, sim, pressureBoundary, varargin)
%CH5_ASE_EVALUATE_VERDICT Standardized Ch5 usable-domain feasibility verdict.
%   verdict = CH5_ASE_EVALUATE_VERDICT(model, cl, sim, pressureBoundary)
%   Returns status in {"feasible", "infeasible", "unverified"} with explicit
%   failure_reasons and full numeric criterion margins. Preserves physical
%   gust Q_hg slot as NOT_RUN_NO_PHYSICAL_GUST_OPERATOR without faking it.
p = inputParser;
addRequired(p, 'model', @isstruct);
addRequired(p, 'cl', @isstruct);
addRequired(p, 'sim', @isstruct);
addOptional(p, 'pressureBoundary', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'ControlEffTarget', 0.60, @(x) isnumeric(x) && isscalar(x) && x > 0);
addParameter(p, 'ElasticReturnTargetDB', -6.0, @(x) isnumeric(x) && isscalar(x));
addParameter(p, 'QMarginTarget', 1.44, @(x) isnumeric(x) && isscalar(x) && x > 1);
parse(p, model, cl, sim, pressureBoundary, varargin{:});
opts = p.Results;

reasons = strings(0, 1);
unverifiedReasons = strings(0, 1);

% 1. Flexible trim convergence and 20 deg elevator authority
trimConverged = (model.flexTrim.status == "CONVERGED");
if ~trimConverged
    reasons(end + 1) = "FLEX_TRIM_NOT_CONVERGED";
elseif abs(rad2deg(model.flexTrim.elevator)) > model.cfg.elevator_position_limit_deg
    reasons(end + 1) = "TRIM_ELEVATOR_EXCEEDS_20DEG";
end

% 2. Linear closed-loop stability and dual-channel GM/PM margins
if ~cl.stableCl
    reasons(end + 1) = "CLOSED_LOOP_UNSTABLE";
end
if ~(isfinite(cl.GM_dB(1)) && cl.GM_dB(1) >= model.cfg.gain_margin_target_db)
    reasons(end + 1) = "GM_ELEVATOR_BELOW_6DB";
end
if ~(isfinite(cl.GM_dB(2)) && cl.GM_dB(2) >= model.cfg.gain_margin_target_db)
    reasons(end + 1) = "GM_AILERON_BELOW_6DB";
end
if ~(isfinite(cl.PM_deg(1)) && cl.PM_deg(1) >= model.cfg.phase_margin_target_deg)
    reasons(end + 1) = "PM_ELEVATOR_BELOW_45DEG";
end
if ~(isfinite(cl.PM_deg(2)) && cl.PM_deg(2) >= model.cfg.phase_margin_target_deg)
    reasons(end + 1) = "PM_AILERON_BELOW_45DEG";
end

% 3. Elastic-band return-ratio gain peak <= -6 dB
if isempty(cl.elasticPeaks) || ~isfinite(cl.elasticPeakMaxDB)
    unverifiedReasons(end + 1) = "ELASTIC_RETURN_PEAK_NOT_EVALUATED";
elseif cl.elasticPeakMaxDB > opts.ElasticReturnTargetDB
    reasons(end + 1) = "ELASTIC_RETURN_PEAK_EXCEEDS_MINUS_6DB";
end

% 4. Static control efficiencies eta_de, eta_da >= 0.60
if ~(isfinite(model.eta_de_trim) && model.eta_de_trim >= opts.ControlEffTarget)
    reasons(end + 1) = "STATIC_ETA_DE_BELOW_0P60";
end
if ~(isfinite(model.eta_da) && model.eta_da >= opts.ControlEffTarget)
    reasons(end + 1) = "STATIC_ETA_DA_BELOW_0P60";
end

% 5. Nonlinear BTT maneuver bounded, finite, no saturation
if ~sim.finite
    reasons(end + 1) = "NONLINEAR_SIM_NONFINITE";
elseif ~sim.bounded
    reasons(end + 1) = "NONLINEAR_SIM_UNBOUNDED";
elseif ~sim.no_saturation
    reasons(end + 1) = "BTT_ACTUATOR_SATURATION";
end

% 6. Dynamic pressure flutter/ASE margin (1.44 * q_nom, i.e., 1.2 * V_nom)
qStatus = "NOT_SCANNED";
qMarginPass = false;
qRatio = NaN;
if ~model.enableASE
    qStatus = "NOT_APPLICABLE_RIGID";
    qMarginPass = true;
elseif isempty(opts.pressureBoundary)
    unverifiedReasons(end + 1) = "DYNAMIC_PRESSURE_SCAN_NOT_RUN";
else
    pb = opts.pressureBoundary;
    qStatus = string(pb.status);
    qRatio = pb.q_F_ratio;
    qMarginPass = logical(pb.margin_1p44_pass);
    if ~qMarginPass
        if pb.status == "NO_CROSSING_WITHIN_SCAN_RANGE" && pb.q_max_scanned_ratio < opts.QMarginTarget
            unverifiedReasons(end + 1) = "Q_SCAN_BELOW_1P44_TARGET";
        else
            reasons(end + 1) = "Q_MARGIN_BELOW_1P44_QNOM";
        end
    end
end

if ~isempty(reasons)
    status = "infeasible";
elseif ~isempty(unverifiedReasons)
    status = "unverified";
else
    status = "feasible";
end

% Coverage advisory (separate from hard 20 deg feasibility)
coverageNote = "WITHIN_15DEG_SAMPLE_DOMAIN";
if abs(rad2deg(model.flexTrim.elevator)) > 15.0 || sim.elevator_peak_deg > 15.0
    coverageNote = "ELEVATOR_SAMPLE_EXTRAPOLATED_15_TO_20DEG";
end

verdict = struct( ...
    'status', status, ...
    'failure_reasons', {cellstr(reasons(:)')}, ...
    'unverified_reasons', {cellstr(unverifiedReasons(:)')}, ...
    'coverage_advisory', coverageNote, ...
    'gust_status', model.gust.status, ...
    'hardware', struct('condition', model.condition, 'variant', model.variant, ...
        'alpha_E', model.alpha_E, 'x_ns_m', model.x_ns_m, 'imu_station', model.imu.name), ...
    'margins', struct( ...
        'trim_elevator_deg', rad2deg(model.flexTrim.elevator), ...
        'sigma_max_cl_per_s', cl.sigmaMaxCl, ...
        'min_elastic_damping_cl', cl.minElasticDampingCl, ...
        'GM_e_dB', cl.GM_dB(1), 'GM_a_dB', cl.GM_dB(2), ...
        'PM_e_deg', cl.PM_deg(1), 'PM_a_deg', cl.PM_deg(2), ...
        'elastic_return_peak_dB', cl.elasticPeakMaxDB, ...
        'eta_de_trim', model.eta_de_trim, 'eta_da', model.eta_da, ...
        'J_C', sim.J_C, 'J_S_static_mm', model.J_S_static_mm, ...
        'J_S_D_rms_mm', sim.J_S_D_rms_mm, ...
        'elevator_sat_duration_s', sim.elevator_saturation_duration_s, ...
        'q_scan_status', qStatus, 'q_F_ratio', qRatio, 'q_margin_1p44_pass', qMarginPass));
end
