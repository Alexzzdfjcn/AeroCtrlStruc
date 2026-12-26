function margins = ch5_rt_d4_margins(result,reference,native,k)
%CH5_RT_D4_MARGINS Finite signed surrogate margins; physical verdict is unchanged.
arguments
    result (1,1) struct
    reference (1,1) struct
    native (1,1) struct
    k (1,1) double
end
margins = struct('margin_GM_dB',-5,'margin_PM_deg',-5,'margin_Lpk_dB',-5, ...
    'margin_qF',-5,'margin_damping',-.05,'margin_stress',-5, ...
    'margin_trim_de',finite_min(20-abs(reference.rigid.trim_deg(1)),-5,-100,20), ...
    'margin_r1_quality',-5,'margin_min_p1',-5);
rigid = (isfield(result,'label') && string(result.label)=="C1") || ...
    (isfield(result,'modal_closed') && isempty(result.modal_closed.zeta));
if rigid
    margins.margin_Lpk_dB = 34;margins.margin_damping = .05;margins.margin_qF = 2.56;
end
sigma = 20;
if isfield(result,'sigma_max'), sigma = finite_min(result.sigma_max,20,-1e6,1e6);end
if ~isfield(result,'GM_dB') || (sigma>=0 && (~isfield(result,'gust') || ~isfield(result,'flight_quality')))
    margins.margin_min_p1 = -1-min(20,max(0,sigma));return
end
margins.margin_GM_dB = finite_min(result.GM_dB,-40,-40,40)-6;
margins.margin_PM_deg = finite_min(result.PM_deg,-180,-180,180)-45;
if ~rigid
    peaks = [result.L_peak_el_dB result.L_peak_el_channels_dB(:)'];peaks(isnan(peaks)) = 40;
    if ~isempty(peaks), margins.margin_Lpk_dB = -6-max(max(-40,min(40,peaks)));end
    margins.margin_damping = finite_min(result.modal_closed.zeta(:)-result.damping_threshold(:),-.05,-.05,.05);
end
if isfield(result,'pressure')
    if ~rigid, margins.margin_qF = finite_min(result.pressure.qF_lower_ratio,0,0,4)-1.44;end
end
extra = [-sigma,min(reference.eta_delta)-.6, ...
    1-native.conditions(k).stress_p995_Pa/(reference.condition.sigma_allow_MPa*1e6)];
if rigid, margins.margin_stress = finite_min(extra(3),-5,-5,1);end
if ~native.wrbm_pass, extra(end+1) = -1;end
if isfield(result,'gust') && isfield(result.gust,'stress_ratio')
    g = result.gust;margins.margin_stress = finite_min(1-g.stress_ratio,-5,-5,1);
    extra = [extra(:);min(g.position_3sigma_margin_rad(:));min(g.rate_3sigma_margin_rad_s(:));1-g.lyapunov_residual/1e-8];
end
if isfield(result,'flight_quality')
    fqOpts = struct();
    if isfield(reference,'ma12_fq_opts'), fqOpts = reference.ma12_fq_opts; end
    margins.margin_r1_quality = quality_margin(result.flight_quality,reference.mach,fqOpts);
end
values = [margins.margin_GM_dB/6;margins.margin_PM_deg/45;margins.margin_Lpk_dB/6; ...
    margins.margin_qF/1.44;margins.margin_damping/.005;margins.margin_stress; ...
    margins.margin_trim_de/20;margins.margin_r1_quality;extra(:)];
values(~isfinite(values)) = -5;margins.margin_min_p1 = min(values);
if isfield(result,'failed_gates') && ~isempty(result.failed_gates)
    failed = string(result.failed_gates);
    if rigid
        failed = failed(~startsWith(failed,["elastic_return","damping_mode_"]) & ...
            failed~="pressure" & failed~="modal_tracking");
    end
    if ~isempty(failed), margins.margin_min_p1 = min(margins.margin_min_p1,-1e-6);end
end
end

function value = finite_min(values,fallback,lo,hi)
if isempty(values), value = fallback;return;end
values(isnan(values)) = fallback;value = min(max(lo,min(hi,values)),[],'all');
end

function value = quality_margin(q,mach,fqOpts)
values = [1-q.pitch_t90_s/3,1-q.pitch_overshoot_pct/15,1-q.pitch_hold_error_pct/5, ...
    1-q.roll_hold_error_pct/3,1-q.roll_end_error_pct/3,1-q.roll_overshoot_pct/10, ...
    1-q.beta_peak_deg/q.beta_limit_deg, ...
    1-[q.pitch_dr_peak_deg q.pitch_da_peak_deg q.pitch_beta_peak_deg q.pitch_phi_peak_deg]/.1-eps, ...
    (min([q.GM_e_dB q.GM_a_dB q.GM_r_dB])-6)/6, ...
    (min([q.PM_e_deg q.PM_a_deg q.PM_r_deg])-45)/45];
if mach==8 || mach==12
    values(end+1) = 1-q.roll_undershoot_deg/.0005;
end
if mach==12
    ma12T90 = 4.5; ma12Beta = 1.2;
    if isfield(fqOpts,'roll_t90_max_s'), ma12T90 = fqOpts.roll_t90_max_s; end
    if isfield(fqOpts,'roll_beta_peak_max_deg'), ma12Beta = fqOpts.roll_beta_peak_max_deg; end
    values = [values 1-q.roll_t90_s/ma12T90 1-q.roll_overshoot_pct/2 ...
        1-q.roll_hold_error_pct/1.5 1-q.roll_end_error_pct/1.5 1-q.roll_beta_peak_deg/ma12Beta];
end
values(~isfinite(values)) = -5;value = max(-10,min(1,min(values)));
if ~q.no_saturation || ~q.finite_bounded, value = min(value,-1);end
if q.r1_pass
    value = max(0,value);
else
    value = min(value,-1e-6);
end
end
