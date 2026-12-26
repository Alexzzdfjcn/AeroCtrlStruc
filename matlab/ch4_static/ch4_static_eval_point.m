function rec = ch4_static_eval_point(ch3Model, surr, x_m, x_s, x_ns, k, mode, fixedXc, elasticScale, pre, marginCfg)
%CH4_STATIC_EVAL_POINT Evaluate static aeroelastic trim, Ch4 constraints, and optional BTT-LQI closed loop.
% mode: static (no control), fixed_xc (8 weights), opt_xc (RT rank then JC).
% fixedXc defaults to [1 10 1 1 10 1 1 1]; elasticScale defaults to 1.
% opt_xc accepts m-by-8 positive finite warm-start rows; fixed_xc requires 8
% weights. JC polish runs after rank in full mode, or after a smoke R1 pass.
% pre may carry batched query data, smoke_mode, thermal overrides, and hull61.
% Optional marginCfg (or pre.margin_cfg) parameterizes active safety margins:
% stress_ratio_limit (0.94), trim_elevator_limit_deg (19.0),
% sm_min_ma0p6 (-0.14), require_convex_hull (true).
if nargin < 7 || isempty(mode), mode = "static"; end
if nargin < 8 || isempty(fixedXc), fixedXc = [1 10 1 1 10 1 1 1]; end
if nargin < 9 || isempty(elasticScale), elasticScale = 1.0; end
if nargin < 10, pre = []; end
if nargin < 11, marginCfg = []; end
mCfg = resolveMarginCfg(marginCfg, pre);

d = ch3Model.data;
[P, trim, base, sinfo] = ch4_static_query(ch3Model, surr, x_m, x_s, x_ns, k, elasticScale, pre);
mach = d.machs(k);
% Static aeroelastic metrics at the converged elastic trim state
a = trim.x(1); de = trim.u(1);
if trim.status == "CONVERGED" && isfinite(a) && isfinite(de)
    w_tip_m = sinfo.w_tip_per_alpha * a + sinfo.w_tip_per_de * de;
    tw_tip_deg = sinfo.twist_per_alpha * a + sinfo.twist_per_de * de;
    eta_de = sinfo.eta_de;
else
    w_tip_m = NaN; tw_tip_deg = NaN; eta_de = NaN;
end
eta_da = sinfo.eta_da;
J_Sk = abs(w_tip_m) / max(sinfo.b_half_ref_m, 1.0);
sig_max_mpa = max(sinfo.sigma_2p5g_mpa);
sig_ratio = sig_max_mpa / sinfo.sigma_allow_mpa;
q_div_ratio = inf;
if sinfo.q_over_qdiv > 1e-12, q_div_ratio = 1.0 / sinfo.q_over_qdiv; end

% Ch4 hard static-aeroelastic feasibility gates
m_base = 31665.30723232659;
if isfield(surr, 'bare_mass_base_kg'), m_base = double(surr.bare_mass_base_kg); end
mass_ok = sinfo.mass.bare_mass_kg <= m_base + 1e-6;
eta_ok = isfinite(eta_de) && isfinite(eta_da) && eta_de >= 0.60 && eta_da >= 0.60 && isfinite(sinfo.eta_dr) && sinfo.eta_dr >= 0.60;
def_ok = isfinite(J_Sk) && J_Sk <= 0.05 && isfinite(tw_tip_deg) && abs(tw_tip_deg) <= 2.5;
str_ok = isfinite(sig_ratio) && sig_ratio <= 1.0;
div_ok = q_div_ratio >= 1.44;
ch4_static_ok = base.static_feasible && mass_ok && eta_ok && def_ok && str_ok && div_ok;

ch4_viol = base.violation ...
    + max(0, (sinfo.mass.bare_mass_kg - m_base) / 1000.0) ...
    + max(0, (0.60 - eta_de) / 0.1) + max(0, (0.60 - eta_da) / 0.1) ...
    + max(0, (0.60 - sinfo.eta_dr) / 0.1) ...
    + max(0, (J_Sk - 0.05) / 0.02) + max(0, (abs(tw_tip_deg) - 2.5) / 1.0) ...
    + max(0, sig_ratio - 1.0) + max(0, (1.44 - min(q_div_ratio, 10)) / 0.5);
if ~isfinite(ch4_viol), ch4_viol = 1e6; end

% Parameterized Ch4 v2 active safety margins & convex-hull containment
stress_margin_ok = isfinite(sig_ratio) && sig_ratio <= mCfg.stress_ratio_limit;
trim_elevator_margin_ok = isfinite(base.trim_elevator_deg) && abs(base.trim_elevator_deg) <= mCfg.trim_elevator_limit_deg;
sm_margin_ok = isfinite(base.SM) && (k ~= 1 || base.SM >= mCfg.sm_min_ma0p6);
hull_ok = ~mCfg.require_convex_hull || (sinfo.inside_61_hull && sinfo.inside_ch3_hull);
margin_ok = ch4_static_ok && stress_margin_ok && trim_elevator_margin_ok && sm_margin_ok && hull_ok;
margin_viol = ch4_viol ...
    + 5.0 * max(0, sig_ratio - mCfg.stress_ratio_limit) ...
    + max(0, abs(base.trim_elevator_deg) / max(mCfg.trim_elevator_limit_deg, 1e-6) - 1.0) ...
    + double(k == 1) * max(0, (mCfg.sm_min_ma0p6 - base.SM) / 0.1) ...
    + double(~hull_ok) * (10.0 + 10.0 * max(0, sinfo.hull_signed_dist));
if ~isfinite(margin_viol), margin_viol = 1e6; end

seedWeights=fixedXc;
if size(fixedXc,2)==8, seedWeights=fixedXc(1,:); end
rec = struct( ...
    'Mach', mach, 'x_m', x_m, 'x_s', x_s, 'x_ns', x_ns, ...
    'bare_mass_kg', sinfo.mass.bare_mass_kg, 'total_mass_kg', sinfo.mass.total_mass_kg, ...
    'cg_x_m', sinfo.mass.cg_total_basic(1), ...
    'LD', base.LD, 'LD_ratio', base.LD_ratio, 'SM', base.SM, ...
    'trim_alpha_deg', base.trim_alpha_deg, 'trim_elevator_deg', base.trim_elevator_deg, ...
    'Cn_beta_dynamic', base.Cn_beta_dynamic, 'LCDP', base.LCDP, 'detLN', base.detLN, ...
    'eta_de', eta_de, 'eta_da', eta_da, 'eta_dr', sinfo.eta_dr, 'eta_dr_roll', sinfo.eta_dr_roll, ...
    'delta_SM_el', sinfo.delta_SM_el, 'delta_x_np_el_m', sinfo.delta_x_np_el_m, ...
    'w_tip_m', w_tip_m, 'J_Sk', J_Sk, 'twist_tip_deg', tw_tip_deg, ...
    'sigma_2p5g_mpa', sinfo.sigma_2p5g_mpa, 'sigma_max_mpa', sig_max_mpa, ...
    'sigma_allow_mpa', sinfo.sigma_allow_mpa, 'stress_ratio', sig_ratio, ...
    'q_div_ratio', q_div_ratio, ...
    'effective_elastic_scale', sinfo.effective_elastic_scale, ...
    'thermal_gamma_E', sinfo.thermal_gamma_E, ...
    'inside_61_hull', logical(sinfo.inside_61_hull), ...
    'inside_ch3_hull', logical(sinfo.inside_ch3_hull), ...
    'hull_signed_dist', double(sinfo.hull_signed_dist), ...
    'ch3_static_feasible', logical(base.static_feasible), ...
    'ch4_static_feasible', logical(ch4_static_ok), ...
    'ch4_violation', ch4_viol, ...
    'stress_margin_ok', logical(stress_margin_ok), ...
    'trim_elevator_margin_ok', logical(trim_elevator_margin_ok), ...
    'sm_margin_ok', logical(sm_margin_ok), ...
    'hull_ok', logical(hull_ok), ...
    'margin_feasible', logical(margin_ok), ...
    'margin_violation', margin_viol, ...
    'xc', seedWeights, 'weights', seedWeights, 'K_3_by_8', nan(3,8), ...
    'mass_ok',mass_ok,'eta_ok',eta_ok,'def_ok',def_ok,'str_ok',str_ok,'div_ok',div_ok, ...
    'J_Ck', NaN, 'GM_min_db', NaN, 'PM_min_deg', NaN, ...
    'elevator_peak_deg', NaN, 'aileron_peak_deg', NaN, ...
    'R1_feasible', false, 'all_feasible', false, 'margin_all_feasible', false ...
);

names=["J_alpha","J_phi","GM_e_dB","GM_a_dB","GM_r_dB","PM_e_deg","PM_a_deg","PM_r_deg", ...
    "rudder_peak_deg","beta_peak_deg","pitch_t90_s","pitch_overshoot_pct", ...
    "roll_t90_s","roll_overshoot_pct","roll_undershoot_deg","roll_hold_error_pct","roll_end_error_pct"];
for name=names, rec.(name)=NaN; end
rec.control_failure="";
rec.pitch_decoupling_pass=false; rec.quality_violation=inf;
rec.controller_evaluations=0;
assert(any(mode==["static","fixed_xc","opt_xc"]),'Ch4:Mode','Unknown evaluation mode.');
if mode == "static" || trim.status ~= "CONVERGED", return; end
cfg=rtm_profile(d.options,mach);
if ~isempty(pre) && isfield(pre,'smoke_mode'), cfg.smoke_mode=pre.smoke_mode; end
try
    if mode=="fixed_xc"
        validateattributes(fixedXc,{'double'},{'vector','numel',8,'positive','finite'});
        design=rtm_lqi(rtm_linearize(P,trim),reshape(fixedXc,1,8),true);
        sims=rtm_simulate(P,trim,design.K,cfg);
        betaLimit=1.5; if mach==.6, betaLimit=.99; end
        r=rtm_metrics(sims,design,betaLimit,mach);
        evaluations=1;
    else
        validateattributes(fixedXc,{'double'},{'2d','ncols',8,'nonempty','positive','finite'});
        warm=fixedXc;
        [r,design]=rtm_control_search(P,trim,cfg,warm,"rank");
        evaluations=r.controller_evaluations;
        if ~cfg.smoke_mode || r.r1_pass
            [r2,design2]=rtm_control_search(P,trim,cfg,[warm;design.weights],"JC");
            evaluations=evaluations+r2.controller_evaluations;
            if (r2.r1_pass && (~r.r1_pass || r2.J_Ck<=r.J_Ck)) ...
                    || (~r.r1_pass && ~r2.r1_pass && r2.quality_violation<r.quality_violation)
                r=r2; design=design2;
            end
        end
    end
    fields=[names,"J_Ck","elevator_peak_deg","aileron_peak_deg"];
    for name=fields, rec.(name)=r.(name); end
    rec.weights=design.weights; rec.xc=design.weights; rec.K_3_by_8=design.K;
    rec.GM_min_db=min(design.GM_dB); rec.PM_min_deg=min(design.PM_deg);
    rec.pitch_decoupling_pass=r.pitch_decoupling_pass; rec.quality_violation=r.quality_violation;
    rec.controller_evaluations=evaluations;
    rec.R1_feasible=logical(r.r1_pass);
    rec.all_feasible=logical(ch4_static_ok && r.r1_pass);
    rec.margin_all_feasible=logical(margin_ok && r.r1_pass);
catch exception
    rec.control_failure=string(exception.identifier)+": "+string(exception.message);
    rec.R1_feasible=false; rec.all_feasible=false; rec.margin_all_feasible=false;
end
end

function mCfg = resolveMarginCfg(marginCfg, pre)
mCfg = struct( ...
    'stress_ratio_limit', 0.94, ...
    'trim_elevator_limit_deg', 19.0, ...
    'sm_min_ma0p6', -0.14, ...
    'require_convex_hull', true ...
);
src = [];
if ~isempty(marginCfg) && isstruct(marginCfg)
    src = marginCfg;
elseif ~isempty(pre) && isstruct(pre) && isfield(pre, 'margin_cfg') && isstruct(pre.margin_cfg)
    src = pre.margin_cfg;
end
if ~isempty(src)
    fn = fieldnames(mCfg);
    for i = 1:numel(fn)
        if isfield(src, fn{i}) && ~isempty(src.(fn{i}))
            mCfg.(fn{i}) = src.(fn{i});
        end
    end
end
mCfg.stress_ratio_limit = double(mCfg.stress_ratio_limit);
mCfg.trim_elevator_limit_deg = double(mCfg.trim_elevator_limit_deg);
mCfg.sm_min_ma0p6 = double(mCfg.sm_min_ma0p6);
mCfg.require_convex_hull = logical(mCfg.require_convex_hull);
end
