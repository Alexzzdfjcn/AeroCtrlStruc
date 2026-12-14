function r = morph_ch3_control_row(base,xc,stage,evaluationId)
%MORPH_CH3_CONTROL_ROW Common schema for evaluated and failed controller cases.
r=base; r.mode=stage; r.evaluation_id=evaluationId;
r.xc_attitude=xc(1); r.xc_integral=xc(2); r.xc_input=xc(3);
r.J_Ck=Inf; r.sigma_max_per_s=Inf; r.GM_min_db=-Inf; r.PM_min_deg=-Inf;
r.GM_e_db=-Inf; r.GM_a_db=-Inf; r.PM_e_deg=-Inf; r.PM_a_deg=-Inf;
r.controllability_rank=0; r.care_relative_residual=Inf; r.jacobian_relative_difference=Inf;
r.margin_pass=false; r.no_saturation=false; r.bounded=false;
fields={'elevator_peak_deg','aileron_peak_deg','elevator_rate_peak_deg_s','aileron_rate_peak_deg_s', ...
    'beta_peak_deg','phi_peak_deg','alpha_min_deg','alpha_max_deg','elevator_min_deg','elevator_max_deg', ...
    'pitch_rise_time_90_s','pitch_overshoot_pct','pitch_hold_end_deg','pitch_hold_error_pct', ...
    'roll_hold_end_deg','roll_hold_reach_pct'};
for field=fields, r.(field{1})=NaN; end
r.fq_pass=false;
r.finite=false; r.crossed_zero_elevator=false; r.response_elevator_in_sample_interval=false;
r.response_elevator_in_15deg=false; r.response_aileron_in_10deg=false;
r.response_elevator_in_40deg=false; r.response_aileron_in_20deg=false;
r.R1_feasible=false; r.all_feasible=false; r.R1_violation=Inf; r.search_status="NOT_EVALUATED";
end
