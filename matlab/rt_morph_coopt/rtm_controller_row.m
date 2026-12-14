function row = rtm_controller_row(base,r,design)
%RTM_CONTROLLER_ROW Shared schema for default, optimized and holdout evaluations.
row=base;
for name=string(fieldnames(r))', row.(name)=r.(name); end
names=["q_att_lon","q_int_lon","r_de","q_beta","q_int_lat","r_da","r_dr","q_phi"];
for j=1:8, row.(names(j))=design.weights(j); end
row.GM_min_db=min(design.GM_dB); row.PM_min_deg=min(design.PM_deg);
row.all_feasible=base.static_feasible && r.r1_pass; row.R1_feasible=r.r1_pass;
row.K_json=string(jsonencode(design.K)); row.care_residual=design.care_residual;
end
