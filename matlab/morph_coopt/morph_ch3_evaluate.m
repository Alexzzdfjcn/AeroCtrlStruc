function record = morph_ch3_evaluate(model,x,k,kind)
%MORPH_CH3_EVALUATE Full five-equation replay and the common controller budget.
if nargin<4, kind="smooth"; end
d=model.data; [P,rows,info]=morph_ch3_query(model,x,k,kind);
name="continuous"; id=info.coverage.nearest_sample_id;
if info.coverage.nearest_distance_u<1e-10, name="M"+compose('%02d',id); end
if id==0 && info.coverage.nearest_distance_u<1e-10, name="M00_ref"; end
[base,P,trim]=morph_ch3_case(P,rows,d.cfg,d.referenceLD(k),name,d.machs(k));
base.m_wing_SF_deg=x(1); base.m_wing_HL_mm=x(2); base.tail_deg=x(3);
base.nearest_sample_id=id; base.nearest_distance_u=info.coverage.nearest_distance_u;
base.inside_training_hull=info.coverage.inside_training_hull;
base.inertia_spd_repaired=info.inertia_spd_repaired; base.model=string(kind);
if trim.status=="CONVERGED"
    [evaluations,choice]=morph_ch3_xc_search(P,trim,d.cfg,base);
    audit=evaluations{:,{'xc_attitude','xc_integral','xc_input','J_Ck','GM_min_db','PM_min_deg','sigma_max_per_s','R1_feasible'}};
else
    r=morph_ch3_control_row(base,[1 1 1],"default",0); r.search_status="TRIM_FAILED_CONTROL_NOT_RUN";
    choice=struct2table([r;r]); choice.mode(2)="optimized"; audit=zeros(0,8);
end
record=struct('id',0,'k',k,'x',x,'base',base,'P',P,'trim',trim,'default',choice(1,:), ...
    'selected',choice(2,:),'xc_evaluations',audit,'controller_evaluations',size(audit,1));
end
