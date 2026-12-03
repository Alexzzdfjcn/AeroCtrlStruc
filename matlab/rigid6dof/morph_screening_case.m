function result = morph_screening_case(row,P,cfg,opt,referenceLD)
%MORPH_SCREENING_CASE Retain a record even when trim, design or response fails.
result=struct('load_status',"NOT_RUN",'strict_status',"NOT_RUN",'R1_status',"NOT_RUN", ...
    'status',"NOT_EVALUATED",'reason',"",'load_alpha_deg',NaN,'load_elevator_deg',NaN, ...
    'CL',NaN,'CD',NaN,'LD',NaN,'LD_ratio',NaN,'load_static_margin',NaN,'load_LCDP',NaN, ...
    'load_Cn_beta_dynamic',NaN,'Cm_delta_e',P.controlGain(5,1),'strict_1g_alpha_deg',NaN, ...
    'strict_1g_elevator_deg',NaN,'strict_1g_aileron_deg',NaN,'strict_beta_deg',NaN,'strict_bank_deg',NaN, ...
    'strict_1g_thrust_N',NaN,'strict_1g_static_margin',NaN,'strict_1g_LCDP',NaN, ...
    'strict_1g_Cn_beta_dynamic',NaN,'acceleration_residual',NaN,'angular_residual',NaN, ...
    'sigma_max_per_s',NaN,'GM_e_db',NaN,'GM_a_db',NaN,'GM_T_db',NaN, ...
    'PM_e_deg',NaN,'PM_a_deg',NaN,'PM_T_deg',NaN,'margin_pass',false,'J_Ck',NaN, ...
    'elevator_peak_deg',NaN,'aileron_peak_deg',NaN,'elevator_rate_peak_deg_s',NaN, ...
    'aileron_rate_peak_deg_s',NaN,'beta_peak_deg',NaN,'no_saturation',false,'bounded',false, ...
    'feasible',false,'full_equilibrium_correction',false);
reasons=strings(0,1);
options=cfg; options.alpha_search_bounds_deg=cfg.physical_alpha_bounds_deg;
options.pitch_authority_tolerance=cfg.criterion_tolerance;
try
    load=base_load_trim(row,options); result.load_status=load.status;
    if load.status=="LIFT_AND_PITCH_BALANCED"
        result.load_alpha_deg=load.alpha_deg; result.load_elevator_deg=load.elevator_deg;
        result.CL=load.CL; result.CD=load.CD; result.LD=load.CL/load.CD; result.LD_ratio=result.LD/referenceLD;
        state=struct('alpha',deg2rad(load.alpha_deg),'elevator',deg2rad(load.elevator_deg));
        state.thrust=P.qReference*P.Sref*load.CD/cos(state.alpha);
        state.x=[P.position0;P.speed0*[cos(state.alpha);0;sin(state.alpha)];0;state.alpha;0;zeros(3,1)];
        state.u=[state.elevator;0;state.thrust];
        metrics=base_fusion_metrics(P,state,cfg);
        result.load_static_margin=metrics.staticMargin; result.load_LCDP=metrics.lcdp;
        result.load_Cn_beta_dynamic=metrics.CnBetaDynamic;
        if load.CD<=0, reasons(end+1)="NONPOSITIVE_LOAD_DRAG"; end
    else
        reasons(end+1)="LOAD_"+load.status;
    end
catch error
    result.load_status="FAILED"; reasons(end+1)="LOAD "+string(error.identifier)+": "+string(error.message);
end
try
    [trim,corrected]=fullTrim(P,cfg); result.full_equilibrium_correction=corrected;
    result.strict_status=trim.status;
    result.strict_1g_alpha_deg=rad2deg(trim.alpha); result.strict_1g_elevator_deg=rad2deg(trim.elevator);
    result.strict_1g_aileron_deg=rad2deg(trim.aileron); result.strict_1g_thrust_N=trim.thrust;
    result.acceleration_residual=trim.accelerationResidual; result.angular_residual=trim.angularResidual;
    if trim.status~="MATHEMATICAL_TRIM"
        reasons(end+1)="STRICT_"+trim.status;
    else
        result.strict_beta_deg=rad2deg(asin(trim.x(5)/P.speed0)); result.strict_bank_deg=rad2deg(trim.x(7));
        metrics=base_fusion_metrics(P,trim,cfg);
        result.strict_1g_static_margin=metrics.staticMargin; result.strict_1g_LCDP=metrics.lcdp;
        result.strict_1g_Cn_beta_dynamic=metrics.CnBetaDynamic;
        if trim.thrust<=0
            result.R1_status="SKIPPED_NONPOSITIVE_THRUST"; reasons(end+1)="NONPOSITIVE_STRICT_THRUST";
        else
            design=rigid_r1_lqi_design(P,trim,metrics,cfg);
            result.sigma_max_per_s=design.sigmaMax; result.margin_pass=design.marginPass;
            result.GM_e_db=design.GM_dB(1); result.GM_a_db=design.GM_dB(2); result.GM_T_db=design.GM_dB(3);
            result.PM_e_deg=design.PM_deg(1); result.PM_a_deg=design.PM_deg(2); result.PM_T_deg=design.PM_deg(3);
            if design.sigmaMax>=0, reasons(end+1)="UNSTABLE_R1_POLES"; end
            pitch=rigid_r1_simulate(P,trim,design,cfg,'pitch');
            roll=rigid_r1_simulate(P,trim,design,cfg,'roll');
            a=pitch.summary; b=roll.summary;
            result.R1_status="SIMULATED"; result.J_Ck=(a.J_active+b.J_active)/2;
            for key=["elevator_peak_deg","aileron_peak_deg","elevator_rate_peak_deg_s","aileron_rate_peak_deg_s","beta_peak_deg"]
                result.(key)=max(a.(key),b.(key));
            end
            result.no_saturation=a.no_saturation && b.no_saturation; result.bounded=a.bounded && b.bounded;
            if ~result.no_saturation, reasons(end+1)="R1_SATURATION"; end
            if ~result.bounded, reasons(end+1)="R1_UNBOUNDED"; end
            if ~result.margin_pass, reasons(end+1)="R1_MARGIN_FAIL"; end
        end
    end
catch error
    if result.strict_status=="NOT_RUN", result.strict_status="FAILED"; end
    result.R1_status="FAILED"; reasons(end+1)="STRICT_R1 "+string(error.identifier)+": "+string(error.message);
end
smMin=opt.static_margin_min(find([.6 1.4 4 8 12]==row.Ma,1));
static=abs(result.load_elevator_deg)<=opt.control_limit_deg && result.load_static_margin>=smMin ...
    && result.load_Cn_beta_dynamic>opt.criterion_tolerance && result.LD_ratio>=opt.ld_ratio_min ...
    && (row.Ma>1.4 || result.load_LCDP>opt.criterion_tolerance);
if ~static, reasons(end+1)="LOAD_STATIC_OR_PERFORMANCE_CONSTRAINT"; end
result.feasible=static && result.CD>0 && result.strict_1g_thrust_N>0 && result.margin_pass ...
    && result.no_saturation && result.bounded && result.strict_status=="MATHEMATICAL_TRIM";
result.status="INFEASIBLE"; if result.feasible, result.status="FEASIBLE"; end
if result.load_status=="FAILED" || result.strict_status=="FAILED" || result.R1_status=="FAILED" ...
        || contains(result.strict_status,"NOT_CONVERGED")
    result.status="NUMERICAL_FAILURE";
end
result.reason=join(reasons,"; ");
end

function [trim,corrected]=fullTrim(P,cfg)
% The inherited longitudinal solver seeds the full three-dimensional equilibrium.
corrected=false;
try
    trim=base_fusion_trim(P,cfg); return
catch error
    if ~strcmp(error.identifier,'Base6DOF:TrimResidual'), rethrow(error); end
end
seed=P; seed.C0([2 4 6])=0; seed.angleGain([2 4 6],1)=0; seed.controlGain([2 4 6],1)=0;
trim=base_fusion_trim(seed,cfg);
if trim.status~="MATHEMATICAL_TRIM", return; end
z0=[trim.alpha;0;0;trim.alpha;trim.elevator;0;trim.thrust/(P.mass*P.g)];
z=z0; flag=0;
for iteration=1:30
    residual=balance(z,P);
    if norm(residual,inf)<1e-12, flag=1; break; end
    J=zeros(7);
    for j=1:7
        h=1e-6*max(1,abs(z(j))); e=zeros(7,1); e(j)=h;
        J(:,j)=(balance(z+e,P)-balance(z-e,P))/(2*h);
    end
    if rcond(J)<1e-12, break; end
    step=J\residual;
    for reduction=0:12
        candidate=z-step/2^reduction;
        if norm(balance(candidate,P),inf)<norm(residual,inf), break; end
    end
    if norm(balance(candidate,P),inf)>=norm(residual,inf), break; end
    z=candidate;
end
[residual,x,u,dx]=balance(z,P);
trim.alpha=z(1); trim.elevator=z(5); trim.aileron=z(6); trim.thrust=u(3); trim.x=x; trim.u=u;
trim.scaledResidual=norm(residual,inf); trim.accelerationResidual=norm(dx(4:6),inf);
trim.angularResidual=norm(dx(10:12),inf); trim.kinematicResidual=abs(dx(3));
trim.controlsWithinLimit=max(abs(rad2deg(u(1:2))))<=cfg.control_limit_deg;
trim.nonnegativeThrust=trim.thrust>=0; corrected=true;
if flag<=0 || trim.scaledResidual>=cfg.trim_residual_tolerance || ...
        abs(rad2deg(z(1)))>max(abs(cfg.physical_alpha_bounds_deg))
    trim.status="FULL_6DOF_EQUILIBRIUM_NOT_CONVERGED";
end
end

function [residual,x,u,dx]=balance(z,P)
v=P.speed0*[cos(z(1))*cos(z(2));sin(z(2));sin(z(1))*cos(z(2))];
x=[P.position0;v;z(3);z(4);0;zeros(3,1)]; u=[z(5);z(6);z(7)*P.mass*P.g];
dx=max37b_rigid_rhs(x,u,P);
residual=[dx(4:6)/P.g;(P.Ibody*dx(10:12))./(P.mass*P.g*[P.Bref;P.Cref;P.Bref]);dx(3)/P.speed0];
end
