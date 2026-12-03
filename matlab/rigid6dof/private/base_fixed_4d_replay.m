function records = base_fixed_4d_replay(Y,xns,data,cfg)
%BASE_FIXED_4D_REPLAY Original protected solvers, real tensor and both trims.
I=[Y(7),Y(10),Y(11);Y(10),Y(8),Y(12);Y(11),Y(12),Y(9)];
mass=struct('mass_kg',Y(1),'cg_basic_m',[Y(2);0;Y(3)],'inertia_body_kg_m2',I);
coef={'CX0','CX_alpha','CX_delta_e','CZ0','CZ_alpha','CZ_delta_e', ...
    'Cm0','Cm_alpha','Cm_delta_e','CY_beta','CY_delta_a','Cl_beta','Cl_delta_a','Cn_beta','Cn_delta_a'};
records=cell(5,1); options=cfg; options.alpha_search_bounds_deg=cfg.physical_alpha_bounds_deg;
options.pitch_authority_tolerance=cfg.criterion_tolerance;
for k=1:5
    row=data.source((k-1)*61+1,:);
    row{1,{'mass (kg)','Xref_A (m)','Yref_A (m)','Zref_A (m)','Sref (m2)','Cref (m)','Bref (m)'}}= ...
        [Y(1),Y(2),0,Y(3),Y(4:6)];
    row.('alpha0 (rad)')=data.alpha(k); row{1,coef}=Y(12+(k-1)*15+(1:15));
    P=base_fusion_parameters(row,data.environment((k-1)*61+1,:),struct('inertiaBodyKgM2',I));
    spec=struct('mode',"conm2",'mass_kg',cfg.nonstructural_mass_kg,'xyz_basic_m',[xns,0,Y(3)]);
    [row,P,info]=base_cg_shift_parameters(row,P,mass,spec);
    t=base_load_trim(row,options); assert(t.status=="LIFT_AND_PITCH_BALANCED");
    t.alpha=deg2rad(t.alpha_deg); t.elevator=deg2rad(t.elevator_deg);
    t.thrust=P.qReference*P.Sref*t.CD/cos(t.alpha);
    t.x=[P.position0;P.speed0*[cos(t.alpha);0;sin(t.alpha)];0;t.alpha;0;zeros(3,1)];
    t.u=[t.elevator;0;t.thrust]; t.dx=max37b_rigid_rhs(t.x,t.u,P);
    metrics=base_fusion_metrics(P,t,cfg);
    level=base_fusion_trim(P,cfg); assert(level.status=="MATHEMATICAL_TRIM");
    levelMetrics=base_fusion_metrics(P,level,cfg);
    % JSON stores complex poles as explicit real/imaginary pairs.
    metrics.bodyPoles=[real(metrics.bodyPoles),imag(metrics.bodyPoles)];
    levelMetrics.bodyPoles=[real(levelMetrics.bodyPoles),imag(levelMetrics.bodyPoles)];
    records{k}=struct('P',P,'info',info,'load',t,'metrics',metrics,'level',level,'level_metrics',levelMetrics);
end
end
