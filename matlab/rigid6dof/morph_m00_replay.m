function check = morph_m00_replay(request,cfg,opt,referenceLD)
%MORPH_M00_REPLAY Replay the frozen Stage 2B hardware without changing sources.
old=load(request.frozen_mat,'native','comparison','cases','records');
mass=base_structure_inertia_from_json(request.old_mass_json);
coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e", ...
    "Cm0","Cm_alpha","Cm_delta_e","CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
columns=["load_alpha_deg","load_elevator_deg","LD","LD_ratio","load_static_margin","load_LCDP", ...
    "load_Cn_beta_dynamic","strict_1g_alpha_deg","strict_1g_elevator_deg","strict_1g_static_margin", ...
    "strict_1g_LCDP","strict_1g_Cn_beta_dynamic","acceleration_residual","angular_residual", ...
    "sigma_max_per_s","GM_e_db","GM_a_db","GM_T_db","PM_e_deg","PM_a_deg","PM_T_deg", ...
    "J_Ck","elevator_peak_deg","aileron_peak_deg","elevator_rate_peak_deg_s","aileron_rate_peak_deg_s","beta_peak_deg"];
values=zeros(5,numel(columns)); parameterError=0;
for k=1:5
    row=old.native(k,:);
    high=old.comparison(old.comparison.Mach==row.Ma,:);
    row{1,coef}=high.native_Fluent';
    ix=find(old.cases.source=="Native_Fluent_exact_structure" & abs(old.cases.x_ns_m-7.35)<1e-12 & old.cases.Mach==row.Ma);
    assert(isscalar(ix),'Morph:ReplayIdentity','Frozen M00 record is not unique.');
    prior=old.records{ix};
    env=array2table([prior.P.rho,prior.P.soundSpeed,prior.P.speed0], ...
        'VariableNames',{'rho (kg/m3)','a (m/s)','V (m/s)'});
    P=base_fusion_parameters(row,env,struct('inertiaBodyKgM2',mass.inertia_body_kg_m2));
    [row,P]=base_cg_shift_parameters(row,P,mass, ...
        struct('mode','conm2','mass_kg',4000,'xyz_basic_m',[7.35,mass.cg_basic_m(2:3)']));
    parameterError=max(parameterError,max(abs([P.mass-prior.P.mass;P.cgBasic-prior.P.cgBasic;P.Ibody(:)-prior.P.Ibody(:)])));
    actual=morph_screening_case(row,P,cfg,opt,referenceLD(k));
    for j=1:numel(columns)
        a=actual.(columns(j)); b=old.cases.(columns(j))(ix);
        if isinf(a) && isequal(a,b), difference=0; else, difference=abs(a-b); end
        assert(isfinite(difference),'Morph:ReplayFinite','Missing or inconsistent frozen metric.');
        values(k,j)=difference;
    end
end
check=struct('status','PASS','cases',5,'max_metric_abs_error',max(values,[],'all'), ...
    'max_hardware_parameter_abs_error',parameterError,'metric_names',columns,'errors_by_Mach',values, ...
    'old_mass_position','[7.350, bare_cg_y, bare_cg_z] BASIC; pyNastran lumped structural inertia');
assert(check.max_metric_abs_error<1e-9 && parameterError<1e-9,'Morph:FrozenReplay','Stage2B replay tolerance failed.');
end
