function summary=run_morph_fluent_validation_eval(requestFile)
% Same Stage 3A hardware and existing default R1; each elevator side is a diagnostic.
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
request=jsondecode(fileread(requestFile));out=request.output_dir;
models=readtable(request.model_csv,'VariableNamingRule','preserve','TextType','string');
geometry=readtable(request.geometry_csv,'VariableNamingRule','preserve','TextType','string');
cfg=readstruct(fullfile(project,'project_config_rigid_r1_closed_loop.json'));
source=load(fullfile(project,'output','MA37B_Base_fixed_4d_kriging_optimization','results_analysis','kriging_4d_opt_results.mat'),'cfg','reference');
coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e","Cm0","Cm_alpha","Cm_delta_e", ...
    "CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
indices=sub2ind([6 5],[1 1 1 3 3 3 5 5 5 2 2 4 4 6 6],[1 2 3 1 2 3 1 2 3 4 5 4 5 4 5]);
atm=load(fullfile(project,'output','MA37B_Base_knee_backsubstitution','results_analysis','knee_backsubstitution_results.mat'),'cases','records');
rows=cell(height(models),1);massError=0;roundtripError=0;
for i=1:height(models)
    row=models(i,:);hardware=geometry(geometry.case==row.case,:);assert(height(hardware)==1);
    cg=hardware{1,{'bare_cg_basic_x_m','bare_cg_basic_y_m','bare_cg_basic_z_m'}}';
    mass=struct('mass_kg',hardware.bare_mass_kg,'cg_basic_m',cg,'inertia_body_kg_m2',inertia(hardware,'bare'));
    sourceRef=struct('sref',row.('Sref (m2)'),'cref',row.('Cref (m)'),'bref',row.('Bref (m)'), ...
        'cg',row{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}','alpha0',row.('alpha0 (rad)'));
    raw=zeros(6,5);raw(indices)=row{1,coef};
    bareRef=sourceRef;bareRef.cg=cg;
    bare=morph_common_reference(raw,sourceRef,bareRef);
    restored=morph_common_reference(bare,bareRef,sourceRef);
    roundtripError=max(roundtripError,max(abs(restored-raw),[],'all'));
    row{1,coef}=bare(indices);row{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}=cg';
    ix=find(atm.cases.source=="Native_Fluent_exact_structure" & atm.cases.Mach==row.Ma,1);
    oldP=atm.records{ix}.P;
    env=array2table([oldP.rho oldP.soundSpeed oldP.speed0],'VariableNames',{'rho (kg/m3)','a (m/s)','V (m/s)'});
    P=base_fusion_parameters(row,env,struct('inertiaBodyKgM2',mass.inertia_body_kg_m2));
    [row,P]=base_cg_shift_parameters(row,P,mass,struct('mode','conm2','mass_kg',4000,'xyz_basic_m',[7.35 0 0]));
    expected=inertia(hardware,'combined');
    cgExpected=hardware{1,{'combined_cg_basic_x_m','combined_cg_basic_y_m','combined_cg_basic_z_m'}}';
    massError=max(massError,max([abs(P.Ibody(:)-expected(:));abs(P.cgBasic-cgExpected);abs(P.mass-hardware.combined_mass_kg)]));
    assert(massError<1e-8 && roundtripError<1e-12,'FluentRigid:MassOrReference','Mass/reference checks failed.');
    totalRef=bareRef;totalRef.cg=P.cgBasic;
    total=morph_common_reference(bare,bareRef,totalRef);
    row{1,coef}=total(indices);
    P.Cref6=total(:,1);P.angleGain=total(:,[2 4]);P.controlGain=total(:,[3 5]);
    P.C0=P.Cref6-P.angleGain(:,1)*P.alphaRef;
    k=find([.6 1.4 4 8 12]==row.Ma,1);
    result=morph_screening_case(row,P,cfg,source.cfg,source.reference(k));
    info=struct('source',row.track,'case',row.case,'Mach',row.Ma,'H_km',row.('H (km)'), ...
        'n_z',row.n_z,'mass_kg',P.mass,'alpha_ref_deg',rad2deg(P.alphaRef));
    for key=string(fieldnames(result))',info.(key)=result.(key);end
    negative=any(strcmpi(string(row.negative_used),["true","1"]));
    info.negative_elevator_used=negative;
    angles=[result.load_elevator_deg result.strict_1g_elevator_deg];
    if negative
        info.elevator_side_consistent=all(angles<=0);
        info.elevator_in_sample_interval=all(angles>=-15 & angles<=0);
    else
        info.elevator_side_consistent=all(angles>=0);
        info.elevator_in_sample_interval=all(angles>=0 & angles<=15);
    end
    info.load_alpha_extrapolation_deg=max([rad2deg(P.alphaRef)-result.load_alpha_deg, ...
        result.load_alpha_deg-rad2deg(P.alphaRef)-5,0]);
    rows{i}=info;
    writetable(struct2table(vertcat(rows{1:i})),fullfile(out,'fluent_rigid_r1_cases.csv'),'Encoding','UTF-8');
    fprintf('FLUENT_RIGID %d/%d %s %s Ma=%g %s de=%g J=%g\n',i,height(models),row.track,row.case,row.Ma, ...
        result.status,result.load_elevator_deg,result.J_Ck);
end
summary=struct('status','RIGID_REEVALUATED_WITH_COVERAGE_LIMITATIONS','case_rows',height(models), ...
    'max_Steiner_absolute_error',massError,'max_reference_roundtrip_error',roundtripError, ...
    'matlab_version',version,'control_policy','same_default_Bryson_LQI_per_case_no_extra_tuning');
writestruct(summary,fullfile(out,'rigid_evaluation_summary.json'));
end

function I=inertia(row,prefix)
v=zeros(1,6);j=0;
for term=["xx","yy","zz","xy","xz","yz"]
    j=j+1;v(j)=row.(prefix+"_I"+term+"_tensor_kg_m2");
end
I=[v(1) v(4) v(5);v(4) v(2) v(6);v(5) v(6) v(3)];
end
