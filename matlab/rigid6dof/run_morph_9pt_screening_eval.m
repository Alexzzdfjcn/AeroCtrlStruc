function summary = run_morph_9pt_screening_eval(requestFile)
%RUN_MORPH_9PT_SCREENING_EVAL Two separate aerodynamic tracks, exact Stage 3A hardware.
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin<1, requestFile=fullfile(project,'output','MA37B_Morph_9pt_Screening','evaluation_request.json'); end
request=jsondecode(fileread(requestFile)); out=request.output_dir;
native=readtable(request.native_csv,'VariableNamingRule','preserve','TextType','string');
common=readtable(request.common_csv,'VariableNamingRule','preserve','TextType','string');
geometry=readtable(request.geometry_csv,'VariableNamingRule','preserve','TextType','string');
cfg=readstruct(fullfile(project,'project_config_rigid_r1_closed_loop.json'));
source=load(fullfile(project,'output','MA37B_Base_fixed_4d_kriging_optimization','results_analysis', ...
    'kriging_4d_opt_results.mat'),'cfg','reference'); opt=source.cfg; referenceLD=source.reference;
assert(height(native)==50 && height(common)==50 && height(geometry)==10,'Morph:Coverage','Expected 10x5 coverage.');
assert(all(geometry.bare_mass_kg==31535.26710577486),'Morph:Mass','Stage 3A locked mass changed.');
coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e", ...
    "Cm0","Cm_alpha","Cm_delta_e","CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
indices=sub2ind([6 5],[1 1 1 3 3 3 5 5 5 2 2 4 4 6 6],[1 2 3 1 2 3 1 2 3 4 5 4 5 4 5]);
names=strings(1,30); n=0;
for axis=["CX","CY","CZ","Cl","Cm","Cn"]
    for term=["0","alpha","delta_e","beta","delta_a"]
        n=n+1; names(n)="full_"+axis+"_"+term;
    end
end
old=load(request.frozen_mat,'native','comparison');
base=sortrows(native(native.case=="M00_ref",:),'Ma');
baseCommon=sortrows(common(common.case=="M00_ref",:),'Ma');
coefficientReplay=max(abs(base{:,coef}-old.native{:,coef}),[],'all');
fluentReplay=max(abs(baseCommon{:,coef}-reshape(old.comparison.native_Fluent,15,5)'),[],'all');
assert(coefficientReplay<1e-12 && fluentReplay<1e-10,'Morph:CoefficientReplay','M00 coefficient replay failed.');
inputData=struct('native',native,'common',common,'geometry',geometry,'cfg',cfg,'opt',opt, ...
    'referenceLD',referenceLD,'implementation_version',request.implementation_version);
checkpoint=fullfile(out,'screening_9pt_eval_checkpoint.mat');
rows=cell(100,1); steinerError=zeros(10,1); transformError=0;
reusedCases=0; computedCases=0;
if isfile(checkpoint)
    saved=load(checkpoint);
    assert(request.resume,'Morph:ResumeRequired','Checkpoint exists; use --resume.');
    assert(isequaln(saved.inputData,inputData),'Morph:ResumeInputs','Checkpoint input mismatch; preserved without overwrite.');
    rows=saved.rows; steinerError=saved.steinerError; transformError=saved.transformError; replay=saved.replay;
    reusedCases=nnz(~cellfun(@isempty,rows));
    fprintf('MORPH_RESUME %d/100 cases reused from checkpoint.\n',reusedCases);
else
    replay=morph_m00_replay(request,cfg,opt,referenceLD);
end
oldMass=base_structure_inertia_from_json(request.old_mass_json);
newI=inertiaFromRow(geometry(geometry.case=="M00_ref",:),'bare');
inertiaDifference=newI-oldMass.inertia_body_kg_m2;
tracks=["Native_CBAERO","BaseFluent_plus_dCBAERO_Sensitivity"];
for track=1:2
    for i=1:50
        count=(track-1)*50+i;
        if ~isempty(rows{count}), continue; end
        row=native(i,:); g=find(geometry.case==row.case); assert(isscalar(g));
        hardware=geometry(g,:);
        cg=hardware{1,{'bare_cg_basic_x_m','bare_cg_basic_y_m','bare_cg_basic_z_m'}}';
        mass=struct('mass_kg',hardware.bare_mass_kg,'cg_basic_m',cg,'inertia_body_kg_m2',inertiaFromRow(hardware,'bare'));
        sourceRef=rowReference(row);
        matrix=zeros(6,5); matrix(indices)=row{1,coef};
        if track==2
            j=find(common.case==row.case & common.Ma==row.Ma); assert(isscalar(j)); c=common(j,:);
            matrix=reshape(c{1,names},5,6)';
            sourceRef=struct('sref',c.Sref_common_m2,'cref',c.Cref_common_m,'bref',c.Bref_common_m, ...
                'cg',c{1,{'cg_common_x_m','cg_common_y_m','cg_common_z_m'}}','alpha0',deg2rad(c.alpha_ref_deg));
        end
        bareRef=rowReference(row); bareRef.cg=cg;
        bareMatrix=morph_common_reference(matrix,sourceRef,bareRef);
        restored=morph_common_reference(bareMatrix,bareRef,sourceRef);
        transformError=max(transformError,max(abs(restored-matrix),[],'all'));
        row{1,coef}=bareMatrix(indices); row{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}=cg';
        env=array2table(environment(row.Ma,project),'VariableNames',{'rho (kg/m3)','a (m/s)','V (m/s)'});
        P=base_fusion_parameters(row,env,struct('inertiaBodyKgM2',mass.inertia_body_kg_m2));
        [row,P]=base_cg_shift_parameters(row,P,mass,struct('mode','conm2','mass_kg',4000,'xyz_basic_m',[7.35 0 0]));
        expected=inertiaFromRow(hardware,'combined');
        cgError=max(abs(P.cgBasic-hardware{1,{'combined_cg_basic_x_m','combined_cg_basic_y_m','combined_cg_basic_z_m'}}'));
        steinerError(g)=max(steinerError(g),max([abs(P.Ibody(:)-expected(:));cgError;abs(P.mass-hardware.combined_mass_kg)]));
        assert(steinerError(g)<1e-8,'Morph:Steiner','MATLAB and Python mass properties disagree.');
        totalRef=bareRef; totalRef.cg=P.cgBasic;
        totalMatrix=morph_common_reference(bareMatrix,bareRef,totalRef);
        row{1,coef}=totalMatrix(indices);
        P.Cref6=totalMatrix(:,1); P.angleGain=totalMatrix(:,[2 4]); P.controlGain=totalMatrix(:,[3 5]);
        P.C0=P.Cref6-P.angleGain(:,1)*P.alphaRef;
        k=find([.6 1.4 4 8 12]==row.Ma); assert(isscalar(k));
        result=morph_screening_case(row,P,cfg,opt,referenceLD(k));
        computedCases=computedCases+1;
        info=struct('source',tracks(track),'case',row.case,'Mach',row.Ma,'H_km',row.('H (km)'), ...
            'n_z',row.n_z,'mass_struct_kg',mass.mass_kg,'mass_ns_kg',4000,'x_ns_m',7.35,'mass_kg',P.mass, ...
            'cg_x_BASIC_m',P.cgBasic(1),'cg_y_BASIC_m',P.cgBasic(2),'cg_z_BASIC_m',P.cgBasic(3), ...
            'alpha_ref_deg',rad2deg(P.alphaRef),'Sref_m2',P.Sref,'Cref_m',P.Cref,'Bref_m',P.Bref);
        for key=string(fieldnames(result))', info.(key)=result.(key); end
        rows{count}=info;
        save(checkpoint,'rows','steinerError','transformError','inputData','replay','-v7');
        writetable(struct2table(vertcat(rows{~cellfun(@isempty,rows)})),fullfile(out,'screening_9pt_6dof_r1_cases.csv'),'Encoding','UTF-8');
        fprintf('MORPH %d/100 %s %s Ma=%g %s J=%g sigma=%g\n',count,tracks(track),row.case,row.Ma,result.status,result.J_Ck,result.sigma_max_per_s);
    end
end
cases=struct2table(vertcat(rows{:}));
summary=struct('status','SCREENING_9PT_EVALUATED','matlab_version',version,'case_rows',height(cases), ...
    'checkpoint_reused_cases',reusedCases,'computed_cases_this_invocation',computedCases, ...
    'tracks',tracks,'feasible_count',nnz(cases.feasible),'numerical_failure_count',nnz(cases.status=="NUMERICAL_FAILURE"), ...
    'R1_simulated_count',nnz(cases.R1_status=="SIMULATED"), ...
    'R1_skipped_nonpositive_thrust_count',nnz(cases.R1_status=="SKIPPED_NONPOSITIVE_THRUST"), ...
    'nonpositive_load_drag_count',nnz(cases.CD<=0),'nonpositive_strict_thrust_count',nnz(cases.strict_1g_thrust_N<=0), ...
    'M00_CBAERO_coefficient_replay_max_abs_error',coefficientReplay,'M00_Fluent_coefficient_replay_max_abs_error',fluentReplay, ...
    'old_2B_hardware_replay',replay,'stage3A_minus_stage2B_bare_inertia_FRD_kg_m2',inertiaDifference, ...
    'stage3A_nonstructural_position_basic_m',[7.35 0 0], ...
    'stage2B_nonstructural_position_basic_m',[7.35 oldMass.cg_basic_m(2:3)'], ...
    'max_Steiner_absolute_error',max(steinerError),'max_reference_roundtrip_error',transformError, ...
    'full_equilibrium_correction_count',nnz(cases.full_equilibrium_correction), ...
    'weights',opt.weights,'control_policy','same_default_Bryson_LQI_per_case_no_extra_tuning', ...
    'aerodynamic_reference','50 native coefficient rows; sensitivity common wrench mapped back to exact hardware CG', ...
    'nonstructural_mass_kg',4000,'x_ns_m',7.35,'Nastran',0,'Pointwise',0,'Fluent',0,'SSH',0);
summary=morph_screening_json_summary(summary);
writestruct(summary,fullfile(out,'screening_9pt_summary.json'));
end

function I=inertiaFromRow(row,prefix)
v=zeros(1,6); n=0;
for term=["xx","yy","zz","xy","xz","yz"]
    n=n+1; v(n)=row.(prefix+"_I"+term+"_tensor_kg_m2");
end
I=[v(1) v(4) v(5);v(4) v(2) v(6);v(5) v(6) v(3)];
end

function ref=rowReference(row)
ref=struct('sref',row.('Sref (m2)'),'cref',row.('Cref (m)'),'bref',row.('Bref (m)'), ...
    'cg',row{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}','alpha0',row.('alpha0 (rad)'));
end

function values=environment(mach,project)
persistent conditions
if isempty(conditions)
    old=load(fullfile(project,'output','MA37B_Base_knee_backsubstitution','results_analysis','knee_backsubstitution_results.mat'),'cases','records');
    conditions=zeros(5,4); j=0;
    for m=[.6 1.4 4 8 12]
        j=j+1; ix=find(old.cases.source=="Native_Fluent_exact_structure" & old.cases.Mach==m,1);
        P=old.records{ix}.P; conditions(j,:)=[m P.rho P.soundSpeed P.speed0];
    end
end
values=conditions(conditions(:,1)==mach,2:4);
end
