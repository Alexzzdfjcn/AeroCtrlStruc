function d = morph_ch3_data(options)
%MORPH_CH3_DATA Read-only, identity-checked inputs and exact common references.
o=morph_ch3_options(options); addpath(fullfile(o.project_dir,'matlab/rigid6dof'));
c=readtable(o.cbaero_csv,'VariableNamingRule','preserve','TextType','string');
h=readtable(o.mass_csv,'VariableNamingRule','preserve','TextType','string');
f=readtable(o.fluent_csv,'VariableNamingRule','preserve','TextType','string');
h=sortrows(h,'id'); ids=(0:60)'; machs=[.6 1.4 4 8 12];
assert(isequal(h.id,ids) && height(c)==305 && height(f)==80,'MorphCh3:Counts','Expected 61/305/80 input rows.');
bare_mass_kg=h.bare_mass_kg(1);
assert(isfinite(bare_mass_kg) && bare_mass_kg>0 && all(abs(h.bare_mass_kg-bare_mass_kg)<1e-6), ...
    'MorphCh3:Mass','All 61 bare masses must agree within 1e-6 kg.');
if isfinite(o.expected_bare_mass_kg)
    assert(abs(bare_mass_kg-o.expected_bare_mass_kg)<1e-5,'MorphCh3:Mass','Expected bare mass mismatch.');
end
fit=[0 8 10 17 23 32 40 43 45 47 52 54]; val=[38 55 56 58];
assert(isequal(unique(f.geometry_id)',unique([fit val])),'MorphCh3:Ids','Unexpected Fluent IDs.');
assert(all(lower(string(f.complete_six_states))=="true"),'MorphCh3:States','Both secants are required.');
x=h{:,{'m_wing_SF_deg','m_wing_HL_mm','tail_deg'}};
lowerBound=[-40 0 -25]; upperBound=[40 2500 30]; u=2*(x-lowerBound)./(upperBound-lowerBound)-1;
assert(all(u>=-1-1e-12 & u<=1+1e-12,'all'),'MorphCh3:Domain','Input outside the effective domain.');
targets=["CX0","CZ0","Cm0","CX_alpha","CZ_alpha","Cm_alpha","CY_beta","Cl_beta","Cn_beta", ...
    "CX_delta_e_p15","CZ_delta_e_p15","Cm_delta_e_p15","CY_delta_a","Cl_delta_a","Cn_delta_a", ...
    "CX_delta_e_m15","CZ_delta_e_m15","Cm_delta_e_m15"];
ft=["CX0","CZ0","Cm0","CX_alpha_per_rad","CZ_alpha_per_rad","Cm_alpha_per_rad", ...
    "CY_beta_per_rad","Cl_beta_per_rad","Cn_beta_per_rad","CX_delta_e_per_rad","CZ_delta_e_per_rad", ...
    "Cm_delta_e_per_rad","CY_delta_a_per_rad","Cl_delta_a_per_rad","Cn_delta_a_per_rad", ...
    "CX_delta_e_negative_per_rad","CZ_delta_e_negative_per_rad","Cm_delta_e_negative_per_rad"];
low=zeros(61,90); high=nan(61,90); rawLow=zeros(6,5,2,61,5); rawHigh=nan(size(rawLow));
refs=cell(1,5); roundtrip=0; localRefs=zeros(61,3);
for k=1:5
    base=c(c.id==0 & c.Ma==machs(k),:); assert(height(base)==1);
    refs{k}=struct('sref',base.Sref_m2,'cref',base.Cref_m,'bref',base.Bref_m, ...
        'cg',h{1,{'bare_cg_basic_x_m','bare_cg_basic_y_m','bare_cg_basic_z_m'}}', 'alpha0',base.alpha0_rad);
    for j=1:61
        row=c(c.id==ids(j) & c.Ma==machs(k),:); assert(height(row)==1);
        assert(max(abs(row{1,{'m_wing_SF_deg','m_wing_HL_mm','tail_deg'}}-x(j,:)))<1e-9);
        ref=struct('sref',row.Sref_m2,'cref',row.Cref_m,'bref',row.Bref_m, ...
            'cg',row{1,{'Xref_BASIC_m','Yref_BASIC_m','Zref_BASIC_m'}}','alpha0',row.alpha0_rad);
        if k==1, localRefs(j,:)=[ref.sref ref.cref ref.bref]; end
        assert(max(abs(localRefs(j,:)-[ref.sref ref.cref ref.bref]))<1e-12);
        pair=morph_ch3_coefficients(row{1,targets}); rawLow(:,:,:,j,k)=pair;
        for side=1:2
            pair(:,:,side)=morph_common_reference(pair(:,:,side),ref,refs{k});
            restored=morph_common_reference(pair(:,:,side),refs{k},ref);
            roundtrip=max(roundtrip,max(abs(restored-rawLow(:,:,side,j,k)),[],'all'));
        end
        low(j,(k-1)*18+(1:18))=morph_ch3_coefficients(pair);
        row=f(f.geometry_id==ids(j) & f.mach==machs(k),:);
        if isempty(row), continue; end
        assert(height(row)==1 && isfinite(row.mass_kg) && row.mass_kg>0);
        assert(max(abs([row.sref_m2 row.cref_m row.bref_m]-localRefs(j,:)))<1e-5, ...
            'MorphCh3:Reference','Fluent geometric references differ.');
        assert(max(abs(row{1,{'m_wing_SF_deg','m_wing_HL_mm','tail_deg'}}-x(j,:)))<1e-9);
        ref=struct('sref',row.sref_m2,'cref',row.cref_m,'bref',row.bref_m, ...
            'cg',row{1,{'moment_ref_X_BASIC_m','moment_ref_Y_BASIC_m','moment_ref_Z_BASIC_m'}}','alpha0',deg2rad(row.alpha_ref_deg));
        pair=morph_ch3_coefficients(row{1,ft}); rawHigh(:,:,:,j,k)=pair;
        for side=1:2, pair(:,:,side)=morph_common_reference(pair(:,:,side),ref,refs{k}); end
        high(j,(k-1)*18+(1:18))=morph_ch3_coefficients(pair);
    end
end
assert(all(isfinite(low),'all') && all(isfinite(high([fit val]+1,:)),'all'));
s=load(o.reference_ld_mat,'reference');
assert(isequal(size(s.reference),[1 5]) && all(isfinite(s.reference) & s.reference>0), ...
    'MorphCh3:Reference','reference must be a positive finite 1x5 vector.');
legacy=load(fullfile(o.project_dir,'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat'),'reference');
a=load(fullfile(o.project_dir,'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat'),'cases','records');
environment=zeros(5,3);
for k=1:5
    j=find(a.cases.source=="Native_Fluent_exact_structure" & a.cases.Mach==machs(k),1);
    assert(~isempty(j)); old=a.records{j}.P; environment(k,:)=[old.rho old.soundSpeed old.speed0];
end
cfg=jsondecode(fileread(fullfile(o.project_dir,'project_config_rigid_r1_closed_loop.json')));
cfg.elevator_position_limit_deg=40; cfg.aileron_position_limit_deg=20; cfg.actuator_rate_limit_deg_s=60;
assert(cfg.duration_s==15 && numel(cfg.condition_weights)==5);
geometryNames=["bare_cg_basic_x_m","bare_cg_basic_y_m","bare_cg_basic_z_m", ...
    "bare_Ixx_frd_kg_m2","bare_Iyy_frd_kg_m2","bare_Izz_frd_kg_m2", ...
    "bare_Ixy_frd_kg_m2","bare_Ixz_frd_kg_m2","bare_Iyz_frd_kg_m2","Sref_m2","Cref_m","Bref_m"];
geometry=[h{:,geometryNames(1:9)} localRefs];
facets=convhulln(u); normals=cross(u(facets(:,2),:)-u(facets(:,1),:),u(facets(:,3),:)-u(facets(:,1),:),2);
normals=normals./sqrt(sum(normals.^2,2)); offsets=sum(normals.*u(facets(:,1),:),2);
flip=normals*mean(u,1)'>offsets; normals(flip,:)=-normals(flip,:); offsets(flip)=-offsets(flip);
d=struct('options',o,'ids',ids,'x',x,'u',u,'machs',machs,'fit_ids',fit,'val_ids',val, ...
    'targets',targets,'geometry_names',geometryNames,'low',low,'high',high,'geometry',geometry, ...
    'mass_table',h,'cbaero_table',c,'fluent_table',f,'raw_low',rawLow,'raw_high',rawHigh, ...
    'common',{refs},'lower',lowerBound,'upper',upperBound,'referenceLD',s.reference(:)', ...
    'environment',environment,'cfg',cfg,'hull_normals',normals,'hull_offsets',offsets,'roundtrip_error',roundtrip);
d.legacyReferenceLD=legacy.reference(:)'; d.bare_mass_kg=bare_mass_kg; d.nonstructural_mass_kg=4000;
d.total_mass_kg=bare_mass_kg+4000; d.x_ns_m=o.x_ns_m; d.baseline_thickness_mm=o.baseline_thickness_mm;
end
