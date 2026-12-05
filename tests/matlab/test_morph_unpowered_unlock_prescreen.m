function tests=test_morph_unpowered_unlock_prescreen
%TEST_MORPH_UNPOWERED_UNLOCK_PRESCREEN Actual read-only anchors and regressions.
tests=functiontests(localfunctions);
end

function setupOnce(t)
project=fileparts(fileparts(fileparts(mfilename('fullpath')))); addpath(fullfile(project,'matlab/rigid6dof'));
out=fullfile(project,'output/MA37B_Morph_unpowered_unlock_prescreen/results_analysis');
t.TestData.models=readtable(fullfile(out,'anchored_piecewise_10pt_coefficients.csv'),'VariableNamingRule','preserve','TextType','string');
t.TestData.geometry=readtable(fullfile(project,'output/MA37B_Morph_9pt_Screening/results_analysis/geometry_9pt_mass_inertia.csv'), ...
    'VariableNamingRule','preserve','TextType','string');
t.TestData.fluent=readtable(fullfile(project,'output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv'), ...
    'VariableNamingRule','preserve','TextType','string');
t.TestData.cfg=jsondecode(fileread(fullfile(project,'project_config_rigid_r1_closed_loop.json')));
t.TestData.source=load(fullfile(project,'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat'),'cases','records');
t.TestData.ref=load(fullfile(project,'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat'),'reference');
t.TestData.old=readtable(fullfile(project,'output/MA37B_Base_unpowered_piecewise_xns_xc_diagnosis/results_analysis/xns_scan_cases.csv'), ...
    'TextType','string','VariableNamingRule','preserve');
end

function env=environment(t,mach)
s=t.TestData.source; j=find(s.cases.source=="Native_Fluent_exact_structure" & s.cases.Mach==mach,1);
P=s.records{j}.P; env=[P.rho P.soundSpeed P.speed0];
end

function testFullWrenchAndAlphaOriginConservation(t)
source=struct('sref',42,'cref',3,'bref',9,'cg',[2;-.2;.4],'alpha0',.11);
target=struct('sref',55,'cref',4,'bref',11,'cg',[3;.3;-.2],'alpha0',.17);
C=reshape(0:29,6,5)/100; D=morph_common_reference(C,source,target);
verifyLessThan(t,max(abs(morph_common_reference(D,target,source)-C),[],'all'),1e-12);
alpha=.2; x=C*[1;alpha-source.alpha0;.07;.04;.05]; y=D*[1;alpha-target.alpha0;.07;.04;.05];
force=source.sref*x(1:3); arm=diag([-1 1 -1])*(source.cg-target.cg);
moment=source.sref*[source.bref;source.cref;source.bref].*x(4:6)+cross(arm,force);
verifyLessThan(t,max(abs([target.sref*y(1:3)-force;target.sref*[target.bref;target.cref;target.bref].*y(4:6)-moment])),1e-10);
end

function testExactM00AnchorsAndMissingNegative(t)
models=t.TestData.models; verifyEqual(t,height(models),200);
coefficients=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e","Cm0","Cm_alpha","Cm_delta_e", ...
    "CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
for j=find(models.case=="M00_ref")'
    r=t.TestData.fluent(t.TestData.fluent.case=="M00_ref" & t.TestData.fluent.Ma==models.Ma(j) & t.TestData.fluent.track==models.track(j),:);
    verifyLessThan(t,max(abs(models{j,coefficients}-r{1,coefficients})),1e-10);
end
missing=models(models.Ma==.6 & models.side=="negative",:);
verifyEqual(t,height(missing),20);
verifyTrue(t,all(missing.coverage_status=="NO_NEGATIVE_SECANT_EXTRAPOLATED"));
end

function testAllTenSteinerAndZeroContinuity(t)
geometry=t.TestData.geometry;
for name=geometry.case'
    h=geometry(geometry.case==name,:);
    for mach=[.6 1.4 4 8 12]
        [P,~,c]=morph_unpowered_prescreen_parameters(t.TestData.models,geometry,environment(t,mach),name,mach,7.35);
        verifyLessThan(t,c.zero_continuity_error,1e-12); verifyLessThan(t,c.reference_roundtrip_error,1e-12);
        v=h{1,{'combined_Ixx_tensor_kg_m2','combined_Iyy_tensor_kg_m2','combined_Izz_tensor_kg_m2', ...
            'combined_Ixy_tensor_kg_m2','combined_Ixz_tensor_kg_m2','combined_Iyz_tensor_kg_m2'}};
        I=[v(1) v(4) v(5);v(4) v(2) v(6);v(5) v(6) v(3)];
        verifyLessThan(t,max(abs(P.Ibody-I),[],'all'),1e-8);
        verifyEqual(t,P.mass,h.combined_mass_kg,'AbsTol',1e-8);
        verifyEqual(t,P.cgBasic,h{1,{'combined_cg_basic_x_m','combined_cg_basic_y_m','combined_cg_basic_z_m'}}','AbsTol',1e-8);
    end
end
end

function testM00AllThirtySixStations(t)
old=t.TestData.old; fields={'trim_elevator_deg','trim_alpha_deg','SM','Cn_beta_dynamic','LD'};
for j=1:height(old)
    k=find([.6 1.4 4 8 12]==old.Mach(j),1);
    r=morph_unpowered_prescreen_case(t.TestData.models,t.TestData.geometry,environment(t,old.Mach(j)), ...
        "M00_ref",old.Mach(j),old.x_ns_m(j),t.TestData.cfg,t.TestData.ref.reference(k));
    current=struct2table(r);
    verifyLessThan(t,max(abs(current{1,fields}-old{j,fields})),1e-10);
    verifyEqual(t,r.unpowered_trim,"CONVERGED"); verifyLessThan(t,r.scaled_trim_residual,1e-12); verifyLessThan(t,r.rhs_residual,1e-8);
end
end

function testNewMorphBTTAndOldParameterRegression(t)
for x=[7.35 8.839]
    for name=["M00_ref","M01_center"]
        [r,P,trim]=morph_unpowered_prescreen_case(t.TestData.models,t.TestData.geometry,environment(t,4),name,4,x,t.TestData.cfg,t.TestData.ref.reference(3));
        verifyEqual(t,r.unpowered_trim,"CONVERGED");
        d=unpowered_btt_lqi_design(P,trim,t.TestData.cfg);
        verifyEqual(t,d.controllabilityRank,8); verifyLessThan(t,d.careRelativeResidual,1e-7); verifyLessThan(t,d.jacobianRelativeDifference,1e-6);
        verifySize(t,d.Acl12,[12 12]); verifySize(t,d.K,[2 8]);
        if name=="M00_ref"
            [oldP,rows]=piecewise_diagnosis_parameters(t.TestData.fluent,t.TestData.geometry,environment(t,4),name,4,x);
            oldP.nz=1; oldTrim=unpowered_btt_trim(oldP,rows,t.TestData.cfg);
            verifyEqual(t,P.Ibody,oldP.Ibody,'AbsTol',1e-12); verifyEqual(t,P.C0,oldP.C0,'AbsTol',1e-12);
            verifyEqual(t,trim.x,oldTrim.x,'AbsTol',1e-12); verifyEqual(t,trim.u,oldTrim.u,'AbsTol',1e-12);
        end
    end
end
end

function testCompleteTwoLevelFactorialReconstruction(t)
g=t.TestData.geometry; corners=g(str2double(extractBetween(g.case,2,3))>=2,:); responses=zeros(8,1);
for j=1:8
    r=morph_unpowered_prescreen_case(t.TestData.models,g,environment(t,4),corners.case(j),4,7.35,t.TestData.cfg,t.TestData.ref.reference(3));
    responses(j)=r.trim_elevator_deg;
end
f=corners{:,{'m_wing_SF_deg','m_wing_HL_mm','tail_deg'}};
z=2*(f-min(f))./(max(f)-min(f))-1;
X=[ones(8,1),z,z(:,1).*z(:,2),z(:,1).*z(:,3),z(:,2).*z(:,3),prod(z,2)];
verifyEqual(t,X'*X,8*eye(8),'AbsTol',1e-12);
b=X'*responses/8; verifyLessThan(t,max(abs(X*b-responses)),1e-10);
verifyEqual(t,2*b(2),mean(responses(z(:,1)==1))-mean(responses(z(:,1)==-1)),'AbsTol',1e-10);
end
