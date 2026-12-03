function tests=test_morph_9pt_screening
%TEST_MORPH_9PT_SCREENING Wrench conservation, exact mass, replay and failure records.
tests=functiontests(localfunctions);
end

function setupOnce(t)
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
t.TestData.project=project; t.TestData.originalPath=path;
addpath(fullfile(project,'matlab','rigid6dof'));
t.TestData.cfg=readstruct(fullfile(project,'project_config_rigid_r1_closed_loop.json'));
t.TestData.oldDir=fullfile(project,'output','MA37B_Base_knee_backsubstitution','results_analysis');
data=load(fullfile(project,'output','MA37B_Base_fixed_4d_kriging_optimization','results_analysis','kriging_4d_opt_results.mat'),'cfg','reference');
t.TestData.opt=data.cfg; t.TestData.referenceLD=data.reference;
t.TestData.request=struct('frozen_mat',fullfile(t.TestData.oldDir,'knee_backsubstitution_results.mat'), ...
    'old_mass_json','E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_Knee_Validation/Zero/structure/results_analysis/mass_properties.json');
end

function teardownOnce(t)
path(t.TestData.originalPath);
end

function testFullReferenceConservationAndRoundtrip(t)
source=struct('sref',31,'cref',4,'bref',13,'cg',[16;.3;.8],'alpha0',.12);
target=struct('sref',42,'cref',5,'bref',11,'cg',[14;-.2;.5],'alpha0',.2);
matrix=reshape(linspace(-.7,1.1,30),6,5);
actual=morph_common_reference(matrix,source,target);
for alpha=[-.1 .3]
    c=matrix*[1;alpha-source.alpha0;-.1;.02;.04];
    d=actual*[1;alpha-target.alpha0;-.1;.02;.04];
    force=source.sref*c(1:3);
    moment=source.sref*[source.bref;source.cref;source.bref].*c(4:6);
    arm=diag([-1 1 -1])*(source.cg-target.cg);
    verifyEqual(t,target.sref*d(1:3),force,'AbsTol',1e-12);
    verifyEqual(t,target.sref*[target.bref;target.cref;target.bref].*d(4:6),moment+cross(arm,force),'AbsTol',1e-11);
end
verifyEqual(t,morph_common_reference(actual,target,source),matrix,'AbsTol',1e-14);
verifyEqual(t,morph_common_reference(matrix,source,source),matrix);
end

function testSteinerMatchesAllTenPythonTensors(t)
geometry=readtable(fullfile(t.TestData.project,'output','MA37B_Morph_9pt_Screening','results_analysis','geometry_9pt_mass_inertia.csv'),'TextType','string');
for j=1:height(geometry)
    g=geometry(j,:); mass=struct('mass_kg',g.bare_mass_kg, ...
        'cg_basic_m',g{1,{'bare_cg_basic_x_m','bare_cg_basic_y_m','bare_cg_basic_z_m'}}', ...
        'inertia_body_kg_m2',tensor(g,'bare'));
    [row,P]=fixture(t); P.mass=mass.mass_kg; P.cgBasic=mass.cg_basic_m; P.Ibody=mass.inertia_body_kg_m2;
    row.('mass (kg)')=mass.mass_kg;
    row{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}=mass.cg_basic_m';
    [~,Q]=base_cg_shift_parameters(row,P,mass,struct('mode','conm2','mass_kg',4000,'xyz_basic_m',[7.35 0 0]));
    verifyLessThan(t,max(abs(Q.Ibody-tensor(g,'combined')),[],'all'),1e-8);
    verifyLessThan(t,max(abs(Q.cgBasic-g{1,{'combined_cg_basic_x_m','combined_cg_basic_y_m','combined_cg_basic_z_m'}}')),1e-8);
end
end

function testM00FrozenStage2BHardwareReplay(t)
check=morph_m00_replay(t.TestData.request,t.TestData.cfg,t.TestData.opt,t.TestData.referenceLD);
verifyEqual(t,check.status,'PASS');
verifyLessThan(t,check.max_metric_abs_error,1e-9);
verifyLessThan(t,check.max_hardware_parameter_abs_error,1e-9);
end

function testSummaryWritestructJsonRoundtrip(t)
values=reshape((1:135)/100,5,27);
I=[11 4 -5;4 22 6;-5 6 33];
original=struct('old_2B_hardware_replay',struct('metric_names',"metric_"+(1:27), ...
    'errors_by_Mach',values),'stage3A_minus_stage2B_bare_inertia_FRD_kg_m2',I);
safe=morph_screening_json_summary(original);
file=[tempname(fullfile(t.TestData.project,'tests')) '.json'];
cleanup=onCleanup(@()delete(file));
writestruct(safe,file); actual=readstruct(file);
verifyEqual(t,[actual.old_2B_hardware_replay.errors_by_Mach.Mach]',[.6;1.4;4;8;12]);
verifyEqual(t,string(actual.old_2B_hardware_replay.metric_names(:)),original.old_2B_hardware_replay.metric_names(:));
for k=1:5
    verifyEqual(t,actual.old_2B_hardware_replay.errors_by_Mach(k).metric_errors(:),values(k,:)','AbsTol',1e-14);
end
d=actual.stage3A_minus_stage2B_bare_inertia_FRD_kg_m2;
verifyEqual(t,[d.Ixx d.Ixy d.Ixz;d.Ixy d.Iyy d.Iyz;d.Ixz d.Iyz d.Izz],I);
verifyEqual(t,original.old_2B_hardware_replay.errors_by_Mach,values);
end

function testNonpositiveThrustDoesNotInterruptFollowingCase(t)
[row,P]=fixture(t); cfg=t.TestData.cfg;
cfg.duration_s=.02; cfg.command_times_s=[.002 .006 .012 .016];
bad=row; bad.CX0=100; Q=P; Q.C0(1)=100;
a=morph_screening_case(bad,Q,cfg,t.TestData.opt,t.TestData.referenceLD(3));
b=morph_screening_case(row,P,cfg,t.TestData.opt,t.TestData.referenceLD(3));
verifyFalse(t,a.feasible); verifyLessThan(t,a.strict_1g_thrust_N,0);
verifyEqual(t,a.R1_status,"SKIPPED_NONPOSITIVE_THRUST");
verifyEqual(t,b.R1_status,"SIMULATED"); verifyTrue(t,isfinite(b.J_Ck));
end

function testThreeDimensionalMassOffsetKeepsFullEquilibrium(t)
[row,P,mass]=fixture(t,true); cfg=t.TestData.cfg;
cfg.duration_s=.02; cfg.command_times_s=[.002 .006 .012 .016];
[row,P]=base_cg_shift_parameters(row,P,mass,struct('mode','conm2','mass_kg',4000,'xyz_basic_m',[7.35 0 0]));
r=morph_screening_case(row,P,cfg,t.TestData.opt,t.TestData.referenceLD(3));
verifyEqual(t,r.strict_status,"MATHEMATICAL_TRIM");
verifyLessThan(t,r.acceleration_residual,1e-8); verifyLessThan(t,r.angular_residual,1e-8);
verifyTrue(t,r.full_equilibrium_correction);
end

function [row,P,mass]=fixture(t,bare)
if nargin<2, bare=false; end
old=load(t.TestData.request.frozen_mat,'native','comparison','cases','records');
row=old.native(3,:); values=old.comparison(old.comparison.Mach==4,:);
coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e", ...
    "Cm0","Cm_alpha","Cm_delta_e","CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
row{1,coef}=values.native_Fluent';
ix=find(old.cases.source=="Native_Fluent_exact_structure" & old.cases.Mach==4 & abs(old.cases.x_ns_m-7.35)<1e-12);
prior=old.records{ix}.P;
mass=base_structure_inertia_from_json(t.TestData.request.old_mass_json);
env=array2table([prior.rho prior.soundSpeed prior.speed0],'VariableNames',{'rho (kg/m3)','a (m/s)','V (m/s)'});
P=base_fusion_parameters(row,env,struct('inertiaBodyKgM2',mass.inertia_body_kg_m2));
if ~bare
    [row,P]=base_cg_shift_parameters(row,P,mass,struct('mode','conm2','mass_kg',4000, ...
        'xyz_basic_m',[7.35 mass.cg_basic_m(2:3)']));
end
end

function I=tensor(g,prefix)
v=zeros(1,6); n=0;
for term=["xx","yy","zz","xy","xz","yz"]
    n=n+1; v(n)=g.(prefix+"_I"+term+"_tensor_kg_m2");
end
I=[v(1) v(4) v(5);v(4) v(2) v(6);v(5) v(6) v(3)];
end
