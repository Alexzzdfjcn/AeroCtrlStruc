function tests=test_knee_backsubstitution
% Synthetic short-time integration in an isolated miniature project.
tests=functiontests(localfunctions);
end

function setupOnce(t)
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
folder=tempname(fullfile(project,'tests')); mkdir(folder);
t.TestData.folder=folder; t.TestData.originalPath=path;
source=fullfile(project,'output','MA37B_Base_fixed_4d_kriging_optimization','results_analysis','kriging_4d_opt_results.mat');
fusion=fullfile(project,'output','MA37B_Base_5Mach_multifidelity','results_analysis','fusion_models.mat');
optDir=fullfile(folder,'output','MA37B_Base_fixed_4d_kriging_optimization','results_analysis'); mkdir(optDir);
fusionDir=fullfile(folder,'output','MA37B_Base_5Mach_multifidelity','results_analysis'); mkdir(fusionDir);
copyfile(source,optDir); copyfile(fusion,fusionDir);
copyfile(fullfile(project,'output','MA37B_Base_5Mach_multifidelity','results_analysis','predictions_and_residuals.csv'),fusionDir);
codeDir=fullfile(folder,'matlab','rigid6dof'); mkdir(codeDir);
copyfile(fullfile(project,'matlab','rigid6dof','run_knee_backsubstitution_eval.m'),codeDir);
mkdir(fullfile(codeDir,'private'));
copyfile(fullfile(project,'matlab','rigid6dof','private','base_fixed_4d_evaluate.m'),fullfile(codeDir,'private'));
mkdir(fullfile(folder,'matlab','ma37b_multifidelity'));
copyfile(fullfile(project,'matlab','ma37b_multifidelity','ma37b_predict_correction.m'),fullfile(folder,'matlab','ma37b_multifidelity'));
cfg=readstruct(fullfile(project,'project_config_rigid_r1_closed_loop.json'));
cfg.duration_s=.02; cfg.command_times_s=[.002 .006 .012 .016];
writestruct(cfg,fullfile(folder,'project_config_rigid_r1_closed_loop.json'));
s=load(source,'data','models','representatives'); f=load(fusion,'models');
x=[-521.6359493701269 16.90827800412832 -321.7924703273953 7.8816379661041145];
y=zeros(1,87);
for j=1:87, y(j)=universal_kriging_predict(s.models{j},x(1:3)); end
native=sortrows(s.data.source(s.data.source.('外形序号')==55,:),'Ma');
coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e", ...
    "Cm0","Cm_alpha","Cm_delta_e","CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
for k=1:5
    model=f.models{k}; row=model.low_database(model.low_database.geometry_id==55,:);
    for j=1:15
        key=coef(j); if contains(key,'_'), key=key+"_per_rad"; end
        native.(coef(j))(k)=row.(key);
    end
    native.('alpha0 (rad)')(k)=deg2rad(row.alpha_ref_deg);
    native.('alpha_trim (deg)')(k)=row.alpha_ref_deg;
end
native{:,{'Lhead','Hbody','Wbody'}}=repmat(x(1:3),5,1);
native.('外形序号')(:)=61;
native{:,{'mass (kg)','Xref_A (m)','Yref_A (m)','Zref_A (m)','Sref (m2)','Cref (m)','Bref (m)'}}=repmat([y(1) y(2) 0 y(3) y(4:6)],5,1);
book=fullfile(folder,'synthetic_native.xlsx');
writetable(native,book,'Sheet','模型系数','UseExcel',false);
I=[y(7) y(10) y(11);y(10) y(8) y(12);y(11) y(12) y(9)]; T=diag([-1 1 -1]); B=T*I*T;
mass=struct('mass_kg',y(1),'cg_m',[y(2) 0 y(3)], ...
    'inertia_cg_components_kg_m2',[B(1,1) B(2,2) B(3,3) -B(1,2) -B(1,3) -B(2,3)]);
massFile=fullfile(folder,'synthetic_mass.json'); writestruct(mass,massFile);
out=fullfile(folder,'output','MA37B_Base_knee_backsubstitution','results_analysis'); mkdir(out);
positions=[7.35 x(4)]; newX=s.representatives{end}.x;
if all(abs(newX(4)-positions)>1e-4), positions(end+1)=newX(4); end
request=struct('native_workbook',book,'mass_json',massFile,'fluent_coefficients','','freeze_xns_m',[], ...
    'physical_geometry_mm',x(1:3),'x_ns_m',positions);
requestFile=fullfile(folder,'synthetic_request.json'); writestruct(request,requestFile);
clear run_knee_backsubstitution_eval
addpath(codeDir,'-begin');
t.TestData.request=request; t.TestData.requestFile=requestFile; t.TestData.out=out;
t.TestData.coef=coef;
t.TestData.positions=positions; t.TestData.optimizedX=newX;
t.TestData.conditions=s.data.env(:,1:3);
t.TestData.highCoefficients=zeros(5,15);
for k=1:5
    c=y(12+(k-1)*15+(1:15));
    c([1 4 7])=c([1 4 7])+c([2 5 8])*(native.('alpha0 (rad)')(k)-s.data.alpha(k));
    t.TestData.highCoefficients(k,:)=c;
end
end

function teardownOnce(t)
path(t.TestData.originalPath); clear run_knee_backsubstitution_eval
folder=char(java.io.File(t.TestData.folder).getCanonicalPath());
testsRoot=char(java.io.File(fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))),'tests')).getCanonicalPath());
assert(strcmpi(fileparts(folder),testsRoot) && ~strcmpi(folder,testsRoot));
if isfolder(folder), rmdir(folder,'s'); end
end

function testStage2ASyntheticReplay(t)
writestruct(t.TestData.request,t.TestData.requestFile);
summary=run_knee_backsubstitution_eval(t.TestData.requestFile);
verifyEqual(t,string(summary.status),"STAGE2A_LOCAL_REPLAY_COMPLETE");
verifyEqual(t,summary.nastran_calls,0); verifyEqual(t,summary.R1_trials,40*numel(t.TestData.positions));
verifyEqual(t,summary.optimized_x,t.TestData.optimizedX,'AbsTol',1e-12);
verifyEqual(t,summary.physical_geometry_mm,t.TestData.request.physical_geometry_mm,'AbsTol',1e-12);
errors=readtable(fullfile(t.TestData.out,'structure_exact_kriging.csv'));
verifyLessThan(t,max(errors.absolute_error),1e-8);
cases=readtable(fullfile(t.TestData.out,'sixdof_R1_by_condition.csv'));
verifyEqual(t,height(cases),20*numel(t.TestData.positions));
verifyEqual(t,sort(unique(cases.x_ns_m)),sort(t.TestData.positions(:)),'AbsTol',1e-12);
verifyLessThan(t,max(cases.acceleration_residual),1e-8);
verifyFalse(t,isfile(fullfile(t.TestData.out,'x_b_star.json')));
end

function request=stage2BRequest(t)
native=readtable(t.TestData.request.native_workbook,'Sheet','模型系数','VariableNamingRule','preserve','TextType','string','UseExcel',false);
high=table(native.Ma,61*ones(5,1),true(5,1),native.Lhead,native.Hbody,native.Wbody, ...
    native.('alpha_trim (deg)'),native.('mass (kg)'), ...
    'VariableNames',{'mach','geometry_id','complete_five_states','lhead_mm','hbody_mm','wbody_mm','alpha_ref_deg','mass_kg'});
for state=["REF","ALPHA_p5","BETA_p5","DE_p15","DA_p10"]
    high.(state+"_status")=repmat("ITERATION_LIMIT_SAVED",5,1);
end
for j=1:15
    name=t.TestData.coef(j);
    key=name; if contains(key,'_'), key=key+"_per_rad"; end
    high.(key)=t.TestData.highCoefficients(:,j);
end
request=t.TestData.request;
request.fluent_coefficients=fullfile(t.TestData.folder,'synthetic_model_coefficients.csv');
writetable(high,request.fluent_coefficients);
end

function testStage2BCompleteSavedSet(t)
request=stage2BRequest(t);
writestruct(request,t.TestData.requestFile);
summary=run_knee_backsubstitution_eval(t.TestData.requestFile);
verifyEqual(t,string(summary.status),"STAGE2B_HIGH_FIDELITY_REPLAY_COMPLETE");
verifyEqual(t,summary.R1_trials,50*numel(t.TestData.positions));
verifyEqual(t,height(readtable(fullfile(t.TestData.out,'aero_Fluent_validation.csv'))),75);
shift=readtable(fullfile(t.TestData.out,'optimization_geometry_shift.csv'));
verifyEqual(t,shift.NSGA2_Knee_new,t.TestData.optimizedX','AbsTol',1e-12);
verifyEqual(t,height(readtable(fullfile(t.TestData.out,'optimization_prediction_comparison.csv'))),3);
verifyFalse(t,isfile(fullfile(t.TestData.out,'x_b_star.json')));
end

function testStage2BFreezeWriteAndReadBack(t)
request=stage2BRequest(t); request.freeze_xns_m=7.35;
writestruct(request,t.TestData.requestFile);
summary=run_knee_backsubstitution_eval(t.TestData.requestFile);
freezeFile=fullfile(t.TestData.out,'x_b_star.json');
assertTrue(t,isfile(freezeFile)); addTeardown(t,@()delete(freezeFile));
freeze=readstruct(freezeFile);
verifyEqual(t,string(freeze.status),"ADOPTED_DISCRETE_BASELINE");
verifyEqual(t,freeze.x_ns_m,7.35);
verifyEqual(t,numel(freeze.conditions),5); verifySize(t,freeze.conditions,[1 5]);
verifyEqual(t,fieldnames(freeze.conditions),{'height_km';'mach';'load_factor'});
verifyEqual(t,[[freeze.conditions.height_km]' [freeze.conditions.mach]' ...
    [freeze.conditions.load_factor]'],t.TestData.conditions);
verifyEqual(t,string(summary.freeze_status),"FROZEN_AFTER_NATIVE_FLUENT_AND_EXISTING_CRITERIA");
savedSummary=readstruct(fullfile(t.TestData.out,'matlab_evaluation_summary.json'));
verifyEqual(t,string(savedSummary.freeze_status),string(summary.freeze_status));
roundtripFile=fullfile(t.TestData.folder,'synthetic_frozen_roundtrip.json');
writestruct(freeze,roundtripFile);
verifyEqual(t,readstruct(roundtripFile),freeze);
verifyEqual(t,jsondecode(fileread(roundtripFile)),jsondecode(fileread(freezeFile)));
end

function testPhysicalGeometryIdentityCannotFollowNewOptimization(t)
request=t.TestData.request; request.physical_geometry_mm(1)=request.physical_geometry_mm(1)+1;
writestruct(request,t.TestData.requestFile);
verifyError(t,@()run_knee_backsubstitution_eval(t.TestData.requestFile),'Knee:PhysicalGeometry');
end
