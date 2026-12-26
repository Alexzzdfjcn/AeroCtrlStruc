function tests=test_ch5_v2_eval
% Offline scheduling, scaling, frozen-controller replay and physical model smoke.
tests=functiontests(localfunctions);
end

function setupOnce(testCase)
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
testCase.TestData.root=root;
testCase.TestData.config=fullfile(root,'project_config_ch5_rt_ase_v2.json');
testCase.TestData.oldPath=path;
addpath(fullfile(root,'matlab/ch5_rt_ase'));
addpath(fullfile(root,'tests/matlab/fixtures'));
testCase.TestData.tmp=tempname;
mkdir(testCase.TestData.tmp);
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
rmdir(testCase.TestData.tmp,'s');
end

function manifest=empty_manifest(stage)
manifest=struct('schema','ch5_v2_eval_input_v1','stage',stage,'cases',[]);
end

function testMetricsDefaultMatchesFrozenCh34BitForBit(testCase)
state=rng; cleanup=onCleanup(@() rng(state)); rng(512);
design=struct('sigma',-1,'GM_dB',[10 11 12],'PM_deg',[50 60 70],'margin_pass',true);
for j=1:50
    stats=rand(2,18); stats(:,11)=0; stats(:,12)=1;
    if j==1, stats(2,13)=Inf; end
    if j==2, stats(1,10)=NaN; end
    verifyTrue(testCase,isequaln(rtm_metrics(stats,design,1.5),rtm_metrics_ch34_frozen(stats,design,1.5)));
    for mach=[.6 1.4 4 8 12]
        expected=rtm_metrics_ch34_frozen(stats,design,1.5,mach);
        actual=rtm_metrics(stats,design,1.5,mach);
        verifyTrue(testCase,isequaln(actual,expected));
        for name=string(fieldnames(expected))'
            if isa(expected.(name),'double')
                verifyEqual(testCase,typecast(actual.(name),'uint64'),typecast(expected.(name),'uint64'));
            end
        end
        verifyTrue(testCase,isequaln(actual,rtm_metrics(stats,design,1.5,mach,struct())));
        verifyTrue(testCase,isequaln(actual,rtm_metrics(stats,design,1.5,mach,[])));
    end
end
end

function testMa12OverridePassesWithoutChangingOtherLimits(testCase)
stats=zeros(2,18); stats(:,12)=1; stats(:,13)=2; stats(:,15)=1;
stats(2,13)=4.8; stats(2,10)=1.35;
design=struct('sigma',-1,'GM_dB',[10 10 10],'PM_deg',[60 60 60],'margin_pass',true);
config=jsondecode(fileread(testCase.TestData.config)); opts=config.flight_quality_overrides.ma12;
verifyFalse(testCase,rtm_metrics(stats,design,1.5,12).r1_pass);
verifyTrue(testCase,rtm_metrics(stats,design,1.5,12,opts).r1_pass);
for key=["roll_t90_max_s","roll_beta_peak_max_deg"]
    verifyFalse(testCase,rtm_metrics(stats,design,1.5,12,rmfield(opts,key)).r1_pass);
end
for mach=[.6 1.4 4 8]
    verifyEqual(testCase,rtm_metrics(stats,design,1.5,mach,opts),rtm_metrics(stats,design,1.5,mach));
end
for column=[14 15 16 18]
    bad=stats;
    if column==14, bad(2,column)=2.01; end
    if column==15, bad(2,column)=1.016; end
    if column==16, bad(2,column)=.00051; end
    if column==18, bad(2,column)=.016; end
    verifyFalse(testCase,rtm_metrics(bad,design,1.5,12,opts).r1_pass);
end
end

function testMergePreservesNullScalarsAndEmptyLists(testCase)
cases=struct('case_id',{'fixture','fixture'},'mach',{.6,12}); rows={}; fresh={};
for layer=["T177_2024T3","r_E_robustness"]
    for zeta=[0 .01]
        row=struct('case_id','fixture','mach',.6,'controller','C5a','thermal_profile',layer, ...
            'zeta_s',zeta,'command_shape','pulse','metric',NaN,'failed_gates',{{}});
        rows{end+1}=row; row.mach=12; fresh{end+1}=row; %#ok<AGROW>
    end
end
existing=jsondecode(jsonencode(struct('rows',{[rows fresh]})));
merged=ch5_rt_v2_merge_rows(existing,fresh,cases,2,"C5a",false);
encoded=jsonencode(merged,ConvertInfAndNaN=true);
verifyEqual(testCase,count(encoded,'"metric":null'),8);
verifyEqual(testCase,count(encoded,'"failed_gates":[]'),8);
end

function testThermalContractAndPulseTiming(testCase)
s=run_ch5_rt_v2_eval(testCase.TestData.config,empty_manifest('d1-d2'),ContractOnly=true);
verifyEqual(testCase,s.status,'CONTRACT_ONLY');
verifyEqual(testCase,s.controllers,["C1","C2","C3","C4","C4p","C5a"]);
verifyEqual(testCase,s.budget,64);
verifyEqual(testCase,[s.thermal_schedule.nominal_E_GPa],[70 70 59.5 59.5 59.5]);
verifyEqual(testCase,[s.thermal_schedule.robustness_E_GPa],[70 70 56 35 35]);
verifyEqual(testCase,[s.thermal_schedule.sigma_allow_MPa], ...
    [233.333333 233.333333 198.333333 198.333333 198.333333]);
verifyEqual(testCase,[s.thermal_schedule.pulse_duration_s],[15 15 15 20 20]);
verifyEqual(testCase,[s.thermal_schedule.step_duration_s],[10 10 10 15 15]);
verifyEqual(testCase,s.thermal_schedule(5).frequency_scale,sqrt(35/59.5),AbsTol=1e-14);
verifyEqual(testCase,s.thermal_schedule(5).wrbm_scale,35/59.5,AbsTol=1e-14);
verifyFalse(testCase,s.complete);
end

function testAppendixAndOptionalControllerAreStageScoped(testCase)
a=run_ch5_rt_v2_eval(testCase.TestData.config,empty_manifest('d3-stage-a'),ContractOnly=true);
b=run_ch5_rt_v2_eval(testCase.TestData.config,empty_manifest('d3-stage-b'),ContractOnly=true,OptionalC5b=true);
verifyEqual(testCase,a.controllers,["C4","C4p","C5a"]);
verifyFalse(testCase,a.appendix);
verifyTrue(testCase,b.appendix);
verifyEqual(testCase,b.controllers,["C4","C4p","C5a","C5b"]);
verifyError(testCase,@() run_ch5_rt_v2_eval(testCase.TestData.config,empty_manifest('d3-stage-a'), ...
    ContractOnly=true,OptionalC5b=true),'Ch5V2:Controller');
end

function testOutputBoundaryBeforeAnyEvaluation(testCase)
legacy=fullfile(testCase.TestData.root,'output/MA37B_RT_Ch5_ASE/forbidden.json');
verifyError(testCase,@() run_ch5_rt_v2_eval(testCase.TestData.config,empty_manifest('d1-d2'),legacy, ...
    ContractOnly=true),'Ch5V2:Output');
escaped=fullfile(testCase.TestData.root,'output/MA37B_RT_Ch5_ASE_v2/../MA37B_RT_Ch5_ASE/bad.json');
verifyError(testCase,@() run_ch5_rt_v2_eval(testCase.TestData.config,empty_manifest('d1-d2'),escaped, ...
    ContractOnly=true),'Ch5V2:Output');
end

function testRejectCoupledAllowableAndLegacySchema(testCase)
c=jsondecode(fileread(testCase.TestData.config));
c.conditions(5).sigma_allow_MPa=116.666667;
file=fullfile(testCase.TestData.tmp,'bad_config.json');
write_json(file,c);
verifyError(testCase,@() run_ch5_rt_v2_eval(file,empty_manifest('d1-d2'),ContractOnly=true),'Ch5V2:Thermal');
c.schema='ch5_rt_ase_m1_v1'; write_json(file,c);
verifyError(testCase,@() run_ch5_rt_v2_eval(file,empty_manifest('d1-d2'),ContractOnly=true),'Ch5V2:Schema');
end

function testDriverFrozenReplayAndSixtyFourCandidateBudget(testCase)
packet=struct('E_GPa',70,'frequency_Hz',(10:21)','wrbm_Nm',100*ones(2,12), ...
    'native_basis_valid',true,'wrbm_native_valid',true);
packetPath=fullfile(testCase.TestData.tmp,'packet.mat');
save(packetPath,'-struct','packet');
stressPath=fullfile(testCase.TestData.tmp,'stress.mat');
stress=struct('TrimVM_by_subcase_Pa',zeros(1,5),'StressTensorMap_E0',zeros(1,3,12));
save(stressPath,'-struct','stress');
item=struct('candidate_id','D3_01','case_id','M00_ref_S','shape','M00_ref_S','mach',12, ...
    'packet_path',packetPath,'stress_path',stressPath,'modal_path','', ...
    'hardware',struct('bare_mass_kg',30584,'x_w_m',6.6136));
manifest=empty_manifest('d1-d2'); manifest.cases=item;
summary=run_ch5_rt_v2_eval(testCase.TestData.config,manifest, ...
    Evaluator=@analytic_test_evaluator,ReferenceBuilder=@fixture_reference);
verifyEqual(testCase,numel(summary.rows),6*2*2);
verifyFalse(testCase,summary.complete);
records=[summary.rows{:}];
verifyTrue(testCase,all(string({records.command_shape})=="pulse"));
verifyEqual(testCase,unique([records.sigma_allow_MPa]),198.333333);
verifyEqual(testCase,[records.maneuver_tip_rms_m],.1*ones(1,24));
verifyEqual(testCase,[records.gm_min_dB],10*ones(1,24));
verifyEqual(testCase,[records.pm_min_deg],60*ones(1,24));
verifyEqual(testCase,[records.L_peak_el_dB],-10*ones(1,24));
verifyTrue(testCase,all(isnan([records.stress_ratio])));
for label=["C1","C2","C3","C4","C4p","C5a"]
    own=records(string({records.controller})==label);
    verifyEqual(testCase,numel(own),4);
    for j=2:4
        verifyEqual(testCase,own(j).weights,own(1).weights);
        verifyEqual(testCase,own(j).filter_parameters,own(1).filter_parameters);
        verifyTrue(testCase,own(j).controller_reused);
    end
    if any(label==["C1","C2"])
        verifyEqual(testCase,[own.tuning_candidates],zeros(1,4));
    else
        verifyEqual(testCase,[own.tuning_candidates],64*ones(1,4));
    end
    verifyEqual(testCase,own(1).frequency_Hz,(10:21)*sqrt(.85),AbsTol=1e-12);
    verifyEqual(testCase,own(3).frequency_Hz,(10:21)*sqrt(.5),AbsTol=1e-12);
end
end

function reference=fixture_reference(config,item)
k=find([config.conditions.mach]==item.mach);
reference=struct('condition',config.conditions(k),'weights',ones(1,8),'K_A_mach',1.1, ...
    'rigid',struct('trim_x',zeros(6,1),'trim_deg',zeros(3,1)));
end

function res=analytic_test_evaluator(ref,packet,~,weights,filter,zeta,~,varargin)
% This seam checks data flow; it never labels a synthetic plant as native.
assert(any(abs(ref.condition.sigma_allow_MPa-[233.333333 198.333333])<1e-10));
assert(abs(packet.wrbm_Nm(1,1)-100*ref.condition.E_GPa/70)<1e-12);
assert(any(zeta==[0 .01]));
assert(strcmp(varargin{end-1},'CommandShape') && any(varargin{end}==["pulse","step"]));
res=struct('pass',true,'score',sum(log10(weights).^2)+sum(filter.^2)/100, ...
    'sigma_max',-1,'GM_dB',[10 10 10],'PM_deg',[60 60 60], ...
    'L_peak_el_dB',-10,'failed_gates',{{}},'J_C',.2, ...
    'maneuver',struct('tip_rms_m',.1), ...
    'gust',struct('tip_rms_m',[.1 .1],'wrbm_rms_Nm',[100 100]));
end

function testFullStageARankingAndStageBStepAppendix(testCase)
tmp=testCase.TestData.tmp;
config=jsondecode(fileread(testCase.TestData.config));
config.m2_output_dir=fullfile(tmp,'inheritance');
folder=fullfile(config.m2_output_dir,'results_analysis'); mkdir(folder);
write_json(fullfile(folder,'eval.json'),struct('complete',true, ...
    'normalization',struct('w_ref_m',ones(1,5),'M_ref_Nm',100*ones(1,5))));
cfg=fullfile(tmp,'screening_config.json'); write_json(cfg,config);
packet=struct('E_GPa',70,'frequency_Hz',(10:21)','wrbm_Nm',100*ones(2,12), ...
    'native_basis_valid',true,'wrbm_native_valid',true);
packetPath=fullfile(tmp,'screening_packet.mat'); save(packetPath,'-struct','packet');
stressPath=fullfile(tmp,'screening_stress.mat');
stress=struct('TrimVM_by_subcase_Pa',zeros(1,5),'StressTensorMap_E0',zeros(1,3,12));
save(stressPath,'-struct','stress');
for stage=["d3-stage-a","d3-stage-b"]
    manifest=empty_manifest(stage); cases={};
    count=12; shapes="M00_ref_S";
    if stage=="d3-stage-b", count=2; shapes=["M00_ref_S","PF_S_star"]; end
    for candidate=1:count
        hardware=config.hardware.candidates(candidate);
        for shape=shapes
            for mach=[.6 1.4 4 8 12]
                cases{end+1}=struct('candidate_id',hardware.id, ...
                    'case_id',string(hardware.id)+"_"+shape,'shape',shape,'mach',mach, ...
                    'packet_path',packetPath,'stress_path',stressPath,'modal_path','', ...
                    'hardware',struct('bare_mass_kg',30584+candidate,'x_w_m',hardware.x_w_m)); %#ok<AGROW>
            end
        end
    end
    manifest.cases=[cases{:}];
    summary=run_ch5_rt_v2_eval(cfg,manifest,Evaluator=@analytic_test_evaluator,ReferenceBuilder=@fixture_reference);
    verifyTrue(testCase,summary.complete);
    verifyEqual(testCase,numel(summary.ranking),count);
    verifyEqual(testCase,[summary.ranking.nominal_feasible_count],5*ones(1,count));
    verifyEqual(testCase,[summary.ranking.robustness_stable_feasible_count],5*ones(1,count));
    verifyEqual(testCase,[summary.ranking.sensitivity_feasible_count],5*ones(1,count));
    verifyEqual(testCase,[summary.ranking.J_S_D],.37*ones(1,count),AbsTol=1e-12);
    verifyEqual(testCase,[summary.ranking.J_C],.2*ones(1,count),AbsTol=1e-12);
    data=[summary.rows{:}];
    if stage=="d3-stage-b"
        verifyTrue(testCase,any(string({data.command_shape})=="step"));
        verifyTrue(testCase,all([data(string({data.command_shape})=="step").controller_reused]));
        verifyEqual(testCase,summary.ranking(1).K_A_by_geometry.M00_ref_S,1.1,AbsTol=1e-12);
        verifyEqual(testCase,summary.ranking(1).K_A_by_geometry.PF_S_star,1.1,AbsTol=1e-12);
    else
        verifyFalse(testCase,any(string({data.command_shape})=="step"));
    end
    parent=fullfile(testCase.TestData.root,'output/MA37B_RT_Ch5_ASE_v2/results_analysis');
    folder=tempname(parent); mkdir(folder); cleanup=onCleanup(@() rmdir(folder,'s'));
    output=fullfile(folder,'eval.json'); write_json(output,summary);
    before=jsondecode(fileread(output));
    selected=find([manifest.cases.mach]==12);
    merged=run_ch5_rt_v2_eval(cfg,manifest,output,CaseIndices=selected,MergeExistingOutput=true, ...
        Evaluator=@ma12_only_evaluator,ReferenceBuilder=@fixture_reference);
    verifyTrue(testCase,merged.complete);
    verifyEqual(testCase,[merged.ranking.J_C],.24*ones(1,count),AbsTol=1e-12);
    after=jsondecode(fileread(output));
    verifyEqual(testCase,after.rows([after.rows.mach]~=12),before.rows([before.rows.mach]~=12));
    verifyEqual(testCase,numel(after.rows),numel(before.rows));
    expectedKeys=string({manifest.cases.case_id})+"@"+string([manifest.cases.mach]);
    actualKeys=string({after.rows.case_id})+"@"+string([after.rows.mach]);
    verifyEqual(testCase,unique(actualKeys,'stable'),expectedKeys);
    clear cleanup
end
end

function testD2BackfillsEveryFiniteRowAfterFreezingNormalization(testCase)
config=jsondecode(fileread(testCase.TestData.config));
[manifest,packetPath,stressPath]=d2_regression_fixture(testCase);
summary=run_ch5_rt_v2_eval(testCase.TestData.config,manifest, ...
    Evaluator=@diagnostic_evaluator,ReferenceBuilder=@fixture_reference);
verifyTrue(testCase,summary.complete);
data=[summary.rows{:}];
verifyEqual(testCase,numel(data),360);
verifyTrue(testCase,all(isfinite([data.J_S_D])));
factors=[config.conditions.mach].*70./[config.conditions.E_nominal_GPa];
verifyEqual(testCase,summary.normalization.w_ref_m,.1*factors,AbsTol=1e-12);
verifyEqual(testCase,summary.normalization.M_ref_Nm,100*factors,AbsTol=1e-10);
verifyEqual(testCase,[data.gm_min_dB],8*ones(1,360));
verifyEqual(testCase,[data.pm_min_deg],55*ones(1,360));
verifyEqual(testCase,[data.L_peak_el_dB],-9*ones(1,360));
verifyEqual(testCase,[data.stress_ratio],.65*ones(1,360));
for row=data
    k=find([config.conditions.mach]==row.mach);
    expected=config.objective.omega_m*row.maneuver_tip_rms_m/summary.normalization.w_ref_m(k)+ ...
        config.objective.omega_g*(config.objective.gamma_M*row.reference_wrbm_rms_Nm/summary.normalization.M_ref_Nm(k)+ ...
        config.objective.gamma_w*row.reference_tip_rms_m/summary.normalization.w_ref_m(k));
    verifyEqual(testCase,row.J_S_D,expected,AbsTol=1e-12);
    verifyEqual(testCase,row.J_S_D,1.4*config.conditions(k).E_nominal_GPa/row.E_GPa,AbsTol=1e-12);
end
minimal=manifest; minimal.cases=manifest.cases(1);
minimal.cases.packet_path=packetPath; minimal.cases.stress_path=stressPath;
summary=run_ch5_rt_v2_eval(testCase.TestData.config,minimal, ...
    Evaluator=@missing_diagnostic_evaluator,ReferenceBuilder=@fixture_reference);
data=[summary.rows{:}];
for key=["maneuver_tip_rms_m","gm_min_dB","pm_min_deg","L_peak_el_dB","stress_ratio","J_S_D"]
    verifyTrue(testCase,all(isnan([data.(key)])));
end
end

function [manifest,packetPath,stressPath]=d2_regression_fixture(testCase)
packet=struct('E_GPa',70,'frequency_Hz',(10:21)','wrbm_Nm',100*ones(2,12), ...
    'native_basis_valid',true,'wrbm_native_valid',true);
packetPath=fullfile(testCase.TestData.tmp,'d2_packet.mat'); save(packetPath,'-struct','packet');
stress=struct('TrimVM_by_subcase_Pa',zeros(1,5),'StressTensorMap_E0',zeros(1,3,12));
stressPath=fullfile(testCase.TestData.tmp,'d2_stress.mat'); save(stressPath,'-struct','stress');
cases={};
for mach=[.6 1.4 4 8 12]
    tag=replace(sprintf('%.1f',mach),'.','p');
    for shape=["M00_ref_S","PF_S_star","PM_S_star_Ma"+tag]
        cases{end+1}=struct('candidate_id','D3_01','case_id',shape,'shape',shape,'mach',mach, ...
            'packet_path',packetPath,'stress_path',stressPath,'modal_path','', ...
            'hardware',struct('bare_mass_kg',30584,'x_w_m',6.6136)); %#ok<AGROW>
    end
end
manifest=empty_manifest('d1-d2'); manifest.cases=[cases{:}];
end

function res=diagnostic_evaluator(varargin)
res=analytic_test_evaluator(varargin{:});
ref=varargin{1}; factor=ref.condition.mach*70/ref.condition.E_GPa;
res.GM_dB=[12 8 10]; res.PM_deg=[70 55 60]; res.L_peak_el_dB=-9;
res.maneuver.tip_rms_m=.2*factor;
res.gust=struct('tip_rms_m',[.09 .1]*factor,'wrbm_rms_Nm',[99 100]*factor,'stress_ratio',.65);
end

function res=missing_diagnostic_evaluator(varargin)
res=analytic_test_evaluator(varargin{:});
res=rmfield(res,{'GM_dB','PM_deg','L_peak_el_dB','maneuver','gust'});
end

function res=ma12_only_evaluator(varargin)
ref=varargin{1}; assert(ref.condition.mach==12,'Only Ma12 may be evaluated.');
res=analytic_test_evaluator(varargin{:}); res.J_C=.4;
res.maneuver.tip_rms_m=.2;
end

function testMa12MergePreservesD2ScalesAndUnchangedRecords(testCase)
[manifest,~,~]=d2_regression_fixture(testCase);
summary=run_ch5_rt_v2_eval(testCase.TestData.config,manifest, ...
    Evaluator=@diagnostic_evaluator,ReferenceBuilder=@fixture_reference);
parent=fullfile(testCase.TestData.root,'output/MA37B_RT_Ch5_ASE_v2/results_analysis');
folder=tempname(parent); mkdir(folder); cleanup=onCleanup(@() rmdir(folder,'s'));
output=fullfile(folder,'eval.json'); write_json(output,summary);
before=jsondecode(fileread(output)); selected=find([manifest.cases.mach]==12);
merged=run_ch5_rt_v2_eval(testCase.TestData.config,manifest,output, ...
    CaseIndices=selected,MergeExistingOutput=true,Evaluator=@ma12_only_evaluator,ReferenceBuilder=@fixture_reference);
verifyTrue(testCase,merged.complete); verifyEqual(testCase,merged.normalization,before.normalization);
verifyEqual(testCase,typecast(merged.normalization.w_ref_m(:),'uint64'),typecast(before.normalization.w_ref_m(:),'uint64'));
verifyEqual(testCase,typecast(merged.normalization.M_ref_Nm(:),'uint64'),typecast(before.normalization.M_ref_Nm(:),'uint64'));
after=jsondecode(fileread(output));
verifyEqual(testCase,after.rows([after.rows.mach]~=12),before.rows([before.rows.mach]~=12));
data=[merged.rows{:}]; verifyTrue(testCase,all(isfinite([data.J_S_D])));
verifyEqual(testCase,[data([data.mach]==12).J_C],.4*ones(1,72));
bad=before; bad.rows(1)=[]; write_json(output,bad); contents=fileread(output);
verifyError(testCase,@() run_ch5_rt_v2_eval(testCase.TestData.config,manifest,output, ...
    CaseIndices=selected,MergeExistingOutput=true,Evaluator=@ma12_only_evaluator, ...
    ReferenceBuilder=@fixture_reference),'Ch5V2:Merge');
verifyEqual(testCase,fileread(output),contents);
bad=before; bad.normalization.w_ref_m(5)=0; write_json(output,bad);
verifyError(testCase,@() run_ch5_rt_v2_eval(testCase.TestData.config,manifest,output, ...
    CaseIndices=selected,MergeExistingOutput=true,Evaluator=@ma12_only_evaluator, ...
    ReferenceBuilder=@fixture_reference),'Ch5V2:Normalization');
end

function testCaseCheckpointsResumeAndInvalidateOnInputChange(testCase)
[manifest,packetPath,~]=d2_regression_fixture(testCase);

parent=fullfile(testCase.TestData.root,'output/MA37B_RT_Ch5_ASE_v2/results_analysis');
folder=tempname(parent);
canonical=string(java.io.File(folder).getCanonicalPath());
verifyTrue(testCase,startsWith(canonical,string(java.io.File(parent).getCanonicalPath())+filesep));
mkdir(folder);
cleanup=onCleanup(@() rmdir(folder,'s'));
output=fullfile(folder,'eval.json');
first=run_ch5_rt_v2_eval(testCase.TestData.config,manifest,output,CaseIndices=[1 2], ...
    Evaluator=@diagnostic_evaluator,ReferenceBuilder=@fixture_reference);
checkpoint=fullfile(folder,'eval_case_001.mat');
saved=load(checkpoint,'checkpointKey');
before=dir(checkpoint);
text=evalc('second=run_ch5_rt_v2_eval(testCase.TestData.config,manifest,output,CaseIndices=[1 2],Evaluator=@diagnostic_evaluator,ReferenceBuilder=@fixture_reference);');
verifyTrue(testCase,contains(text,'CH5_V2 RESUME'));
verifyTrue(testCase,isequaln(first.rows,second.rows));
after=dir(checkpoint);
verifyEqual(testCase,after.datenum,before.datenum);
packet=load(packetPath); packet.fixture_revision=1;
save(packetPath,'-struct','packet');
text=evalc('third=run_ch5_rt_v2_eval(testCase.TestData.config,manifest,output,CaseIndices=[1 2],Evaluator=@diagnostic_evaluator,ReferenceBuilder=@fixture_reference);');
verifyFalse(testCase,contains(text,'CH5_V2 RESUME'));
updated=load(checkpoint,'checkpointKey');
verifyNotEqual(testCase,updated.checkpointKey.inputs.packet_path.bytes,saved.checkpointKey.inputs.packet_path.bytes);
verifyTrue(testCase,isequaln(first.rows,third.rows));
partial=run_ch5_rt_v2_eval(testCase.TestData.config,manifest,fullfile(folder,'partial.json'), ...
    CaseIndices=3:15,Evaluator=@diagnostic_evaluator,ReferenceBuilder=@fixture_reference);
verifyFalse(testCase,partial.complete);
text=evalc('final=run_ch5_rt_v2_eval(testCase.TestData.config,manifest,output,Evaluator=@diagnostic_evaluator,ReferenceBuilder=@fixture_reference);');
verifyTrue(testCase,final.complete);
verifyEqual(testCase,numel(final.rows),360);
verifyEqual(testCase,count(text,'CH5_V2 RESUME'),15);
verifyTrue(testCase,all(isfinite(cellfun(@(r) r.J_S_D,final.rows))));
end

function testPhysicalHybridModelSmoke(testCase)
A=diag([-1 -1 -2 -3 -4 -1.5]);
B=[1 0 0;0 .15 1;0 1 .2;1 0 0;0 .1 1;0 1 0];
rigid=struct('A',A,'B',B,'mass',1000,'I',diag([2000 3000 4000]), ...
    'speed',300,'mach',12,'trim_deg',zeros(3,1),'trim_x',zeros(6,1), ...
    'rhs',@(x,u) A*x+B*u-.01*x.^3);
poly=zeros(3,18,22); poly(2,7:18,7:18)=-.5*eye(12);
poly(1,7:18,22)=.2; poly(1,7:18,19:21)=.01;
p=struct('polynomial',poly,'D',zeros(18,2),'E',zeros(2,22),'beta',[.2;1], ...
    'cref_m',4,'qbar_Pa',1,'frequency_Hz',(3:14)','native_basis_valid',true, ...
    'wrbm_native_valid',true,'imu_slopes_frd',zeros(3,12), ...
    'imu_displacement_frd',.01*ones(3,12),'imu_arm_frd_m',zeros(3,1), ...
    'tip_up_m',.1*ones(2,12),'wrbm_Nm',100*ones(2,12));
model=ch5_rt_parameters(p,rigid,Zeta=.01);
cl=ch5_rt_closed_loop(model,ones(1,8));
verifyLessThan(testCase,cl.sigma_max,0);
verifyLessThan(testCase,model.dc_error,1e-12);
pulse=ch5_rt_simulate(cl,CommandShape="pulse",Dt=.05);
step=ch5_rt_simulate(cl,CommandShape="step",Dt=.05);
verifyTrue(testCase,pulse.finite && step.finite);
verifyEqual(testCase,pulse.profile_s(end),20);
verifyEqual(testCase,step.profile_s(end),15);
verifyEqual(testCase,pulse.command_shape,"pulse");
end

function testRealV3HandoffAndV2SurrogateBuilder(testCase)
root=testCase.TestData.root;
c=jsondecode(fileread(testCase.TestData.config)); c.ch4_root=root;
h=jsondecode(fileread(fullfile(root,c.handoff)));
seeds=h.strategies.M00_ref_on_S.per_mach;
seed=seeds(1);
hw=struct('x_s',cell2mat(struct2cell(h.adopted_shared_hardware.x_s_S_star))', ...
    'x_w_m',6.6136,'bare_mass_kg',seed.native_bare_mass_kg, ...
    'total_mass_kg',seed.native_mass_kg,'cg_total_basic_m',seed.native_cg_basic_m, ...
    'I_total_frd_kg_m2',seed.native_I_frd_kg_m2);
hw.cg_bare_basic_m=(hw.total_mass_kg*hw.cg_total_basic_m(:)-4000*[6.6136;0;0])/hw.bare_mass_kg;
surr=load(fullfile(root,c.static_surrogate));
verifyEqual(testCase,surr.symmetrized_v2,int32(1));
entries=ch5_rt_build_reference(c,Hardware=hw,SeedEntries=seed,X_m=[0 0 0], ...
    MachIndices=1,StaticOverlay="ch4_surrogate",Surrogate=surr,SetupScratch=false,RequireReferenceLD=true);
verifyEqual(testCase,entries{1}.eta_source,"CH4_STATIC_SURROGATE");
verifyTrue(testCase,isfinite(entries{1}.K_A_mach));
verifyEqual(testCase,entries{1}.condition.E_GPa,70);
verifyEqual(testCase,entries{1}.rigid.mass,seed.native_mass_kg);
end

function write_json(file,data)
fid=fopen(file,'w'); cleanup=onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(data));
end
