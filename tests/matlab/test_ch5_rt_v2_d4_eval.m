function tests=test_ch5_rt_v2_d4_eval
% Synthetic regression only; no solver, SSH, or production result writes.
tests=functiontests(localfunctions);
end

function setupOnce(testCase)
repo=fileparts(fileparts(fileparts(mfilename('fullpath'))));
testCase.TestData.repo=repo;
root=fullfile(repo,'output/MA37B_RT_Ch5_ASE_v2/m4_morph_coopt');
if ~isfolder(root), mkdir(root); end
testCase.TestData.tmp=string(tempname(root)); mkdir(testCase.TestData.tmp);
testCase.TestData.oldPath=path; addpath(fullfile(repo,'matlab/ch5_rt_ase'));
config=jsondecode(fileread(fullfile(repo,'project_config_ch5_rt_ase_v2.json')));
config.m2_output_dir=fullfile(testCase.TestData.tmp,'m2');
folder=fullfile(config.m2_output_dir,'results_analysis'); mkdir(folder);
write_json(fullfile(folder,'eval.json'),struct('complete',true, ...
    'normalization',struct('w_ref_m',ones(1,5),'M_ref_Nm',100*ones(1,5))));
testCase.TestData.config=fullfile(testCase.TestData.tmp,'config.json');
write_json(testCase.TestData.config,config);
packet=struct('E_GPa',70,'frequency_Hz',(10:21)','wrbm_Nm',100*ones(2,12), ...
    'native_basis_valid',true,'wrbm_native_valid',true);
packetPath=fullfile(testCase.TestData.tmp,'packet.mat'); save(packetPath,'-struct','packet');
stress=struct('TrimVM_by_subcase_Pa',ones(1,5)*1e6,'StressTensorMap_E0',zeros(1,3,12));
stressPath=fullfile(testCase.TestData.tmp,'stress.mat'); save(stressPath,'-struct','stress');
native=struct('wrbm_pass',true,'conditions',repmat(struct('stress_p995_Pa',2.5e6),1,5));
staticPath=fullfile(testCase.TestData.tmp,'static.json'); write_json(staticPath,native);
testCase.TestData.item=struct('candidate_id','D3_02','case_id','D3_02_M00_ref','shape','M00_ref', ...
    'split','train','x_m',[0 0 0],'mach',12,'packet_path',packetPath,'stress_path',stressPath, ...
    'static_path',staticPath,'modal_path','', ...
    'hardware',struct('bare_mass_kg',30562.46,'x_w_m',7.5395));
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
rmdir(testCase.TestData.tmp,'s');
end

function testLockedControllerContractAndStageBoundary(testCase)
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d4','cases',[]);
summary=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,ContractOnly=true);
verifyEqual(testCase,summary.controllers,["C1","C3","C5a"]);
verifyEqual(testCase,summary.budget,64); verifyFalse(testCase,summary.appendix);
manifest.stage='d302-precheck';
summary=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,ContractOnly=true);
verifyEqual(testCase,summary.controllers,["C4","C4p","C5a"]); verifyTrue(testCase,summary.appendix);
bad=fullfile(testCase.TestData.repo,'output/MA37B_RT_Ch5_ASE_v2/results_analysis/forbidden.json');
verifyError(testCase,@() run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,bad,ContractOnly=true),'Ch5V2:Output');
manifest.stage='d4';
bad=fullfile(testCase.TestData.repo,'output/MA37B_RT_Ch5_ASE_v2/m3_hardware_screening/stage_b_d302_precheck/bad.json');
verifyError(testCase,@() run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,bad,ContractOnly=true),'Ch5V2:Output');
end

function testHeterogeneousCasesThirteenMetricsFrozenReplay(testCase)
item=testCase.TestData.item; another=item; another.extra_source='heterogeneous fixture';
another.case_id='D3_02_M07'; another.shape='M07'; another.x_m=[1 0 0];
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d4','cases',{{item,another}});
output=fullfile(testCase.TestData.tmp,'heterogeneous/eval.json');
summary=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output,CaseIndices=1, ...
    Evaluator=@synthetic_evaluator,ReferenceBuilder=@synthetic_reference);
verifyFalse(testCase,summary.complete); verifyEqual(testCase,numel(summary.rows),12);
rows=[summary.rows{:}];
keys=["K_A_mach","J_S_D","J_C","GLA_percent","margin_GM_dB","margin_PM_deg", ...
    "margin_Lpk_dB","margin_qF","margin_damping","margin_stress","margin_trim_de", ...
    "margin_r1_quality","margin_min_p1"];
for key=keys, verifyTrue(testCase,all(isfinite([rows.(key)]))); end
verifyEqual(testCase,[rows.GLA_percent],50*ones(1,12));
verifyEqual(testCase,[rows.J_S_D],.37*ones(1,12),AbsTol=1e-12);
verifyTrue(testCase,all(string({rows.command_shape})=="pulse"));
verifyEqual(testCase,unique([rows.sigma_allow_MPa]),198.333333);
for controller=["C1","C3","C5a"]
    own=rows(string({rows.controller})==controller);
    verifyEqual(testCase,[own.tuning_candidates],64*ones(1,4));
    for j=2:4
        verifyEqual(testCase,own(j).weights,own(1).weights);
        verifyEqual(testCase,own(j).filter_parameters,own(1).filter_parameters);
        verifyTrue(testCase,own(j).controller_reused);
    end
    verifyEqual(testCase,own(1).frequency_Hz,(10:21)*sqrt(.85),AbsTol=1e-12);
    verifyEqual(testCase,own(3).frequency_Hz,(10:21)*sqrt(.5),AbsTol=1e-12);
end
end

function testCheckpointResumeCollectAndStaleInputRejection(testCase)
calls=0;
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d4','cases',testCase.TestData.item);
output=fullfile(testCase.TestData.tmp,'resume/eval.json');
summary=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output, ...
    Evaluator=@counted_evaluator,ReferenceBuilder=@synthetic_reference);
evaluatedCalls=calls; verifyGreaterThan(testCase,calls,0);
again=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output,CollectOnly=true, ...
    Evaluator=@counted_evaluator,ReferenceBuilder=@synthetic_reference);
verifyEqual(testCase,calls,evaluatedCalls); verifyEqual(testCase,again.rows,summary.rows);
manifest.cases.x_m=[1 1 1];
verifyError(testCase,@() run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output,CollectOnly=true, ...
    Evaluator=@counted_evaluator,ReferenceBuilder=@synthetic_reference),'Ch5V2:Checkpoint');
    function result=counted_evaluator(varargin)
        calls=calls+1;
        result=synthetic_evaluator(varargin{:});
    end
end

function testPrecheckStepAppendixUsesFrozenController(testCase)
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d302-precheck','cases',testCase.TestData.item);
root=fullfile(testCase.TestData.repo,'output/MA37B_RT_Ch5_ASE_v2/m3_hardware_screening/stage_b_d302_precheck');
if ~isfolder(root), mkdir(root); end
folder=string(tempname(root)); mkdir(folder); cleanup=onCleanup(@() rmdir(folder,'s'));
summary=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,fullfile(folder,'eval.json'), ...
    Evaluator=@synthetic_evaluator,ReferenceBuilder=@synthetic_reference);
verifyEqual(testCase,numel(summary.rows),24);
rows=[summary.rows{:}]; step=rows(string({rows.command_shape})=="step");
verifyEqual(testCase,numel(step),12); verifyTrue(testCase,all([step.controller_reused]));
end

function testC1OptFairBudgetRigidExemptionsAndPhysicalFailures(testCase)
item=testCase.TestData.item; trimItem=item; trimItem.case_id='D3_02_trim_failed';
unstableItem=item; unstableItem.case_id='D3_02_unstable';
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d4','cases',{{item,trimItem,unstableItem}});
calls=struct('case_id',{},'label',{},'stage',{},'full',{},'zeta',{},'E_GPa',{},'weights',{},'filter',{});
summary=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest, ...
    fullfile(testCase.TestData.tmp,'rigid_gates/eval.json'), ...
    Evaluator=@recording_evaluator,ReferenceBuilder=@rigid_reference);
data=[summary.rows{:}]; rigid=data(string({data.controller})=="C1");
verifyEqual(testCase,numel(rigid),12);
verifyEqual(testCase,[rigid.tuning_candidates],64*ones(1,12));
good=rigid(string({rigid.case_id})==string(item.case_id));
verifyTrue(testCase,all([good.pass]));
verifyTrue(testCase,all(cellfun(@isempty,{good.failed_gates})));
verifyEqual(testCase,[good.L_peak_el_dB],-40*ones(1,4));
verifyEqual(testCase,vertcat(good.weights),ones(4,8)); % Elastic return penalties cannot bias the winning weights.
verifyEqual(testCase,[good.margin_Lpk_dB],34*ones(1,4));
verifyEqual(testCase,[good.margin_qF],2.56*ones(1,4));
verifyEqual(testCase,[good.margin_damping],.05*ones(1,4));
verifyTrue(testCase,all([good.margin_min_p1]>=0));
for j=2:4
    verifyEqual(testCase,good(j).weights,good(1).weights);
    verifyTrue(testCase,good(j).controller_reused);
end
trimRows=rigid(string({rigid.case_id})==string(trimItem.case_id));
verifyFalse(testCase,any([trimRows.pass]));
verifyTrue(testCase,all([trimRows.margin_trim_de]<0));
for row=trimRows, verifyEqual(testCase,string(row.failed_gates),"trim"); end
unstable=rigid(string({rigid.case_id})==string(unstableItem.case_id));
verifyFalse(testCase,any([unstable.pass])); verifyFalse(testCase,any([unstable.stable]));
verifyFalse(testCase,any([calls(string({calls.case_id})==string(unstableItem.case_id) & ~[calls.full]).stage]>1));
own=calls(string({calls.case_id})==string(item.case_id));
tuning=own(~[own.full]); final=own([own.full]);
verifyEqual(testCase,numel(tuning),64*3); verifyEqual(testCase,numel(final),4);
verifyTrue(testCase,all(string({calls.label})=="C1_opt"));
verifyEqual(testCase,[tuning.zeta],zeros(1,192));
verifyEqual(testCase,[tuning.E_GPa],59.5*ones(1,192));
verifyEqual(testCase,vertcat(tuning.filter),repmat([1 -6],192,1));
candidateBank=tuning([tuning.stage]==1);
verifyEqual(testCase,vertcat(candidateBank(1:12).weights),ones(12,8));
config=jsondecode(fileread(testCase.TestData.config)); reference=rigid_reference(config,item);
packet=load(item.packet_path); packet.E_GPa=59.5; packet.wrbm_Nm=packet.wrbm_Nm*.85;
raw=rigid_fixture_evaluator(reference,packet,"C1_opt",ones(1,8),[1 -6],0,struct(),Stage=3,Full=true,CommandShape="pulse");
raw.label="C1"; native=jsondecode(fileread(item.static_path));
expected=ch5_rt_d4_margins(raw,reference,native,5);
for name=string(fieldnames(expected))', verifyEqual(testCase,good(1).(name),expected.(name)); end
    function result=recording_evaluator(ref,packet,label,weights,filter,zeta,stress,varargin)
        args=struct(varargin{:});
        if label=="C1_opt"
            calls(end+1)=struct('case_id',ref.case_name,'label',label,'stage',args.Stage,'full',args.Full, ...
                'zeta',zeta,'E_GPa',packet.E_GPa,'weights',weights,'filter',filter);
        end
        result=rigid_fixture_evaluator(ref,packet,label,weights,filter,zeta,stress,varargin{:});
    end
end

function testCaseIndicesMustBeDisjointAndInRange(testCase)
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d4','cases',testCase.TestData.item);
for indices={[1 1],2}
    verifyError(testCase,@() run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest, ...
        fullfile(testCase.TestData.tmp,'indices/eval.json'),CaseIndices=indices{1}),'Ch5V2:CaseIndices');
end
end

function testFullD4ManifestCompletesAndMergeUsesOnlyCheckpoints(testCase)
items={}; names=["M00_ref","T"+string(1:25),"M03","M31","M36","M60"];
for i=1:30
    for mach=[.6 1.4 4 8 12]
        item=testCase.TestData.item; item.shape=names(i); item.case_id="D3_02_"+names(i); item.mach=mach;
        if i>26, item.split='blind'; elseif i>20, item.split='train_anchor'; end
        items{end+1}=item; %#ok<AGROW>
    end
end
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d4','cases',{items});
output=fullfile(testCase.TestData.tmp,'complete/eval.json');
summary=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output, ...
    Evaluator=@synthetic_evaluator,ReferenceBuilder=@synthetic_reference);
verifyTrue(testCase,summary.complete); verifyEqual(testCase,numel(summary.rows),1800);
merged=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output,CollectOnly=true, ...
    Evaluator=@synthetic_evaluator,ReferenceBuilder=@synthetic_reference);
verifyTrue(testCase,merged.complete); verifyEqual(testCase,merged.rows,summary.rows);
before=jsondecode(fileread(output)); selected=find(cellfun(@(r) r.mach==12,items));
updated=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output, ...
    CaseIndices=selected,MergeExistingOutput=true,Evaluator=@ma12_only_evaluator,ReferenceBuilder=@synthetic_reference);
verifyTrue(testCase,updated.complete);
after=jsondecode(fileread(output));
verifyEqual(testCase,after.rows([after.rows.mach]~=12),before.rows([before.rows.mach]~=12));
verifyEqual(testCase,numel(after.rows),1800);
verifyEqual(testCase,[after.rows([after.rows.mach]==12).J_C],.4*ones(1,360));
collected=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output, ...
    CaseIndices=selected,MergeExistingOutput=true,CollectOnly=true, ...
    Evaluator=@ma12_only_evaluator,ReferenceBuilder=@synthetic_reference);
verifyTrue(testCase,collected.complete);
verifyEqual(testCase,jsondecode(jsonencode(collected.rows)),after.rows);
bad=before; bad.rows(end+1)=bad.rows(1); write_json(output,bad); contents=fileread(output);
verifyError(testCase,@() run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output, ...
    CaseIndices=selected,MergeExistingOutput=true,CollectOnly=true, ...
    Evaluator=@ma12_only_evaluator,ReferenceBuilder=@synthetic_reference),'Ch5V2:Merge');
verifyEqual(testCase,fileread(output),contents);
end

function testPrecheckMa12MergePreservesOtherMachRecords(testCase)
items={};
for shape=["M00_ref_S","PF_S_star"]
    for mach=[.6 1.4 4 8 12]
        item=testCase.TestData.item; item.shape=shape; item.case_id="D3_02_"+shape; item.mach=mach;
        items{end+1}=item; %#ok<AGROW>
    end
end
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d302-precheck','cases',{items});
root=fullfile(testCase.TestData.repo,'output/MA37B_RT_Ch5_ASE_v2/m3_hardware_screening/stage_b_d302_precheck');
folder=string(tempname(root)); mkdir(folder); cleanup=onCleanup(@() rmdir(folder,'s'));
output=fullfile(folder,'eval.json');
run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output, ...
    Evaluator=@synthetic_evaluator,ReferenceBuilder=@synthetic_reference);
before=jsondecode(fileread(output)); selected=find(cellfun(@(r) r.mach==12,items));
updated=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest,output, ...
    CaseIndices=selected,MergeExistingOutput=true,Evaluator=@ma12_only_evaluator,ReferenceBuilder=@synthetic_reference);
verifyTrue(testCase,updated.complete); after=jsondecode(fileread(output));
verifyEqual(testCase,numel(after.rows),240);
verifyEqual(testCase,after.rows([after.rows.mach]~=12),before.rows([before.rows.mach]~=12));
end

function testOverrideQualityAndContinuousMarginsAgree(testCase)
config=jsondecode(fileread(testCase.TestData.config));
ref=synthetic_reference(config,testCase.TestData.item);
ref.ma12_fq_opts=config.flight_quality_overrides.ma12;
stats=zeros(2,18); stats(:,12)=1; stats(:,13)=2; stats(:,15)=1;
stats(2,13)=4.8; stats(2,10)=1.35;
design=struct('sigma',-1,'GM_dB',[10 10 10],'PM_deg',[60 60 60],'margin_pass',true);
packet=load(testCase.TestData.item.packet_path);
packet.wrbm_Nm=packet.wrbm_Nm*ref.condition.E_GPa/packet.E_GPa; packet.E_GPa=ref.condition.E_GPa;
res=synthetic_evaluator(ref,packet,"C5a",ones(1,8),[1 -6],0,struct(),Stage=3,Full=true,CommandShape="pulse");
native=jsondecode(fileread(testCase.TestData.item.static_path));
res.flight_quality=rtm_metrics(stats,design,1.5,12,ref.ma12_fq_opts);
verifyTrue(testCase,res.flight_quality.r1_pass);
margins=ch5_rt_d4_margins(res,ref,native,5);
verifyEqual(testCase,margins.margin_r1_quality,1-4.8/5,AbsTol=1e-14);
verifyEqual(testCase,margins.margin_min_p1,margins.margin_r1_quality,AbsTol=1e-14);
ref=rmfield(ref,'ma12_fq_opts'); res.flight_quality=rtm_metrics(stats,design,1.5,12);
verifyFalse(testCase,res.flight_quality.r1_pass);
margins=ch5_rt_d4_margins(res,ref,native,5);
verifyLessThan(testCase,margins.margin_r1_quality,0); verifyLessThan(testCase,margins.margin_min_p1,0);
end

function res=ma12_only_evaluator(varargin)
ref=varargin{1}; assert(ref.mach==12,'Only Ma12 may be evaluated.');
res=synthetic_evaluator(varargin{:}); res.J_C=.4;
end

function testRealPmAnchorReferenceHasNoModalDependency(testCase)
repo=testCase.TestData.repo;
hardware=jsondecode(fileread(fullfile(repo, ...
    'output/MA37B_RT_Ch5_ASE_v2/m3_hardware_screening/stage_a/D3_02_M00_ref_S/hardware_mass_properties.json')));
handoff=jsondecode(fileread(fullfile(repo, ...
    'output/MA37B_RT_Ch4_Static_Aeroelastic_v2/results_analysis/ch4_to_ch5_rt_handoff_v3.json')));
seed=handoff.strategies.P_M_S_star_knee.per_mach(5);
items={};
for mach=[.6 1.4 4 8 12]
    item=testCase.TestData.item; item.hardware=hardware; item.mach=mach; item.shape='PM_S_star_Ma12p0';
    item.case_id='D3_02_PM_S_star_Ma12p0'; item.split='train_anchor'; item.modal_path='missing_modal_is_intentional.mat';
    item.x_m=[seed.x_m.m_wing_SF_deg seed.x_m.m_wing_TW_deg seed.x_m.m_wing_HL];
    items{end+1}=item; %#ok<AGROW>
end
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d4','cases',{items});
summary=run_ch5_rt_v2_d4_eval(testCase.TestData.config,manifest, ...
    fullfile(testCase.TestData.tmp,'reference.json'),ReferenceOnly=true);
verifyEqual(testCase,numel(summary.rows),5);
for row=[summary.rows{:}]
    verifyTrue(testCase,isfinite(row.CL_alpha) && isfinite(row.CL_de) && row.sref_m2>0);
    verifyTrue(testCase,all(isfinite(row.trim_deg)));
end
end

function testMatlabNeedsOnlyFourSyncedTruthFiles(testCase)
% Calibration is already embedded in the physical packet; MATLAB reads only its parent input JSON.
config=jsondecode(fileread(testCase.TestData.config));
config.piston_calibration=fullfile(fileparts(config.piston_calibration),'not_uploaded_calibration.json');
file=fullfile(testCase.TestData.tmp,'four_truth_config.json'); write_json(file,config);
manifest=struct('schema','ch5_v2_eval_input_v1','stage','d4','cases',testCase.TestData.item);
summary=run_ch5_rt_v2_d4_eval(file,manifest,fullfile(testCase.TestData.tmp,'four_truth/eval.json'), ...
    Evaluator=@synthetic_evaluator,ReferenceBuilder=@synthetic_reference);
verifyEqual(testCase,numel(summary.rows),12);
end

function reference=synthetic_reference(config,item)
k=find([config.conditions.mach]==item.mach);
reference=struct('condition',config.conditions(k),'weights',ones(1,8),'K_A_mach',1.1,'eta_delta',[1 1 1], ...
    'mach',item.mach,'rigid',struct('trim_x',zeros(6,1),'trim_deg',zeros(3,1)));
end

function reference=rigid_reference(config,item)
reference=synthetic_reference(config,item); reference.case_name=item.case_id;
if endsWith(string(item.case_id),'trim_failed'), reference.rigid.trim_deg(1)=21; end
end

function res=rigid_fixture_evaluator(ref,packet,label,weights,filter,zeta,stress,varargin)
args=struct(varargin{:});
if label=="C1_opt" && args.Stage==1 && ~args.Full
    stable=~endsWith(string(ref.case_name),'unstable');
    res=struct('pass',stable,'score',100*double(~stable),'label',label,'failed_gates',{{}});
    return
end
res=synthetic_evaluator(ref,packet,label,weights,filter,zeta,stress,varargin{:});
if label~="C1_opt", return; end
res.pass=false;
res.failed_gates={'elastic_return_mimo','elastic_return_e','damping_mode_1','pressure','modal_tracking'};
res.L_peak_el_dB=1e6/(1+sum(log10(weights).^2));
res.L_peak_el_channels_dB=res.L_peak_el_dB*ones(1,3);
res.score=1e9+res.L_peak_el_dB;
res.modal_closed.zeta(:)=-.1; res.pressure.qF_lower_ratio=[.5 .5];
if abs(ref.rigid.trim_deg(1))>20, res.failed_gates{end+1}='trim'; end
if endsWith(string(ref.case_name),'unstable')
    res.sigma_max=1; res.failed_gates{end+1}='closed_loop';
end
end

function res=synthetic_evaluator(ref,packet,label,weights,filter,zeta,~,varargin)
assert(label~="C1",'D4 must evaluate C1 through C1_opt.');
assert(abs(packet.wrbm_Nm(1,1)-100*ref.condition.E_GPa/70)<1e-10);
assert(any(zeta==[0 .01]) && strcmp(varargin{end-1},'CommandShape'));
quality=struct();
names=["pitch_t90_s","pitch_overshoot_pct","pitch_hold_error_pct","roll_hold_error_pct", ...
    "roll_end_error_pct","roll_overshoot_pct","beta_peak_deg","pitch_dr_peak_deg","pitch_da_peak_deg", ...
    "pitch_beta_peak_deg","pitch_phi_peak_deg","roll_undershoot_deg","roll_t90_s","roll_beta_peak_deg"];
for name=names, quality.(name)=0; end
quality.beta_limit_deg=1; quality.no_saturation=true; quality.finite_bounded=true; quality.r1_pass=true;
quality.J_Ck=.2; quality.quality_violation=0;
for name=["GM_e_dB","GM_a_dB","GM_r_dB"], quality.(name)=10; end
for name=["PM_e_deg","PM_a_deg","PM_r_deg"], quality.(name)=60; end
res=struct('pass',true,'label',label,'score',sum(log10(weights).^2)+sum(filter.^2)/100, ...
    'sigma_max',-1,'GM_dB',[10 10 10],'PM_deg',[60 60 60],'L_peak_el_dB',-10, ...
    'L_peak_el_channels_dB',-10*ones(1,3),'failed_gates',{{}},'J_C',.2, ...
    'modal_closed',struct('zeta',.02*ones(1,12)),'damping_threshold',.005*ones(1,12), ...
    'pressure',struct('qF_lower_ratio',[2 2]),'flight_quality',quality,'open_loop_wrbm_rms_Nm',200, ...
    'maneuver',struct('tip_rms_m',.1),'gust',struct('tip_rms_m',[.1 .1],'wrbm_rms_Nm',[100 100], ...
    'stress_ratio',.5,'position_3sigma_margin_rad',ones(3,1),'rate_3sigma_margin_rad_s',ones(3,1),'lyapunov_residual',0));
end

function write_json(path,value)
fid=fopen(path,'w','n','UTF-8'); cleanup=onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value));
end
