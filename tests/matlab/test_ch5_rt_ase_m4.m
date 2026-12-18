function tests = test_ch5_rt_ase_m4
%TEST_CH5_RT_ASE_M4 Local synthetic contracts, signed margins and cache dispatch.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
testCase.TestData.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
testCase.TestData.oldPath = path;
addpath(fullfile(testCase.TestData.root,'matlab/ch5_rt_ase'));
if ispc
    testCase.TestData.scratch = 'D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp';
else
    testCase.TestData.scratch = '/tmp/panx_ch5_rt_scratch/tmp';
end
if ~isfolder(testCase.TestData.scratch), mkdir(testCase.TestData.scratch);end
setenv('TMP',testCase.TestData.scratch);setenv('TEMP',testCase.TestData.scratch);setenv('TMPDIR',testCase.TestData.scratch);
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
end

function [r,ref,native] = margin_fixture()
q = struct('pitch_t90_s',1,'pitch_overshoot_pct',1,'pitch_hold_error_pct',1, ...
    'roll_hold_error_pct',1,'roll_end_error_pct',1,'roll_overshoot_pct',1, ...
    'beta_peak_deg',.1,'beta_limit_deg',1.5,'pitch_dr_peak_deg',.01,'pitch_da_peak_deg',.01, ...
    'pitch_beta_peak_deg',.01,'pitch_phi_peak_deg',.01,'GM_e_dB',10,'GM_a_dB',10,'GM_r_dB',10, ...
    'PM_e_deg',60,'PM_a_deg',60,'PM_r_deg',60,'roll_undershoot_deg',0,'roll_t90_s',1, ...
    'roll_beta_peak_deg',.1,'no_saturation',true,'finite_bounded',true,'r1_pass',true);
r = struct('GM_dB',[10 10 10],'PM_deg',[60 60 60],'L_peak_el_dB',-10, ...
    'L_peak_el_channels_dB',[-10 -10 -10],'sigma_max',-.1,'modal_closed',struct('zeta',ones(12,1)*.01), ...
    'damping_threshold',ones(12,1)*.005,'pressure',struct('qF_lower_ratio',[2 2]), ...
    'gust',struct('stress_ratio',.5,'position_3sigma_margin_rad',ones(3,1), ...
    'rate_3sigma_margin_rad_s',ones(3,1),'lyapunov_residual',1e-12),'flight_quality',q,'failed_gates',{{}});
ref = struct('rigid',struct('trim_deg',[10 0 0]),'eta_delta',[1 1 1],'mach',12, ...
    'condition',struct('sigma_allow_MPa',100));
native = struct('wrbm_pass',true,'conditions',struct('stress_p995_Pa',1e6));
end

function testSignedMarginsAndQualityBoundary(testCase)
[r,ref,native] = margin_fixture();
m = ch5_rt_d4_margins(r,ref,native,1);
verifyEqual(testCase,m.margin_GM_dB,4);verifyEqual(testCase,m.margin_PM_deg,15);
verifyGreaterThan(testCase,m.margin_min_p1,0);verifyGreaterThan(testCase,m.margin_r1_quality,0);
r.flight_quality.roll_overshoot_pct = 2.01;r.flight_quality.r1_pass = false;
m = ch5_rt_d4_margins(r,ref,native,1);verifyLessThan(testCase,m.margin_r1_quality,0);
verifyLessThan(testCase,m.margin_min_p1,0);
end

function testFiniteRigidUnstableAndNonfiniteGateMargins(testCase)
[r,ref,native] = margin_fixture();
r.label = "C1";r.modal_closed.zeta = [];r.damping_threshold = [];
r.L_peak_el_dB = -Inf;r.L_peak_el_channels_dB = [-Inf -Inf -Inf];r.pressure.qF_lower_ratio = [Inf Inf];
r.failed_gates = {'elastic_return_mimo','damping_mode_1'};r.feasible = false;
m = ch5_rt_d4_margins(r,ref,native,1);
verifyTrue(testCase,all(isfinite(cell2mat(struct2cell(m)))));verifyEqual(testCase,m.margin_Lpk_dB,34);
verifyEqual(testCase,m.margin_damping,.05);verifyEqual(testCase,m.margin_qF,2.56);
verifyGreaterThanOrEqual(testCase,m.margin_min_p1,0);verifyFalse(testCase,r.feasible);
unstable = struct('label',"C2",'sigma_max',.2,'feasible',false);
m = ch5_rt_d4_margins(unstable,ref,native,1);
verifyEqual(testCase,m.margin_min_p1,-1.2,AbsTol=1e-12);verifyTrue(testCase,all(isfinite(cell2mat(struct2cell(m)))));
verifyFalse(testCase,unstable.feasible);
unstable.sigma_max = NaN;m = ch5_rt_d4_margins(unstable,ref,native,1);
verifyTrue(testCase,isfinite(m.margin_min_p1) && m.margin_min_p1<0);
[r,ref,native] = margin_fixture();r.label = "C4";r.GM_dB(:) = Inf;r.PM_deg(:) = Inf;
r.L_peak_el_dB = -Inf;r.L_peak_el_channels_dB(:) = -Inf;r.pressure.qF_lower_ratio(:) = Inf;
r.flight_quality.pitch_t90_s = NaN;r.flight_quality.roll_overshoot_pct = Inf;r.flight_quality.r1_pass = false;
m = ch5_rt_d4_margins(r,ref,native,1);
verifyTrue(testCase,all(isfinite(cell2mat(struct2cell(m)))));verifyEqual(testCase,m.margin_GM_dB,34);
verifyEqual(testCase,m.margin_PM_deg,135);verifyEqual(testCase,m.margin_Lpk_dB,34);
verifyEqual(testCase,m.margin_qF,2.56);verifyGreaterThanOrEqual(testCase,m.margin_r1_quality,-10);
verifyLessThan(testCase,m.margin_r1_quality,0);verifyLessThan(testCase,m.margin_min_p1,0);
r.flight_quality.pitch_t90_s = 1;r.flight_quality.roll_overshoot_pct = 1;r.flight_quality.r1_pass = true;
m = ch5_rt_d4_margins(r,ref,native,1);verifyGreaterThanOrEqual(testCase,m.margin_r1_quality,0);
end

function testReferenceOwnMassTrimAndPretrim(testCase)
[temp,configFile,folder] = fixture(testCase);cleanup = onCleanup(@() rmdir(temp,'s'));
refs = ch5_rt_d4_reference(configFile,"M00_ref",RequireModal=false);
verifyEqual(testCase,numel(refs),5);
for k = 1:5
    r = refs{k};verifyTrue(testCase,isfinite(r.K_A_mach) && isfinite(r.L_over_D));
    verifyLessThan(testCase,norm(r.rigid.rhs(r.rigid.trim_x,deg2rad(r.rigid.trim_deg)),inf),1e-8);
end
refs2 = ch5_rt_d4_reference(configFile,"M00_ref");
verifyEqual(testCase,refs{1}.rigid.A,refs2{1}.rigid.A);
packet = load(fullfile(folder,'results_analysis/modal_basis.mat'));packet.cg_basic_m(1) = packet.cg_basic_m(1)+.01;
save(fullfile(folder,'results_analysis/modal_basis.mat'),'-struct','packet');
verifyError(testCase,@() ch5_rt_d4_reference(configFile,"M00_ref"),'Ch5RT:Mass');
end

function testFourControllerDispatchAndResume(testCase)
[temp,configFile,folder] = fixture(testCase);cleanup = onCleanup(@() rmdir(temp,'s'));
packet = load(fullfile(folder,'results_analysis/modal_basis.mat'));
directory = fullfile(folder,'gaf_sub4_Ma4p0');mkdir(directory);
write_json(fullfile(directory,'rfa_final_validation.json'),struct('status',"PASS"));
write_json(fullfile(directory,'RFA_native_PK_validation.json'),struct('status',"PASS"));
save(fullfile(directory,'validated_hybrid_packet.mat'),'-struct','packet');
stress = struct('StressTensorMap_E0',zeros(2,3,12),'TrimVM_by_subcase_Pa',zeros(2,5));
save(fullfile(folder,'results_analysis/native_modal_stress.mat'),'-struct','stress');
native = struct('wrbm_pass',true,'conditions',repmat(struct('pass_gate',true,'stress_p995_Pa',0),1,5));
write_json(fullfile(folder,'results_analysis/native_static_checks.json'),native);
study = run_ch5_rt_d4_doe(configFile,Shapes="M00_ref",Budget=1);
verifyEqual(testCase,numel(study.records),5);
labels = cellfun(@(r) r.controller,study.records);verifyEqual(testCase,sort(unique(labels)),["C1" "C2" "C3" "C4"]);
verifyEqual(testCase,sum(cellfun(@(r) r.zeta_s==.01,study.records)),1);
first = dir(fullfile(folder,'ase_sub4_Ma4p0/*.mat'));pause(.1);
repeat = run_ch5_rt_d4_doe(configFile,Shapes="M00_ref",Budget=1,Resume=true);
verifyEqual(testCase,study,repeat);second = dir(fullfile(folder,'ase_sub4_Ma4p0/*.mat'));
verifyEqual(testCase,[first.datenum],[second.datenum]);
for j = 1:numel(study.records)
    verifyTrue(testCase,isfield(study.records{j},'margin_min_p1'));
    verifyTrue(testCase,isfield(study.records{j},'failed_gates'));
end
cacheFile = fullfile(folder,'ase_sub4_Ma4p0/C1_zeta00_imu_fwd.mat');
old = load(cacheFile);old.provenance.revision = "m4_v1";old.row.audit_old_cache = true;
save(cacheFile,'-struct','old');
fresh = run_ch5_rt_d4_doe(configFile,Shapes="M00_ref",Controllers="C1",Budget=1,Resume=true);
verifyFalse(testCase,isfield(fresh.records{1},'audit_old_cache'));
cached = load(cacheFile,'provenance');verifyEqual(testCase,cached.provenance.revision,"m4_round1_v2");
verifyTrue(testCase,isnumeric(cached.provenance.stress) && isvector(cached.provenance.stress));
stress.StressTensorMap_E0(1) = 1e-3;save(fullfile(folder,'results_analysis/native_modal_stress.mat'),'-struct','stress');
old = load(cacheFile);old.row.audit_stress_digest = true;save(cacheFile,'-struct','old');
recomputed = run_ch5_rt_d4_doe(configFile,Shapes="M00_ref",Controllers="C1",Budget=1,Resume=true);
verifyFalse(testCase,isfield(recomputed.records{1},'audit_stress_digest'));
old = load(cacheFile);old.provenance.trim(1) = old.provenance.trim(1)+1e-11;
old.provenance.static_P.qS = old.provenance.static_P.qS*(1+1e-12);
old.row.audit_cross_os_hit = true;save(cacheFile,'-struct','old');
crossHit = run_ch5_rt_d4_doe(configFile,Shapes="M00_ref",Controllers="C1",Budget=1,Resume=true);
verifyTrue(testCase,isfield(crossHit.records{1},'audit_cross_os_hit'));
old = load(cacheFile);old.provenance.trim(1) = old.provenance.trim(1)+1e-5;save(cacheFile,'-struct','old');
trimMiss = run_ch5_rt_d4_doe(configFile,Shapes="M00_ref",Controllers="C1",Budget=1,Resume=true);
verifyFalse(testCase,isfield(trimMiss.records{1},'audit_cross_os_hit'));
old = load(cacheFile);old.provenance.mass = old.provenance.mass*(1+1e-12);
old.row.audit_strict_mass = true;save(cacheFile,'-struct','old');
massMiss = run_ch5_rt_d4_doe(configFile,Shapes="M00_ref",Controllers="C1",Budget=1,Resume=true);
verifyFalse(testCase,isfield(massMiss.records{1},'audit_strict_mass'));
end

function testDecoupledFilterSubspaceMacAndC4p(testCase)
[temp,configFile,folder] = fixture(testCase);cleanup = onCleanup(@() rmdir(temp,'s'));
directory = fullfile(folder,'gaf_sub4_Ma4p0');mkdir(directory);
packet = load(fullfile(folder,'results_analysis/modal_basis.mat'));
% Build near-degenerate 0.008 Hz modal pair at modes 11-12 with 45-deg aerodynamic coupling rotation
freq = (3:14)';freq(11) = 13.000;freq(12) = 13.008;packet.frequency_Hz = freq;
poly = packet.polynomial;
poly(1,17,17) = 0;poly(1,18,18) = 0;
poly(1,17,18) = 250;poly(1,18,17) = 250;
packet.polynomial = poly;
refs = ch5_rt_d4_reference(configFile,"M00_ref",RequireModal=false);
ref = refs{3};
model = ch5_rt_parameters(packet,ref.rigid,Zeta=0,IMUStation="imu_fwd");
clUnfilt = ch5_rt_closed_loop(model,ref.weights);
diag = ch5_rt_modal_subspace_diagnostics(clUnfilt);
verifyTrue(testCase,diag.min_single_open_mac < 0.7 || diag.min_single_closed_mac < 0.7);
verifyGreaterThan(testCase,diag.min_subspace_open_mac,0.95);
verifyGreaterThan(testCase,diag.min_subspace_closed_mac,0.95);
verifyGreaterThan(testCase,diag.min_cl_ol_mac,0.95);
verifyTrue(testCase,diag.physical_subspace_tracking_pass);

[F,finfo] = ch5_rt_design_filter(clUnfilt.loop,model.frequency_Hz,Decoupled=true, ...
    LowpassScale=1.2,LowpassScaleLat=1.4,LowpassScaleRud=0.6,NotchTriggerDB=-6, ...
    ModalPoles=clUnfilt.modal_open.pole);
verifyTrue(testCase,finfo.decoupled);
verifyLessThan(testCase,norm(dcgain(F)-eye(3),'fro'),1e-8);
fr = freqresp(F,2*pi*5);
verifyLessThan(testCase,norm(fr(1,2:3),'fro'),1e-10);
verifyLessThan(testCase,norm(fr(2:3,1),'fro'),1e-10);

stress = struct('StressTensorMap_E0',zeros(2,3,12),'TrimVM_by_subcase_Pa',zeros(2,5));
ev = @(x,f,s) ch5_rt_case_evaluate(ref,packet,"C4p",x,f,0,stress,Stage=s,FastBTT=true,IMUStation="imu_fwd");
tRes = ch5_rt_retune_xc(ev,ref.weights,Budget=16,Filter=true,Mode="c4p_decoupled");
verifyEqual(testCase,size(tRes.parameters),[16 12]);
rC4p = ch5_rt_case_evaluate(ref,packet,"C4p",tRes.best.weights,tRes.best.filter,0,stress,FastBTT=true,IMUStation="imu_fwd");
verifyEqual(testCase,rC4p.label,"C4p");
rC1o = ch5_rt_case_evaluate(ref,packet,"C1_opt",ref.weights,[1 -6],0,stress,FastBTT=true,IMUStation="imu_fwd");
verifyEqual(testCase,rC1o.label,"C1_opt");
end

function testReferenceMultistartAcrossMorphBox(testCase)
[temp,configFile,folder] = fixture(testCase);cleanup = onCleanup(@() rmdir(temp,'s'));
corners = [-40 -15 2500;40 15 0;-40 15 0;40 -15 2500];
for j = 1:size(corners,1)
    meta = struct('shape_name',"M00_ref",'x_m',corners(j,:),'machs',[.6 1.4 4 8 12],'split',"train");
    write_json(fullfile(folder,'shape_metadata.json'),meta);
    refs = ch5_rt_d4_reference(configFile,"M00_ref",RequireModal=false);
    for k = 1:5
        r = refs{k};verifyLessThan(testCase,norm(r.rigid.rhs(r.rigid.trim_x,deg2rad(r.rigid.trim_deg)),inf),1e-8);
    end
end
end

function testBlockedNativeModelStaysBlocked(testCase)
[temp,configFile,~] = fixture(testCase);cleanup = onCleanup(@() rmdir(temp,'s'));
study = run_ch5_rt_d4_doe(configFile,Shapes="M00_ref",Budget=1);
verifyTrue(testCase,all(cellfun(@(r) ~r.feasible,study.records)));
verifyTrue(testCase,all(cellfun(@(r) r.evaluation_status=="BLOCKED_NATIVE_MODEL",study.records)));
end

function [temp,configFile,folder] = fixture(testCase)
temp = string(tempname(testCase.TestData.scratch));mkdir(temp);
configSource = fullfile(testCase.TestData.root,'project_config_ch5_rt_ase.json');
if ~ispc && isfile(fullfile(testCase.TestData.root,'project_config_ch5_rt_ase_linux.json'))
    configSource = fullfile(testCase.TestData.root,'project_config_ch5_rt_ase_linux.json');
end
config = jsondecode(fileread(configSource));
configFile = fullfile(temp,'config.json');write_json(configFile,config);
root = fullfile(temp,'output/MA37B_RT_Ch5_ASE');lockDir = fullfile(root,'m3_hardware_screening/results_analysis');mkdir(lockDir);
lock = struct('selected_candidate',"D3_04",'x_s_D_star',[1.0543 .5186 1.0091 1.5],'x_w_D_star_m',8.457);
write_json(fullfile(lockDir,'selected_d3_hardware.json'),lock);
folder = fullfile(root,'m4_morph_coopt/M00_ref');mkdir(fullfile(folder,'results_analysis'));
write_json(fullfile(folder,'shape_metadata.json'),struct('shape_name',"M00_ref",'x_m',[0 0 0],'machs',4,'split',"train"));
h = jsondecode(fileread(config.handoff));h = h.strategies.M00_ref_on_S.per_mach(1);
hardware = struct('x_s',lock.x_s_D_star,'x_w_m',8.457,'total_mass_kg',h.native_mass_kg, ...
    'bare_mass_kg',h.native_mass_kg-4000,'cg_bare_basic_m',h.native_cg_basic_m, ...
    'cg_total_basic_m',h.native_cg_basic_m,'I_total_frd_kg_m2',h.native_I_frd_kg_m2);
write_json(fullfile(folder,'hardware_mass_properties.json'),hardware);
polynomial = zeros(3,18,22);polynomial(2,7:18,7:18) = -.5*eye(12);polynomial(1,7:18,22) = .2;
packet = struct('polynomial',polynomial,'D',zeros(18,2),'E',zeros(2,22),'beta',[.2;1], ...
    'cref_m',4,'qbar_Pa',1,'frequency_Hz',(3:14)','native_basis_valid',true,'wrbm_native_valid',true, ...
    'imu_slopes_frd',zeros(3,12),'imu_displacement_frd',.01*ones(3,12),'imu_arm_frd_m',zeros(3,1), ...
    'tip_up_m',.1*ones(2,12),'wrbm_Nm',100*ones(2,12),'total_mass_kg',hardware.total_mass_kg, ...
    'cg_basic_m',hardware.cg_total_basic_m,'I_frd_kg_m2',hardware.I_total_frd_kg_m2);
save(fullfile(folder,'results_analysis/modal_basis.mat'),'-struct','packet');
end

function write_json(path,value)
fid = fopen(path,'w','n','UTF-8');assert(fid>=0);cleanup = onCleanup(@() fclose(fid));fprintf(fid,'%s',jsonencode(value));
end
