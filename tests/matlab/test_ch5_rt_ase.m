function tests = test_ch5_rt_ase
%TEST_CH5_RT_ASE Independent synthetic-plant numerical and boundary checks.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
testCase.TestData.oldPath = path;
testCase.TestData.oldTmp = getenv('TMP');
testCase.TestData.oldTemp = getenv('TEMP');
if ispc
    scratch = 'D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp';
else
    scratch = '/tmp/panx_ch5_rt_scratch/tmp';
end
if ~isfolder(scratch)
    mkdir(scratch);
end
setenv('TMP',scratch);
setenv('TEMP',scratch);
setenv('TMPDIR',scratch);
clear tempdir
if ispc
    assert(startsWith(string(tempdir),"D:",IgnoreCase=true));
else
    assert(startsWith(string(tempdir),"/tmp/panx_ch5_rt_scratch"));
end
addpath(fullfile(root,'matlab','ch5_rt_ase'));
testCase.TestData.root = root;
testCase.TestData.scratch = scratch;
[packet,rigid] = fixture();
testCase.TestData.packet = packet;
testCase.TestData.rigid = rigid;
testCase.TestData.model = ch5_rt_parameters(packet,rigid);
testCase.TestData.cl = ch5_rt_closed_loop(testCase.TestData.model,ones(1,8));
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
setenv('TMP',testCase.TestData.oldTmp);
setenv('TEMP',testCase.TestData.oldTemp);
clear tempdir
end

function testHybridDCAndStateCount(testCase)
m = testCase.TestData.model;
verifyLessThan(testCase,m.dc_error,1e-12);
verifyEqual(testCase,size(m.A),[38 38]);
verifyEqual(testCase,size(m.B),[38 3]);
verifyEqual(testCase,size(m.Bg),[38 1]);
verifyLessThan(testCase,max(real(eig(m.A))),0);
end

function testNativeGatesFailClosed(testCase)
p = testCase.TestData.packet;
p.wrbm_native_valid = false;
verifyError(testCase,@() ch5_rt_parameters(p,testCase.TestData.rigid),'Ch5RT:Native');
end

function testDampingSwitch(testCase)
m = ch5_rt_parameters(testCase.TestData.packet,testCase.TestData.rigid,Zeta=.01);
base = testCase.TestData.model;
ix = base.idx.etaDot;
verifyLessThan(testCase,max(diag(m.A(ix,ix)-base.A(ix,ix))),0);
end

function testSeparatedComplexGustBlockLyapunov(testCase)
p = testCase.TestData.packet;
p.polynomial(:, :,22) = 0;
p.Ag = [-.4 -2;2 -.4];
p.Bg = [1;0];
p.Cg = zeros(18,2);
p.Cg(7:18,:) = repmat([.1 -.03],12,1);
p.Dg = zeros(18,1);
p.Qhg0 = p.Dg-p.Cg*(p.Ag\p.Bg);
m = ch5_rt_parameters(p,testCase.TestData.rigid);
verifyEqual(testCase,numel(m.idx.gust),2);
cl = ch5_rt_closed_loop(m,ones(1,8));
g = ch5_rt_gust_lyapunov(cl,1.2,StressMap=zeros(1,size(cl.A,1)),TrimStress=10,AllowStress=20);
verifyLessThan(testCase,g.lyapunov_residual,1e-8);
system = ss(g.A,g.B,g.C(1,:),0);
integralValue = integral(@(w) spectrum(system,w),0,Inf,RelTol=1e-8,AbsTol=1e-12)/pi;
verifyLessThan(testCase,abs(sqrt(integralValue)/g.wrbm_rms_Nm(1)-1),1e-4);
p.Ag(1,1) = 1;
verifyError(testCase,@() ch5_rt_parameters(p,testCase.TestData.rigid),'Ch5RT:GustStability');
end

function testGustPolesDoNotReplacePhysicalModes(testCase)
p = testCase.TestData.packet;
p.polynomial(:,:,22) = 0;
tau = p.cref_m/(2*testCase.TestData.rigid.speed);
b = 2*pi*p.frequency_Hz(1)*tau;
p.Ag = [-1e-5 -b;b -1e-5];
p.Bg = [1;0];p.Cg = zeros(18,2);p.Cg(7,:) = [1 .2];p.Dg = zeros(18,1);
p.Qhg0 = p.Dg-p.Cg*(p.Ag\p.Bg);
m = ch5_rt_parameters(p,testCase.TestData.rigid);
cl = ch5_rt_closed_loop(m,ones(1,8),ModalOnly=true);
verifyEqual(testCase,cl.modal_open.pole,testCase.TestData.cl.modal_open.pole,AbsTol=1e-9);
verifyEqual(testCase,cl.modal_closed.pole,testCase.TestData.cl.modal_closed.pole,AbsTol=1e-9);
end

function testNativeThreeStationIMUSelection(testCase)
p = testCase.TestData.packet;
p.imu_slopes_frd_all = zeros(3,3,12);
p.imu_displacement_frd_all = zeros(3,3,12);
for station = 1:3
    p.imu_slopes_frd_all(station,:,:) = .01*station;
    p.imu_displacement_frd_all(station,:,:) = .02*station;
end
p.imu_arm_frd_m_all = [-4 0 4;0 0 0;0 0 0];
defaultModel = ch5_rt_parameters(p,testCase.TestData.rigid);
verifyEqual(testCase,defaultModel.imu_station,"imu_fwd");
names = ["imu_fwd","imu_mid","imu_aft"];
for station = 1:3
    m = ch5_rt_parameters(p,testCase.TestData.rigid,IMUStation=names(station));
    verifyEqual(testCase,m.imu_station,names(station));
    verifyEqual(testCase,m.Cmeas(1,m.idx.eta),.01*station*ones(1,12),AbsTol=1e-12);
    verifyEqual(testCase,m.packet.imu_arm_frd_m,p.imu_arm_frd_m_all(:,station));
end
end

function testThreeLoopMargins(testCase)
cl = testCase.TestData.cl;
verifySize(testCase,cl.GM_dB,[1 3]);
verifySize(testCase,cl.PM_deg,[1 3]);
verifySize(testCase,cl.L_peak_el_channels_dB,[1 3]);
verifyLessThan(testCase,cl.sigma_max,0);
verifyTrue(testCase,all(cl.loopStable));
verifyEqual(testCase,numel(cl.modal_closed.zeta),12);
verifyGreaterThan(testCase,min(cl.modal_closed.mac),.99);
verifyLessThan(testCase,cl.L_peak_el_dB,0);
response = freqresp(cl.loop,3);
for ch = 1:3
    other = setdiff(1:3,ch);
    closed = feedback(cl.loop,eye(2),other,other);
    expected = response(ch,ch)-response(ch,other)*((eye(2)+response(other,other))\response(other,ch));
    verifyEqual(testCase,evalfr(closed(ch,ch),3i),expected,AbsTol=1e-10);
end
end

function testDirectionalFilter(testCase)
s = tf('s');
L = ss([1 1 0; 1 1 0; 0 0 .1])*(30/(s+30));
[F,info] = ch5_rt_design_filter(L,[3;9],LowpassScale=.6,NotchTriggerDB=-15);
verifySize(testCase,F,[3 3]);
verifyTrue(testCase,any(info.triggered));
verifyLessThan(testCase,norm(dcgain(F)-eye(3),'fro'),1e-8);
verifyLessThan(testCase,max(real(pole(F))),0);
response = freqresp(F,2*pi*3);
verifyGreaterThan(testCase,abs(response(1,2)),1e-3);
end

function testNarrowElasticPeakResolution(testCase)
s = tf('s');
wn = 2*pi*5.137;
sigma = 1e-4;
G = .01*wn^2/(s^2+2*sigma*s+wn^2);
L = append(G,ss(.01),ss(.01));
peaks = ch5_rt_elastic_peaks(L,[5;8],-sigma+1i*wn);
expected = 20*log10(.01*wn/(2*sigma));
verifyLessThan(testCase,abs(peaks.L_peak_el_dB-expected),.001);
verifyLessThan(testCase,abs(peaks.L_peak_el_channels_dB(1)-expected),.001);
[~,info] = ch5_rt_design_filter(L,[5;8],NotchTriggerDB=-6,ModalPoles=-sigma+1i*wn);
verifyTrue(testCase,info.triggered(1));
end

function testDrydenLyapunovIntegral(testCase)
cl = testCase.TestData.cl;
n = size(cl.A,1);
g = ch5_rt_gust_lyapunov(cl,1.2,StressMap=zeros(1,n),TrimStress=10,AllowStress=20);
verifyLessThan(testCase,g.lyapunov_residual,1e-8);
verifyEqual(testCase,g.gust_variance,1.44,RelTol=1e-12);
system = ss(g.A,g.B,g.C(1,:),0);
integralValue = integral(@(w) spectrum(system,w),0,Inf,RelTol=1e-8,AbsTol=1e-12)/pi;
relativeError = abs(sqrt(integralValue)/g.wrbm_rms_Nm(1)-1);
fprintf('DRYDEN_CHECK residual=%.12g integral_RMS_relative_error=%.12g\n',g.lyapunov_residual,relativeError);
verifyLessThan(testCase,relativeError,1e-4);
verifyEqual(testCase,g.stress_ratio,.5,AbsTol=1e-12);
end

function values = spectrum(system,w)
values = zeros(size(w));
for j = 1:numel(w)
    values(j) = abs(evalfr(system,1i*w(j)))^2;
end
end

function testOneCosineSixGradients(testCase)
cl = testCase.TestData.cl;
sim = ch5_rt_simulate(cl,Mode="gust",Uref=.5,Dt=.05);
verifyEqual(testCase,numel(sim.cases),6);
verifyTrue(testCase,sim.finite);
verifyTrue(testCase,sim.no_saturation);
verifyGreaterThan(testCase,sim.tip_rms_m,0);
verifyLessThanOrEqual(testCase,sim.tip_rms_m,sim.tip_peak_m+1e-12);
verifyGreaterThan(testCase,sim.tip_peak_m,0);
verifyEqual(testCase,sim.profile_s,[1 1.5 8 8.5 15]);
end

function testBttWindowAndLimits(testCase)
cl = testCase.TestData.cl;
sim = ch5_rt_simulate(cl,Dt=.05);
verifyTrue(testCase,sim.finite);
verifyEqual(testCase,numel(sim.cases),2);
verifyEqual(testCase,[sim.cases{1}.trial sim.cases{2}.trial],[1 2]);
verifyEqual(testCase,sim.cases{1}.time_s(end),10);
verifyEqual(testCase,sim.profile_s,[1 1.5 8 8.5 10]);
ix = cl.model.idx.act;
x = sim.cases{1}.state;
verifyLessThanOrEqual(testCase,max(abs(x(ix(1:2:6),:)),[],2),deg2rad([40;20;30])+1e-10);
verifyLessThanOrEqual(testCase,max(abs(x(ix(2:2:6),:)),[],'all'),deg2rad(60)+1e-10);
pulseLow = ch5_rt_simulate(cl,Dt=.05,CommandShape="pulse");
verifyEqual(testCase,pulseLow.cases{1}.time_s(end),15);
cl.model.mach = 8;
high = ch5_rt_simulate(cl,Dt=.05);
verifyEqual(testCase,high.profile_s,[1 1.5 10.5 11 15]);
pulseHigh = ch5_rt_simulate(cl,Dt=.05,CommandShape="pulse");
verifyEqual(testCase,pulseHigh.profile_s,[1 1.5 10.5 11 20]);
end

function testPressureBracket(testCase)
scan = ch5_rt_scan_pressure(@(x) [x-2 x-2.5],Refine=true);
verifyTrue(testCase,scan.pass_1p44);
verifyLessThan(testCase,max(abs(scan.qF_lower_ratio-[2 2.5])),.001);
verifyLessThan(testCase,max(scan.qF_upper_ratio-scan.qF_lower_ratio),.001);
failed = ch5_rt_scan_pressure(@(x) [x-1.2 x-2.5]);
verifyFalse(testCase,failed.pass_1p44);
end

function testVerdictAndObjective(testCase)
cl = testCase.TestData.cl;
cl.GM_dB = [10 10 10];
cl.PM_deg = [60 60 60];
cl.L_peak_el_dB = -10;
cl.L_peak_el_channels_dB = [-10 -10 -10];
cl.damping_pass = true;
gust = struct('position_3sigma_margin_rad',ones(3,1),'rate_3sigma_margin_rad_s',ones(3,1), ...
    'stress_ratio',.5,'lyapunov_residual',1e-12);
sim = struct('finite',true,'no_saturation',true);
metrics = struct('r1_pass',true,'eta_delta',[1 1 1], ...
    'maneuver_tip_m',ones(5,1),'gust_wrbm_Nm',2*ones(5,1),'gust_tip_m',ones(5,1));
refs = struct('w_ref_m',ones(5,1),'M_ref_Nm',2*ones(5,1));
v = ch5_rt_evaluate_verdict(cl,gust,sim,struct('pass_1p44',true),metrics,refs);
verifyTrue(testCase,v.pass);
verifyEqual(testCase,v.J_S_D,1,AbsTol=1e-12);
gust.stress_ratio = NaN;
v = ch5_rt_evaluate_verdict(cl,gust,sim,struct('pass_1p44',true),metrics,refs);
verifyFalse(testCase,v.pass);
gust.stress_ratio = .5;
cl.L_peak_el_channels_dB(3) = -5;
v = ch5_rt_evaluate_verdict(cl,gust,sim,struct('pass_1p44',true),metrics,refs);
verifyFalse(testCase,v.gates.elastic_return);
end

function testRetuneFunnelAndFourCases(testCase)
evaluator = @(x,f,s) struct('pass',true,'score',sum(log10(x).^2)+double(s)/100+0*sum(f));
result = ch5_rt_retune_xc(evaluator,ones(1,8),Budget=4,Filter=true);
verifyTrue(testCase,result.best.pass);
verifyEqual(testCase,result.budget,4);
adapters = struct('native_basis_valid',true,'native_wrbm_valid',true,'shared_hardware',"synthetic", ...
    'evaluate',@(label,x,f,s) struct('pass',true,'score',sum(x)+s+0*strlength(label)+sum(isfinite(f))));
result = run_ch5_rt_pilot_study(adapters,ones(1,8),Budget=3);
verifyTrue(testCase,all(isfield(result,{'C1','C2','C3','C4'})));
verifyEqual(testCase,result.C3.budget,result.C4.budget);
failed = @(x,f,s) struct('pass',false,'score',1/(1+sum(log10(x).^2))+0*sum(f)+0*s);
candidate = ch5_rt_retune_xc(failed,ones(1,8),Budget=4);
verifyFalse(testCase,candidate.best.pass);
verifyLessThan(testCase,candidate.best.score,1);
end

function testM3EnhancedBudgetGridBoundsAndLegacyCompatibility(testCase)
evaluator = @(x,f,s) struct('pass',true,'score',sum(log10(x).^2)+sum((f-[1 -8]).^2)+0*s);
legacy = ch5_rt_retune_xc(evaluator,ones(1,8),Budget=5,Filter=true);
explicit = ch5_rt_retune_xc(evaluator,ones(1,8),Budget=5,Filter=true,Mode="m2_legacy");
verifyEqual(testCase,legacy,explicit);
enhanced = ch5_rt_retune_xc(evaluator,ones(1,8),Budget=64,Filter=true,Mode="m3_enhanced");
repeat = ch5_rt_retune_xc(evaluator,ones(1,8),Budget=64,Filter=true,Mode="m3_enhanced");
verifyEqual(testCase,enhanced.parameters,repeat.parameters);
verifyEqual(testCase,enhanced.parameters(1:12,1:8),ones(12,8));
[lowpass,trigger] = ndgrid([.45 .75 1.05 1.45],[-10.5 -8 -5.5]);
verifyEqual(testCase,sortrows(enhanced.parameters(1:12,9:10)),sortrows([lowpass(:) trigger(:)]));
lo = [-2 -2 -2 0 -2 -2 -3 -2];hi = [3 4 2 4 4 2 3 3];
verifyTrue(testCase,all(log10(enhanced.parameters(:,1:8))>=lo-1e-12,'all'));
verifyTrue(testCase,all(log10(enhanced.parameters(:,1:8))<=hi+1e-12,'all'));
verifyTrue(testCase,all(enhanced.parameters(:,9:10)>=[.25 -11.5],'all'));
verifyTrue(testCase,all(enhanced.parameters(:,9:10)<=[2 -4],'all'));
verifyEqual(testCase,numel(enhanced.history),64);
verifyTrue(testCase,all([enhanced.history.stage]==3));
end

function testM3FastBttAndM2DefaultEquivalence(testCase)
mainRoot = fullfile(fileparts(testCase.TestData.root),'AeroCtrlStruc');
addpath(fullfile(mainRoot,'matlab/rt_morph_coopt'));
reference = struct('rigid',testCase.TestData.rigid,'K',testCase.TestData.cl.K,'mach',4, ...
    'condition',struct('E_GPa',70,'sigma_w_m_s',1,'sigma_allow_MPa',1e6));
stress = struct('StressTensorMap_E0',zeros(2,3,12),'TrimVM_by_subcase_Pa',zeros(2,5));
packet = testCase.TestData.packet;
legacy = ch5_rt_case_evaluate(reference,packet,"C4",ones(1,8),[1 -6],0,stress,Stage=2);
explicit = ch5_rt_case_evaluate(reference,packet,"C4",ones(1,8),[1 -6],0,stress,Stage=2,FastBTT=false);
verifyEqual(testCase,legacy,explicit);
fast = ch5_rt_case_evaluate(reference,packet,"C4",ones(1,8),[1 -6],0,stress,Stage=2,FastBTT=true);
verifyEqual(testCase,fast.K,legacy.K,AbsTol=1e-12);
verifyEqual(testCase,fast.PM_deg,legacy.PM_deg,AbsTol=1e-6);
verifyEqual(testCase,fast.L_peak_el_dB,legacy.L_peak_el_dB,AbsTol=1e-6);
clock = tic;
result = ch5_rt_case_evaluate(reference,packet,"C4",ones(1,8),[1 -6],0,stress,Stage=3,FastBTT=true);
verifyLessThan(testCase,toc(clock),2);
verifyTrue(testCase,isfield(result,'J_C') && isfield(result,'flight_quality'));
verifyTrue(testCase,isfinite(result.J_C));
verifyEqual(testCase,result.gates.r1_quality,result.flight_quality.r1_pass);
end

function testM3HardwareReferenceMassTransferAndTrim(testCase)
temp = string(tempname(testCase.TestData.scratch));mkdir(temp);cleanup = onCleanup(@() rmdir(temp,'s'));
config = load_test_config(testCase.TestData.root);
configFile = fullfile(temp,'config.json');write_fixture_json(configFile,config);
handoff = jsondecode(fileread(config.handoff));
for geom = ["M00","PF_S_star"]
    name = "D3_01";source = handoff.strategies.M00_ref_on_S.per_mach(1);
    if geom=="PF_S_star"
        name = name+"_PF_S_star";source = handoff.strategies.P_F_S_star_knee.per_mach(1);
    end
    folder = fullfile(temp,'output/MA37B_RT_Ch5_ASE/m3_hardware_screening',name,'results_analysis');mkdir(folder);
    hardware = struct('candidate_id',"D3_01",'geom',geom,'total_mass_kg',source.native_mass_kg, ...
        'cg_total_basic_m',source.native_cg_basic_m,'I_total_frd_kg_m2',source.native_I_frd_kg_m2);
    write_fixture_json(fullfile(fileparts(folder),'hardware_mass_properties.json'),hardware);
    basis = struct('native_basis_valid',true,'wrbm_native_valid',true,'total_mass_kg',hardware.total_mass_kg, ...
        'cg_basic_m',hardware.cg_total_basic_m,'I_frd_kg_m2',hardware.I_total_frd_kg_m2);
    save(fullfile(folder,'modal_basis.mat'),'-struct','basis');
    refs = ch5_rt_hardware_reference(configFile,"D3_01",Geom=geom);
    verifyEqual(testCase,numel(refs),5);
    for k = 1:5
        r = refs{k};verifyEqual(testCase,r.rigid.mass,hardware.total_mass_kg);
        verifyEqual(testCase,r.rigid.I,hardware.I_total_frd_kg_m2);
        verifyLessThan(testCase,norm(r.rigid.rhs(r.rigid.trim_x,deg2rad(r.rigid.trim_deg)),inf),1e-8);
        verifyTrue(testCase,all(isfinite([r.static_metrics.SM r.static_metrics.Cn_beta_dyn r.static_metrics.LCDP])));
    end
    basis.cg_basic_m(1) = basis.cg_basic_m(1)+.001;save(fullfile(folder,'modal_basis.mat'),'-struct','basis');
    verifyError(testCase,@() ch5_rt_hardware_reference(configFile,"D3_01",Geom=geom),'Ch5RT:Mass');
end
end

function testM3NativeGatesAndNullSafeBlockedSummary(testCase)
temp = string(tempname(testCase.TestData.scratch));mkdir(temp);cleanup = onCleanup(@() rmdir(temp,'s'));
config = load_test_config(testCase.TestData.root);
configFile = fullfile(temp,'config.json');write_fixture_json(configFile,config);
root = fullfile(temp,'output/MA37B_RT_Ch5_ASE/m3_hardware_screening');
for mach = [.6 1.4 4 8 12]
    leaf = "gaf_sub4_Ma"+replace(sprintf('%.1f',mach),'.','p');
    pk = 'RFA_native_PK_validation.json';
    if mach>4
        leaf = "piston_Ma"+replace(sprintf('%.1f',mach),'.','p');pk = 'piston_PK_validation.json';
    end
    directory = fullfile(root,'D3_01',leaf);mkdir(directory);
    write_fixture_json(fullfile(directory,'rfa_final_validation.json'),struct('status',"PASS"));
    write_fixture_json(fullfile(directory,pk),struct('status',"FAIL"));
end
study = run_ch5_rt_d3_screening(configFile,Candidates="D3_01");
verifyFalse(testCase,study.candidates{1}.models_pass);
verifyEqual(testCase,study.candidates{1}.feasible_mach_count_zeta00,0);
verifyEqual(testCase,study.candidates{1}.stable_count,0);
verifyTrue(testCase,isnan(study.candidates{1}.J_S_D));
json = jsondecode(fileread(fullfile(root,'results_analysis/D3_hardware_screening_sub4_M00.json')));
verifyEmpty(testCase,json.candidates.J_S_D);
verifyFalse(testCase,isfile(fullfile(root,'D3_01/results_analysis/hardware_rigid_reference.json')));
end

function config = load_test_config(root)
path = fullfile(root,'project_config_ch5_rt_ase.json');
if ~ispc && isfile(fullfile(root,'project_config_ch5_rt_ase_linux.json'))
    path = fullfile(root,'project_config_ch5_rt_ase_linux.json');
end
config = jsondecode(fileread(path));
end

function write_fixture_json(path,value)
fid = fopen(path,'w','n','UTF-8');assert(fid>=0);cleanup = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value));
end

function testM3ScreeningEvaluationResumeAndComplexJson(testCase)
temp = string(tempname(testCase.TestData.scratch));mkdir(temp);cleanup = onCleanup(@() rmdir(temp,'s'));
config = load_test_config(testCase.TestData.root);
configFile = fullfile(temp,'config.json');write_fixture_json(configFile,config);
handoff = jsondecode(fileread(config.handoff));source = handoff.strategies.M00_ref_on_S.per_mach(1);
root = fullfile(temp,'output/MA37B_RT_Ch5_ASE/m3_hardware_screening');
folder = fullfile(root,'D3_01');analysis = fullfile(folder,'results_analysis');mkdir(analysis);
hardware = struct('candidate_id',"D3_01",'geom',"M00",'total_mass_kg',source.native_mass_kg, ...
    'cg_total_basic_m',source.native_cg_basic_m,'I_total_frd_kg_m2',source.native_I_frd_kg_m2);
write_fixture_json(fullfile(folder,'hardware_mass_properties.json'),hardware);
packet = testCase.TestData.packet;
packet.total_mass_kg = hardware.total_mass_kg;packet.cg_basic_m = hardware.cg_total_basic_m;
packet.I_frd_kg_m2 = hardware.I_total_frd_kg_m2;
save(fullfile(analysis,'modal_basis.mat'),'-struct','packet');
stress = struct('StressTensorMap_E0',zeros(2,3,12),'TrimVM_by_subcase_Pa',zeros(2,5));
save(fullfile(analysis,'native_modal_stress.mat'),'-struct','stress');
native = struct('wrbm_pass',true,'conditions',repmat(struct('pass_gate',true,'stress_p995_Pa',0),1,5));
write_fixture_json(fullfile(analysis,'native_static_checks.json'),native);
for mach = [.6 1.4 4 8 12]
    leaf = "gaf_sub4_Ma"+replace(sprintf('%.1f',mach),'.','p');pk = 'RFA_native_PK_validation.json';
    if mach>4
        leaf = "piston_Ma"+replace(sprintf('%.1f',mach),'.','p');pk = 'piston_PK_validation.json';
    end
    directory = fullfile(folder,leaf);mkdir(directory);
    write_fixture_json(fullfile(directory,'rfa_final_validation.json'),struct('status',"PASS"));
    write_fixture_json(fullfile(directory,pk),struct('status',"PASS"));
    save(fullfile(directory,'validated_hybrid_packet.mat'),'-struct','packet');
end
first = run_ch5_rt_d3_screening(configFile,Candidates="D3_01",Budget=1,Dampings=0);
second = run_ch5_rt_d3_screening(configFile,Candidates="D3_01",Budget=1,Dampings=0,Resume=true);
verifyEqual(testCase,first,second);
verifyTrue(testCase,first.candidates{1}.models_pass);
record = first.candidates{1}.records{1};
verifyTrue(testCase,isfield(record,'sigma_max') && isfield(record,'failed_gates'));
json = jsondecode(fileread(fullfile(root,'results_analysis/D3_hardware_screening_sub4_M00.json')));
verifyTrue(testCase,isfield(json.candidates.records(1).modal_closed.pole,'real'));
verifyTrue(testCase,isfield(json.candidates.records(1).modal_closed.pole,'imag'));
end

function [packet,rigid] = fixture()
A = diag([-1 -1 -2 -3 -4 -1.5]);
B = [1 0 0; 0 .15 1; 0 1 .2; 1 0 0; 0 .1 1; 0 1 0];
rigid = struct('A',A,'B',B,'mass',1000,'I',diag([2000 3000 4000]), ...
    'speed',300,'mach',4,'trim_deg',[0;0;0],'trim_x',zeros(6,1), ...
    'rhs',@(x,u) A*x+B*u-.01*x.^3);
polynomial = zeros(3,18,22);
polynomial(2,7:18,7:18) = -.5*eye(12);
polynomial(1,7:18,22) = .2;
polynomial(1,7:18,19:21) = .01;
packet = struct('polynomial',polynomial,'D',zeros(18,2),'E',zeros(2,22),'beta',[.2;1], ...
    'cref_m',4,'qbar_Pa',1,'frequency_Hz',(3:14)', ...
    'native_basis_valid',true,'wrbm_native_valid',true,'imu_slopes_frd',zeros(3,12), ...
    'imu_displacement_frd',.01*ones(3,12),'imu_arm_frd_m',zeros(3,1), ...
    'tip_up_m',.1*ones(2,12),'wrbm_Nm',100*ones(2,12));
end
