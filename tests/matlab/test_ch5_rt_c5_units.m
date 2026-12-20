function tests = test_ch5_rt_c5_units
%TEST_CH5_RT_C5_UNITS Self-contained C4p/C5a/C5b, CommandShape, and reference builder tests.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
testCase.TestData.oldPath = path;
testCase.TestData.oldTmp = getenv('TMP');
testCase.TestData.oldTemp = getenv('TEMP');
testCase.TestData.oldTmpDir = getenv('TMPDIR');
if ispc
    scratch = 'D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp';
else
    scratch = '/tmp/panx_ch5_rt_scratch/tmp';
end
if ~isfolder(scratch)
    mkdir(scratch);
end
setenv('TMP', scratch);
setenv('TEMP', scratch);
setenv('TMPDIR', scratch);
clear tempdir
addpath(fullfile(root, 'matlab', 'ch5_rt_ase'), ...
    fullfile(root, 'matlab', 'rt_morph_coopt'), ...
    fullfile(root, 'matlab', 'rigid6dof'));
testCase.TestData.root = root;
testCase.TestData.scratch = scratch;
[packet, rigid, ref] = synthetic_ase_fixture();
testCase.TestData.packet = packet;
testCase.TestData.rigid = rigid;
testCase.TestData.ref = ref;
testCase.TestData.model = ch5_rt_parameters(packet, rigid, Zeta=0.01, IMUStation="imu_fwd");
end

function teardownOnce(testCase)
path(testCase.TestData.oldPath);
setenv('TMP', testCase.TestData.oldTmp);
setenv('TEMP', testCase.TestData.oldTemp);
setenv('TMPDIR', testCase.TestData.oldTmpDir);
clear tempdir
end

function testC4pDcGainAndC5aInvariance(testCase)
model = testCase.TestData.model;
ref = testCase.TestData.ref;
cl0 = ch5_rt_closed_loop(model, ref.weights, Diagnostics=true);

[F4p, ~] = ch5_rt_design_filter(cl0.loop, model.frequency_Hz, Decoupled=true, ...
    LowpassScale=1.0, LowpassScaleLat=1.2, LowpassScaleRud=0.6, ...
    NotchTriggerDB=-8.5, ModalPoles=cl0.modal_open.pole);
verifyLessThan(testCase, norm(dcgain(F4p) - eye(3), 'fro'), 1e-8);

[F5a, ~] = ch5_rt_design_filter(cl0.loop, model.frequency_Hz, Decoupled=true, RowNormMIMO=true, ...
    LowpassScale=1.8, LowpassScaleLat=2.0, LowpassScaleRud=1.0, NotchTriggerDB=-9.5, ...
    NotchDenominatorZeta=0.10, NotchPasses=3, ModalPoles=cl0.modal_open.pole);
cr = freqresp(F5a, 1.0);
verifyLessThan(testCase, norm(cr(1, 2:3), 'fro'), 1e-10);
verifyLessThan(testCase, norm(cr(2:3, 1), 'fro'), 1e-10);

cl5_0 = ch5_rt_closed_loop(model, ref.weights, Filter=F5a, FeedforwardGain=zeros(3, 2));
Kff = [0.9 * cl0.K(:, 1), 0.9 * cl0.K(:, 6)];
cl5_f = ch5_rt_closed_loop(model, ref.weights, Filter=F5a, FeedforwardGain=Kff);
verifyLessThan(testCase, abs(cl5_0.sigma_max - cl5_f.sigma_max), 1e-12);
verifyLessThan(testCase, max(abs(cl5_0.GM_dB - cl5_f.GM_dB)), 1e-10);
verifyLessThan(testCase, max(abs(cl5_0.PM_deg - cl5_f.PM_deg)), 1e-10);
verifyLessThan(testCase, abs(cl5_0.L_peak_el_dB - cl5_f.L_peak_el_dB), 1e-10);
end

function testC5bKalmanLoopClosureIdentity(testCase)
model = testCase.TestData.model;
ref = testCase.TestData.ref;
lqgP = [0.0, -1.0, -1.0, -9.0, 2.5, 0.5, 0.5];
clb = ch5_rt_lqg_observer(model, ref.weights, lqgP, SigmaW=ref.condition.sigma_w_m_s, Diagnostics=true);
verifyTrue(testCase, logical(clb.valid));
verifyLessThan(testCase, clb.sigma_max, 0);

keep = setdiff(1:size(clb.A, 1), model.idx.gust);
eAcl = eig(clb.A(keep, keep));
eFb = pole(feedback(clb.loop, eye(3)));
verifyEqual(testCase, numel(eAcl), numel(eFb));
eigErr = eig_multiset_rel_err(eAcl, eFb);
verifyLessThan(testCase, eigErr, 1e-5);
end

function relErr = eig_multiset_rel_err(a, b)
% Match eigenvalues 1-to-1 so conjugate pairs or repeated roots never flip order.
a = a(:);
b = b(:);
remaining = b;
maxDiff = 0;
for i = 1:numel(a)
    [d, idx] = min(abs(remaining - a(i)));
    maxDiff = max(maxDiff, d);
    remaining(idx) = [];
end
relErr = maxDiff / max(1, max(abs(a)));
end

function testSchurElasticPeaksAndNotchDc(testCase)
model = testCase.TestData.model;
ref = testCase.TestData.ref;
cl0 = ch5_rt_closed_loop(model, ref.weights, Diagnostics=true);
[F5a, ~] = ch5_rt_design_filter(cl0.loop, model.frequency_Hz, Decoupled=true, RowNormMIMO=true, ...
    LowpassScale=1.8, LowpassScaleLat=2.0, LowpassScaleRud=1.0, NotchTriggerDB=-9.5, ...
    NotchDenominatorZeta=0.10, NotchPasses=3, ModalPoles=cl0.modal_open.pole);
cl5_f = ch5_rt_closed_loop(model, ref.weights, Filter=F5a, FeedforwardGain=[0.9 * cl0.K(:, 1), 0.9 * cl0.K(:, 6)]);

pk = ch5_rt_elastic_peaks(cl5_f.loop, model.frequency_Hz, [cl5_f.modal_open.pole; cl5_f.modal_closed.pole]);
refResp = freqresp(cl5_f.loop, pk.sample_rad_s);
refVals = zeros(numel(pk.sample_rad_s), 4);
others = [2 3; 1 3; 1 2];
for k = 1:numel(pk.sample_rad_s)
    R = refResp(:, :, k);
    refVals(k, 1) = max(svd(R));
    for ch = 1:3
        o = others(ch, :);
        M = eye(2) + R(o, o);
        refVals(k, ch + 1) = abs(R(ch, ch) - R(ch, o) * (M \ R(o, ch)));
    end
end
verifyLessThan(testCase, max(abs(pk.sample_values - refVals), [], 'all'), 1e-9);
verifyLessThan(testCase, norm(dcgain(F5a) - eye(3), 'fro'), 1e-10);
cr = freqresp(F5a, 1.0);
verifyLessThan(testCase, max(norm(cr(1, 2:3), 'fro'), norm(cr(2:3, 1), 'fro')), 1e-12);
end

function testCommandShapeDefaultStepVsPulseAndActuatorHistory(testCase)
model = testCase.TestData.model;
ref = testCase.TestData.ref;
packet = testCase.TestData.packet;
lqgP = [0.0, -1.0, -1.0, -9.0, 2.5, 0.5, 0.5];
clb = ch5_rt_lqg_observer(model, ref.weights, lqgP, SigmaW=ref.condition.sigma_w_m_s, Diagnostics=true);
verifyTrue(testCase, logical(clb.valid));
verifyLessThan(testCase, clb.sigma_max, 0);

% Default CommandShape must be ideal "step" (15 s window at Ma=12).
simStep = ch5_rt_simulate(clb, Mode="btt", Dt=0.05);
verifyEqual(testCase, simStep.command_shape, "step");
verifyEqual(testCase, simStep.cases{1}.time_s(end), 15);
verifyEqual(testCase, size(simStep.cases{1}.actuator_deg), [3, numel(simStep.cases{1}.time_s)]);
tPre = simStep.cases{1}.time_s <= 1.0 + 1e-12;
verifyLessThan(testCase, max(abs(simStep.cases{1}.state(1:6, tPre)), [], 'all'), 1e-12);
yEndStep = simStep.cases{2}.state(6, end) / deg2rad(5);
verifyGreaterThan(testCase, yEndStep, 0.70);
verifyLessThan(testCase, yEndStep, 1.15);

% Explicit "pulse" must use 20 s window at Ma=12 and return near zero.
simPulse = ch5_rt_simulate(clb, Mode="btt", CommandShape="pulse", Dt=0.05);
verifyEqual(testCase, simPulse.command_shape, "pulse");
verifyEqual(testCase, simPulse.cases{1}.time_s(end), 20);
yEndPulse = simPulse.cases{2}.state(6, end) / deg2rad(5);
verifyLessThan(testCase, abs(yEndPulse), 0.15);

stress = struct('TrimVM_by_subcase_Pa', zeros(1, 5), 'StressTensorMap_E0', zeros(1, 3, 12));
evStep = ch5_rt_case_evaluate(ref, packet, "C5b", ref.weights, lqgP, 0.01, stress, ...
    Stage=3, Full=false, FastBTT=true, EvaluateStableMetrics=true, IMUStation="imu_fwd");
verifyEqual(testCase, evStep.flight_quality.command_shape, "step");
yr = evStep.maneuver.cases{2}.state(6, end) / deg2rad(5);
expectedEndErr = abs(yr - 1.0) * 100;
verifyLessThan(testCase, abs(evStep.flight_quality.roll_end_error_pct - expectedEndErr), 1e-8);
verifyEqual(testCase, size(evStep.maneuver.cases{1}.actuator_deg), [3, numel(evStep.maneuver.cases{1}.time_s)]);

evPulse = ch5_rt_case_evaluate(ref, packet, "C5b", ref.weights, lqgP, 0.01, stress, ...
    Stage=3, Full=false, FastBTT=true, EvaluateStableMetrics=true, IMUStation="imu_fwd", CommandShape="pulse");
verifyEqual(testCase, evPulse.flight_quality.command_shape, "pulse");
verifyEqual(testCase, evPulse.maneuver.cases{1}.time_s(end), 20);
end

function testBuildReferenceSurrogateAndNativeFluent(testCase)
[config, ch3Model, nativeCases, hw, seeds, refLD] = synthetic_reference_fixture(testCase.TestData.root);

[surrEntries, surrMeta] = ch5_rt_build_reference(config, Hardware=hw, SeedEntries=seeds, ...
    X_m=[0 0 0], AeroSource="surrogate", TrimMode="multistart", StaticOverlay="none", ...
    Ch3Model=ch3Model, SetupScratch=false);
verifyEqual(testCase, surrMeta.main_root, string(testCase.TestData.root));
verifyEqual(testCase, numel(surrEntries), 5);
for k = 1:5
    e = surrEntries{k};
    verifyLessThan(testCase, norm(e.rigid.rhs(e.rigid.trim_x, deg2rad(e.rigid.trim_deg)), inf), 1e-8);
    verifyTrue(testCase, all(isfinite([e.static_metrics.SM, e.static_metrics.Cn_beta_dyn, ...
        e.static_metrics.LCDP, e.K_A_mach, e.CL_alpha, e.CL_de, e.L_over_D])));
    verifyGreaterThan(testCase, e.static_metrics.SM, 0);
    verifyGreaterThan(testCase, e.K_A_mach, 0);
end

[natEntries, ~] = ch5_rt_build_reference(config, Hardware=hw, SeedEntries=seeds, ...
    AeroSource="native_fluent", NativeCases=nativeCases, NativeConfigName="PF_SYN", ...
    TrimMode="single", StaticOverlay="none", ReferenceLD=refLD, SetupScratch=false);
verifyEqual(testCase, numel(natEntries), 5);
for k = 1:5
    es = surrEntries{k};
    en = natEntries{k};
    verifyLessThan(testCase, norm(en.rigid.rhs(en.rigid.trim_x, deg2rad(en.rigid.trim_deg)), inf), 1e-8);
    verifyLessThan(testCase, abs(en.static_metrics.SM - es.static_metrics.SM), 1e-8);
    verifyLessThan(testCase, abs(en.static_metrics.Cn_beta_dyn - es.static_metrics.Cn_beta_dyn), 1e-8);
    verifyLessThan(testCase, abs(en.static_metrics.LCDP - es.static_metrics.LCDP), 1e-8);
    verifyLessThan(testCase, abs(en.K_A_mach - es.K_A_mach), 1e-8);
end

step8 = repmat(struct('dC_el_alpha', [0.01; 0.99; -0.02; 0.99; -0.03; 0.99], ...
    'dC_el_beta', [0.99; 0.04; 0.99; -0.01; 0.99; 0.02], ...
    'dC_el_de', [0.0; 0.99; -0.01; 0.99; 0.05; 0.99], ...
    'dC_el_da', [0.99; 0.0; 0.99; 0.02; 0.99; 0.0], ...
    'dC_el_dr', zeros(6, 1), 'eta_dr_caero', 0.85, 'eta_dr_roll_caero', 0.80), 1, 5);
fixedEntries = ch5_rt_build_reference(config, Hardware=hw, SeedEntries=seeds, ...
    AeroSource="native_fluent", NativeCases=nativeCases, NativeConfigName="PF_SYN", ...
    TrimMode="fixed", StaticOverlay="step8", Step8Entries=step8, ReferenceLD=refLD, SetupScratch=false);
e1 = fixedEntries{1};
verifyEqual(testCase, e1.eta_source, "STEP8_NATIVE");
verifyEqual(testCase, e1.static_P.angleGain([2 4 6], 1), e1.P.angleGain([2 4 6], 1), AbsTol=1e-12);
verifyEqual(testCase, e1.static_P.angleGain([1 3 5], 2), e1.P.angleGain([1 3 5], 2), AbsTol=1e-12);
verifyEqual(testCase, e1.static_P.controlGain(6, 3), 0.85 * e1.P.controlGain(6, 3), AbsTol=1e-12);
verifyEqual(testCase, e1.static_P.controlGain(4, 3), 0.80 * e1.P.controlGain(4, 3), AbsTol=1e-12);

badBasis = struct('native_basis_valid', true, 'wrbm_native_valid', true, ...
    'total_mass_kg', hw.total_mass_kg * 1.01, 'cg_basic_m', hw.cg_total_basic_m, ...
    'I_frd_kg_m2', hw.I_total_frd_kg_m2);
verifyError(testCase, @() ch5_rt_build_reference(config, Hardware=hw, SeedEntries=seeds, ...
    AeroSource="native_fluent", NativeCases=nativeCases, NativeConfigName="PF_SYN", ...
    RequireModal=true, ModalBasis=badBasis, SetupScratch=false), 'Ch5RT:Mass');

% Strict P2-3 guards: missing scratch, multi-hardware modal check, bad lengths, Mach mismatch, missing ReferenceLD
verifyError(testCase, @() ch5_rt_build_reference(config, Hardware=hw, SeedEntries=seeds, ...
    AeroSource="native_fluent", NativeCases=nativeCases, NativeConfigName="PF_SYN", ...
    SetupScratch=true), 'Ch5RT:Config');

goodBasis = struct('native_basis_valid', true, 'wrbm_native_valid', true, ...
    'total_mass_kg', hw.total_mass_kg, 'cg_basic_m', hw.cg_total_basic_m, ...
    'I_frd_kg_m2', hw.I_total_frd_kg_m2);
hwBad2 = repmat(hw, 1, 5);
hwBad2(2).total_mass_kg = hw.total_mass_kg * 1.05;
verifyError(testCase, @() ch5_rt_build_reference(config, Hardware=hwBad2, SeedEntries=seeds, ...
    AeroSource="native_fluent", NativeCases=nativeCases, NativeConfigName="PF_SYN", ...
    RequireModal=true, ModalBasis=goodBasis, SetupScratch=false), 'Ch5RT:Mass');

verifyError(testCase, @() ch5_rt_build_reference(config, Hardware=hw, SeedEntries=seeds(1:4), ...
    AeroSource="native_fluent", NativeCases=nativeCases, NativeConfigName="PF_SYN", ...
    SetupScratch=false), 'Ch5RT:InputLength');

badSeeds = seeds;
for k = 1:5
    badSeeds(k).Mach = config.conditions(k).mach;
end
badSeeds(3).Mach = 9.9;
verifyError(testCase, @() ch5_rt_build_reference(config, Hardware=hw, SeedEntries=badSeeds, ...
    AeroSource="native_fluent", NativeCases=nativeCases, NativeConfigName="PF_SYN", ...
    SetupScratch=false), 'Ch5RT:MachMismatch');

verifyError(testCase, @() ch5_rt_build_reference(config, Hardware=hw, SeedEntries=seeds, ...
    AeroSource="native_fluent", NativeCases=nativeCases, NativeConfigName="PF_SYN", ...
    RequireReferenceLD=true, SetupScratch=false), 'Ch5RT:ReferenceLD');
end

function [packet, rigid, ref] = synthetic_ase_fixture()
A = diag([-1 -1 -2 -3 -4 -1.5]);
B = [1 0 0; 0 0.15 1; 0 1 0.2; 1 0 0; 0 0.1 1; 0 1 0];
rigid = struct('A', A, 'B', B, 'mass', 1000, 'I', diag([2000 3000 4000]), ...
    'speed', 300, 'mach', 12, 'trim_deg', [0; 0; 0], 'trim_x', zeros(6, 1), ...
    'rhs', @(x, u) A*x + B*u - 0.01*x.^3);
polynomial = zeros(3, 18, 22);
polynomial(2, 7:18, 7:18) = -0.5 * eye(12);
polynomial(1, 7:18, 22) = 0.2;
polynomial(1, 7:18, 19:21) = 0.01;
packet = struct('polynomial', polynomial, 'D', zeros(18, 2), 'E', zeros(2, 22), 'beta', [0.2; 1], ...
    'cref_m', 4, 'qbar_Pa', 1, 'frequency_Hz', (3:14)', ...
    'native_basis_valid', true, 'wrbm_native_valid', true, 'imu_slopes_frd', zeros(3, 12), ...
    'imu_displacement_frd', 0.01 * ones(3, 12), 'imu_arm_frd_m', zeros(3, 1), ...
    'tip_up_m', 0.1 * ones(2, 12), 'wrbm_Nm', 100 * ones(2, 12));
ref = struct('rigid', rigid, 'weights', ones(1, 8), 'mach', 12, ...
    'condition', struct('E_GPa', 35, 'sigma_w_m_s', 0.5, 'U_ref_m_s', 0.5, 'sigma_allow_MPa', 1e6));
end

function [config, ch3Model, nativeCases, hw, seeds, refLD] = synthetic_reference_fixture(repoRoot)
machs = [0.6, 1.4, 4, 8, 12];
nz = [1, 1, 1, 0.89, 0.75];
speeds = [192.3, 413.1, 1204.5, 2597.1, 3937.1];
qnom = [13613, 22652, 15265, 7300, 5943];
conditions = repmat(struct('mach', 0, 'n_z', 1, 'speed_m_s', 0, 'q_nom_Pa', 0), 1, 5);
for k = 1:5
    conditions(k) = struct('mach', machs(k), 'n_z', nz(k), 'speed_m_s', speeds(k), 'q_nom_Pa', qnom(k));
end
config = struct('ch4_root', repoRoot, 'conditions', conditions);

aero21 = [-0.05, -0.10, 0.02, -0.20, -3.00, -0.50, -0.50, -0.10, 0.20, ...
    -0.02, -0.40, -0.80, 0.00, -0.20, 0.02, -0.01, 0.20, 0.00, 0.03, 0.01, -0.10];
origin = [9.0, 0.0, 0.2];
sref = 50.0;
cref = 8.0;
bref = 12.0;
geomMeans = [origin(1), origin(2), origin(3), ...
    log(sqrt(2e4)), log(sqrt(2e5)), log(sqrt(2.2e5)), 0, 0, 0, sref, cref, bref];

geometry = cell(1, 12);
for j = 1:12
    geometry{j} = struct('constant', true, 'y_mean', geomMeans(j));
end
aeroVec = repmat(aero21, 1, 5);
low = cell(1, 105);
correction = cell(1, 105);
zeroReg = struct('choice', 1, 'models', {{struct('spec', struct('kind', "zero"), 'yc', 0)}});
for j = 1:105
    low{j} = struct('constant', true, 'y_mean', aeroVec(j));
    correction{j} = zeroReg;
end

[cx, cy, cz] = ndgrid([-1 1], [-1 1], [-1 1]);
t = (1:53)';
interior = 0.85 * [sin(1.3*t), cos(2.1*t), sin(3.7*t)];
uSites = [cx(:), cy(:), cz(:); interior];
refLD = 2.5 * ones(1, 5);
ch3Model = struct('geometry', {geometry}, 'low', {low}, 'correction', {correction}, ...
    'data', struct('lower', [-40 -15 0], 'upper', [40 15 2500], 'u', uSites, ...
    'ids', (1:61)', 'bare_mass_kg', 31600, 'alpha', zeros(5, 1), 'referenceLD', refLD'));

nativeCases = repmat(struct('config_name', "PF_SYN", 'Mach', 0, 'bare_mass_kg', 31600, ...
    'moment_origin_basic_m', origin, 'sref_m2', sref, 'cref_m', cref, 'bref_m', bref, ...
    'alpha_ref_deg', 0, 'native_aero', aero21), 1, 5);
seeds = repmat(struct('native_trim_alpha_deg', 8, 'native_trim_elevator_deg', -2), 1, 5);
for k = 1:5
    nativeCases(k).Mach = machs(k);
end
hw = struct('total_mass_kg', 35600, 'cg_total_basic_m', [8.8; 0.0; 0.15], ...
    'I_total_frd_kg_m2', diag([2.2e4, 2.3e5, 2.5e5]));
end
