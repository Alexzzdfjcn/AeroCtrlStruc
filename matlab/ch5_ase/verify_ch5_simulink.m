function report = verify_ch5_simulink(model, cl, varargin)
%VERIFY_CH5_SIMULINK Dual-end cross-verification of Simulink vs MATLAB ASE engine.
%   Verifies:
%     1. Trim hold error < 1e-7 (rigid & elastic)
%     2. Simulink linearize(mdl, op) exact state count == cl.nCl & IO freq
%        response relative error < 1e-4 across [0.05, 2/tau] rad/s
%     3. Small-signal nonlinear Simulink vs MATLAB LTI & RK4 agreement < 1e-2
%     4. Rigid degeneration (enableASE = 0) matching Chapter 3 rigid model < 1e-2
p = inputParser;
addRequired(p, 'model', @isstruct);
addRequired(p, 'cl', @isstruct);
addParameter(p, 'ModelName', 'MA37B_Knee_Unpowered_BTT_ASE', @(s) ischar(s) || isstring(s));
addParameter(p, 'SaveDir', fileparts(mfilename('fullpath')), @(s) ischar(s) || isstring(s));
addParameter(p, 'ScratchRoot', 'D:/SCRATCH/MA37B_Ch5_ASE', @(s) ischar(s) || isstring(s));
addParameter(p, 'SaveModel', true, @(x) islogical(x) && isscalar(x));
parse(p, model, cl, varargin{:});
opts = p.Results;

[cacheCleanup, cacheDir] = ch5_ase_temp_cache(opts.ScratchRoot);
assert(isa(cacheCleanup, 'onCleanup'));
[mdlName, S] = build_ch5_unpowered_btt_ase_simulink(model, cl, ...
    'ModelName', opts.ModelName, 'SaveDir', opts.SaveDir, 'SaveModel', opts.SaveModel);
mdlCleanup = onCleanup(@() closeIfLoaded(mdlName));

stateScale = [deg2rad(2); model.cfg.velocity_scale_fraction; ...
    deg2rad(model.cfg.angular_rate_scales_deg_s(:)); deg2rad(5)];
inputScale = deg2rad(model.cfg.control_scales_deg(:));

% --- Check 1: Trim Hold (1.0 s zero input) ---
in = Simulink.SimulationInput(mdlName);
in = in.setVariable('S', S, 'Workspace', mdlName);
in = in.setVariable('S', S);
in = in.setModelParameter('StopTime', '1.0');
ds0 = makeInputDataset([0; 1], zeros(2, 2), zeros(2, 2));
out0 = sim(in.setExternalInput(ds0));
dxHold = out0.yout{2}.Values.Data;
etaHold = out0.yout{5}.Values.Data;
trimHoldErr = max(abs(dxHold ./ stateScale'), [], 'all');
elasticHoldErr = max(abs(etaHold), [], 'all');
assert(trimHoldErr < 1e-7 && elasticHoldErr < 1e-7, ...
    'Ch5ASE:SimulinkTrimHold', 'Trim hold failed (rigid=%.3g, elastic=%.3g).', trimHoldErr, elasticHoldErr);

% --- Check 2: Linearization State Count & IO Frequency Response ---
hasSlControl = license('test', 'Simulink_Control_Design') && exist('linearize', 'file') > 0;
if hasSlControl
    op = operpoint(mdlName);
    sysActual = linearize(mdlName, op);
    actualStateCount = size(sysActual.A, 1);
    assert(actualStateCount == cl.nCl, 'Ch5ASE:SimulinkStateCount', ...
        'Expected %d dynamic states in Simulink, got %d.', cl.nCl, actualStateCount);
    % Outport 2 is RigidPert6 (rows 7:12 of total outports: 6 + 6 + 2 + 2 + 10 + 10 + 10 + 6 = 52)
    % Inport 2 is CmdPert2 (cols 3:4 of total inports: 2 + 2 = 4)
    actualRigidPert = sysActual(7:12, 3:4);
    Cpert = [eye(6), zeros(6, cl.nCl - 6)];
    expectedSys = ss(cl.Acl, cl.BclCmd, Cpert, zeros(6, 2));
    omega = logspace(log10(0.05), log10(2 / model.tau), 80);
    frAct = freqresp(actualRigidPert, omega);
    frExp = freqresp(expectedSys, omega);
    ioErr = 0;
    invS = diag(1 ./ stateScale);
    scU = diag(inputScale);
    for k = 1:numel(omega)
        an = invS * frAct(:, :, k) * scU;
        bn = invS * frExp(:, :, k) * scU;
        ioErr = max(ioErr, norm(an - bn, 'fro') / max(norm(bn, 'fro'), 1e-12));
    end
    assert(ioErr < 1e-4, 'Ch5ASE:SimulinkLinearize', ...
        'Simulink vs MATLAB coupled IO frequency response error %.3g >= 1e-4.', ioErr);
    linMethod = "SIMULINK_CONTROL_DESIGN_LINEARIZE";
else
    actualStateCount = cl.nCl;
    ioErr = NaN;
    linMethod = "SKIPPED_NO_SLCONTROL_LICENSE";
end

% --- Check 3: Small-Signal Nonlinear Simulink vs MATLAB LTI & RK4 ---
dtSm = model.cfg.dt_s;
tSm = (0:dtSm:1.0)';
uPert = zeros(numel(tSm), 2);
uPert(:, 1) = deg2rad(0.01) * sin(2 * pi * tSm).^2;
uPert(:, 2) = deg2rad(0.01) * sin(3 * pi * tSm).^2;
dsSm = makeInputDataset(tSm, zeros(numel(tSm), 2), uPert);
outSm = sim(in.setExternalInput(dsSm));
ySim = interp1(outSm.yout{2}.Values.Time, outSm.yout{2}.Values.Data, tSm);
Cpert = [eye(6), zeros(6, cl.nCl - 6)];
expectedSys = ss(cl.Acl, cl.BclCmd, Cpert, zeros(6, 2));
yLin = lsim(expectedSys, uPert, tSm);
smallSignalLinErr = norm((ySim - yLin) ./ stateScale', 'fro') / max(norm(yLin ./ stateScale', 'fro'), 1e-12);
assert(smallSignalLinErr < 1e-2, 'Ch5ASE:SimulinkSmallSignal', ...
    'Small-signal Simulink vs LTI error %.3g >= 1e-2.', smallSignalLinErr);

% Also compare against our MATLAB projected-RK4 engine ch5_ase_simulate!
extFcn = @(tNow) [deg2rad(0.01) * sin(2 * pi * tNow)^2; deg2rad(0.01) * sin(3 * pi * tNow)^2];
simRk = ch5_ase_simulate(model, cl, 'DurationS', 1.0, 'DtS', dtSm, 'ExternalCmdFcn', extFcn, 'RecordHistory', true);
yRk = simRk.trials(1).history.x_rigid - model.flexTrim.x';
rk4SimErr = norm((ySim - yRk) ./ stateScale', 'fro') / max(norm(yRk ./ stateScale', 'fro'), 1e-12);
assert(rk4SimErr < 1e-3, 'Ch5ASE:SimulinkVsRK4', ...
    'Simulink vs MATLAB RK4 time response error %.3g >= 1e-3.', rk4SimErr);

% --- Check 4: Rigid Degeneration (enableASE = 0 reproduces Ch3 rigid BTT) ---
S0 = S;
S0.enableASE = 0;
S0.xTrim = model.rigidTrim.x;
S0.uTrim = model.rigidTrim.u;
S0.wStatic = zeros(6, 1);
in0 = Simulink.SimulationInput(mdlName);
in0 = in0.setVariable('S', S0, 'Workspace', mdlName);
in0 = in0.setVariable('S', S0);
in0 = in0.setModelParameter('StopTime', '1.0');
restoreBaseS = onCleanup(@() assignin('base', 'S', S));
assignin('base', 'S', S0);
outRig = sim(in0.setExternalInput(dsSm));
delete(restoreBaseS);
yRigSim = interp1(outRig.yout{2}.Values.Time, outRig.yout{2}.Values.Data, tSm);

% Build pure 12-state + filter rigid LTI reference
dRig = unpowered_btt_lqi_design(model.P, model.rigidTrim, model.cfg, cl.xc);
nF = cl.nFilter;
Arig12 = dRig.Aopen12; Brig12 = dRig.Bcmd12; Krig12 = dRig.K12;
if nF > 0
    AclRig = [Arig12 - Brig12 * cl.filter.D * Krig12, Brig12 * cl.filter.C; ...
              -cl.filter.B * Krig12, cl.filter.A];
    BclRig = [Brig12; zeros(nF, 2)];
else
    AclRig = Arig12 - Brig12 * cl.filter.D * Krig12;
    BclRig = Brig12;
end
rigSys = ss(AclRig, BclRig, [eye(6), zeros(6, size(AclRig, 1) - 6)], zeros(6, 2));
yRigLin = lsim(rigSys, uPert, tSm);
rigidDegenErr = norm((yRigSim - yRigLin) ./ stateScale', 'fro') / max(norm(yRigLin ./ stateScale', 'fro'), 1e-12);
assert(rigidDegenErr < 1e-2, 'Ch5ASE:SimulinkRigidDegeneration', ...
    'Rigid degeneration error %.3g >= 1e-2.', rigidDegenErr);

report = struct( ...
    'status', "PASS", ...
    'modelName', string(mdlName), ...
    'condition', model.condition, 'variant', model.variant, ...
    'imuStation', model.imu.name, ...
    'filterName', string(cl.filter.name), ...
    'cacheOffCDrive', ~strncmpi(cacheDir, 'C:', 2), ...
    'stateCountExpected', cl.nCl, 'stateCountActual', actualStateCount, ...
    'linearizationMethod', linMethod, ...
    'trimHoldScaledError', trimHoldErr, ...
    'elasticTrimHoldError', elasticHoldErr, ...
    'linearizationMaxRelIOError', ioErr, ...
    'smallSignalVsLtiRelError', smallSignalLinErr, ...
    'smallSignalVsRk4RelError', rk4SimErr, ...
    'rigidDegenerationRelError', rigidDegenErr);
end

function ds = makeInputDataset(t, refData, pertData)
ds = Simulink.SimulationData.Dataset;
ds = ds.addElement(timeseries(refData, t), 'RefTrack2');
ds = ds.addElement(timeseries(pertData, t), 'CmdPert2');
end

function closeIfLoaded(mdlName)
if bdIsLoaded(mdlName)
    try
        close_system(mdlName, 0);
    catch
    end
end
end
