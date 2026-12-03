function summary = plot_ase5_ppt_time_responses()
%PLOT_ASE5_PPT_TIME_RESPONSES Generate publication-grade PPT time-domain figures.
% Uses the verified closed-loop snapshot without modifying SLX files or
% existing baseline MAT/JSON outputs.
folder = fileparts(mfilename('fullpath'));
project = fileparts(fileparts(folder));
addpath(folder, fullfile(project, 'matlab', 'rigid6dof'));
analysis = fullfile(project, 'output', 'MA37_locked_reference_0_Ma4_5S5A_ASE', 'results_analysis');
figDir = fullfile(analysis, 'ppt_figures');
if ~isfolder(figDir)
    mkdir(figDir);
end

v = load(fullfile(analysis, 'closed_loop_verification.mat'), 'summary', 'P', 'L', 'E', 'S');
assert(strcmp(v.summary.status, 'CLOSED_LOOP_LOCAL_VERIFIED'), ...
    'ASE5:Verification', 'Closed loop baseline must be verified first.');
base = load(fullfile(analysis, 'rigid_baseline.mat'), 'P', 'L');
perf = load(fullfile(analysis, 'ase_performance.mat'), 't', 'u', 'elastic', 'rigid');

P = v.P; L = v.L; E = v.E; S = v.S;
P0 = base.P; L0 = base.L;
mdl = 'MAX37B_Locked0_ASE_Ma4';
open_system(fullfile(folder, [mdl '.slx']));

matlabPath = addpath(fileparts(folder));
pathCleanup = onCleanup(@()path(matlabPath));
cleanup = aeroctrl.temporarySimulinkCache(); %#ok<NASGU> Keep temporary Simulink cache alive.

%% Case 1: Unfiltered LQR instability vs Compensated ASE (0 - 0.9 s, 0.01 deg aileron doublet at 0.05-0.15 s)
fprintf('[1/4] Running Case 1: Unfiltered vs Compensated ASE (0-0.9 s)...\n');
tUnfilt = (0:0.0005:0.9)';
uUnfilt = zeros(numel(tUnfilt), 3);
idPulse = tUnfilt >= 0.05 & tUnfilt <= 0.15;
uUnfilt(idPulse, 2) = deg2rad(0.01) * sin(2 * pi * (tUnfilt(idPulse) - 0.05) / 0.10);

nFilt = size(E.filterA, 1);
E_unfilt = E;
E_unfilt.filterA = -10 * eye(nFilt);
E_unfilt.filterB = zeros(nFilt, 3);
E_unfilt.filterC = zeros(3, nFilt);
E_unfilt.filterD = eye(3);

simCompShort = runSimulation(mdl, P, L, E, S, uUnfilt, tUnfilt, true);
fprintf('  Compensated short done.\n');
simUnfiltShort = runSimulation(mdl, P, L, E_unfilt, S, uUnfilt, tUnfilt, true);
fprintf('  Unfiltered short done.\n');

assert(all(isfinite(simUnfiltShort.state), 'all') && all(isfinite(simCompShort.state), 'all'), ...
    'ASE5:PPTCase1Finite', 'Case 1 simulation became nonfinite.');

%% Case 2: Initial combined perturbation recovery (Rigid vs Compensated ASE, 0 - 12 s)
% Perturbation from each model's trim: dAlpha=+0.15 deg, dBeta=+0.08 deg, dPhi=+0.20 deg, dTheta=+0.08 deg
fprintf('[2/4] Running Case 2: Initial perturbation recovery (0-12 s)...\n');
tPert = (0:0.005:12)';
uPert = zeros(numel(tPert), 3);

dAlpha = deg2rad(0.15);
dBeta  = deg2rad(0.08);
dPhi   = deg2rad(0.20);
dTheta = deg2rad(0.08);

P_pert = applyPerturbation(P, L, dAlpha, dBeta, dPhi, dTheta);
P0_pert = applyPerturbation(P0, L0, dAlpha, dBeta, dPhi, dTheta);

E0 = E;
E0.enable = 0;

simRigidPert = runSimulation(mdl, P0_pert, L0, E0, S, uPert, tPert, false);
fprintf('  Rigid perturbation done.\n');
simAsePert   = runSimulation(mdl, P_pert,  L,  E,  S, uPert, tPert, true);
fprintf('  ASE perturbation done.\n');

checkDomain(simRigidPert, P0, 'RigidPerturbation');
checkDomain(simAsePert, P, 'AsePerturbation');

%% Case 3: Reuse verified 0-30 s 0.05 deg doublet data from ase_performance.mat
tDbl = perf.t;
rigidDbl = perf.rigid;
aseDbl   = perf.elastic;

%% Plot Figure 1: Unfiltered LQR Instability vs Compensated ASE
fig1 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1240 820]);
tl1 = tiledlayout(fig1, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

cUnfilt = [0.85 0.12 0.12];
cComp   = [0.00 0.45 0.74];

ax = nexttile(tl1);
plot(ax, tUnfilt, rad2deg(simUnfiltShort.motion(:, 2) - L.uTrim(2)), 'Color', cUnfilt, 'LineWidth', 1.5); hold(ax, 'on');
plot(ax, tUnfilt, rad2deg(simCompShort.motion(:, 2) - L.uTrim(2)), 'Color', cComp, 'LineWidth', 1.7);
styleAxes(ax, 'Time (s)', 'Aileron increment \Delta\delta_a (deg)', '(a) Aileron deflection increment');
legend(ax, 'Unfiltered LQR (unstable)', 'Compensated ASE', 'Location', 'northwest', 'Box', 'off');
inset = axes(fig1, 'Position', [0.125 0.565 0.165 0.135]);
plot(inset, tUnfilt, rad2deg(simCompShort.motion(:, 2) - L.uTrim(2)), 'Color', cComp, 'LineWidth', 1.3);
grid(inset, 'on'); box(inset, 'on'); xlim(inset, [0 0.9]);
title(inset, 'Compensated zoom', 'FontSize', 8.5); set(inset, 'FontSize', 8);

ax = nexttile(tl1);
plot(ax, tUnfilt, rad2deg(simUnfiltShort.state(:, 10)), 'Color', cUnfilt, 'LineWidth', 1.5); hold(ax, 'on');
plot(ax, tUnfilt, rad2deg(simCompShort.state(:, 10)), 'Color', cComp, 'LineWidth', 1.7);
styleAxes(ax, 'Time (s)', 'Roll rate p (deg/s)', '(b) Body roll rate');

ax = nexttile(tl1);
plot(ax, tUnfilt, simUnfiltShort.elasticAcceleration(:, 3), 'Color', cUnfilt, 'LineWidth', 1.5); hold(ax, 'on');
plot(ax, tUnfilt, simCompShort.elasticAcceleration(:, 3), 'Color', cComp, 'LineWidth', 1.7);
styleAxes(ax, 'Time (s)', 'Elastic a_{IMU,z} (m/s^2)', '(c) IMU vertical elastic acceleration');

ax = nexttile(tl1);
plot(ax, tUnfilt, rad2deg(simUnfiltShort.motion(:, 4)), 'Color', cUnfilt, 'LineWidth', 1.5); hold(ax, 'on');
plot(ax, tUnfilt, rad2deg(simCompShort.motion(:, 4)), 'Color', cComp, 'LineWidth', 1.7);
styleAxes(ax, 'Time (s)', 'Aileron rate (deg/s)', '(d) Aileron deflection rate');

title(tl1, 'Ma = 4, q = 28.12 kPa | Spillover Instability of Unfiltered Rigid LQR vs. Compensated ASE', ...
    'FontSize', 14, 'FontWeight', 'bold');
subtitle(tl1, '0.01 deg aileron command pulse (0.05-0.15 s); unfiltered max real pole = +5.533 /s vs. compensated = -0.0070 /s', ...
    'FontSize', 11);
saveFigure(fig1, figDir, 'ppt_fig1_unfiltered_vs_compensated_ase');

%% Plot Figure 2: Perturbation Recovery - Attitude & Aerodynamic Angles (Rigid vs Compensated ASE)
fig2 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1280 960]);
tl2 = tiledlayout(fig2, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

cRigid = [0.12 0.32 0.65];
cAse   = [0.85 0.33 0.10];

alpha0Trim = atan2(P0.velocity0(3), P0.velocity0(1));
alphaTrim  = atan2(P.velocity0(3),  P.velocity0(1));

ax = nexttile(tl2);
plotPair(ax, tPert, rad2deg(simRigidPert.error(:, 7)), rad2deg(simAsePert.error(:, 7)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\phi (deg)', '(a) Roll angle error');
legend(ax, 'Compensated ASE', 'Rigid (same actuator + filter)', 'Location', 'northeast', 'Box', 'off');

ax = nexttile(tl2);
plotPair(ax, tPert, rad2deg(simRigidPert.error(:, 8)), rad2deg(simAsePert.error(:, 8)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\theta (deg)', '(b) Pitch angle error');

ax = nexttile(tl2);
plotPair(ax, tPert, rad2deg(simRigidPert.air(:, 1) - alpha0Trim), rad2deg(simAsePert.air(:, 1) - alphaTrim), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\alpha (deg)', '(c) Angle-of-attack increment');

ax = nexttile(tl2);
plotPair(ax, tPert, rad2deg(simRigidPert.air(:, 2)), rad2deg(simAsePert.air(:, 2)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\beta (deg)', '(d) Sideslip angle');

ax = nexttile(tl2);
plotPair(ax, tPert, rad2deg(simRigidPert.state(:, 10)), rad2deg(simAsePert.state(:, 10)), cRigid, cAse);
styleAxes(ax, 'Time (s)', 'p (deg/s)', '(e) Body roll rate');

ax = nexttile(tl2);
plotPair(ax, tPert, rad2deg(simRigidPert.state(:, 11)), rad2deg(simAsePert.state(:, 11)), cRigid, cAse);
styleAxes(ax, 'Time (s)', 'q (deg/s)', '(f) Body pitch rate');

title(tl2, 'Initial State Perturbation Recovery: Rigid vs. Compensated ASE (Attitude & Airdata)', ...
    'FontSize', 14, 'FontWeight', 'bold');
subtitle(tl2, 'Ma = 4, q = 28.12 kPa | Initial offset: \Delta\alpha = +0.15 deg, \Delta\beta = +0.08 deg, \Delta\phi = +0.20 deg, \Delta\theta = +0.08 deg', ...
    'FontSize', 11);
saveFigure(fig2, figDir, 'ppt_fig2_perturbation_attitude_air');

%% Plot Figure 3: Perturbation Recovery - Controls, Rates, Normal Load & Elastic Acceleration
fig3 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1280 960]);
tl3 = tiledlayout(fig3, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl3);
plotPair(ax, tPert, rad2deg(simRigidPert.motion(:, 1) - L0.uTrim(1)), rad2deg(simAsePert.motion(:, 1) - L.uTrim(1)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\delta_e (deg)', '(a) Elevator deflection increment');
legend(ax, 'Compensated ASE', 'Rigid (same actuator + filter)', 'Location', 'northeast', 'Box', 'off');

ax = nexttile(tl3);
plotPair(ax, tPert, rad2deg(simRigidPert.motion(:, 2) - L0.uTrim(2)), rad2deg(simAsePert.motion(:, 2) - L.uTrim(2)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\delta_a (deg)', '(b) Aileron deflection increment');

ax = nexttile(tl3);
plotPair(ax, tPert, rad2deg(simRigidPert.motion(:, 3)), rad2deg(simAsePert.motion(:, 3)), cRigid, cAse);
styleAxes(ax, 'Time (s)', 'd\delta_e/dt (deg/s)', '(c) Elevator deflection rate');

ax = nexttile(tl3);
plotPair(ax, tPert, rad2deg(simRigidPert.motion(:, 4)), rad2deg(simAsePert.motion(:, 4)), cRigid, cAse);
yline(ax, 60, ':', 'Color', [0.45 0.45 0.45], 'LineWidth', 1.1);
yline(ax, -60, ':', 'Color', [0.45 0.45 0.45], 'LineWidth', 1.1);
ylim(ax, [-68 68]);
styleAxes(ax, 'Time (s)', 'd\delta_a/dt (deg/s)', '(d) Aileron deflection rate (\pm60 deg/s limit)');

nzRigid = (-simRigidPert.specificForceIMU(:, 3) + simRigidPert.specificForceIMU(1, 3)) / P0.g;
nzAse   = (-simAsePert.specificForceIMU(:, 3)   + simAsePert.specificForceIMU(1, 3))   / P.g;
ax = nexttile(tl3);
plotPair(ax, tPert, nzRigid, nzAse, cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta n_z (g)', '(e) IMU normal load factor increment');

ax = nexttile(tl3);
hZ = plot(ax, tPert, simAsePert.elasticAcceleration(:, 3), 'Color', [0.90 0.55 0.30], 'LineWidth', 0.9); hold(ax, 'on');
hY = plot(ax, tPert, simAsePert.elasticAcceleration(:, 2), 'Color', [0.25 0.62 0.25], 'LineWidth', 0.9);
hX = plot(ax, tPert, simAsePert.elasticAcceleration(:, 1), 'Color', [0.00 0.45 0.74], 'LineWidth', 1.1);
styleAxes(ax, 'Time (s)', 'a_{IMU,elas} (m/s^2)', '(f) IMU elastic vibration acceleration (ASE)');
legend(ax, [hX hY hZ], {'x', 'y', 'z'}, 'Location', 'northeast', 'Box', 'off');

title(tl3, 'Initial State Perturbation Recovery: Control Activity & Elastic Loads (Rigid vs. ASE)', ...
    'FontSize', 14, 'FontWeight', 'bold');
subtitle(tl3, 'No position saturation; transient \pm60 deg/s aileron rate saturation at 0.05-0.28 s with clean elastic decay', ...
    'FontSize', 11);
saveFigure(fig3, figDir, 'ppt_fig3_perturbation_control_elastic');

%% Plot Figure 4: 0.05 deg Command Doublet Full Comparison (0 - 30 s, Rigid vs Compensated ASE)
fig4 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1280 960]);
tl4 = tiledlayout(fig4, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl4);
plotPair(ax, tDbl, rad2deg(rigidDbl.error(:, 7)), rad2deg(aseDbl.error(:, 7)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\phi (deg)', '(a) Roll angle error');
legend(ax, 'Compensated ASE', 'Rigid (same actuator + filter)', 'Location', 'northeast', 'Box', 'off');

ax = nexttile(tl4);
plotPair(ax, tDbl, rad2deg(rigidDbl.error(:, 8)), rad2deg(aseDbl.error(:, 8)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\theta (deg)', '(b) Pitch angle error');

ax = nexttile(tl4);
plotPair(ax, tDbl, rad2deg(rigidDbl.motion(:, 1) - L0.uTrim(1)), rad2deg(aseDbl.motion(:, 1) - L.uTrim(1)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\delta_e (deg)', '(c) Elevator increment (1-3 s doublet)');

ax = nexttile(tl4);
plotPair(ax, tDbl, rad2deg(rigidDbl.motion(:, 2) - L0.uTrim(2)), rad2deg(aseDbl.motion(:, 2) - L.uTrim(2)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\Delta\delta_a (deg)', '(d) Aileron increment (7-9 s doublet)');

ax = nexttile(tl4);
plotPair(ax, tDbl, rad2deg(rigidDbl.air(:, 2)), rad2deg(aseDbl.air(:, 2)), cRigid, cAse);
styleAxes(ax, 'Time (s)', '\beta (deg)', '(e) Sideslip angle');

ax = nexttile(tl4);
hZ = plot(ax, tDbl, aseDbl.elasticAcceleration(:, 3), 'Color', [0.90 0.55 0.30], 'LineWidth', 0.8); hold(ax, 'on');
hY = plot(ax, tDbl, aseDbl.elasticAcceleration(:, 2), 'Color', [0.25 0.62 0.25], 'LineWidth', 0.8);
hX = plot(ax, tDbl, aseDbl.elasticAcceleration(:, 1), 'Color', [0.00 0.45 0.74], 'LineWidth', 1.0);
styleAxes(ax, 'Time (s)', 'a_{IMU,elas} (m/s^2)', '(f) IMU elastic vibration acceleration (ASE)');
legend(ax, [hX hY hZ], {'x', 'y', 'z'}, 'Location', 'northeast', 'Box', 'off');

title(tl4, 'Identical 0.05 deg Actuator Command Doublets: Full Rigid vs. Compensated ASE Comparison', ...
    'FontSize', 14, 'FontWeight', 'bold');
subtitle(tl4, '0-30 s baseline window | Elevator doublet at 1-3 s, aileron doublet at 7-9 s', ...
    'FontSize', 11);
saveFigure(fig4, figDir, 'ppt_fig4_doublet_full_comparison');

%% Build & Save Quantitative Summary JSON
summary = struct();
summary.status = "PPT_FIGURES_GENERATED";
summary.outputDir = string(figDir);
summary.figures = [ ...
    "ppt_fig1_unfiltered_vs_compensated_ase.png", ...
    "ppt_fig2_perturbation_attitude_air.png", ...
    "ppt_fig3_perturbation_control_elastic.png", ...
    "ppt_fig4_doublet_full_comparison.png"];

summary.case1_unfiltered_vs_compensated = struct( ...
    'windowSec', [tUnfilt(1), tUnfilt(end)], ...
    'pulseAmpDeg', 0.01, ...
    'unfilteredMaxAbsDeltaAileronDeg', max(abs(rad2deg(simUnfiltShort.motion(:, 2) - L.uTrim(2)))), ...
    'compensatedMaxAbsDeltaAileronDeg', max(abs(rad2deg(simCompShort.motion(:, 2) - L.uTrim(2)))), ...
    'unfilteredMaxAbsRollRateDegS', max(abs(rad2deg(simUnfiltShort.state(:, 10)))), ...
    'compensatedMaxAbsRollRateDegS', max(abs(rad2deg(simCompShort.state(:, 10)))), ...
    'unfilteredMaxAbsElasticAccZ', max(abs(simUnfiltShort.elasticAcceleration(:, 3))), ...
    'compensatedMaxAbsElasticAccZ', max(abs(simCompShort.elasticAcceleration(:, 3))));

summary.case2_initial_perturbation = struct( ...
    'windowSec', [tPert(1), tPert(end)], ...
    'initialOffsetDeg', struct('dAlpha', 0.15, 'dBeta', 0.08, 'dPhi', 0.20, 'dTheta', 0.08), ...
    'rigid', computePertMetrics(tPert, simRigidPert, P0, L0), ...
    'ase', computePertMetrics(tPert, simAsePert, P, L));

fid = fopen(fullfile(figDir, 'ppt_figures_summary.json'), 'w', 'n', 'UTF-8');
fileCleanup = onCleanup(@()fclose(fid));
fprintf(fid, '%s\n', jsonencode(summary, 'PrettyPrint', true));
disp(summary.case1_unfiltered_vs_compensated);
disp(summary.case2_initial_perturbation.rigid);
disp(summary.case2_initial_perturbation.ase);
end

function Pnew = applyPerturbation(P, L, dAlpha, dBeta, dPhi, dTheta)
alphaTrim = atan2(P.velocity0(3), P.velocity0(1));
betaTrim  = asin(P.velocity0(2) / P.speed0);
a = alphaTrim + dAlpha;
b = betaTrim  + dBeta;
Pnew = P;
Pnew.velocity0 = P.speed0 * [cos(a)*cos(b); sin(b); sin(a)*cos(b)];
Pnew.euler0 = L.xTrim(7:9) + [dPhi; dTheta; 0];
end

function resp = runSimulation(mdl, P, L, E, S, u, t, elasticEnabled)
ds = Simulink.SimulationData.Dataset;
ds = ds.addElement(timeseries(u, t), 'CommandPerturbation3');
in = Simulink.SimulationInput(mdl);
in = in.setVariable('P', P, 'Workspace', mdl);
in = in.setVariable('L', L, 'Workspace', mdl);
in = in.setVariable('E', E, 'Workspace', mdl);
A5 = E.actuator;
A5.initialPosition = L.uTrim(1:2);
in = in.setVariable('A5', A5, 'Workspace', 'MAX37B_ASE_Actuator');
in = in.setVariable('A5rateLimit', A5.rateLimit, 'Workspace', 'MAX37B_ASE_Actuator');
in = in.setVariable('A5positionLimit', A5.positionLimit, 'Workspace', 'MAX37B_ASE_Actuator');
in = in.setExternalInput(ds);
in = in.setModelParameter('StopTime', num2str(t(end), 17));
out = sim(in);

interpPort = @(idx) interpUnique(out.yout{idx}.Values, t);
state = interpPort(1);
air   = interpPort(2);
wrench = interpPort(3);
cmd   = interpPort(6);
elasticMotion = interpPort(8);
motion = interpPort(9);
error  = interpPort(10);

if elasticEnabled
    eta = elasticMotion(:, 1:10) + S.etaTrim';
else
    eta = zeros(numel(t), 10);
    elasticMotion(:) = 0;
end
phi = S.imuPhiBody;
elasticAcceleration = elasticMotion(:, 21:30) * phi';
specificForce = zeros(numel(t), 3);
for k = 1:numel(t)
    x = state(k, :)';
    omega = x(10:12);
    R = ase5_body_to_ned(x(7:9));
    g = R' * [0; 0; P.g];
    omegaDot = P.Ibody \ (wrench(k, 4:6)' - cross(omega, P.Ibody * omega));
    acc = (wrench(k, 1:3)' + [cmd(k, 3); 0; 0]) / P.mass + g;
    [~, specificForce(k, :)] = ase5_imu(omega, omegaDot, acc, g, ...
        eta(k, :)', elasticMotion(k, 11:20)', elasticMotion(k, 21:30)', S);
end
resp = struct('state', state, 'air', air, 'error', error, 'motion', motion, ...
    'elasticMotion', elasticMotion, 'elasticAcceleration', elasticAcceleration, ...
    'specificForceIMU', specificForce);
end

function vals = interpUnique(ts, t)
[tu, idx] = unique(ts.Time, 'last');
vals = interp1(tu, ts.Data(idx, :), t);
end

function checkDomain(resp, P, tag)
assert(all(isfinite(resp.state), 'all'), ['ASE5:' tag 'Finite'], '%s produced nonfinite states.', tag);
inAlpha = all(resp.air(:, 1) >= P.alphaLocalBounds(1) & resp.air(:, 1) <= P.alphaLocalBounds(2));
inElev  = all(resp.motion(:, 1) >= P.elevatorBounds(1) & resp.motion(:, 1) <= P.elevatorBounds(2));
inAil   = all(abs(resp.motion(:, 2)) <= max(abs(P.aileronSampleBounds)));
assert(inAlpha && inElev && inAil, ['ASE5:' tag 'Domain'], ...
    '%s left aerodynamic sample domain (alpha=[%.2f, %.2f] deg, de=[%.2f, %.2f] deg, |da|_max=%.2f deg).', ...
    tag, rad2deg(min(resp.air(:, 1))), rad2deg(max(resp.air(:, 1))), ...
    rad2deg(min(resp.motion(:, 1))), rad2deg(max(resp.motion(:, 1))), rad2deg(max(abs(resp.motion(:, 2)))));
end

function m = computePertMetrics(t, resp, P, L)
dur = t(end) - t(1);
rmsTime = @(z) sqrt(trapz(t, z.^2, 1) / dur);
deInc = rad2deg(resp.motion(:, 1) - L.uTrim(1));
daInc = rad2deg(resp.motion(:, 2) - L.uTrim(2));
m = struct( ...
    'finalAbsRollDeg', abs(rad2deg(resp.error(end, 7))), ...
    'finalAbsPitchDeg', abs(rad2deg(resp.error(end, 8))), ...
    'rollErrorRMSDeg', rad2deg(rmsTime(resp.error(:, 7))), ...
    'pitchErrorRMSDeg', rad2deg(rmsTime(resp.error(:, 8))), ...
    'elevatorIncrementRMSDeg', rmsTime(deInc), ...
    'aileronIncrementRMSDeg', rmsTime(daInc), ...
    'elevatorRatePeakDegS', rad2deg(max(abs(resp.motion(:, 3)))), ...
    'aileronRatePeakDegS', rad2deg(max(abs(resp.motion(:, 4)))), ...
    'alphaRangeDeg', rad2deg([min(resp.air(:, 1)), max(resp.air(:, 1))]), ...
    'betaPeakDeg', rad2deg(max(abs(resp.air(:, 2)))), ...
    'elasticAccRMSMPerS2', rmsTime(resp.elasticAcceleration), ...
    'normalLoadPeakG', max(abs((-resp.specificForceIMU(:, 3) + resp.specificForceIMU(1, 3)) / P.g)));
end

function plotPair(ax, t, yRigid, yAse, cRigid, cAse)
plot(ax, t, yAse,   '-',  'Color', cAse,   'LineWidth', 1.8); hold(ax, 'on');
plot(ax, t, yRigid, '--', 'Color', cRigid, 'LineWidth', 1.4);
end

function styleAxes(ax, xlab, ylab, ttl)
grid(ax, 'on');
box(ax, 'on');
xlabel(ax, xlab, 'FontSize', 11);
ylabel(ax, ylab, 'FontSize', 11);
title(ax, ttl, 'FontSize', 12, 'FontWeight', 'bold');
ax.FontSize = 10.5;
ax.XLim = [ax.XLim(1), ax.XLim(2)];
end

function saveFigure(fig, figDir, name)
exportgraphics(fig, fullfile(figDir, [name '.png']), 'Resolution', 300);
savefig(fig, fullfile(figDir, [name '.fig']));
close(fig);
end
