function [mdlName, S] = build_ch5_unpowered_btt_ase_simulink(model, cl, varargin)
%BUILD_CH5_UNPOWERED_BTT_ASE_SIMULINK Programmatically build native unpowered BTT-ASE .slx.
%   [mdlName, S] = BUILD_CH5_UNPOWERED_BTT_ASE_SIMULINK(model, cl, Name, Value, ...)
%   Creates a clean, zero-algebraic-loop Simulink model matching the exact
%   Chapter 5 unpowered BTT-ASE equations (T = 0, [de, da] dual 20 Hz limited
%   actuators, 8-state LQI with anti-windup, full 2026-12-05 IMU elastic
%   angle + rate feedback, 10-mode Roger unsteady plant, optional 2-ch filter).
p = inputParser;
addRequired(p, 'model', @isstruct);
addRequired(p, 'cl', @isstruct);
addParameter(p, 'ModelName', 'MA37B_Knee_Unpowered_BTT_ASE', @(s) ischar(s) || isstring(s));
addParameter(p, 'SaveDir', fileparts(mfilename('fullpath')), @(s) ischar(s) || isstring(s));
addParameter(p, 'SaveModel', true, @(x) islogical(x) && isscalar(x));
parse(p, model, cl, varargin{:});
opts = p.Results;

mdlName = char(string(opts.ModelName));
saveDir = char(string(opts.SaveDir));
slxPath = fullfile(saveDir, [mdlName '.slx']);

% Build algebraic-loop-free workspace parameter packet S
S = buildSimulinkPacket(model, cl);

maxPole = max([max(model.lagDecay(:)); max(abs(cl.polesCl(:)))]);
nSub = max(1, ceil(model.cfg.dt_s * maxPole / 1.8));
dtStep = model.cfg.dt_s / nSub;

if bdIsLoaded(mdlName)
    close_system(mdlName, 0);
end
new_system(mdlName);
set_param(mdlName, ...
    'SolverType', 'Fixed-step', ...
    'Solver', 'ode4', ...
    'FixedStep', num2str(dtStep, '%.15g'), ...
    'StopTime', num2str(model.cfg.duration_s, '%.15g'), ...
    'SaveOutput', 'on', ...
    'SaveFormat', 'Dataset', ...
    'ReturnWorkspaceOutputs', 'on', ...
    'SignalLogging', 'off');

% Assign S to ModelWorkspace AND base workspace (built-in/MATLABFcn evaluates in base),
% and attach InitFcn so opening the saved .slx standalone populates S automatically.
mw = get_param(mdlName, 'ModelWorkspace');
mw.assignin('S', S);
assignin('base', 'S', S);
set_param(mdlName, 'InitFcn', ...
    'if ~evalin(''base'',''exist(''''S'''',''''var'''')''), assignin(''base'',''S'',get_param(bdroot,''ModelWorkspace'').getVariable(''S'')); end');

% --- Top-level Inports ---
% In1: RefTrack2 = [d_alpha_ref; d_phi_ref] (rad)
% In2: CmdPert2  = [d_de_pert; d_da_pert] (rad, injected at actuator command for linearization/small-signal check)
add_block('simulink/Sources/In1', [mdlName '/RefTrack2'], 'Position', [40 120 70 134], 'PortDimensions', '2');
add_block('simulink/Sources/In1', [mdlName '/CmdPert2'], 'Position', [40 240 70 254], 'PortDimensions', '2');

% --- Rigid BTT 6-state Integrator & Nonlinear RHS ---
add_block('simulink/Continuous/Integrator', [mdlName '/RigidState6'], ...
    'Position', [960 120 995 160], 'InitialCondition', 'S.xTrim');
add_block('simulink/Math Operations/Sum', [mdlName '/RigidPert6'], ...
    'Position', [1045 125 1075 155], 'Inputs', '+-');
add_block('simulink/Sources/Constant', [mdlName '/XTrimConst'], ...
    'Position', [960 185 1015 210], 'Value', 'S.xTrim');
add_block('simulink/Signal Routing/Mux', [mdlName '/RigidRhsMux'], ...
    'Position', [770 110 775 170], 'Inputs', '[6 2 6]');
add_block('built-in/MATLABFcn', [mdlName '/RigidBTTRhs'], ...
    'Position', [825 120 915 160], 'MATLABFcn', 'ch5_ase_sim_rigid_rhs(u, S)', ...
    'OutputDimensions', '6');

% --- Elastic + Roger Unsteady Plant (Strictly-proper State-Space, D=0 -> ZERO algebraic loop!) ---
% Input u_el = [dx_r(6); d_u_pos(2); u_vel(2); u_acc(2)] (12 x 1)
% State x_el = [d_eta(10); eta_dot(10); w_lag] (nEl x 1)
% Strictly proper output x_el breaks the IMU -> LQI -> Filter -> ActAcc -> ElasticIn loop cleanly!
add_block('simulink/Signal Routing/Mux', [mdlName '/ElasticInMux'], ...
    'Position', [760 300 765 380], 'Inputs', '[6 2 2 2]');
add_block('simulink/Continuous/State-Space', [mdlName '/ElasticRogerPlant'], ...
    'Position', [810 315 910 365], ...
    'A', 'S.A_el', 'B', 'S.B_el', 'C', 'eye(S.nEl)', 'D', 'zeros(S.nEl,12)', 'X0', 'zeros(S.nEl,1)');
add_block('simulink/Math Operations/Gain', [mdlName '/ImuErrorGain'], ...
    'Position', [945 385 995 415], 'Gain', 'S.C_imu', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Gain', [mdlName '/EnableASEImu'], ...
    'Position', [1020 385 1060 415], 'Gain', 'S.enableASE');
add_block('simulink/Math Operations/Gain', [mdlName '/RigidIncFromState'], ...
    'Position', [945 250 995 275], 'Gain', 'S.C_inc_el', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Gain', [mdlName '/RigidIncFromInput'], ...
    'Position', [945 280 995 305], 'Gain', 'S.D_inc_in', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Sum', [mdlName '/RigidIncSum'], ...
    'Position', [1020 260 1045 290], 'Inputs', '++');
add_block('simulink/Math Operations/Gain', [mdlName '/EnableASEWrench'], ...
    'Position', [1065 260 1105 290], 'Gain', 'S.enableASE');
add_block('simulink/Math Operations/Gain', [mdlName '/EtaSelect'], ...
    'Position', [945 315 995 335], 'Gain', 'S.C_eta', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Gain', [mdlName '/EtaDotSelect'], ...
    'Position', [945 340 995 360], 'Gain', 'S.C_edot', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Gain', [mdlName '/EtaDdotFromState'], ...
    'Position', [945 425 995 445], 'Gain', 'S.C_eddot', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Gain', [mdlName '/EtaDdotFromInput'], ...
    'Position', [945 450 995 470], 'Gain', 'S.D_eddot', 'Multiplication', 'Matrix(K*u)');
add_block('simulink/Math Operations/Sum', [mdlName '/EtaDdotSum'], ...
    'Position', [1020 435 1045 460], 'Inputs', '++');

% --- Strapdown IMU Measured Rigid Perturbation (dx_r_meas = dx_r + enableASE * dxr_imu_err) ---
add_block('simulink/Math Operations/Sum', [mdlName '/ImuMeasured6'], ...
    'Position', [1120 130 1150 160], 'Inputs', '++');

% --- LQI Integral Error (2 states) with Anti-Windup ---
add_block('simulink/Signal Routing/Mux', [mdlName '/AntiWindupMux'], ...
    'Position', [140 95 145 185], 'Inputs', '[2 6 2 2 2 2]');
add_block('built-in/MATLABFcn', [mdlName '/AntiWindupErr'], ...
    'Position', [180 120 275 160], 'MATLABFcn', 'ch5_ase_sim_antiwindup(u, S)', ...
    'OutputDimensions', '2');
add_block('simulink/Continuous/Integrator', [mdlName '/IntegralState2'], ...
    'Position', [305 125 335 155], 'InitialCondition', '[0;0]');

% --- LQI Feedback Gain (-K * [dx_r_meas; z_int]) ---
add_block('simulink/Signal Routing/Mux', [mdlName '/LqiStateMux'], ...
    'Position', [370 105 375 155], 'Inputs', '[6 2]');
add_block('simulink/Math Operations/Gain', [mdlName '/LqiGainK'], ...
    'Position', [405 110 455 150], 'Gain', '-S.K', 'Multiplication', 'Matrix(K*u)');

% --- Optional 2-Channel ASE Control Filter ---
if S.nFilter > 0
    add_block('simulink/Continuous/State-Space', [mdlName '/AseFilter'], ...
        'Position', [485 110 555 150], ...
        'A', 'S.F_A', 'B', 'S.F_B', 'C', 'S.F_C', 'D', 'S.F_D', 'X0', 'zeros(S.nFilter,1)');
else
    add_block('simulink/Math Operations/Gain', [mdlName '/AseFilter'], ...
        'Position', [485 110 555 150], 'Gain', 'S.F_D', 'Multiplication', 'Matrix(K*u)');
end

% --- Trim Command + Filter Output + External Perturbation -> Position Saturation ---
add_block('simulink/Sources/Constant', [mdlName '/UTrimConst'], ...
    'Position', [520 185 570 210], 'Value', 'S.uTrim');
add_block('simulink/Math Operations/Sum', [mdlName '/RawCmdSum'], ...
    'Position', [590 115 620 155], 'Inputs', '+++');
add_block('simulink/Discontinuities/Saturation', [mdlName '/CmdPosSat'], ...
    'Position', [645 120 675 150], 'UpperLimit', 'S.posLimit', 'LowerLimit', '-S.posLimit');

% --- Dual 2nd-Order Limited Actuators (20 Hz, zeta=0.70, +-20/+-10 deg, +-60 deg/s) ---
% Position integrator (limited) & velocity integrator (limited) -> exact 4 states!
%   acc = wn^2*(u_cmd_sat - pos) - 2*zeta*wn*vel
add_block('simulink/Math Operations/Sum', [mdlName '/ActErrSum'], ...
    'Position', [510 460 535 490], 'Inputs', '+-');
add_block('simulink/Math Operations/Gain', [mdlName '/ActWnSq'], ...
    'Position', [555 460 595 490], 'Gain', 'S.wn^2');
add_block('simulink/Math Operations/Gain', [mdlName '/ActDamp'], ...
    'Position', [555 515 595 545], 'Gain', '2*S.zeta*S.wn');
add_block('simulink/Math Operations/Sum', [mdlName '/ActAccSum'], ...
    'Position', [615 465 640 495], 'Inputs', '+-');
add_block('simulink/Continuous/Integrator', [mdlName '/ActVel2'], ...
    'Position', [675 465 710 495], 'InitialCondition', '[0;0]', ...
    'LimitOutput', 'on', 'UpperSaturationLimit', 'S.rateLimit', 'LowerSaturationLimit', '-S.rateLimit');
add_block('simulink/Continuous/Integrator', [mdlName '/ActPos2'], ...
    'Position', [750 465 785 495], 'InitialCondition', 'S.uTrim', ...
    'LimitOutput', 'on', 'UpperSaturationLimit', 'S.posLimit', 'LowerSaturationLimit', '-S.posLimit');
add_block('simulink/Math Operations/Sum', [mdlName '/ActPosPert'], ...
    'Position', [820 465 845 495], 'Inputs', '+-');

% --- Outports (clean structured monitoring matching verify_ch5_simulink) ---
% Out1: RigidState6      (6)  [alpha, beta, p, q, r, phi]
% Out2: RigidPert6       (6)  dx_r = x_r - x_trim
% Out3: ActuatorPos2     (2)  [de; da]
% Out4: ActuatorVel2     (2)  [de_dot; da_dot]
% Out5: ElasticEta10     (10) d_eta
% Out6: ElasticEtaDot10  (10) eta_dot
% Out7: ElasticEtaDdot10 (10) eta_ddot
% Out8: ImuMeasured6     (6)  dx_r_meas
add_block('simulink/Sinks/Out1', [mdlName '/Out_RigidState6'], 'Position', [1220 70 1250 84]);
add_block('simulink/Sinks/Out1', [mdlName '/Out_RigidPert6'], 'Position', [1220 110 1250 124]);
add_block('simulink/Sinks/Out1', [mdlName '/Out_ActPos2'], 'Position', [1220 450 1250 464]);
add_block('simulink/Sinks/Out1', [mdlName '/Out_ActVel2'], 'Position', [1220 490 1250 504]);
add_block('simulink/Sinks/Out1', [mdlName '/Out_ElasticEta10'], 'Position', [1220 310 1250 324]);
add_block('simulink/Sinks/Out1', [mdlName '/Out_ElasticEtaDot10'], 'Position', [1220 335 1250 349]);
add_block('simulink/Sinks/Out1', [mdlName '/Out_ElasticEtaDdot10'], 'Position', [1220 360 1250 374]);
add_block('simulink/Sinks/Out1', [mdlName '/Out_ImuMeasured6'], 'Position', [1220 140 1250 154]);

% --- Wire Signals ---
% Rigid loop
add_line(mdlName, 'RigidRhsMux/1', 'RigidBTTRhs/1', 'autorouting', 'on');
add_line(mdlName, 'RigidBTTRhs/1', 'RigidState6/1', 'autorouting', 'on');
add_line(mdlName, 'RigidState6/1', 'RigidPert6/1', 'autorouting', 'on');
add_line(mdlName, 'XTrimConst/1', 'RigidPert6/2', 'autorouting', 'on');
add_line(mdlName, 'RigidState6/1', 'RigidRhsMux/1', 'autorouting', 'on');
add_line(mdlName, 'ActPos2/1', 'RigidRhsMux/2', 'autorouting', 'on');
add_line(mdlName, 'EnableASEWrench/1', 'RigidRhsMux/3', 'autorouting', 'on');

% Elastic Roger block (strictly proper State-Space -> algebraic-loop-free outputs)
add_line(mdlName, 'RigidPert6/1', 'ElasticInMux/1', 'autorouting', 'on');
add_line(mdlName, 'ActPosPert/1', 'ElasticInMux/2', 'autorouting', 'on');
add_line(mdlName, 'ActVel2/1', 'ElasticInMux/3', 'autorouting', 'on');
add_line(mdlName, 'ActAccSum/1', 'ElasticInMux/4', 'autorouting', 'on');
add_line(mdlName, 'ElasticInMux/1', 'ElasticRogerPlant/1', 'autorouting', 'on');
add_line(mdlName, 'ElasticRogerPlant/1', 'ImuErrorGain/1', 'autorouting', 'on');
add_line(mdlName, 'ImuErrorGain/1', 'EnableASEImu/1', 'autorouting', 'on');
add_line(mdlName, 'ElasticRogerPlant/1', 'RigidIncFromState/1', 'autorouting', 'on');
add_line(mdlName, 'ElasticInMux/1', 'RigidIncFromInput/1', 'autorouting', 'on');
add_line(mdlName, 'RigidIncFromState/1', 'RigidIncSum/1', 'autorouting', 'on');
add_line(mdlName, 'RigidIncFromInput/1', 'RigidIncSum/2', 'autorouting', 'on');
add_line(mdlName, 'RigidIncSum/1', 'EnableASEWrench/1', 'autorouting', 'on');
add_line(mdlName, 'ElasticRogerPlant/1', 'EtaSelect/1', 'autorouting', 'on');
add_line(mdlName, 'ElasticRogerPlant/1', 'EtaDotSelect/1', 'autorouting', 'on');
add_line(mdlName, 'ElasticRogerPlant/1', 'EtaDdotFromState/1', 'autorouting', 'on');
add_line(mdlName, 'ElasticInMux/1', 'EtaDdotFromInput/1', 'autorouting', 'on');
add_line(mdlName, 'EtaDdotFromState/1', 'EtaDdotSum/1', 'autorouting', 'on');
add_line(mdlName, 'EtaDdotFromInput/1', 'EtaDdotSum/2', 'autorouting', 'on');

% IMU measured state
add_line(mdlName, 'RigidPert6/1', 'ImuMeasured6/1', 'autorouting', 'on');
add_line(mdlName, 'EnableASEImu/1', 'ImuMeasured6/2', 'autorouting', 'on');

% Anti-windup & LQI & Filter
add_line(mdlName, 'RefTrack2/1', 'AntiWindupMux/1', 'autorouting', 'on');
add_line(mdlName, 'ImuMeasured6/1', 'AntiWindupMux/2', 'autorouting', 'on');
add_line(mdlName, 'RawCmdSum/1', 'AntiWindupMux/3', 'autorouting', 'on');
add_line(mdlName, 'CmdPosSat/1', 'AntiWindupMux/4', 'autorouting', 'on');
add_line(mdlName, 'ActPos2/1', 'AntiWindupMux/5', 'autorouting', 'on');
add_line(mdlName, 'ActVel2/1', 'AntiWindupMux/6', 'autorouting', 'on');
add_line(mdlName, 'AntiWindupMux/1', 'AntiWindupErr/1', 'autorouting', 'on');
add_line(mdlName, 'AntiWindupErr/1', 'IntegralState2/1', 'autorouting', 'on');

add_line(mdlName, 'ImuMeasured6/1', 'LqiStateMux/1', 'autorouting', 'on');
add_line(mdlName, 'IntegralState2/1', 'LqiStateMux/2', 'autorouting', 'on');
add_line(mdlName, 'LqiStateMux/1', 'LqiGainK/1', 'autorouting', 'on');
add_line(mdlName, 'LqiGainK/1', 'AseFilter/1', 'autorouting', 'on');

% Actuator command & 2nd-order dynamics
add_line(mdlName, 'AseFilter/1', 'RawCmdSum/1', 'autorouting', 'on');
add_line(mdlName, 'UTrimConst/1', 'RawCmdSum/2', 'autorouting', 'on');
add_line(mdlName, 'CmdPert2/1', 'RawCmdSum/3', 'autorouting', 'on');
add_line(mdlName, 'RawCmdSum/1', 'CmdPosSat/1', 'autorouting', 'on');

add_line(mdlName, 'CmdPosSat/1', 'ActErrSum/1', 'autorouting', 'on');
add_line(mdlName, 'ActPos2/1', 'ActErrSum/2', 'autorouting', 'on');
add_line(mdlName, 'ActErrSum/1', 'ActWnSq/1', 'autorouting', 'on');
add_line(mdlName, 'ActWnSq/1', 'ActAccSum/1', 'autorouting', 'on');
add_line(mdlName, 'ActVel2/1', 'ActDamp/1', 'autorouting', 'on');
add_line(mdlName, 'ActDamp/1', 'ActAccSum/2', 'autorouting', 'on');
add_line(mdlName, 'ActAccSum/1', 'ActVel2/1', 'autorouting', 'on');
add_line(mdlName, 'ActVel2/1', 'ActPos2/1', 'autorouting', 'on');
add_line(mdlName, 'ActPos2/1', 'ActPosPert/1', 'autorouting', 'on');
add_line(mdlName, 'UTrimConst/1', 'ActPosPert/2', 'autorouting', 'on');

% Outports
add_line(mdlName, 'RigidState6/1', 'Out_RigidState6/1', 'autorouting', 'on');
add_line(mdlName, 'RigidPert6/1', 'Out_RigidPert6/1', 'autorouting', 'on');
add_line(mdlName, 'ActPos2/1', 'Out_ActPos2/1', 'autorouting', 'on');
add_line(mdlName, 'ActVel2/1', 'Out_ActVel2/1', 'autorouting', 'on');
add_line(mdlName, 'EtaSelect/1', 'Out_ElasticEta10/1', 'autorouting', 'on');
add_line(mdlName, 'EtaDotSelect/1', 'Out_ElasticEtaDot10/1', 'autorouting', 'on');
add_line(mdlName, 'EtaDdotSum/1', 'Out_ElasticEtaDdot10/1', 'autorouting', 'on');
add_line(mdlName, 'ImuMeasured6/1', 'Out_ImuMeasured6/1', 'autorouting', 'on');

if opts.SaveModel
    save_system(mdlName, slxPath);
end
end

function S = buildSimulinkPacket(model, cl)
% Build algebraic-loop-free Elastic+Roger state-space matrices (A_el, B_el, C_el, D_el)
% matching ch5_ase_parameters / ch5_ase_closed_loop to machine precision.
lin = model.lin;
nMode = model.nMode;
nLag = model.nLag;
nLagStates = 16 * nLag;
nEl = 2 * nMode + nLagStates; % [d_eta(10); eta_dot(10); w_lag]

% Assemble coupled M15 solve in terms of [dx_r(6); x_el(nEl); u_act_6(6)]
% where u_act_6 = [d_u_pos(2); u_vel(2); u_acc(2)].
qbar = model.qbar;
Sr = lin.Sr;
M15 = lin.M15;
Qdir = model.Qdir;
Blag = model.Blag;
lagDecay = model.lagDecay;
A6 = lin.A6;
B6 = lin.B6;
Ke = model.Ke;

% RHS15 = R_r*dx_r(6) + R_el*x_el(nEl) + R_act6*u_act_6(6)
R_r = zeros(15, 6);
R_r(1:5, :) = A6(1:5, :);
R_r(1:5, 1:5) = R_r(1:5, 1:5) + qbar * Sr * Qdir(1:6, 1:5);
R_r(6:15, 1:5) = qbar * Qdir(7:16, 1:5);

R_el = zeros(15, nEl);
R_el(6:15, 1:nMode) = -Ke;
Qel = [Qdir(:, 6:25), repmat(eye(16), 1, nLag)]; % 16 x nEl
R_el(1:5, :) = R_el(1:5, :) + qbar * Sr * Qel(1:6, :);
R_el(6:15, :) = R_el(6:15, :) + qbar * Qel(7:16, :);

R_act6 = zeros(15, 6);
R_act6(1:5, 1:2) = B6(1:5, :);
Qact = Qdir(:, 26:31); % 16 x 6: [d_u(2), u_dot(2), u_ddot(2)]
R_act6(1:5, :) = R_act6(1:5, :) + qbar * Sr * Qact(1:6, :);
R_act6(6:15, :) = R_act6(6:15, :) + qbar * Qact(7:16, :);

Sol_r = M15 \ R_r;
Sol_el = M15 \ R_el;
Sol_act = M15 \ R_act6;

% Incremental rigid rates beyond pure rigid (A6*dx_r + B6*d_u_pos):
D_inc_r = [Sol_r(1:5, :) - A6(1:5, :); zeros(1, 6)];
C_inc_el = [Sol_el(1:5, :); zeros(1, nEl)];
D_inc_act = [Sol_act(1:5, :) - [B6(1:5, :), zeros(5, 4)]; zeros(1, 6)];

% Elastic + lag state-space ODE:
%   x_el_dot = A_el * x_el + B_el * [dx_r(6); d_u_pos(2); u_vel(2); u_acc(2)]
A_el = zeros(nEl);
A_el(1:nMode, nMode + 1:2 * nMode) = eye(nMode);
A_el(nMode + 1:2 * nMode, :) = Sol_el(6:15, :);
A_el(2 * nMode + 1:end, 2 * nMode + 1:end) = -diag(lagDecay);
A_el(2 * nMode + 1:end, nMode + 1:2 * nMode) = Blag(:, 6:15);

B_el = zeros(nEl, 12);
B_el(nMode + 1:2 * nMode, 1:6) = Sol_r(6:15, :);
B_el(nMode + 1:2 * nMode, 7:12) = Sol_act(6:15, :);
B_el(2 * nMode + 1:end, 1:5) = Blag(:, 1:5);
B_el(2 * nMode + 1:end, 9:10) = Blag(:, 16:17); % u_vel(2)

% Output y_el (42 x 1) = [dx_ase_inc(6); d_eta(10); eta_dot(10); eta_ddot(10); dxr_imu_err(6)]
C_eta = [eye(nMode), zeros(nMode, nEl - nMode)];
C_edot = [zeros(nMode), eye(nMode), zeros(nMode, nLagStates)];
C_eddot = Sol_el(6:15, :);
C_imu = [model.imu.C_angle_6x10, model.imu.C_rate_6x10, zeros(6, nLagStates)];

C_el = [C_inc_el; C_eta; C_edot; C_eddot; C_imu];
D_el = [D_inc_r, D_inc_act; ...
        zeros(20, 12); ...
        Sol_r(6:15, :), Sol_act(6:15, :); ...
        zeros(6, 12)];

posLim = deg2rad([model.cfg.elevator_position_limit_deg; model.cfg.aileron_position_limit_deg]);
rateLim = deg2rad(model.cfg.actuator_rate_limit_deg_s) * ones(2, 1);

S = struct( ...
    'P', model.P, ...
    'xTrim', model.flexTrim.x, ...
    'uTrim', model.flexTrim.u, ...
    'wStatic', model.flexTrim.wStatic, ...
    'enableASE', double(model.enableASE), ...
    'K', cl.K, ...
    'nFilter', cl.nFilter, ...
    'F_A', cl.filter.A, 'F_B', cl.filter.B, 'F_C', cl.filter.C, 'F_D', cl.filter.D, ...
    'wn', lin.wn, 'zeta', lin.zeta, ...
    'posLimit', posLim, 'rateLimit', rateLim, ...
    'nEl', nEl, 'A_el', A_el, 'B_el', B_el, 'C_el', C_el, 'D_el', D_el, ...
    'C_inc_el', C_inc_el, 'D_inc_in', [D_inc_r, D_inc_act], ...
    'C_eta', C_eta, 'C_edot', C_edot, 'C_eddot', C_eddot, ...
    'D_eddot', [Sol_r(6:15, :), Sol_act(6:15, :)], 'C_imu', C_imu);
end
