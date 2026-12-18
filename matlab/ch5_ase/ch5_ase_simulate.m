function sim = ch5_ase_simulate(model, cl, varargin)
%CH5_ASE_SIMULATE Nonlinear projected-RK4 BTT-ASE maneuver simulator.
%   sim = CH5_ASE_SIMULATE(model, cl, Name, Value, ...)
%   Executes standard unpowered BTT cosine-step maneuvers (+2 deg alpha,
%   +5 deg phi, 0-15 s, dt=0.002 s) OR custom command-perturbation trial
%   (for Simulink small-signal cross-verification).
%   Includes piecewise elevator static model, dual 20 Hz limited actuators
%   with anti-windup LQI clamping, exact 15x15 coupled effective mass +
%   Roger lag states, optional 2-channel filter, and full 2026-12-05 IMU
%   elastic angle + rate feedback.
p = inputParser;
addRequired(p, 'model', @isstruct);
addRequired(p, 'cl', @isstruct);
addParameter(p, 'Trials', ["alpha", "roll"], @(x) isstring(x) || iscellstr(x) || ischar(x));
addParameter(p, 'DurationS', [], @(x) isempty(x) || (isnumeric(x) && isscalar(x) && x > 0));
addParameter(p, 'DtS', [], @(x) isempty(x) || (isnumeric(x) && isscalar(x) && x > 0));
addParameter(p, 'ExternalCmdFcn', [], @(x) isempty(x) || isa(x, 'function_handle'));
addParameter(p, 'RecordHistory', true, @(x) islogical(x) && isscalar(x));
addParameter(p, 'HistoryStride', 1, @(x) isnumeric(x) && isscalar(x) && x >= 1);
parse(p, model, cl, varargin{:});
opts = p.Results;

cfg = model.cfg;
dt = cfg.dt_s;
if ~isempty(opts.DtS), dt = opts.DtS; end
nSub = 1;
if model.enableASE
    maxPole = max([max(model.lagDecay(:)); max(abs(cl.polesCl(:)))]);
    nSub = max(1, ceil(dt * maxPole / 1.8));
end
dtSub = dt / nSub;
duration = cfg.duration_s;
if ~isempty(opts.DurationS), duration = opts.DurationS; end
steps = round(duration / dt);
assert(abs(steps * dt - duration) < 1e-9, 'Ch5ASE:TimeGrid', 'Duration must be an integer multiple of dt.');

trialList = string(opts.Trials);
if ~isempty(opts.ExternalCmdFcn)
    trialList = "external";
end
nTrials = numel(trialList);

% Unpack constants for tight RK4 inner loop.
P = model.P;
trim = model.flexTrim;
enableASE = model.enableASE;
K = cl.K; % 2 x 8
F = cl.filter;
nf = size(F.A, 1);
nMode = model.nMode;
nLag = model.nLag;
nLagStates = 16 * nLag;
nTotal = model.lin.nTotal; % 6 + 20 + 16*nLag + 4
nState = nTotal + 2 + nf;  % [x_r(6); d_eta(10); eta_dot(10); w_lag; act(4); z_int(2); x_f(nf)]

idxR = 1:6;
idxEta = 7:(6 + nMode);
idxEdot = (7 + nMode):(6 + 2 * nMode);
idxLag = (7 + 2 * nMode):(6 + 2 * nMode + nLagStates);
idxAct = (nTotal - 3):nTotal; % [de; de_dot; da; da_dot] (ABSOLUTE surface positions!)
idxInt = (nTotal + 1):(nTotal + 2);
idxFilt = (nTotal + 3):nState;

limits = deg2rad([cfg.elevator_position_limit_deg; cfg.aileron_position_limit_deg]);
rateLimit = deg2rad(cfg.actuator_rate_limit_deg_s);
wn = 2 * pi * cfg.actuator_frequency_hz;
zeta = cfg.actuator_damping;

qbar = model.qbar;
Ke = model.Ke;
Qdir = model.Qdir;
Blag = model.Blag;
lagDecay = model.lagDecay;
Qacc15 = model.Qacc15;
Cang = model.imu.C_angle_6x10;
Crate = model.imu.C_rate_6x10;
imuPhi = model.imu.phiFrd;
tipUpL = model.wingtip.leftUpwardModal_m;
tipUpR = model.wingtip.rightUpwardModal_m;
tipTwL = model.wingtip.leftTwistModal_rad;
tipTwR = model.wingtip.rightTwistModal_rad;

y0 = zeros(nState, 1);
y0(idxR) = trim.x;
y0(idxAct) = [trim.elevator; 0; trim.aileron; 0];

trialResults = cell(nTrials, 1);
for ti = 1:nTrials
    modeName = trialList(ti);
    y = projectState(y0);
    stride = round(opts.HistoryStride);
    nRec = floor(steps / stride) + 1;
    if opts.RecordHistory
        histTime = zeros(nRec, 1);
        histX = zeros(nRec, 6);
        histAct = zeros(nRec, 4);
        histInt = zeros(nRec, 2);
        histEta = zeros(nRec, nMode);
        histEdot = zeros(nRec, nMode);
        histEddot = zeros(nRec, nMode);
        histTipL_mm = zeros(nRec, 1);
        histTipR_mm = zeros(nRec, 1);
        histTwistL_deg = zeros(nRec, 1);
        histTwistR_deg = zeros(nRec, 1);
        histImuAcc = zeros(nRec, 3);
        histSat = false(nRec, 2); % [elev_sat, ail_sat]
    end

    % Running accumulators
    jTrackInt = 0; prevTrackErr = 0;
    tipDynSqL = 0; tipDynSqR = 0;
    tipTwDynSqL = 0; tipTwDynSqR = 0;
    imuAccSq = 0;
    satTimeElev = 0; satTimeAil = 0; satTimeAny = 0;
    peakPos = [0; 0]; peakRate = [0; 0];
    elevMin = inf; elevMax = -inf;
    ailMin = inf; ailMax = -inf;
    alphaMin = inf; alphaMax = -inf;
    betaPeak = 0; phiPeak = 0;
    tipDynPeakL_mm = 0; tipDynPeakR_mm = 0;
    tipTotPeakL_mm = 0; tipTotPeakR_mm = 0;
    tipTwDynPeak_deg = 0;
    imuAccPeak = 0;
    etaDynPeak = zeros(1, nMode);
    isFinite = true; isBounded = true; anySat = false;
    recPtr = 0;

    for step = 0:steps
        t = step * dt;
        [k1, diag1] = evalRhs(t, y, modeName);

        % Track metrics at current time step
        dEta = y(idxEta);
        etaTot = trim.eta + dEta;
        eDdot = diag1.etaDdot;
        tipDynL_mm = 1e3 * (tipUpL * dEta);
        tipDynR_mm = 1e3 * (tipUpR * dEta);
        tipTotL_mm = 1e3 * (tipUpL * etaTot);
        tipTotR_mm = 1e3 * (tipUpR * etaTot);
        twDynL_deg = rad2deg(tipTwL * dEta);
        twDynR_deg = rad2deg(tipTwR * dEta);
        imuAcc = imuPhi * eDdot; % 3 x 1 m/s^2

        if modeName == "alpha"
            amp = deg2rad(cfg.pitch_command_deg);
            active = y(1) - trim.alpha;
            errSq = (commandFraction(t) - active / amp)^2;
        elseif modeName == "roll"
            amp = deg2rad(cfg.roll_command_deg);
            active = y(6) - trim.phi;
            errSq = (commandFraction(t) - active / amp)^2;
        else
            errSq = 0;
        end
        if step > 0
            jTrackInt = jTrackInt + dt * 0.5 * (prevTrackErr + errSq);
        end
        prevTrackErr = errSq;

        wTrap = dt;
        if step == 0 || step == steps, wTrap = 0.5 * dt; end
        tipDynSqL = tipDynSqL + wTrap * tipDynL_mm^2;
        tipDynSqR = tipDynSqR + wTrap * tipDynR_mm^2;
        tipTwDynSqL = tipTwDynSqL + wTrap * twDynL_deg^2;
        tipTwDynSqR = tipTwDynSqR + wTrap * twDynR_deg^2;
        imuAccSq = imuAccSq + wTrap * sum(imuAcc.^2);

        elevSatNow = diag1.satFlags(1) || diag1.satFlags(3) || diag1.satFlags(5);
        ailSatNow = diag1.satFlags(2) || diag1.satFlags(4) || diag1.satFlags(6);
        if step < steps
            if elevSatNow, satTimeElev = satTimeElev + dt; end
            if ailSatNow, satTimeAil = satTimeAil + dt; end
            if elevSatNow || ailSatNow, satTimeAny = satTimeAny + dt; end
        end
        anySat = anySat || elevSatNow || ailSatNow;

        peakPos = max(peakPos, abs(y(idxAct([1 3]))));
        peakRate = max(peakRate, abs(y(idxAct([2 4]))));
        elevMin = min(elevMin, y(idxAct(1))); elevMax = max(elevMax, y(idxAct(1)));
        ailMin = min(ailMin, y(idxAct(3))); ailMax = max(ailMax, y(idxAct(3)));
        alphaMin = min(alphaMin, y(1)); alphaMax = max(alphaMax, y(1));
        betaPeak = max(betaPeak, abs(y(2)));
        phiPeak = max(phiPeak, abs(y(6)));
        tipDynPeakL_mm = max(tipDynPeakL_mm, abs(tipDynL_mm));
        tipDynPeakR_mm = max(tipDynPeakR_mm, abs(tipDynR_mm));
        tipTotPeakL_mm = max(tipTotPeakL_mm, abs(tipTotL_mm));
        tipTotPeakR_mm = max(tipTotPeakR_mm, abs(tipTotR_mm));
        tipTwDynPeak_deg = max(tipTwDynPeak_deg, max(abs([twDynL_deg, twDynR_deg])));
        imuAccPeak = max(imuAccPeak, norm(imuAcc));
        etaDynPeak = max(etaDynPeak, abs(dEta(:)'));

        isFinite = isFinite && all(isfinite(y)) && all(isfinite(k1));
        isBounded = isBounded && abs(y(1)) < deg2rad(85) && abs(y(2)) < deg2rad(45) && abs(y(6)) < deg2rad(85);

        if opts.RecordHistory && mod(step, stride) == 0
            recPtr = recPtr + 1;
            histTime(recPtr) = t;
            histX(recPtr, :) = y(idxR)';
            histAct(recPtr, :) = y(idxAct)';
            histInt(recPtr, :) = y(idxInt)';
            histEta(recPtr, :) = dEta';
            histEdot(recPtr, :) = y(idxEdot)';
            histEddot(recPtr, :) = eDdot';
            histTipL_mm(recPtr) = tipDynL_mm;
            histTipR_mm(recPtr) = tipDynR_mm;
            histTwistL_deg(recPtr) = twDynL_deg;
            histTwistR_deg(recPtr) = twDynR_deg;
            histImuAcc(recPtr, :) = imuAcc';
            histSat(recPtr, :) = [elevSatNow, ailSatNow];
        end

        if step == steps || ~isFinite, break; end

        yCur = y;
        tCur = t;
        k1Sub = k1;
        for sub = 1:nSub
            if sub > 1
                [k1Sub, ~] = evalRhs(tCur, yCur, modeName);
            end
            y2 = projectState(yCur + 0.5 * dtSub * k1Sub);
            [k2, ~] = evalRhs(tCur + 0.5 * dtSub, y2, modeName);
            y3 = projectState(yCur + 0.5 * dtSub * k2);
            [k3, ~] = evalRhs(tCur + 0.5 * dtSub, y3, modeName);
            y4 = projectState(yCur + dtSub * k3);
            [k4, ~] = evalRhs(tCur + dtSub, y4, modeName);
            yCur = projectState(yCur + (dtSub / 6) * (k1Sub + 2 * k2 + 2 * k3 + k4));
            tCur = tCur + dtSub;
            if ~all(isfinite(yCur))
                isFinite = false;
                break;
            end
        end
        if ~isFinite, break; end
        y = yCur;
    end

    tSpan = max(duration, dt);
    tipRmsL_mm = sqrt(tipDynSqL / tSpan);
    tipRmsR_mm = sqrt(tipDynSqR / tSpan);
    tipRmsCombined_mm = sqrt(0.5 * (tipRmsL_mm^2 + tipRmsR_mm^2));
    tipTwRms_deg = sqrt(0.5 * (tipTwDynSqL + tipTwDynSqR) / tSpan);
    imuAccRms_m_s2 = sqrt(imuAccSq / tSpan);

    res = struct( ...
        'trial', modeName, ...
        'J_active', sqrt(jTrackInt / tSpan), ...
        'J_S_D_left_rms_mm', tipRmsL_mm, ...
        'J_S_D_right_rms_mm', tipRmsR_mm, ...
        'J_S_D_rms_mm', tipRmsCombined_mm, ...
        'J_S_D_max_side_rms_mm', max(tipRmsL_mm, tipRmsR_mm), ...
        'tip_dyn_peak_mm', max(tipDynPeakL_mm, tipDynPeakR_mm), ...
        'tip_total_peak_mm', max(tipTotPeakL_mm, tipTotPeakR_mm), ...
        'tip_twist_dyn_rms_deg', tipTwRms_deg, ...
        'tip_twist_dyn_peak_deg', tipTwDynPeak_deg, ...
        'imu_elastic_acc_rms_m_s2', imuAccRms_m_s2, ...
        'imu_elastic_acc_rms_g', imuAccRms_m_s2 / P.g, ...
        'imu_elastic_acc_peak_m_s2', imuAccPeak, ...
        'elevator_peak_deg', rad2deg(peakPos(1)), ...
        'aileron_peak_deg', rad2deg(peakPos(2)), ...
        'elevator_rate_peak_deg_s', rad2deg(peakRate(1)), ...
        'aileron_rate_peak_deg_s', rad2deg(peakRate(2)), ...
        'elevator_min_deg', rad2deg(elevMin), 'elevator_max_deg', rad2deg(elevMax), ...
        'aileron_min_deg', rad2deg(ailMin), 'aileron_max_deg', rad2deg(ailMax), ...
        'alpha_min_deg', rad2deg(alphaMin), 'alpha_max_deg', rad2deg(alphaMax), ...
        'beta_peak_deg', rad2deg(betaPeak), 'phi_peak_deg', rad2deg(phiPeak), ...
        'elevator_saturation_duration_s', satTimeElev, ...
        'aileron_saturation_duration_s', satTimeAil, ...
        'any_saturation_duration_s', satTimeAny, ...
        'no_saturation', ~anySat && isFinite, ...
        'finite', isFinite, ...
        'bounded', isBounded && isFinite, ...
        'eta_dyn_peak', etaDynPeak);

    if opts.RecordHistory
        res.history = struct( ...
            'time_s', histTime(1:recPtr), ...
            'x_rigid', histX(1:recPtr, :), ...
            'actuator', histAct(1:recPtr, :), ...
            'integral', histInt(1:recPtr, :), ...
            'eta_dyn', histEta(1:recPtr, :), ...
            'eta_dot', histEdot(1:recPtr, :), ...
            'eta_ddot', histEddot(1:recPtr, :), ...
            'tip_dyn_left_mm', histTipL_mm(1:recPtr), ...
            'tip_dyn_right_mm', histTipR_mm(1:recPtr), ...
            'tip_twist_left_deg', histTwistL_deg(1:recPtr), ...
            'tip_twist_right_deg', histTwistR_deg(1:recPtr), ...
            'imu_elastic_acc_frd_m_s2', histImuAcc(1:recPtr, :), ...
            'saturated', histSat(1:recPtr, :));
    end
    trialResults{ti} = res;
end

trials = vertcat(trialResults{:});
sim = struct( ...
    'trials', trials, ...
    'J_C', mean([trials.J_active]), ...
    'J_S_D_rms_mm', mean([trials.J_S_D_rms_mm]), ...
    'J_S_D_max_rms_mm', max([trials.J_S_D_max_side_rms_mm]), ...
    'tip_dyn_peak_mm', max([trials.tip_dyn_peak_mm]), ...
    'tip_total_peak_mm', max([trials.tip_total_peak_mm]), ...
    'tip_twist_dyn_rms_deg', mean([trials.tip_twist_dyn_rms_deg]), ...
    'imu_elastic_acc_rms_m_s2', mean([trials.imu_elastic_acc_rms_m_s2]), ...
    'imu_elastic_acc_rms_g', mean([trials.imu_elastic_acc_rms_g]), ...
    'elevator_peak_deg', max([trials.elevator_peak_deg]), ...
    'aileron_peak_deg', max([trials.aileron_peak_deg]), ...
    'elevator_rate_peak_deg_s', max([trials.elevator_rate_peak_deg_s]), ...
    'aileron_rate_peak_deg_s', max([trials.aileron_rate_peak_deg_s]), ...
    'elevator_saturation_duration_s', max([trials.elevator_saturation_duration_s]), ...
    'aileron_saturation_duration_s', max([trials.aileron_saturation_duration_s]), ...
    'any_saturation_duration_s', max([trials.any_saturation_duration_s]), ...
    'no_saturation', all([trials.no_saturation]), ...
    'finite', all([trials.finite]), ...
    'bounded', all([trials.bounded]));

    function st = projectState(st)
        pos = max(-limits, min(limits, st(idxAct([1 3]))));
        vel = max(-rateLimit, min(rateLimit, st(idxAct([2 4]))));
        atStop = abs(pos) >= limits & (pos .* vel > 0);
        vel(atStop) = 0;
        st(idxAct([1 3])) = pos;
        st(idxAct([2 4])) = vel;
    end

    function frac = commandFraction(tNow)
        a = cfg.command_times_s;
        frac = 0;
        if tNow >= a(1) && tNow < a(2)
            frac = 0.5 * (1 - cos(pi * (tNow - a(1)) / (a(2) - a(1))));
        elseif tNow >= a(2) && tNow < a(3)
            frac = 1;
        elseif tNow >= a(3) && tNow < a(4)
            frac = 0.5 * (1 + cos(pi * (tNow - a(3)) / (a(4) - a(3))));
        end
    end

    function [dy, info] = evalRhs(tNow, st, mName)
        xr = st(idxR);
        dEta = st(idxEta);
        eDot = st(idxEdot);
        wLag = st(idxLag);
        pos = max(-limits, min(limits, st(idxAct([1 3]))));
        vel = max(-rateLimit, min(rateLimit, st(idxAct([2 4]))));
        zInt = st(idxInt);
        xf = st(idxFilt);

        % Strapdown IMU measured rigid state (full 2026-12-05 elastic angle + rate feedback)
        dxr = xr - trim.x;
        if enableASE
            dxrMeas = dxr + Cang * dEta + Crate * eDot;
        else
            dxrMeas = dxr;
        end

        % LQI raw feedback + optional 2-channel ASE filter
        uFb = -K * [dxrMeas; zInt]; % 2 x 1 feedback delta
        if nf > 0
            xfDot = F.A * xf + F.B * uFb;
            uFilt = F.C * xf + F.D * uFb;
        else
            xfDot = zeros(0, 1);
            uFilt = F.D * uFb;
        end
        if mName == "external"
            uExt = opts.ExternalCmdFcn(tNow);
            uRaw = trim.u + uFilt + uExt(:);
        else
            uRaw = trim.u + uFilt;
        end

        % Dual 2nd-order limited actuators (20 Hz, zeta=0.70, +-20/+-10 deg, +-60 deg/s)
        uCmd = max(-limits, min(limits, uRaw));
        acc = wn^2 * (uCmd - pos) - 2 * zeta * wn * vel;
        posContact = (abs(pos) >= limits - 1e-12) & (pos .* vel > 0);
        velEff = vel;
        velEff(posContact) = 0;
        rateContact = (abs(vel) >= rateLimit - 1e-12) & (vel .* acc > 0);
        acc(rateContact | (posContact & (pos .* acc > 0))) = 0;

        % Reference command & anti-windup clamping for integral states [z_alpha; z_phi]
        requested = [0; 0];
        if mName == "alpha"
            requested(1) = deg2rad(cfg.pitch_command_deg) * commandFraction(tNow);
        elseif mName == "roll"
            requested(2) = deg2rad(cfg.roll_command_deg) * commandFraction(tNow);
        end
        intErr = requested - [dxrMeas(1); dxrMeas(6)];
        blocked = uRaw - uCmd;
        rateBlocked = rateContact & ((uRaw - pos) .* vel > 0);
        blocked = blocked + rateBlocked .* (uRaw - pos);
        for k = 1:2
            % Check direction through filter DC gain sign (or F.D when algebraic)
            eff = -K(:, 6 + k) * intErr(k);
            if any(eff .* blocked > 1e-12)
                intErr(k) = 0;
            end
        end

        % Rigid nonlinear Fluent BTT RHS + static flex trim wrench
        dxrRigid = unpowered_btt_rhs(xr, pos, P);
        if enableASE
            % Current (alpha, beta) rigid wrench sensitivity Sr (5 x 6)
            ca = cos(xr(1)); sa = sin(xr(1)); cb = cos(xr(2)); sb = sin(xr(2));
            Sr = zeros(5, 6);
            Sr(1, 1) = -sa / (P.mass * P.speed0 * cb);
            Sr(1, 3) = ca / (P.mass * P.speed0 * cb);
            Sr(2, 1) = -ca * sb / (P.mass * P.speed0);
            Sr(2, 2) = cb / (P.mass * P.speed0);
            Sr(2, 3) = -sa * sb / (P.mass * P.speed0);
            Sr(3:5, 4:6) = P.Ibody \ eye(3);

            % Direct unsteady incremental generalized force (16 x 1)
            duPos = pos - trim.u;
            uDir = [dxr(1:5); dEta; eDot; duPos; velEff; acc]; % 31 x 1
            wSum = sum(reshape(wLag, 16, nLag), 2);
            Qinc16 = qbar * (Qdir * uDir + wSum);

            % Coupled 15x15 effective mass solve for [alpha_dot..r_dot; eta_ddot]
            M15 = eye(15) - [Sr * Qacc15(1:6, :); Qacc15(7:16, :)];
            rhs15 = [dxrRigid(1:5) + Sr * (trim.wStatic + Qinc16(1:6)); ...
                     -Ke * dEta + Qinc16(7:16)];
            sol15 = M15 \ rhs15;

            xrDot = [sol15(1:5); dxrRigid(6)];
            eDdot = sol15(6:15);

            uLag = [dxr(1:5); eDot; velEff]; % 17 x 1
            wLagDot = -lagDecay .* wLag + Blag * uLag;
        else
            xrDot = dxrRigid;
            eDdot = zeros(nMode, 1);
            wLagDot = -lagDecay .* wLag;
        end

        dy = [xrDot; eDot; eDdot; wLagDot; velEff(1); acc(1); velEff(2); acc(2); intErr; xfDot];
        info = struct('etaDdot', eDdot, ...
            'satFlags', [abs(uRaw) >= limits; rateContact; posContact]);
    end
end
