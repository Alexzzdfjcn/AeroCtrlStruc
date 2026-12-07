function cl = ch5_ase_closed_loop(model, xc, varargin)
%CH5_ASE_CLOSED_LOOP Assemble BTT LQI + optional 2-ch filter closed-loop ASE
%and evaluate poles, modal identities, GM/PM, and elastic-band return peaks.
%   cl = CH5_ASE_CLOSED_LOOP(model, xc, Name, Value, ...)
%   Name-Value options:
%     'Filter'            : [] (identity/unfiltered) or struct('A','B','C','D')
%     'DesignBase'        : 'rigid' (default, Ch3 inherited LQI) | 'flex'
%     'ComputeReturnPeaks': true (default) | false (fast mode for xc search)
%     'KOverride'         : [] or explicit 2x8 gain matrix K
p = inputParser;
addRequired(p, 'model', @isstruct);
addRequired(p, 'xc', @(x) isnumeric(x) && numel(x) == 3 && all(x > 0) && all(isfinite(x)));
addParameter(p, 'Filter', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'DesignBase', 'rigid', @(s) ischar(s) || isstring(s));
addParameter(p, 'ComputeReturnPeaks', true, @(x) islogical(x) && isscalar(x));
addParameter(p, 'KOverride', [], @(x) isempty(x) || (isnumeric(x) && isequal(size(x), [2 8])));
parse(p, model, xc, varargin{:});
opts = p.Results;

xcVec = double(xc(:)');
if isempty(opts.KOverride)
    if strcmpi(char(string(opts.DesignBase)), 'rigid')
        lqiDesign = unpowered_btt_lqi_design(model.P, model.rigidTrim, model.cfg, xcVec);
    else
        lqiDesign = unpowered_btt_lqi_design(model.localP, model.flexTrim, model.cfg, xcVec);
    end
    K = lqiDesign.K; % 2 x 8: [K_x(2x6), K_z(2x2)]
else
    lqiDesign = struct('K', opts.KOverride, 'xc', struct('attitude', xcVec(1), ...
        'integral', xcVec(2), 'input', xcVec(3)), 'GM_dB', [NaN NaN], 'PM_deg', [NaN NaN], ...
        'sigmaMax', NaN, 'marginPass', false);
    K = opts.KOverride;
end

if isempty(opts.Filter)
    F = struct('A', zeros(0, 0), 'B', zeros(0, 2), 'C', zeros(2, 0), 'D', eye(2), ...
        'name', "IDENTITY_UNFILTERED", 'enabled', false);
else
    F = opts.Filter;
    if ~isfield(F, 'enabled'), F.enabled = ~isempty(F.A) || norm(F.D - eye(2), 'fro') > 1e-12; end
    if ~isfield(F, 'name'), F.name = "CUSTOM_FILTER"; end
end

% Open-loop plant states: [x_r(6); d_eta(10); eta_dot(10); w_lag; act(4)]
% Augmented with 2 LQI integral states z = [z_alpha; z_phi]:
%   z_dot = r_ref - [alpha_meas - alpha_0; phi_meas - phi_0]
% Full measurement matrix C_meas (6 x nTotal):
%   x_r_meas = x_r + enableASE * (C_angle_6x10 * d_eta + C_rate_6x10 * eta_dot)
nTotal = model.lin.nTotal;
idx = model.lin.idx;
Cmeas6 = zeros(6, nTotal);
Cmeas6(:, idx.rigid) = eye(6);
if model.enableASE
    Cmeas6(:, idx.eta) = model.imu.C_angle_6x10;
    Cmeas6(:, idx.etaDot) = model.imu.C_rate_6x10;
end
Ctrack2 = Cmeas6([1 6], :); % [alpha_meas; phi_meas]

% Augmented open-loop state before filter: x_aug = [x_total(nTotal); z_int(2)]
nAug = nTotal + 2;
Aaug = zeros(nAug);
Baug = zeros(nAug, 2);
BrefAug = zeros(nAug, 2);
Aaug(1:nTotal, 1:nTotal) = model.lin.Aopen;
Aaug(nTotal + 1:nAug, 1:nTotal) = -Ctrack2;
Baug(1:nTotal, :) = model.lin.Bopen;
BrefAug(nTotal + 1:nAug, :) = eye(2);

% Controller raw feedback: u_raw = -K * [x_r_meas; z_int] = -Kaug * x_aug
Kaug = [K(:, 1:6) * Cmeas6, K(:, 7:8)]; % 2 x nAug

% Loop transfer broken at actuator command input u_cmd:
%   u_cmd = F(s) * (-Kaug * x_aug) = -L(s) * u_cmd
%   So L(s) = F(s) * Kaug * (sI - Aaug)^{-1} * Baug.
nf = size(F.A, 1);
nCl = nAug + nf;
% Closed-loop dynamics:
%   x_aug_dot = Aaug * x_aug + Baug * u_cmd + BrefAug * r_ref
%   x_f_dot   = F.A * x_f + F.B * (-Kaug * x_aug)
%   u_cmd     = F.C * x_f + F.D * (-Kaug * x_aug)
Acl = [Aaug - Baug * F.D * Kaug, Baug * F.C; ...
       -F.B * Kaug, F.A];
BclRef = [BrefAug; zeros(nf, 2)];
BclCmd = [Baug; zeros(nf, 2)]; % perturbation injected at actuator command input (for Simulink linearize check)

% Open-loop system for loop transfer L(s) = [Kaug -> F]:
Aloop = [Aaug, zeros(nAug, nf); F.B * Kaug, F.A];
Bloop = [Baug; zeros(nf, 2)];
Cloop = [F.D * Kaug, F.C];
Dloop = zeros(2, 2);

% Closed-loop poles and physical 5S+5A elastic branch tracking
if model.enableASE
    [Vcl, Dcl] = eig(Acl);
    polesCl = diag(Dcl);
    sigmaMaxCl = max(real(polesCl));
    if isfield(model.lin, 'polesOpen') && isfield(model.lin, 'Vopen')
        polesOpen = model.lin.polesOpen;
        Vop = model.lin.Vopen;
    else
        [Vop, Dop] = eig(model.lin.Aplant);
        polesOpen = diag(Dop);
    end
    sigmaMaxOpen = max(real(polesOpen));
    modalOpen = trackPhysicalModes(polesOpen, Vop, model.lin.idx.eta, model.frequencies_hz, model.modeLabels, model.nativeModeIds);
    modalClosed = trackPhysicalModes(polesCl, Vcl, model.lin.idx.eta, model.frequencies_hz, model.modeLabels, model.nativeModeIds);
    minElasticDampCl = min([modalClosed.damping_ratio]);
    minElasticDampOpen = min([modalOpen.damping_ratio]);
else
    % Pure rigid degeneration: exclude decoupled zero-damping structural/lag dummy states.
    actIdx = [idx.rigid, idx.act, (nTotal + 1):nCl];
    polesCl = eig(Acl(actIdx, actIdx));
    sigmaMaxCl = max(real(polesCl));
    polesOpen = eig(model.lin.A6);
    sigmaMaxOpen = max(real(polesOpen));
    modalOpen = repmat(struct('label', "", 'native_mode_id', NaN, 'vac_freq_hz', NaN, ...
        'freq_hz', NaN, 'sigma_per_s', NaN, 'damping_ratio', NaN, 'dominant_mac', NaN, ...
        'matched', false), numel(model.frequencies_hz), 1);
    for m = 1:numel(model.frequencies_hz)
        modalOpen(m).label = string(model.modeLabels(m));
        modalOpen(m).native_mode_id = model.nativeModeIds(m);
        modalOpen(m).vac_freq_hz = model.frequencies_hz(m);
    end
    modalClosed = modalOpen;
    minElasticDampCl = NaN;
    minElasticDampOpen = NaN;
end

% Dual-channel stability margins (other loop closed — physically accurate MIMO SISO-at-input!)
loopSys = ss(Aloop, Bloop, Cloop, Dloop);
gm = inf(1, 2);
pm = inf(1, 2);
gmFreqHz = nan(1, 2);
pmFreqHz = nan(1, 2);
channelMargins = cell(1, 2);
for ch = 1:2
    other = 3 - ch;
    % Close the other channel: L_ch = feedback(loopSys, 1, other, other) then extract (ch, ch)
    closedOther = feedback(loopSys, 1, other, other);
    sisoLoop = closedOther(ch, ch);
    m = allmargin(sisoLoop);
    channelMargins{ch} = m;
    gVals = abs(20 * log10(m.GainMargin));
    gValid = isfinite(gVals) & m.GainMargin > 0;
    if any(gValid)
        [gm(ch), idxG] = min(gVals(gValid));
        fAll = m.GMFrequency(gValid) / (2 * pi);
        gmFreqHz(ch) = fAll(idxG);
    end
    pVals = abs(m.PhaseMargin);
    pValid = isfinite(pVals);
    if any(pValid)
        [pm(ch), idxP] = min(pVals(pValid));
        fAll = m.PMFrequency(pValid) / (2 * pi);
        pmFreqHz(ch) = fAll(idxP);
    end
end
marginPass = (sigmaMaxCl < 0) && all(gm >= model.cfg.gain_margin_target_db) && all(pm >= model.cfg.phase_margin_target_deg);

% Elastic-band return-ratio gain peaks (other loop closed, target <= -6 dB).
if opts.ComputeReturnPeaks
    elasticPeaks = evaluateElasticBandPeaks(loopSys, model.frequencies_hz);
    elasticPeakMaxDB = max([elasticPeaks.peakReturnGainDB]);
    elasticPeakPass = all([elasticPeaks.targetPass]);
else
    elasticPeaks = struct([]);
    elasticPeakMaxDB = NaN;
    elasticPeakPass = false;
end

cl = struct( ...
    'xc', xcVec, 'K', K, 'lqiDesign', lqiDesign, 'filter', F, ...
    'Cmeas6', Cmeas6, 'Ctrack2', Ctrack2, 'Kaug', Kaug, ...
    'Aaug', Aaug, 'Baug', Baug, 'BrefAug', BrefAug, ...
    'Acl', Acl, 'BclRef', BclRef, 'BclCmd', BclCmd, ...
    'Aloop', Aloop, 'Bloop', Bloop, 'Cloop', Cloop, 'Dloop', Dloop, ...
    'nAug', nAug, 'nFilter', nf, 'nCl', nCl, ...
    'polesOpen', polesOpen, 'polesCl', polesCl, ...
    'sigmaMaxOpen', sigmaMaxOpen, 'sigmaMaxCl', sigmaMaxCl, ...
    'stableOpen', sigmaMaxOpen < 0, 'stableCl', sigmaMaxCl < 0, ...
    'modalOpen', modalOpen, 'modalClosed', modalClosed, ...
    'minElasticDampingOpen', minElasticDampOpen, 'minElasticDampingCl', minElasticDampCl, ...
    'GM_dB', gm, 'PM_deg', pm, 'GM_min_dB', min(gm), 'PM_min_deg', min(pm), ...
    'GM_freq_hz', gmFreqHz, 'PM_freq_hz', pmFreqHz, ...
    'channelMargins', {channelMargins}, 'marginPass', marginPass, ...
    'elasticPeaks', elasticPeaks, 'elasticPeakMaxDB', elasticPeakMaxDB, ...
    'elasticPeakPass', elasticPeakPass);
end

function rows = trackPhysicalModes(poles, V, etaIdx, refFreqHz, labels, nativeIds)
% Match the 10 physical 5S+5A structural modes by modal eigenvector energy & frequency.
nMode = numel(refFreqHz);
oscIdx = find(imag(poles) > 0.5); % > ~0.08 Hz oscillatory upper-half poles
U = V(etaIdx, oscIdx);
uNorm = sqrt(sum(abs(U).^2, 1));
rows = repmat(struct('label', "", 'native_mode_id', NaN, 'vac_freq_hz', NaN, ...
    'freq_hz', NaN, 'sigma_per_s', NaN, 'damping_ratio', NaN, 'dominant_mac', NaN, ...
    'matched', false), nMode, 1);

used = false(size(oscIdx));
% Greedy by strongest modal participation + closest frequency, then Hungarian-like refinement
score = zeros(nMode, numel(oscIdx));
for m = 1:nMode
    for j = 1:numel(oscIdx)
        if uNorm(j) > 1e-12
            macM = abs(U(m, j))^2 / (uNorm(j)^2);
        else
            macM = 0;
        end
        fCand = imag(poles(oscIdx(j))) / (2 * pi);
        fPen = abs(fCand - refFreqHz(m)) / max(refFreqHz(m), 1.0);
        % High score for high modal purity and near vacuum frequency
        score(m, j) = macM - 0.35 * fPen;
    end
end
assign = zeros(nMode, 1);
for step = 1:nMode
    bestVal = -inf; bestM = 0; bestJ = 0;
    for m = 1:nMode
        if assign(m) > 0, continue; end
        for j = 1:numel(oscIdx)
            if used(j), continue; end
            if score(m, j) > bestVal
                bestVal = score(m, j); bestM = m; bestJ = j;
            end
        end
    end
    if bestM > 0 && bestJ > 0
        assign(bestM) = bestJ;
        used(bestJ) = true;
    end
end

for m = 1:nMode
    rows(m).label = string(labels(m));
    rows(m).native_mode_id = nativeIds(m);
    rows(m).vac_freq_hz = refFreqHz(m);
    j = assign(m);
    if j > 0
        p = poles(oscIdx(j));
        rows(m).freq_hz = imag(p) / (2 * pi);
        rows(m).sigma_per_s = real(p);
        rows(m).damping_ratio = -real(p) / max(abs(p), 1e-12);
        rows(m).dominant_mac = abs(U(m, j))^2 / max(uNorm(j)^2, 1e-30);
        rows(m).matched = true;
    end
end
end

function peaks = evaluateElasticBandPeaks(loopSys, modalFreqHz)
% Sample + refine elastic-band loop return gain peaks (other loop closed).
bandRad = 2 * pi * [0.85 * min(modalFreqHz), 1.15 * max(modalFreqHz)];
chNames = ["elevator", "aileron"];
peaks = repmat(struct('channel', 0, 'channelName', "", 'frequencyBandHz', bandRad / (2 * pi), ...
    'peakReturnGainDB', NaN, 'peakFrequencyHz', NaN, 'targetDB', -6.0, ...
    'targetPass', false, 'otherLoops', "CLOSED", ...
    'method', "4000_LOG_POINTS_PLUS_POLE_NEIGHBORHOODS_AND_LOCAL_PEAK_REFINEMENT", ...
    'omega', [], 'magnitudeDB', []), 2, 1);

for ch = 1:2
    other = 3 - ch;
    sys = feedback(loopSys, 1, other, other);
    sys = sys(ch, ch);
    ps = pole(sys);
    ps = ps(imag(ps) >= bandRad(1) & imag(ps) <= bandRad(2));
    w = logspace(log10(bandRad(1)), log10(bandRad(2)), 1200);
    for k = 1:numel(ps)
        width = max(abs(real(ps(k))), 1e-4);
        w = [w, imag(ps(k)) + linspace(-10, 10, 41) * width]; %#ok<AGROW>
    end
    w = unique(w(w >= bandRad(1) & w <= bandRad(2)));
    mag = abs(squeeze(freqresp(sys, w)));
    mag = mag(:)';
    [peakVal, idxPeak] = max(mag);
    peakW = w(idxPeak);
    candIdx = find(mag(2:end - 1) > mag(1:end - 2) & mag(2:end - 1) > mag(3:end)) + 1;
    if ~isempty(candIdx)
        [~, ordCand] = sort(mag(candIdx), 'descend');
        candIdx = candIdx(ordCand(1:min(8, numel(ordCand))));
        % Upper-Hessenberg reduction makes scalar frequency evaluation O(n^2) inside fminbnd.
        [Th, Hh] = hess(sys.A);
        Bh = Th' * sys.B;
        Ch = sys.C * Th;
        Ds = sys.D;
        nSys = size(Hh, 1);
        eyeSys = eye(nSys);
        evalMag = @(z) abs(Ch * ((1i * z * eyeSys - Hh) \ Bh) + Ds);
        for k = candIdx(:)'
            [wr, negVal] = fminbnd(@(z) -evalMag(z), w(k - 1), w(k + 1), ...
                optimset('TolX', 1e-7, 'Display', 'off'));
            if -negVal > peakVal
                peakVal = -negVal;
                peakW = wr;
            end
        end
    end
    peakDB = 20 * log10(max(peakVal, 1e-16));
    peaks(ch).channel = ch;
    peaks(ch).channelName = chNames(ch);
    peaks(ch).peakReturnGainDB = peakDB;
    peaks(ch).peakFrequencyHz = peakW / (2 * pi);
    peaks(ch).targetPass = (peakDB <= -6.0);
    % Keep compact decimated spectrum for plotting (800 points + refined peak)
    stepIdx = unique([round(linspace(1, numel(w), min(800, numel(w)))), idxPeak]);
    peaks(ch).omega = w(stepIdx);
    peaks(ch).magnitudeDB = 20 * log10(max(mag(stepIdx), 1e-16));
end
end
