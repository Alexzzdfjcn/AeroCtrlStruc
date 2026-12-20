function cl = ch5_rt_lqg_observer(model, xc, lqgParams, options)
%CH5_RT_LQG_OBSERVER Kalman modal-state observer LQG (Control System Toolbox only).
% lqgParams = [log10_w_u, log10_w_el, log10_r_meas, log10_q_etadot, lp_out, gamma_alpha, gamma_phi]
arguments
    model (1,1) struct
    xc (1,8) double {mustBePositive,mustBeFinite}
    lqgParams (1,7) double {mustBeFinite}
    options.SigmaW (1,1) double {mustBeNonnegative} = 1.0
    options.Diagnostics (1,1) logical = true
    options.ModalOnly (1,1) logical = false
    options.Controller = []
end

nModel = size(model.A, 1);
gustIdx = [];
if isfield(model.idx, 'gust') && ~isempty(model.idx.gust)
    gustIdx = model.idx.gust;
end
keep = setdiff(1:nModel, gustIdx);
nD = numel(keep);
posMap = zeros(1, nModel);
posMap(keep) = 1:nD;
etaD = posMap(model.idx.eta);
etaDotD = posMap(model.idx.etaDot);

Ap = model.A(keep, keep);
Bp = model.B(keep, :);
Bgp = model.Bg(keep, :);
Cp = model.Cmeas(:, keep);
CtrackP = model.Cmeas([1 6], keep);

gammaAlpha = max(0, min(1.5, lqgParams(6)));
gammaPhi = max(0, min(1.5, lqgParams(7)));

if isempty(options.Controller)
    sx = deg2rad([2 5 10 10 10 5 2 5]);
    su = deg2rad([15 10 15]);
    sy = deg2rad([2 5 10 10 10 5]);
    Dx = diag(sx);
    Du = diag(su);
    Cr = zeros(2, 6);
    Cr(1, 1) = 1;
    Cr(2, 6) = 1;
    A8 = [model.rigid.A zeros(6, 2); -Cr zeros(2)];
    B8 = [model.rigid.B; zeros(2, 3)];
    Q8 = diag([xc(1) xc(4) 1 1 1 xc(8) xc(2) xc(5)]);
    R = diag(xc([3 6 7]));
    try
        Kn = lqr(Dx \ A8 * Dx, Dx \ B8 * Du, Q8, R);
    catch
        cl = invalid_cl(model, xc, 'lqr_rigid_failed');
        return
    end
    Krig = Du * Kn / Dx;
    Kobs = [Krig(:, 1:6) zeros(3, nD - 6)];
    KI = Krig(:, 7:8);

    % Optional active modal-rate damping added via full-state LQR
    qEtaDot = 0;
    if lqgParams(4) > -8
        qEtaDot = 10^lqgParams(4);
    end
    if qEtaDot > 0
        sFull = ones(1, nD + 2);
        sFull(1:6) = sx(1:6);
        sFull(etaD) = 1e-2;
        sFull(etaDotD) = 1e-2 * 2 * pi * mean(model.frequency_Hz);
        sFull(nD + (1:2)) = sx(7:8);
        Ds = diag(sFull);
        Qfull = zeros(nD + 2);
        Qfull(1:6, 1:6) = diag([xc(1) xc(4) 1 1 1 xc(8)]);
        Qfull(nD + (1:2), nD + (1:2)) = diag([xc(2) xc(5)]);
        Qfull(etaDotD, etaDotD) = qEtaDot * eye(numel(etaDotD));
        Aaug = [Ap zeros(nD, 2); -CtrackP zeros(2)];
        Baug = [Bp; zeros(2, 3)];
        try
            Kfn = lqr(Ds \ Aaug * Ds, Ds \ Baug * Du, Qfull, R);
            Kfull = Du * Kfn / Ds;
            if all(isfinite(Kfull(:))) && norm(Kfull, 'fro') < 1e4
                Kobs = Kfull(:, 1:nD);
                KI = Kfull(:, nD + (1:2));
            end
        catch
            % Keep rigid Bryson gain cleanly if full-state LQR fails conditioning
        end
    end

    wu = 10^lqgParams(1);
    wel = 10^lqgParams(2);
    rmeas = 10^lqgParams(3);
    wmean = 2 * pi * mean(model.frequency_Hz);
    Qel = zeros(nD);
    Qel(etaD, etaD) = 1e-4 * eye(numel(etaD));
    Qel(etaDotD, etaDotD) = 1e-4 * (wmean^2) * eye(numel(etaDotD));
    Qproc = Bp * (wu * diag(su.^2)) * Bp' + Bgp * (max(1e-4, options.SigmaW^2)) * Bgp' + wel * Qel + 1e-12 * eye(nD);
    Qproc = 0.5 * (Qproc + Qproc');
    Rmeas = rmeas * diag(sy.^2);
    Rmeas = 0.5 * (Rmeas + Rmeas');
    try
        [Pe, ~, ~, report] = care(Ap', Cp', Qproc, Rmeas);
        if report < 0 || any(~isfinite(Pe(:)))
            cl = invalid_cl(model, xc, 'care_observer_failed');
            return
        end
        Lobs = (Pe * Cp') / Rmeas;
        obsEigs = eig(Ap - Lobs * Cp);
        if any(~isfinite(Lobs(:))) || max(real(obsEigs)) >= -1e-6 || norm(Lobs, 'fro') > 1e6
            cl = invalid_cl(model, xc, 'observer_unstable_or_ill_conditioned');
            return
        end
    catch
        cl = invalid_cl(model, xc, 'care_exception');
        return
    end

    lpScale = max(0.5, min(4.0, lqgParams(5)));
    s = tf('s');
    wc = 2 * pi * min(model.frequency_Hz) * lpScale;
    Fout = balreal(blkdiag(ss(wc^2 / (s^2 + sqrt(2)*wc*s + wc^2)), ...
        ss(wc^2 / (s^2 + sqrt(2)*wc*s + wc^2)), ...
        ss(wc^2 / (s^2 + sqrt(2)*wc*s + wc^2))));
    Fout = (dcgain(Fout) \ eye(3)) * Fout;
    Kff = [gammaAlpha * Kobs(:, 1), gammaPhi * Kobs(:, 6)];
    ctrl = struct('Ad', Ap, 'Bd', Bp, 'Cd', Cp, 'Lobs', Lobs, 'Kobs', Kobs, 'KI', KI, ...
        'Fout', Fout, 'Kff', Kff, 'Krig', Krig, 'obs_sigma_max', max(real(obsEigs)), ...
        'lqg_params', lqgParams);
else
    ctrl = options.Controller;
end

Ad = ctrl.Ad;
Bd = ctrl.Bd;
Cd = ctrl.Cd;
Lobs = ctrl.Lobs;
Kobs = ctrl.Kobs;
KI = ctrl.KI;
Fout = ctrl.Fout;
Kff = ctrl.Kff;
[Af, Bf, Cf, Df] = ssdata(Fout);
nf = size(Af, 1);
nO = size(Ad, 1);

% Full state X = [x (nModel); z (2); x_hat (nO); x_f (nf)]
% u_raw = Kff*r - Kobs*x_hat - KI*z
% u_out = Cf*x_f + Df*u_raw = -Df*KI*z - Df*Kobs*x_hat + Cf*x_f + Df*Kff*r
Ctrack = model.Cmeas([1 6], :);
nTot = nModel + 2 + nO + nf;
iX = 1:nModel;
iZ = nModel + (1:2);
iH = nModel + 2 + (1:nO);
iF = nModel + 2 + nO + (1:nf);

Acl = zeros(nTot);
Acl(iX, iX) = model.A;
Acl(iX, iZ) = -model.B * Df * KI;
Acl(iX, iH) = -model.B * Df * Kobs;
Acl(iX, iF) = model.B * Cf;

Acl(iZ, iX) = -Ctrack;

Acl(iH, iX) = Lobs * model.Cmeas;
Acl(iH, iZ) = -Bd * Df * KI;
Acl(iH, iH) = Ad - Lobs * Cd - Bd * Df * Kobs;
Acl(iH, iF) = Bd * Cf;

Acl(iF, iZ) = -Bf * KI;
Acl(iF, iH) = -Bf * Kobs;
Acl(iF, iF) = Af;

Bref = zeros(nTot, 2);
Bref(iX, :) = model.B * Df * Kff;
Bref(iZ, :) = eye(2);
Bref(iH, :) = Bd * Df * Kff;
Bref(iF, :) = Bf * Kff;

Bg = zeros(nTot, 1);
Bg(iX, 1) = model.Bg;

commandMap = zeros(3, nTot);
commandMap(:, iZ) = -Df * KI;
commandMap(:, iH) = -Df * Kobs;
commandMap(:, iF) = Cf;
commandRefMap = Df * Kff;

sigmaMax = max(real(eig(Acl)));
if options.ModalOnly
    cl = struct('A', Acl, 'K', [Kobs(:, 1:6) KI], 'F', Fout, 'model', model, 'sigma_max', sigmaMax, ...
        'controller', ctrl, 'valid', true, ...
        'modal_open', track_physical_modes(model.A, model.idx.eta, model.frequency_Hz, model.idx.gust, nModel), ...
        'modal_closed', track_physical_modes(Acl, model.idx.eta, model.frequency_Hz, model.idx.gust, nModel));
    return
end

% Exact actuator-input loop transfer L(s): v -> u_cmd = -u_out
% Closing v = -u_cmd = u_out reproduces Acl identically.
keepL = setdiff(1:nTot, gustIdx);
Al = zeros(nTot);
Al(iX, iX) = model.A;
Al(iZ, iX) = -Ctrack;
Al(iH, iX) = Lobs * model.Cmeas;
Al(iH, iZ) = -Bd * Df * KI;
Al(iH, iH) = Ad - Lobs * Cd - Bd * Df * Kobs;
Al(iH, iF) = Bd * Cf;
Al(iF, iZ) = -Bf * KI;
Al(iF, iH) = -Bf * Kobs;
Al(iF, iF) = Af;
Bl = zeros(nTot, 3);
Bl(iX, :) = model.B;
Cl = -commandMap;
L = ss(Al(keepL, keepL), Bl(keepL, :), Cl(:, keepL), zeros(3));

if ~options.Diagnostics
    cl = struct('A', Acl, 'K', [Kobs(:, 1:6) KI], 'F', Fout, 'model', model, 'sigma_max', sigmaMax, ...
        'controller', ctrl, 'valid', true);
    return
end

GM = inf(1, 3);
PM = inf(1, 3);
loopStable = false(1, 3);
for ch = 1:3
    others = setdiff(1:3, ch);
    closedOthers = feedback(L, eye(2), others, others);
    margin = allmargin(closedOthers(ch, ch));
    gains = abs(20 * log10(margin.GainMargin));
    gains = gains(~isnan(gains));
    phases = margin.PhaseMargin;
    phases = phases(~isnan(phases));
    if ~isempty(gains), GM(ch) = min(gains); end
    if ~isempty(phases), PM(ch) = min(phases); end
    loopStable(ch) = logical(margin.Stable == 1);
end
openModes = track_physical_modes(model.A, model.idx.eta, model.frequency_Hz, model.idx.gust, nModel);
closedModes = track_physical_modes(Acl, model.idx.eta, model.frequency_Hz, model.idx.gust, nModel);
peaks = ch5_rt_elastic_peaks(L, model.frequency_Hz, [openModes.pole; closedModes.pole]);
threshold = max(0, openModes.zeta - 0.001);
if model.mach <= 1.4
    supported = openModes.zeta >= 0.005;
    threshold(supported) = max(threshold(supported), 0.005);
end
dampingPass = all(closedModes.zeta >= threshold) && min([openModes.mac; closedModes.mac]) >= 0.8;
allModesFloor = (model.mach > 1.4) || all(closedModes.zeta >= 0.005);

Cact = zeros(3, nTot);
Crate = Cact;
for ch = 1:3
    Cact(ch, model.idx.act(2*ch-1)) = 1;
    Crate(ch, model.idx.act(2*ch)) = 1;
end
pad = zeros(2, nTot - nModel);
Ctip = [model.Ctip pad];
Cwrbm = [model.Cwrbm pad];
Cacc = [model.Cacc zeros(3, nTot - nModel)] + model.Dacc(:, 1:3) * commandMap;
DaccGust = model.Dacc(:, 4);

cl = struct('A', Acl, 'Bref', Bref, 'Bg', Bg, 'K', [Kobs(:, 1:6) KI], 'F', Fout, 'loop', L, ...
    'GM_dB', GM, 'PM_deg', PM, 'loopStable', loopStable, 'L_peak_el_dB', peaks.L_peak_el_dB, ...
    'L_peak_el_channels_dB', peaks.L_peak_el_channels_dB, 'elastic_peaks', peaks, ...
    'sigma_max', sigmaMax, 'modal_open', openModes, 'modal_closed', closedModes, ...
    'damping_pass', dampingPass, 'damping_threshold', threshold, 'low_mach_all_modes_ge_0p005', allModesFloor, ...
    'Ctip', Ctip, 'Cwrbm', Cwrbm, 'Cacc', Cacc, 'DaccGust', DaccGust, ...
    'DaccRef', model.Dacc(:, 1:3) * commandRefMap, ...
    'Cact', Cact, 'Crate', Crate, 'model', model, 'commandMap', commandMap, ...
    'commandRefMap', commandRefMap, 'Kff', Kff, 'controller', ctrl, 'valid', true);
end

function cl = invalid_cl(model, xc, reason)
cl = struct('valid', false, 'reason', reason, 'sigma_max', Inf, 'model', model, 'K', zeros(3, 8), ...
    'GM_dB', zeros(1, 3), 'PM_deg', zeros(1, 3), 'loopStable', false(1, 3), ...
    'L_peak_el_dB', Inf, 'L_peak_el_channels_dB', inf(1, 3), 'xc', xc);
end

function result = track_physical_modes(A, etaIndex, frequency, gustIndex, nModel)
keep = setdiff(1:size(A, 1), gustIndex);
[reduced, values] = eig(A(keep, keep));
vectors = zeros(size(A, 1), size(reduced, 2));
vectors(keep, :) = reduced;
poles = diag(values);
positive = find(imag(poles) > 1e-6);
% Exclude pure observer-error / filter poles whose physical plant state norm is negligible.
if size(A, 1) > nModel
    physNorm = vecnorm(vectors(1:nModel, positive), 2, 1);
    fullNorm = max(vecnorm(vectors(:, positive), 2, 1), realmin);
    physMask = (physNorm ./ fullNorm) > 1e-2;
    if sum(physMask) >= numel(frequency)
        positive = positive(physMask);
    end
end
shapes = vectors(etaIndex, positive);
mac = abs(shapes).^2 ./ max(sum(abs(shapes).^2, 1), realmin);
cost = 1 - mac + 0.02 * abs(log(abs(imag(poles(positive))).' ./ (2 * pi * frequency)));
assert(size(cost, 2) >= numel(frequency), 'Ch5RT:Tracking', 'Missing oscillatory modal roots.');
assignment = assign_minimum(cost);
ix = positive(assignment);
result = struct('pole', poles(ix), 'zeta', -real(poles(ix)) ./ abs(poles(ix)), ...
    'mac', mac(sub2ind(size(mac), (1:numel(frequency))', assignment)), ...
    'assigned_root_indices', ix);
end

function assignment = assign_minimum(cost)
[n, m] = size(cost);
u = zeros(n, 1); v = zeros(m+1, 1); p = zeros(m+1, 1); way = zeros(m+1, 1);
for i = 1:n
    p(1) = i; j0 = 1; minv = inf(m+1, 1); used = false(m+1, 1);
    while true
        used(j0) = true; i0 = p(j0); delta = inf; j1 = 0;
        for j = 2:m+1
            if ~used(j)
                cur = cost(i0, j-1) - u(i0) - v(j);
                if cur < minv(j), minv(j) = cur; way(j) = j0; end
                if minv(j) < delta, delta = minv(j); j1 = j; end
            end
        end
        for j = 2:m+1
            if used(j), u(p(j)) = u(p(j)) + delta; v(j) = v(j) - delta;
            else, minv(j) = minv(j) - delta; end
        end
        j0 = j1;
        if p(j0) == 0, break; end
    end
    while true
        j1 = way(j0); p(j0) = p(j1); j0 = j1;
        if j0 == 1, break; end
    end
end
assignment = zeros(n, 1);
for j = 2:m+1
    if p(j) > 0, assignment(p(j)) = j - 1; end
end
end
