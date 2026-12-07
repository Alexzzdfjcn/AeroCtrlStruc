function scan = ch5_ase_scan_pressure(model, controllers, varargin)
%CH5_ASE_SCAN_PRESSURE Fixed-Mach standard-atmosphere dynamic pressure scan.
%   scan = CH5_ASE_SCAN_PRESSURE(model, controllers, Name, Value, ...)
%   Scans standard-atmosphere altitudes at fixed Mach (recomputing rho, a,
%   V=Ma*a, qbar=0.5*rho*V^2, tau=Cref/(2*V)) with fixed hardware and fixed
%   controller gains/filters. Tracks open-loop and closed-loop 5S+5A roots
%   and refines any stability crossing q_F by bisection (never fabricates
%   q_F when no crossing occurs inside the scanned range).
%
%   controllers: struct array with fields:
%     .name   : string label (e.g. "C2_inherited", "C3_retuned", "C4_filtered")
%     .K      : fixed 2x8 LQI gain matrix
%     .xc     : 1x3 xc vector
%     .filter : [] or filter struct
p = inputParser;
addRequired(p, 'model', @isstruct);
addRequired(p, 'controllers', @isstruct);
addParameter(p, 'QRatioGrid', [0.5, 0.75, 1.0, 1.2, 1.44, 1.6, 1.8, 2.0, 2.25, 2.5, 3.0], ...
    @(x) isnumeric(x) && all(x > 0));
addParameter(p, 'Packet', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'ModalBasis', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'RigidStruct', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'BisectionTolPa', 5.0, @(x) isnumeric(x) && isscalar(x) && x > 0);
parse(p, model, controllers, varargin{:});
opts = p.Results;

mach = model.mach;
qNom = model.qbar;
nCtrl = numel(controllers);

% Anchor standard-atmosphere scale factor to exact M00_ref nominal rho & a
[rhoIsaNom, aIsaNom] = usStdAtm1976(model.altitude_m);
rhoScale = model.rho / rhoIsaNom;
aScale = model.soundSpeed / aIsaNom;

% Sea-level maximum achievable dynamic pressure at this Mach
[rhoSL, aSL] = usStdAtm1976(0.0);
qMaxSeaLevel = 0.5 * (rhoSL * rhoScale) * (mach * aSL * aScale)^2;

qTargets = sort(unique(opts.QRatioGrid(:) * qNom));
qTargets = qTargets(qTargets <= qMaxSeaLevel * (1 + 1e-9));
if qTargets(end) < min(opts.QRatioGrid(end) * qNom, qMaxSeaLevel) * 0.999
    qTargets(end + 1) = qMaxSeaLevel;
end

nPts = numel(qTargets);
rows = cell(nPts, 1);
for i = 1:nPts
    pt = atmosphereForQ(qTargets(i), mach, rhoScale, aScale);
    rows{i} = evalPressurePoint(model, controllers, pt, opts);
end
pointsTbl = vertcat(rows{:});

% Summarize open-loop & each closed-loop flutter / ASE stability boundary q_F
boundaries = repmat(struct('loop', "", 'nominal_stable', false, ...
    'crossing_found', false, 'status', "", 'q_F_pa', NaN, 'q_F_ratio', NaN, ...
    'altitude_F_km', NaN, 'critical_freq_hz', NaN, 'critical_mode', "", ...
    'q_max_scanned_pa', NaN, 'q_max_scanned_ratio', NaN, ...
    'margin_1p44_pass', false), 1 + nCtrl, 1);

% 1. Open-loop boundary
boundaries(1) = findBoundary("open_loop", pointsTbl, @(r) r.sigmaOpenMax, ...
    @(qVal) evalSingleSigma(model, controllers, 0, qVal, mach, rhoScale, aScale, opts), ...
    qNom, opts.BisectionTolPa);

% 2. Each closed-loop controller boundary
for c = 1:nCtrl
    boundaries(1 + c) = findBoundary(string(controllers(c).name), pointsTbl, ...
        @(r) r.sigmaClosedMax(c), ...
        @(qVal) evalSingleSigma(model, controllers, c, qVal, mach, rhoScale, aScale, opts), ...
        qNom, opts.BisectionTolPa);
end

scan = struct( ...
    'condition', model.condition, 'variant', model.variant, ...
    'mach', mach, 'q_nom_pa', qNom, 'altitude_nom_m', model.altitude_m, ...
    'q_sea_level_max_pa', qMaxSeaLevel, ...
    'points', pointsTbl, 'boundaries', boundaries);
end

function rec = evalPressurePoint(model, controllers, pt, opts)
nCtrl = numel(controllers);
rec = struct( ...
    'qbar_pa', pt.qbar, 'q_ratio', pt.qbar / model.qbar, ...
    'altitude_m', pt.altitude_m, 'rho', pt.rho, 'speed', pt.speed, ...
    'status', "PENDING", 'trim_alpha_deg', NaN, 'trim_elevator_deg', NaN, ...
    'kFlexMinEig', NaN, 'eta_de_trim', NaN, 'eta_da', NaN, ...
    'sigmaOpenMax', NaN, 'openCriticalFreqHz', NaN, 'openCriticalMode', "", ...
    'sigmaClosedMax', nan(1, nCtrl), 'closedCriticalFreqHz', nan(1, nCtrl), ...
    'closedCriticalMode', strings(1, nCtrl));
try
    mq = buildAtPoint(model, pt, opts);
catch exc
    rec.status = "MODEL_FAILED:" + string(exc.identifier);
    return;
end
if mq.flexTrim.status ~= "CONVERGED"
    rec.status = "TRIM_NOT_CONVERGED";
    return;
end
rec.trim_alpha_deg = rad2deg(mq.flexTrim.alpha);
rec.trim_elevator_deg = rad2deg(mq.flexTrim.elevator);
rec.kFlexMinEig = mq.kFlexMinEig;
rec.eta_de_trim = mq.eta_de_trim;
rec.eta_da = mq.eta_da;
if abs(rec.trim_elevator_deg) > mq.cfg.elevator_physical_limit_deg
    rec.status = "OUTSIDE_PHYSICAL_ELEVATOR_30DEG";
else
    rec.status = "EVALUATED";
end

% Open-loop aeroelastic flutter root (10 physical 5S+5A structural modes, matching SOL145 PK).
cl0 = ch5_ase_closed_loop(mq, controllers(1).xc, 'KOverride', controllers(1).K, ...
    'Filter', controllers(1).filter, 'ComputeReturnPeaks', false);
sigOpenEl = [cl0.modalOpen.sigma_per_s];
[rec.sigmaOpenMax, iEl] = max(sigOpenEl);
rec.openCriticalFreqHz = cl0.modalOpen(iEl).freq_hz;
rec.openCriticalMode = cl0.modalOpen(iEl).label;

for c = 1:nCtrl
    if c == 1
        clc = cl0;
    else
        clc = ch5_ase_closed_loop(mq, controllers(c).xc, 'KOverride', controllers(c).K, ...
            'Filter', controllers(c).filter, 'ComputeReturnPeaks', false);
    end
    rec.sigmaClosedMax(c) = clc.sigmaMaxCl;
    [~, iCl] = max(real(clc.polesCl));
    rec.closedCriticalFreqHz(c) = abs(imag(clc.polesCl(iCl))) / (2 * pi);
    rec.closedCriticalMode(c) = identifyPoleMode(clc.modalClosed, clc.polesCl(iCl));
end
end

function [sigma, freqHz, modeLabel, altKm] = evalSingleSigma(model, controllers, ctrlIdx, qVal, mach, rhoScale, aScale, opts)
pt = atmosphereForQ(qVal, mach, rhoScale, aScale);
altKm = pt.altitude_m / 1e3;
mq = buildAtPoint(model, pt, opts);
if ctrlIdx == 0
    cl = ch5_ase_closed_loop(mq, controllers(1).xc, 'KOverride', controllers(1).K, ...
        'Filter', controllers(1).filter, 'ComputeReturnPeaks', false);
    sigOpenEl = [cl.modalOpen.sigma_per_s];
    [sigma, iEl] = max(sigOpenEl);
    freqHz = cl.modalOpen(iEl).freq_hz;
    modeLabel = cl.modalOpen(iEl).label;
else
    cl = ch5_ase_closed_loop(mq, controllers(ctrlIdx).xc, 'KOverride', controllers(ctrlIdx).K, ...
        'Filter', controllers(ctrlIdx).filter, 'ComputeReturnPeaks', false);
    sigma = cl.sigmaMaxCl;
    [~, i] = max(real(cl.polesCl));
    freqHz = abs(imag(cl.polesCl(i))) / (2 * pi);
    modeLabel = identifyPoleMode(cl.modalClosed, cl.polesCl(i));
end
end

function mq = buildAtPoint(model, pt, opts)
args = {'ImuStation', model.imu.name, 'EnableASE', model.enableASE, 'PointOverride', pt};
if ~isempty(opts.Packet), args = [args, {'Packet', opts.Packet}]; end
if ~isempty(opts.ModalBasis), args = [args, {'ModalBasis', opts.ModalBasis}]; end
if ~isempty(opts.RigidStruct), args = [args, {'RigidStruct', opts.RigidStruct}]; end
mq = ch5_ase_parameters(model.condition, model.variant, args{:});
end

function b = findBoundary(loopName, pts, sigmaGetter, evalFcn, qNom, tolPa)
validMask = arrayfun(@(r) (r.status == "EVALUATED") && isfinite(sigmaGetter(r)), pts);
vPts = pts(validMask);
b = struct('loop', loopName, 'nominal_stable', false, 'crossing_found', false, ...
    'status', "NO_VALID_POINTS", 'q_F_pa', NaN, 'q_F_ratio', NaN, 'altitude_F_km', NaN, ...
    'critical_freq_hz', NaN, 'critical_mode', "", 'q_max_scanned_pa', NaN, ...
    'q_max_scanned_ratio', NaN, 'margin_1p44_pass', false);
if isempty(vPts), return; end

qs = [vPts.qbar_pa];
sigs = arrayfun(sigmaGetter, vPts);
b.q_max_scanned_pa = max(qs);
b.q_max_scanned_ratio = b.q_max_scanned_pa / qNom;

[~, iNom] = min(abs(qs - qNom));
b.nominal_stable = (sigs(iNom) < 0);
if ~b.nominal_stable
    b.status = "ALREADY_UNSTABLE_AT_NOMINAL";
    b.q_F_pa = qs(iNom);
    b.q_F_ratio = qs(iNom) / qNom;
    b.altitude_F_km = vPts(iNom).altitude_m / 1e3;
    b.margin_1p44_pass = false;
    return;
end

% Search upward from nominal for first sigma >= 0 crossing
upIdx = find(qs >= qNom * (1 - 1e-6));
crossPos = find(sigs(upIdx) >= 0, 1, 'first');
if isempty(crossPos)
    b.status = "NO_CROSSING_WITHIN_SCAN_RANGE";
    b.crossing_found = false;
    b.margin_1p44_pass = (b.q_max_scanned_ratio >= 1.44 - 1e-6);
    return;
end

hiIdx = upIdx(crossPos);
loIdx = upIdx(max(1, crossPos - 1));
qLo = qs(loIdx);
qHi = qs(hiIdx);
freqHz = NaN; modeLabel = ""; altKm = vPts(hiIdx).altitude_m / 1e3;
for iter = 1:30
    if (qHi - qLo) <= tolPa, break; end
    qMid = 0.5 * (qLo + qHi);
    try
        [sMid, fMid, mMid, aMid] = evalFcn(qMid);
    catch
        break;
    end
    if sMid < 0
        qLo = qMid;
    else
        qHi = qMid; freqHz = fMid; modeLabel = mMid; altKm = aMid;
    end
end
b.crossing_found = true;
b.status = "CROSSING_FOUND";
b.q_F_pa = 0.5 * (qLo + qHi);
b.q_F_ratio = b.q_F_pa / qNom;
b.altitude_F_km = altKm;
b.critical_freq_hz = freqHz;
b.critical_mode = modeLabel;
b.margin_1p44_pass = (b.q_F_ratio >= 1.44);
end

function lbl = identifyPoleMode(modalRows, poleVal)
lbl = "rigid_or_lag";
if abs(imag(poleVal)) < 0.5, return; end
f = abs(imag(poleVal)) / (2 * pi);
[dMin, idx] = min(abs([modalRows.freq_hz] - f));
if isfinite(dMin) && dMin < max(0.5, 0.08 * f)
    lbl = modalRows(idx).label;
end
end

function pt = atmosphereForQ(qTarget, mach, rhoScale, aScale)
% Invert q(H) = 0.5 * rho(H)*rhoScale * (mach * a(H)*aScale)^2 via bisection on H in [0, 75000] m.
hLo = 0.0; hHi = 75000.0;
for iter = 1:50
    hMid = 0.5 * (hLo + hHi);
    [rM, aM] = usStdAtm1976(hMid);
    qM = 0.5 * (rM * rhoScale) * (mach * aM * aScale)^2;
    if qM > qTarget
        hLo = hMid;
    else
        hHi = hMid;
    end
end
h = 0.5 * (hLo + hHi);
[rH, aH] = usStdAtm1976(h);
rho = rH * rhoScale;
a = aH * aScale;
v = mach * a;
pt = struct('altitude_m', h, 'rho', rho, 'soundSpeed', a, 'speed', v, 'qbar', 0.5 * rho * v^2);
end

function [rho, a] = usStdAtm1976(hM)
% US Standard Atmosphere 1976 up to 80 km (geopotential approximation).
g0 = 9.80665; R = 287.05287; gamma = 1.4;
h = max(0, min(80000, hM));
layers = [0, 11000, 20000, 32000, 47000, 51000, 71000, 84852];
laps = [-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002];
T = 288.15; P = 101325.0;
for k = 1:numel(laps)
    hb = layers(k); ht = layers(k + 1); L = laps(k);
    dh = min(h, ht) - hb;
    if dh <= 0, break; end
    if abs(L) < 1e-12
        P = P * exp(-g0 * dh / (R * T));
    else
        Tnew = T + L * dh;
        P = P * (Tnew / T)^(-g0 / (R * L));
        T = Tnew;
    end
end
rho = P / (R * T);
a = sqrt(gamma * R * T);
end
