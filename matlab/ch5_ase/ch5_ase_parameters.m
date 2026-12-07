function model = ch5_ase_parameters(conditionName, variant, varargin)
%CH5_ASE_PARAMETERS Assemble unpowered BTT-ASE hybrid coupled plant.
%   model = CH5_ASE_PARAMETERS(conditionName, variant, Name, Value, ...)
%   Combines Chapter 3 Fluent piecewise rigid static aerodynamics (M00_ref,
%   x_ns = 8.839 m, T = 0, L = n_z*m*g) with Stage 2 ZONA51 Roger unsteady
%   aerodynamics (16 physical FRD+5S5A coordinates, zero drift states) and
%   Stage 1 strapdown IMU elastic angle+rate feedback.
%
%   Name-Value options:
%     'ImuStation'   : 'imu_fwd' (default) | 'imu_mid' | 'imu_aft'
%     'EnableASE'    : true (default) | false (exact Ch3 rigid degeneration)
%     'PointOverride': struct('rho',..., 'speed',..., 'soundSpeed',...,
%                             'qbar',..., 'altitude_m',...) for q_F scan
%     'ConfigPath'   : path to project_config_ch5_unpowered_ase.json
%     'Packet'       : preloaded Stage 2 gaf_rfa struct (for unit tests)
%     'ModalBasis'   : preloaded Stage 1 modal_basis struct (for unit tests)
%     'RigidStruct'  : struct('P',P,'rows',rows,'cfg',cfg) (for unit tests)
%     'GustOperator' : [] (default; explicit hook for future physical Q_hg)
p = inputParser;
addRequired(p, 'conditionName', @(s) ischar(s) || isstring(s));
addRequired(p, 'variant', @(s) ischar(s) || isstring(s));
addParameter(p, 'ImuStation', 'imu_fwd', @(s) ischar(s) || isstring(s));
addParameter(p, 'EnableASE', true, @(x) islogical(x) && isscalar(x));
addParameter(p, 'PointOverride', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'ConfigPath', '', @(s) ischar(s) || isstring(s));
addParameter(p, 'Packet', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'ModalBasis', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'RigidStruct', [], @(x) isempty(x) || isstruct(x));
addParameter(p, 'GustOperator', [], @(x) isempty(x) || isstruct(x));
parse(p, conditionName, variant, varargin{:});
opts = p.Results;

condStr = char(string(opts.conditionName));
varStr = char(string(opts.variant));
imuStr = char(string(opts.ImuStation));

worktreeRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if strlength(string(opts.ConfigPath)) == 0
    cfgPath = fullfile(worktreeRoot, 'project_config_ch5_unpowered_ase.json');
else
    cfgPath = char(string(opts.ConfigPath));
end
projectCfg = jsondecode(fileread(cfgPath));
outDir = fullfile(worktreeRoot, projectCfg.output_dir);
analysisDir = fullfile(outDir, 'results_analysis');

% Load Stage 2 RFA packet and Stage 1 full-grid modal basis.
if isempty(opts.Packet)
    pktPath = fullfile(analysisDir, sprintf('gaf_rfa_%s_%s.mat', condStr, varStr));
    assert(isfile(pktPath), 'Ch5ASE:MissingPacket', 'Missing Stage 2 packet: %s', pktPath);
    R = load(pktPath);
    assert(logical(R.validation_pass), 'Ch5ASE:RFAUnverified', ...
        'Stage 2 packet %s did not pass RFA/PK validation.', pktPath);
else
    R = opts.Packet;
end
if isempty(opts.ModalBasis)
    mbPath = fullfile(analysisDir, sprintf('modal_basis_%s.mat', varStr));
    assert(isfile(mbPath), 'Ch5ASE:MissingModalBasis', 'Missing Stage 1 basis: %s', mbPath);
    MB = load(mbPath);
else
    MB = opts.ModalBasis;
end

% Load Chapter 3 rigid piecewise parameters at x_ns = 8.839 m (M00_ref).
xns = double(projectCfg.mass_mount.position_basic_m(1));
mach = double(R.mach);
if isempty(opts.RigidStruct)
    rigidDir = fullfile(worktreeRoot, 'matlab', 'rigid6dof');
    if isempty(strfind(path, rigidDir)), addpath(rigidDir); end %#ok<STREMP>
    mainRepo = 'E:/Project/PanxDissertation/AeroCtrlStruc';
    r1Cfg = jsondecode(fileread(fullfile(worktreeRoot, 'project_config_rigid_r1_closed_loop.json')));
    models = readtable(projectCfg.stage2_gaf_rfa.rigid_reference_csv, ...
        'VariableNamingRule', 'preserve', 'TextType', 'string');
    geomCsv = fullfile(mainRepo, 'output', 'MA37B_Morph_9pt_Screening', ...
        'results_analysis', 'geometry_9pt_mass_inertia.csv');
    geometry = readtable(geomCsv, 'VariableNamingRule', 'preserve', 'TextType', 'string');
    atm = [double(R.rho), double(R.soundSpeed), double(R.speed)];
    [P, rows, refCheck] = piecewise_diagnosis_parameters(models, geometry, atm, "M00_ref", mach, xns);
    P.nz = 1.0;
    P.g = 9.80665;
    P.altitude0 = double(R.altitude_m);
else
    P = opts.RigidStruct.P;
    rows = opts.RigidStruct.rows;
    r1Cfg = opts.RigidStruct.cfg;
    refCheck = struct('reference_roundtrip_error', 0);
end
if ~ismember('n_z', rows.Properties.VariableNames)
    rows.n_z = repmat(P.nz, height(rows), 1);
end

% Apply optional fixed-Mach standard-atmosphere dynamic pressure override.
rho = double(R.rho);
speed = double(R.speed);
soundSpeed = double(R.soundSpeed);
qbar = double(R.qbar);
altitudeM = double(R.altitude_m);
Cref = double(R.Cref);
Sref = double(R.Sref);
Bref = double(R.Bref);
if ~isempty(opts.PointOverride)
    pt = opts.PointOverride;
    rho = double(pt.rho);
    speed = double(pt.speed);
    soundSpeed = double(pt.soundSpeed);
    qbar = double(pt.qbar);
    altitudeM = double(pt.altitude_m);
    P.rho = rho; P.speed0 = speed; P.soundSpeed = soundSpeed; P.altitude0 = altitudeM;
    if ismember('q (Pa)', rows.Properties.VariableNames), rows.('q (Pa)')(:) = qbar; end
    if ismember('rho (kg/m3)', rows.Properties.VariableNames), rows.('rho (kg/m3)')(:) = rho; end
    if ismember('V (m/s)', rows.Properties.VariableNames), rows.('V (m/s)')(:) = speed; end
    if ismember('a (m/s)', rows.Properties.VariableNames), rows.('a (m/s)')(:) = soundSpeed; end
end
tau = Cref / (2 * speed);
assert(abs(0.5 * rho * speed^2 / qbar - 1) < 1e-8, 'Ch5ASE:QbarMismatch', ...
    'Inconsistent rho/V/qbar at %s.', condStr);

% Extract 16-DOF FRD physical Roger coefficients (A0, A1, A2, A_lag).
coeff = double(R.physical_coefficients); % (3 + nLag) x 16 x 18
beta = double(R.beta(:));
nLag = numel(beta);
nMode = 10;
assert(size(coeff, 1) == 3 + nLag && size(coeff, 2) == 16 && size(coeff, 3) == 18, ...
    'Ch5ASE:CoeffShape', 'Expected (3+nLag)x16x18 physical_coefficients.');
A0 = squeeze(coeff(1, :, :));
A1 = squeeze(coeff(2, :, :));
A2 = squeeze(coeff(3, :, :));
Aj = coeff(4:end, :, :); % nLag x 16 x 18
Ke = double(R.physical_stiffness(7:16, 7:16));
Ke = 0.5 * (Ke + Ke');
omegaModal = sqrt(max(diag(Ke), 0));
freqHz = omegaModal / (2 * pi);

% Verify DC velocity-slope equivalence: V0*tau*D1(:,3) == A0(:,5), V0*tau*D1(:,2) == -A0(:,6).
D1 = A1;
for j = 1:nLag
    D1 = D1 + squeeze(Aj(j, :, :)) / beta(j);
end
dcAlphaCol = speed * tau * D1(:, 3);
dcBetaCol = speed * tau * D1(:, 2);
dcAlphaRelDiff = norm(dcAlphaCol - A0(:, 5), 'fro') / max(norm(A0(:, 5), 'fro'), 1e-12);
dcBetaRelDiff = norm(dcBetaCol + A0(:, 6), 'fro') / max(norm(A0(:, 6), 'fro'), 1e-12);

% Static elastic equilibrium operator (exact zero-frequency match to dynamic operator).
Kflex = Ke - qbar * A0(7:16, 7:16);
kFlexCond = cond(Kflex);
assert(isfinite(kFlexCond) && kFlexCond < 1e8, 'Ch5ASE:StaticDivergence', ...
    'Static aeroelastic stiffness matrix (Ke - q*A0_ee) is singular/ill-conditioned (cond=%.3g).', kFlexCond);
KflexMinEig = min(eig(0.5 * (Kflex + Kflex')));

% Note: elastic static excitation uses exact DC limit [dcAlphaCol(7:16), dcBetaCol(7:16), A0(7:16,17:18)]
% so steady-state of the dynamic lag model matches static trim to machine precision.
QstatElasticInput = [dcAlphaCol(7:16), dcBetaCol(7:16), A0(7:16, 17:18)]; % 10 x 4
Geta = Kflex \ (qbar * QstatElasticInput); % eta = Geta * [alpha; beta; de; da]

% Solve rigid trim first (exact Chapter 3 baseline).
[rigidTrim, rigidLocalP] = unpowered_btt_trim(P, rows, r1Cfg);

% Solve unpowered flexible trim (T = 0, L = n_z*m*g, piecewise elevator).
if opts.EnableASE
    flexTrim = solveUnpoweredFlexTrim(P, r1Cfg, rigidTrim, Geta, A0, qbar);
else
    flexTrim = rigidTrim;
    flexTrim.eta = zeros(nMode, 1);
    flexTrim.wStatic = zeros(6, 1);
    flexTrim.CL = computeForceCoeff(rigidTrim.alpha, rigidTrim.beta, rigidTrim.u, zeros(6, 1), P, qbar, Sref, 'CL');
    flexTrim.CD = computeForceCoeff(rigidTrim.alpha, rigidTrim.beta, rigidTrim.u, zeros(6, 1), P, qbar, Sref, 'CD');
    flexTrim.LD = flexTrim.CL / flexTrim.CD;
end

localP = P;
if flexTrim.elevator < 0
    localP.controlGain(:, 1) = P.elevatorNegativeGain;
end
localP.elevatorNegativeGain = localP.controlGain(:, 1);

% Static control effectiveness ratios eta_de and eta_da (target >= 0.60).
% Flex moment increment per unit rad control: dM_flex = qbar * A0(4:6,7:16) * Geta(:,3:4).
dMflex_de = qbar * A0(5, 7:16) * Geta(:, 3);
dMflex_da = qbar * A0(4, 7:16) * Geta(:, 4);
Cm_de_neg_rigid = P.elevatorNegativeGain(5);
Cm_de_pos_rigid = P.controlGain(5, 1);
Cl_da_rigid = P.controlGain(4, 2);
dCm_de_flex = dMflex_de / (qbar * Sref * Cref);
dCl_da_flex = dMflex_da / (qbar * Sref * Bref);
eta_de_neg = (Cm_de_neg_rigid + dCm_de_flex) / Cm_de_neg_rigid;
eta_de_pos = (Cm_de_pos_rigid + dCm_de_flex) / Cm_de_pos_rigid;
eta_de_trim = eta_de_neg;
if flexTrim.elevator >= 0, eta_de_trim = eta_de_pos; end
eta_da = (Cl_da_rigid + dCl_da_flex) / Cl_da_rigid;

% Effective pitch static margin shift (dCm/dalpha elastic increment).
dMflex_alpha = qbar * A0(5, 7:16) * Geta(:, 1);
dFzflex_alpha = qbar * A0(3, 7:16) * Geta(:, 1);
dCm_alpha_flex = dMflex_alpha / (qbar * Sref * Cref);
dCZ_alpha_flex = dFzflex_alpha / (qbar * Sref);
SM_rigid = -P.angleGain(5, 1) / (-P.angleGain(3, 1));
SM_flex = -(P.angleGain(5, 1) + dCm_alpha_flex) / (-(P.angleGain(3, 1) + dCZ_alpha_flex));

% Select IMU station & build full 2026-12-05 elastic angle+rate sensor matrices.
imu = selectImuStation(R, MB, imuStr);

% Select unbiased symmetric left/right wingtip LE/TE & wingroot monitors.
wingtip = ch5_ase_wingtip_monitors(MB);
tipStaticL_mm = 1e3 * (wingtip.leftUpwardModal_m * flexTrim.eta);
tipStaticR_mm = 1e3 * (wingtip.rightUpwardModal_m * flexTrim.eta);
tipStaticTwistL_deg = rad2deg(wingtip.leftTwistModal_rad * flexTrim.eta);
tipStaticTwistR_deg = rad2deg(wingtip.rightTwistModal_rad * flexTrim.eta);
J_S_static_mm = max(abs([tipStaticL_mm, tipStaticR_mm]));

% Assemble drift-free unsteady aerodynamic operator matrices (unit-q, multiplied by qbar in RHS):
% Direct (non-lag, non-acc) inputs:
%   u_dir = [d_alpha; d_beta; p; q; r; d_eta(10); eta_dot(10); d_u(2); u_dot(2); u_ddot(2)] (31 x 1)
% Lag inputs (per lag pole j = 1..nLag):
%   u_lag = [d_alpha; d_beta; p; q; r; eta_dot(10); u_dot(2)] (17 x 1)
% Acceleration coupling (into M_15):
%   a_vec = [alpha_dot; beta_dot; p_dot; q_dot; r_dot; eta_ddot(10)] (15 x 1)
Qdir = zeros(16, 31);
Qdir(:, 1) = speed * tau * A1(:, 3);
Qdir(:, 2) = speed * tau * A1(:, 2);
Qdir(1:6, 1) = Qdir(1:6, 1) - dcAlphaCol(1:6); % Exact s=0 DC cancellation on rigid channels
Qdir(1:6, 2) = Qdir(1:6, 2) - dcBetaCol(1:6);
Qdir(:, 3) = tau * A1(:, 4);
Qdir(:, 4) = tau * A1(:, 5) - speed * tau^2 * A2(:, 3);
Qdir(:, 5) = tau * A1(:, 6) + speed * tau^2 * A2(:, 2);
Qdir(:, 6:15) = A0(:, 7:16);
Qdir(:, 16:25) = tau * A1(:, 7:16);
Qdir(7:16, 26:27) = A0(7:16, 17:18); % Rigid static control comes from Fluent piecewise model
Qdir(:, 28:29) = tau * A1(:, 17:18);
Qdir(:, 30:31) = tau^2 * A2(:, 17:18);

Blag = zeros(16 * nLag, 17);
lagDecay = zeros(16 * nLag, 1);
for j = 1:nLag
    rowsJ = (1:16) + 16 * (j - 1);
    Ajj = squeeze(Aj(j, :, :));
    Blag(rowsJ, 1) = speed * Ajj(:, 3);
    Blag(rowsJ, 2) = speed * Ajj(:, 2);
    Blag(rowsJ, 3) = Ajj(:, 4);
    Blag(rowsJ, 4) = Ajj(:, 5) + (speed * tau / beta(j)) * Ajj(:, 3);
    Blag(rowsJ, 5) = Ajj(:, 6) - (speed * tau / beta(j)) * Ajj(:, 2);
    Blag(rowsJ, 6:15) = Ajj(:, 7:16);
    Blag(rowsJ, 16:17) = Ajj(:, 17:18);
    lagDecay(rowsJ) = beta(j) / tau;
end

Qacc15 = qbar * tau^2 * [speed * A2(:, 3), speed * A2(:, 2), A2(:, 4:6), A2(:, 7:16)]; % 16 x 15

% Build open-loop linearized plant around flexTrim (exact match to nonlinear RHS).
% Open-loop state vector (without controller integrators or filter):
%   x_plant = [dx_r(6); d_eta(10); eta_dot(10); w_lag(16*nLag); du_act(4)]
%   where du_act = [d_de; de_dot; d_da; da_dot], input = u_cmd_pert = [d_de_cmd; d_da_cmd].
lin = assembleOpenLoopLinear(localP, flexTrim, r1Cfg, qbar, Ke, Qdir, Blag, lagDecay, Qacc15, opts.EnableASE);

% Record physical gust hook cleanly (never faked with control doublets).
if isempty(opts.GustOperator)
    gust = struct('enabled', false, 'status', "NOT_RUN_NO_PHYSICAL_GUST_OPERATOR", ...
        'operator', [], 'note', 'Hook reserved for physical Nastran/ZONA51 Q_hg gust column.');
else
    gust = struct('enabled', true, 'status', "CUSTOM_GUST_OPERATOR_PROVIDED", ...
        'operator', opts.GustOperator, 'note', 'User-supplied physical gust operator.');
end

% Check analytical Steiner vs Nastran native inertia consistency.
nativeMass = double(R.mass_kg);
nativeInertia = double(R.inertia_cg_frd_kg_m2);
inertiaRelDiff = norm(P.Ibody - nativeInertia, 'fro') / norm(P.Ibody, 'fro');

model = struct( ...
    'condition', string(condStr), 'variant', string(varStr), ...
    'alpha_E', double(R.alpha_E), 'mach', mach, 'altitude_m', altitudeM, ...
    'rho', rho, 'speed', speed, 'soundSpeed', soundSpeed, 'qbar', qbar, 'tau', tau, ...
    'Sref', Sref, 'Cref', Cref, 'Bref', Bref, 'x_ns_m', xns, ...
    'enableASE', logical(opts.EnableASE), ...
    'P', P, 'localP', localP, 'rigidLocalP', rigidLocalP, 'rows', rows, 'cfg', r1Cfg, ...
    'projectCfg', projectCfg, 'rigidTrim', rigidTrim, 'flexTrim', flexTrim, ...
    'A0', A0, 'A1', A1, 'A2', A2, 'Aj', Aj, 'beta', beta, 'nLag', nLag, 'nMode', nMode, ...
    'Ke', Ke, 'omegaModal', omegaModal, 'frequencies_hz', freqHz, ...
    'modeLabels', ch5_ase_strlist(R.mode_labels), 'nativeModeIds', double(R.native_mode_ids(:)), ...
    'dcAlphaCol', dcAlphaCol, 'dcBetaCol', dcBetaCol, ...
    'dcAlphaRelDiff', dcAlphaRelDiff, 'dcBetaRelDiff', dcBetaRelDiff, ...
    'kFlexCond', kFlexCond, 'kFlexMinEig', KflexMinEig, 'Geta', Geta, ...
    'Qdir', Qdir, 'Blag', Blag, 'lagDecay', lagDecay, 'Qacc15', Qacc15, ...
    'eta_de_neg', eta_de_neg, 'eta_de_pos', eta_de_pos, 'eta_de_trim', eta_de_trim, 'eta_da', eta_da, ...
    'SM_rigid', SM_rigid, 'SM_flex', SM_flex, 'dSM_flex', SM_flex - SM_rigid, ...
    'imu', imu, 'wingtip', wingtip, ...
    'tipStaticLeft_mm', tipStaticL_mm, 'tipStaticRight_mm', tipStaticR_mm, ...
    'tipStaticTwistLeft_deg', tipStaticTwistL_deg, 'tipStaticTwistRight_deg', tipStaticTwistR_deg, ...
    'J_S_static_mm', J_S_static_mm, ...
    'lin', lin, 'gust', gust, ...
    'massConsistency', struct('ch3_mass_kg', P.mass, 'native_mass_kg', nativeMass, ...
        'mass_rel_diff', abs(P.mass - nativeMass) / P.mass, ...
        'inertia_fro_rel_diff', inertiaRelDiff, ...
        'reference_roundtrip_error', refCheck.reference_roundtrip_error));
end

function flexTrim = solveUnpoweredFlexTrim(P, cfg, rigidTrim, Geta, A0, qbar)
% Sign-consistent 5-equation unpowered flexible trim:
%   z = [alpha; beta; phi; delta_e; delta_a], eta = Geta*[alpha; beta; de; da]
%   W_static_flex = qbar * A0(1:6,7:16) * eta.
solutions = cell(2, 1);
valid = false(2, 1);
for side = 1:2
    fixed = P;
    if side == 2, fixed.controlGain(:, 1) = P.elevatorNegativeGain; end
    fixed.elevatorNegativeGain = fixed.controlGain(:, 1);
    z = [rigidTrim.alpha; rigidTrim.beta; rigidTrim.phi; rigidTrim.elevator; rigidTrim.aileron];
    if side == 1 && z(4) < 0, z(4) = abs(z(4)) * 0.25; end
    if side == 2 && z(4) >= 0, z(4) = -max(abs(z(4)) * 0.25, deg2rad(2)); end
    iterations = 0;
    for it = 1:40
        iterations = it;
        res = flexBalance(z, fixed, Geta, A0, qbar);
        if norm(res, inf) < 1e-12, break; end
        J = zeros(5);
        for j = 1:5
            e = zeros(5, 1); e(j) = 1e-6 * max(1, abs(z(j)));
            J(:, j) = (flexBalance(z + e, fixed, Geta, A0, qbar) - flexBalance(z - e, fixed, Geta, A0, qbar)) / (2 * e(j));
        end
        if rcond(J) < 1e-12, break; end
        step = J \ res;
        accepted = false;
        for red = 0:16
            cand = z - step / 2^red;
            if norm(flexBalance(cand, fixed, Geta, A0, qbar), inf) < norm(res, inf)
                z = cand; accepted = true; break;
            end
        end
        if ~accepted, break; end
    end
    [res, x, u, dx, eta, wStatic] = flexBalance(z, fixed, Geta, A0, qbar);
    signOK = (side == 1 && z(4) >= 0) || (side == 2 && z(4) < 0);
    valid(side) = signOK && all(isfinite(z)) && norm(res, inf) < 1e-10 ...
        && norm(dx, inf) < 1e-8 && abs(z(1)) < deg2rad(85) && abs(z(2)) < deg2rad(45) && abs(z(3)) < deg2rad(85);
    status = "NO_SIGN_CONSISTENT_FLEX_ROOT";
    if valid(side), status = "CONVERGED"; end
    CL = computeForceCoeff(z(1), z(2), u, wStatic, fixed, qbar, P.Sref, 'CL');
    CD = computeForceCoeff(z(1), z(2), u, wStatic, fixed, qbar, P.Sref, 'CD');
    solutions{side} = struct('status', status, 'alpha', z(1), 'beta', z(2), 'phi', z(3), ...
        'elevator', z(4), 'aileron', z(5), 'x', x, 'u', u, 'nz', P.nz, ...
        'eta', eta, 'wStatic', wStatic, 'scaledResidual', norm(res, inf), ...
        'rhsResidual', norm(dx, inf), 'iterations', iterations, 'side', side, ...
        'CL', CL, 'CD', CD, 'LD', CL / CD, ...
        'elevatorWithin20Deg', abs(rad2deg(z(4))) <= cfg.elevator_position_limit_deg, ...
        'elevatorWithin15Deg', abs(rad2deg(z(4))) <= 15.0, ...
        'elevatorWithin30Deg', abs(rad2deg(z(4))) <= cfg.elevator_physical_limit_deg);
end
if any(valid)
    idx = find(valid);
    [~, pick] = min(cellfun(@(s) abs(s.alpha - rigidTrim.alpha), solutions(idx)));
    flexTrim = solutions{idx(pick)};
else
    [~, pick] = min(cellfun(@(s) s.scaledResidual, solutions));
    flexTrim = solutions{pick};
end
end

function [res, x, u, dx, eta, wStatic] = flexBalance(z, P, Geta, A0, qbar)
x = [z(1:2); zeros(3, 1); z(3)];
u = z(4:5);
eta = Geta * [z(1); z(2); u(1); u(2)];
wStatic = qbar * A0(1:6, 7:16) * eta;
dx = unpowered_btt_rhs(x, u, P) + rigidWrenchToRates(x(1), x(2), wStatic, P);
res = [dx(1:2) * P.speed0 / (P.nz * P.g); ...
    (P.Ibody * dx(3:5)) ./ (qbar * P.Sref * [P.Bref; P.Cref; P.Bref])];
end

function dr = rigidWrenchToRates(alpha, beta, W, P)
ca = cos(alpha); sa = sin(alpha); cb = cos(beta); sb = sin(beta);
da = (W(3) * ca - W(1) * sa) / (P.mass * P.speed0 * cb);
db = (W(2) * cb - (W(1) * ca + W(3) * sa) * sb) / (P.mass * P.speed0);
dw = P.Ibody \ W(4:6);
dr = [da; db; dw; 0];
end

function val = computeForceCoeff(alpha, beta, u, wStatic, P, qbar, Sref, which)
c = P.C0 + P.angleGain * [alpha; beta] + P.controlGain(:, 2) * u(2) + piecewise_elevator_model(P, u(1));
Fa = qbar * (P.forceScale * c) + wStatic(1:3);
ca = cos(alpha); sa = sin(alpha);
L = -Fa(3) * ca + Fa(1) * sa;
D = -Fa(1) * ca - Fa(3) * sa;
if strcmp(which, 'CL')
    val = L / (qbar * Sref);
else
    val = D / (qbar * Sref);
end
end

function imu = selectImuStation(R, MB, imuName)
names = ch5_ase_strlist(R.imu_names);
idx = find(strtrim(names) == string(imuName), 1);
assert(~isempty(idx), 'Ch5ASE:UnknownIMU', 'IMU station %s not found in packet.', imuName);
phiAll = double(R.imu_phi_frd); % [10 x 3 x 3] or [10 x nImu x 3]
psiAll = double(R.imu_psi_frd);
phiFrd = squeeze(phiAll(:, idx, :))'; % 3 x 10
psiFrd = squeeze(psiAll(:, idx, :))'; % 3 x 10
xyzBasic = double(R.imu_xyz_basic_m(idx, :));
gridId = double(R.imu_grid_ids(idx));
cgBasic = double(R.cg_basic_m(:)');
Tfrd = double(R.T_basic_to_frd);
armFrd = (Tfrd * (xyzBasic - cgBasic)')';
allStations = struct('names', strtrim(names(:)), 'grid_ids', double(R.imu_grid_ids(:)), ...
    'xyz_basic_m', double(R.imu_xyz_basic_m));
% Build 6x10 angle contamination matrix into x_r = [alpha; beta; p; q; r; phi]
% and 6x10 rate contamination matrix into x_r:
%   alpha_meas = alpha + psi_y * d_eta; phi_meas = phi + psi_x * d_eta
%   [p;q;r]_meas = [p;q;r] + psi_frd * eta_dot
C_angle_6x10 = zeros(6, 10);
C_angle_6x10(1, :) = psiFrd(2, :);
C_angle_6x10(6, :) = psiFrd(1, :);
C_rate_6x10 = zeros(6, 10);
C_rate_6x10(3:5, :) = psiFrd(1:3, :);
imu = struct('name', string(imuName), 'index', idx, 'gridId', gridId, ...
    'xyzBasic_m', xyzBasic, 'armFrd_m', armFrd, ...
    'phiFrd', phiFrd, 'psiFrd', psiFrd, ...
    'C_angle_6x10', C_angle_6x10, 'C_rate_6x10', C_rate_6x10, ...
    'allStations', allStations, 'hasModalBasis', ~isempty(MB));
end

function lin = assembleOpenLoopLinear(localP, trim, cfg, qbar, Ke, Qdir, Blag, lagDecay, Qacc15, enableASE)
% Linearize unpowered rigid BTT around trim (matching unpowered_btt_lqi_design).
[A6, B6] = rigidJacobian(trim.x, trim.u, localP, 1e-5);
[Ah, Bh] = rigidJacobian(trim.x, trim.u, localP, 0.5e-5);
jacErr = norm([A6 - Ah, B6 - Bh], 'fro') / max(1, norm([Ah, Bh], 'fro'));
assert(jacErr < 1e-6, 'Ch5ASE:RigidJacobian', 'Rigid Jacobian step-halving failed (%.3g).', jacErr);

% Also include trim-point derivative of rigidWrenchToRates(alpha, beta, wStatic)
% because wStatic != 0 at flex trim!
if enableASE && norm(trim.wStatic) > 0
    for k = 1:2
        h = 1e-5 * max(1, abs(trim.x(k)));
        ep = trim.x; ep(k) = ep(k) + h;
        em = trim.x; em(k) = em(k) - h;
        A6(:, k) = A6(:, k) + (rigidWrenchToRates(ep(1), ep(2), trim.wStatic, localP) ...
            - rigidWrenchToRates(em(1), em(2), trim.wStatic, localP)) / (2 * h);
    end
end

nMode = size(Ke, 1);
nLagStates = numel(lagDecay);
nPlant = 6 + 2 * nMode + nLagStates; % [dx_r(6); d_eta(10); eta_dot(10); w_lag]
wn = 2 * pi * cfg.actuator_frequency_hz;
zeta = cfg.actuator_damping;

% Rigid wrench -> [alpha_dot; beta_dot; p_dot; q_dot; r_dot] at trim (5 x 6).
Sr = rigidWrenchSensitivity5x6(trim.alpha, trim.beta, localP);

if enableASE
    M15 = eye(15) - [Sr * Qacc15(1:6, :); Qacc15(7:16, :)];
    m15Cond = cond(M15);
    assert(isfinite(m15Cond) && m15Cond < 1e8, 'Ch5ASE:M15Cond', ...
        'Coupled 15x15 effective mass ill-conditioned (cond=%.3g).', m15Cond);
else
    M15 = eye(15);
    m15Cond = 1.0;
end

% Map open-loop plant states + actuator [d_de; de_dot; d_da; da_dot] + cmd [d_de_c; d_da_c]
% into [x_r_dot(6); eta_dot(10); eta_ddot(10); w_lag_dot; act_dot(4)].
nTotal = nPlant + 4;
Aopen = zeros(nTotal);
Bopen = zeros(nTotal, 2);

iR = 1:6;
iEta = 7:(6 + nMode);
iEdot = (7 + nMode):(6 + 2 * nMode);
iLag = (7 + 2 * nMode):nPlant;
iAct = (nPlant + 1):nTotal; % [d_de, de_dot, d_da, da_dot]

% Actuator dynamics: u_ddot = -wn^2*u - 2*zeta*wn*u_dot + wn^2*u_cmd
Aact2 = [0 1; -wn^2 -2 * zeta * wn];
Aopen(iAct(1:2), iAct(1:2)) = Aact2;
Aopen(iAct(3:4), iAct(3:4)) = Aact2;
Bopen(iAct(2), 1) = wn^2;
Bopen(iAct(4), 2) = wn^2;

% Elastic kinematics: d(d_eta)/dt = eta_dot
Aopen(iEta, iEdot) = eye(nMode);

% phi_dot row (row 6 of x_r): purely kinematic, no aerodynamic wrench term
Aopen(6, iR) = A6(6, :);

% Assemble RHS of the 15 coupled dynamic equations [alpha_dot..r_dot; eta_ddot]:
%   M15 * [z5_dot; eta_ddot] = R_state * x_total + R_cmd * u_cmd
Rstate = zeros(15, nTotal);
Rcmd = zeros(15, 2);

% Rigid Fluent + static-flex-rotated terms
Rstate(1:5, iR) = A6(1:5, :);
Rstate(1:5, iAct([1 3])) = B6(1:5, :);
% Elastic structural restoring force
Rstate(6:15, iEta) = -Ke;

if enableASE
    % Build u_dir (31) = Tdir_x * x_total + Tdir_u * u_cmd
    % u_dir = [d_alpha; d_beta; p; q; r; d_eta(10); eta_dot(10); d_u(2); u_dot(2); u_ddot(2)]
    TdirX = zeros(31, nTotal);
    TdirU = zeros(31, 2);
    TdirX(1:5, 1:5) = eye(5);
    TdirX(6:15, iEta) = eye(10);
    TdirX(16:25, iEdot) = eye(10);
    TdirX(26:27, iAct([1 3])) = eye(2);
    TdirX(28:29, iAct([2 4])) = eye(2);
    TdirX(30, iAct(1:2)) = [-wn^2, -2 * zeta * wn];
    TdirX(31, iAct(3:4)) = [-wn^2, -2 * zeta * wn];
    TdirU(30, 1) = wn^2;
    TdirU(31, 2) = wn^2;

    Qstate16 = qbar * (Qdir * TdirX);
    Qcmd16 = qbar * (Qdir * TdirU);

    % Add lag states (+qbar * sum_j w_j) into 16 generalized forces
    nL = round(nLagStates / 16);
    Ssum = repmat(eye(16), 1, nL);
    Qstate16(:, iLag) = Qstate16(:, iLag) + qbar * Ssum;

    Rstate(1:5, :) = Rstate(1:5, :) + Sr * Qstate16(1:6, :);
    Rstate(6:15, :) = Rstate(6:15, :) + Qstate16(7:16, :);
    Rcmd(1:5, :) = Rcmd(1:5, :) + Sr * Qcmd16(1:6, :);
    Rcmd(6:15, :) = Rcmd(6:15, :) + Qcmd16(7:16, :);

    % Lag state ODEs: w_lag_dot = -diag(lagDecay)*w_lag + Blag * u_lag
    % u_lag = [d_alpha; d_beta; p; q; r; eta_dot(10); u_dot(2)]
    TlagX = zeros(17, nTotal);
    TlagX(1:5, 1:5) = eye(5);
    TlagX(6:15, iEdot) = eye(10);
    TlagX(16:17, iAct([2 4])) = eye(2);
    Aopen(iLag, iLag) = -diag(lagDecay);
    Aopen(iLag, :) = Aopen(iLag, :) + Blag * TlagX;
else
    Aopen(iLag, iLag) = -diag(lagDecay);
end

solA = M15 \ Rstate;
solB = M15 \ Rcmd;
Aopen(1:5, :) = solA(1:5, :);
Aopen(iEdot, :) = solA(6:15, :);
Bopen(1:5, :) = solB(1:5, :);
Bopen(iEdot, :) = solB(6:15, :);

% Pure open-loop plant without actuator states (cached once for open-loop poles / flutter scan)
Aplant = Aopen(1:nPlant, 1:nPlant);
[Vopen, Dopen] = eig(Aplant);
polesOpen = diag(Dopen);

lin = struct('A6', A6, 'B6', B6, 'jacobianRelDiff', jacErr, ...
    'Sr', Sr, 'M15', M15, 'm15Cond', m15Cond, ...
    'Aplant', Aplant, 'Vopen', Vopen, 'polesOpen', polesOpen, ...
    'Aopen', Aopen, 'Bopen', Bopen, ...
    'nPlant', nPlant, 'nTotal', nTotal, 'wn', wn, 'zeta', zeta, ...
    'idx', struct('rigid', iR, 'eta', iEta, 'etaDot', iEdot, 'lag', iLag, 'act', iAct));
end

function Sr = rigidWrenchSensitivity5x6(alpha, beta, P)
ca = cos(alpha); sa = sin(alpha); cb = cos(beta); sb = sin(beta);
Sr = zeros(5, 6);
Sr(1, 1) = -sa / (P.mass * P.speed0 * cb);
Sr(1, 3) = ca / (P.mass * P.speed0 * cb);
Sr(2, 1) = -ca * sb / (P.mass * P.speed0);
Sr(2, 2) = cb / (P.mass * P.speed0);
Sr(2, 3) = -sa * sb / (P.mass * P.speed0);
Sr(3:5, 4:6) = P.Ibody \ eye(3);
end

function [A, B] = rigidJacobian(x0, u0, P, h)
A = zeros(6); B = zeros(6, 2);
for k = 1:6
    e = zeros(6, 1); e(k) = h * max(1, abs(x0(k)));
    A(:, k) = (unpowered_btt_rhs(x0 + e, u0, P) - unpowered_btt_rhs(x0 - e, u0, P)) / (2 * e(k));
end
for k = 1:2
    e = zeros(2, 1); e(k) = h * max(1, abs(u0(k)));
    B(:, k) = (unpowered_btt_rhs(x0, u0 + e, P) - unpowered_btt_rhs(x0, u0 - e, P)) / (2 * e(k));
end
end
