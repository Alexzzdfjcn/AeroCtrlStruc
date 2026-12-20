function [entries, meta] = ch5_rt_build_reference(configOrPath, options)
%CH5_RT_BUILD_REFERENCE Unified rigid aero transfer, trim, linearization and static overlay.
arguments
    configOrPath
    options.Hardware = struct()
    options.SeedEntries = []
    options.X_m (1,3) double = [0 0 0]
    options.MachIndices (1,:) double {mustBeInteger,mustBePositive} = []
    options.AeroSource (1,1) string {mustBeMember(options.AeroSource,["surrogate","native_fluent"])} = "surrogate"
    options.TrimMode (1,1) string {mustBeMember(options.TrimMode,["fixed","single","multistart"])} = "multistart"
    options.StaticOverlay (1,1) string {mustBeMember(options.StaticOverlay,["none","ch4_surrogate","step8"])} = "none"
    options.Ch3Model = []
    options.NativeCases = []
    options.NativeConfigName (1,1) string = ""
    options.NativeConfigPrefix (1,1) string = ""
    options.Step8Entries = []
    options.Surrogate = []
    options.ReferenceLD (1,:) double = []
    options.RequireReferenceLD (1,1) logical = false
    options.RequireModal (1,1) logical = false
    options.ModalBasis = []
    options.ModalBasisPath (1,1) string = ""
    options.NativeErrorMessage (1,1) string = "Own modal basis and WRBM must pass."
    options.MassErrorMessage (1,1) string = "Hardware truth and modal packet disagree."
    options.SetupScratch (1,1) logical = true
    options.ValidateScratch (1,1) logical = true
end

if isstruct(configOrPath)
    config = configOrPath;
    configPath = "";
else
    configPath = resolve_existing_file(string(configOrPath));
    config = jsondecode(fileread(configPath));
end

scratch = "";
if options.SetupScratch
    assert(isfield(config, 'local_scratch') && strlength(string(config.local_scratch)) > 0, ...
        'Ch5RT:Config', 'config.local_scratch is required when SetupScratch=true.');
    scratch = setup_scratch(string(config.local_scratch), options.ValidateScratch);
end

if options.RequireModal
    assert(numel(options.Hardware) >= 1 && isfield(options.Hardware, 'total_mass_kg'), ...
        'Ch5RT:Hardware', 'Hardware struct with mass properties is required for modal verification.');
    for hIdx = 1:numel(options.Hardware)
        assert_modal_mass(options.Hardware(hIdx), options.ModalBasis, options.ModalBasisPath, ...
            options.NativeErrorMessage, options.MassErrorMessage);
    end
end

mainRoot = "";
ch4Root = "";
if isfield(config, 'ch4_root') && strlength(string(config.ch4_root)) > 0
    ch4Root = string(config.ch4_root);
    mainRoot = resolve_main_root(ch4Root);
    addpath(fullfile(mainRoot, 'matlab/rt_morph_coopt'), fullfile(mainRoot, 'matlab/rigid6dof'));
    if options.StaticOverlay == "ch4_surrogate"
        ch4StaticDir = fullfile(ch4Root, 'matlab/ch4_static');
        if isfolder(ch4StaticDir)
            addpath(ch4StaticDir);
        end
    end
end

ch3Model = options.Ch3Model;
Y = [];
cy = 0;
if options.AeroSource == "surrogate"
    if isempty(ch3Model)
        assert(strlength(mainRoot) > 0, 'Ch5RT:Config', 'config.ch4_root or Ch3Model is required for surrogate aero.');
        loaded = load(fullfile(mainRoot, 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat'), 'model');
        ch3Model = loaded.model;
    end
    [Y, ~, cy] = rtm_predict(ch3Model, options.X_m(:)', "smooth");
end

surr = options.Surrogate;
if options.StaticOverlay == "ch4_surrogate" && isempty(surr) && strlength(ch4Root) > 0
    surrFile = fullfile(ch4Root, 'output/MA37B_RT_Ch4_Static_Aeroelastic/step5_doe_7d/ch4_static_surrogate.mat');
    if isfile(surrFile)
        surr = load(surrFile);
    end
end

nTotal = numel(config.conditions);
if isempty(options.MachIndices)
    machIndices = 1:nTotal;
else
    machIndices = options.MachIndices;
    assert(all(machIndices <= nTotal), 'Ch5RT:MachIndices', 'MachIndices out of range.');
end
nCond = numel(machIndices);
assert(~isempty(options.SeedEntries), 'Ch5RT:Seed', 'SeedEntries are required.');
assert(numel(options.Hardware) >= 1 && isfield(options.Hardware, 'total_mass_kg'), ...
    'Ch5RT:Hardware', 'Hardware struct with mass properties is required.');
assert(any(numel(options.SeedEntries) == [1, nCond, nTotal]), 'Ch5RT:InputLength', ...
    'SeedEntries length (%d) must be 1, %d, or %d.', numel(options.SeedEntries), nCond, nTotal);
assert(any(numel(options.Hardware) == [1, nCond, nTotal]), 'Ch5RT:InputLength', ...
    'Hardware length (%d) must be 1, %d, or %d.', numel(options.Hardware), nCond, nTotal);
if ~isempty(options.ReferenceLD)
    assert(any(numel(options.ReferenceLD) == [1, nCond, nTotal]), 'Ch5RT:InputLength', ...
        'ReferenceLD length (%d) must be 1, %d, or %d.', numel(options.ReferenceLD), nCond, nTotal);
end
if options.StaticOverlay == "step8"
    assert(~isempty(options.Step8Entries), 'Ch5RT:StaticOverlay', 'Step8Entries are required for step8 overlay.');
    assert(any(numel(options.Step8Entries) == [1, nCond, nTotal]), 'Ch5RT:InputLength', ...
        'Step8Entries length (%d) must be 1, %d, or %d.', numel(options.Step8Entries), nCond, nTotal);
end

entries = cell(1, nCond);
for idx = 1:nCond
    k = machIndices(idx);
    condition = config.conditions(k);
    seed = select_condition_entry(options.SeedEntries, idx, k, nCond, nTotal);
    hw = select_condition_entry(options.Hardware, idx, k, nCond, nTotal);
    mach = double(condition.mach);
    if isfield(seed, 'Mach')
        assert(abs(double(seed.Mach) - mach) < 1e-8, 'Ch5RT:MachMismatch', ...
            'Seed entry Mach (%.6g) disagrees with condition Mach (%.6g).', double(seed.Mach), mach);
    elseif isfield(seed, 'mach')
        assert(abs(double(seed.mach) - mach) < 1e-8, 'Ch5RT:MachMismatch', ...
            'Seed entry mach (%.6g) disagrees with condition Mach (%.6g).', double(seed.mach), mach);
    end
    cg = reshape(double(hw.cg_total_basic_m), 1, 3);
    I = double(hw.I_total_frd_kg_m2);
    massKg = double(hw.total_mass_kg);

    if options.AeroSource == "surrogate"
        origin = [Y(2), cy, Y(3)];
        [aero, even] = rtm_aero(Y(12 + (k - 1)*21 + (1:21)), Y, cg - origin);
        alpha0 = ch3Model.data.alpha(k);
        reference = [Y(4), Y(5), Y(6)];
        aeroSourceNote = "Ch3 frozen corrected rigid model at M00, exact Ch4 native mass/CG transfer";
    else
        assert(~isempty(options.NativeCases), 'Ch5RT:RigidSource', 'NativeCases are required for native_fluent aero.');
        e = select_native_case(options.NativeCases, mach, options.NativeConfigName, options.NativeConfigPrefix);
        origin = reshape(double(e.moment_origin_basic_m), 1, 3);
        Yscale = [double(e.bare_mass_kg), origin(1), origin(3), ...
            double(e.sref_m2), double(e.cref_m), double(e.bref_m), zeros(1, 6)];
        [aero, even] = rtm_aero(reshape(double(e.native_aero), 1, 21), Yscale, cg - origin);
        alpha0 = deg2rad(double(e.alpha_ref_deg));
        reference = [double(e.sref_m2), double(e.cref_m), double(e.bref_m)];
        aeroSourceNote = "Ch4 Step9 native Fluent rigid coefficients, odd/even rudder and exact CG transfer";
    end

    aero = reshape(aero, 6, 6);
    P = struct('mass', massKg, 'g', 9.80665, 'nz', condition.n_z, 'speed', condition.speed_m_s, ...
        'qS', condition.q_nom_Pa * reference(1), 'scale', [reference(3); reference(2); reference(3)], ...
        'I', I, 'invI', I \ eye(3), ...
        'C0', aero(:, 1) - aero(:, 2) * alpha0, 'angleGain', aero(:, 2:3), ...
        'controlGain', aero(:, 4:6), 'rudderEvenGain', even(:), 'mach', mach);

    if options.TrimMode == "fixed"
        trim = struct('x', [deg2rad(seed.native_trim_alpha_deg); zeros(5, 1)], ...
            'u', [deg2rad(seed.native_trim_elevator_deg); 0; 0]);
        eqOffset = rtm_rhs(trim.x, trim.u, P);
        trim.rhs_residual = norm(eqOffset, inf);
        lin = rtm_linearize(P, trim);
        % Frozen equilibrium includes native static elastic prestress; retain its constant wrench.
        rigid = struct('A', lin.A, 'B', lin.B, 'mass', P.mass, 'I', I, 'speed', P.speed, 'mach', P.mach, ...
            'trim_x', trim.x, 'trim_deg', rad2deg(trim.u), 'rhs', @(x, u) rtm_rhs(x, u, P) - eqOffset, ...
            'source', aeroSourceNote, 'equilibrium_constant_offset_per_s', eqOffset, 'P', P);
    else
        if options.TrimMode == "single"
            trim = solve_trim_single(P, seed);
        else
            trim = solve_trim_multistart(P, seed);
        end
        lin = rtm_linearize(P, trim);
        rigid = struct('A', lin.A, 'B', lin.B, 'mass', P.mass, 'I', I, 'speed', P.speed, 'mach', P.mach, ...
            'trim_x', trim.x, 'trim_deg', rad2deg(trim.u), 'rhs', @(x, u) rtm_rhs(x, u, P), 'P', P);
    end

    [~, c] = rtm_rhs(trim.x, trim.u, P);
    a = trim.x(1);
    ca = P.angleGain(:, 1);
    CL = c(1)*sin(a) - c(3)*cos(a);
    CD = -c(1)*cos(a) - c(3)*sin(a);
    CLalpha = ca(1)*sin(a) + c(1)*cos(a) - ca(3)*cos(a) + c(3)*sin(a);
    CLde = P.controlGain(1, 1)*sin(a) - P.controlGain(3, 1)*cos(a);
    LD = CL / CD;
    KA = NaN;
    refLDVal = NaN;
    if ~isempty(options.ReferenceLD)
        refLDVal = double(select_condition_entry(options.ReferenceLD, idx, k, nCond, nTotal));
    elseif ~isempty(ch3Model) && isfield(ch3Model, 'data') && isfield(ch3Model.data, 'referenceLD')
        assert(k <= numel(ch3Model.data.referenceLD), 'Ch5RT:ReferenceLD', 'ch3Model.data.referenceLD too short.');
        refLDVal = double(ch3Model.data.referenceLD(k));
    end
    if isfinite(refLDVal) && refLDVal > 0
        KA = LD / refLDVal;
    elseif options.RequireReferenceLD
        error('Ch5RT:ReferenceLD', 'Positive finite ReferenceLD is required for Mach %.6g.', mach);
    end
    if options.RequireReferenceLD
        assert(isfinite(KA) && isfinite(LD), 'Ch5RT:ReferenceLD', 'Non-finite K_A or L/D for Mach %.6g.', mach);
    end
    metrics = struct('SM', -ca(5)/CLalpha, ...
        'Cn_beta_dyn', P.angleGain(6, 2)*cos(a) - I(3, 3)/I(1, 1)*P.angleGain(4, 2)*sin(a), ...
        'LCDP', P.angleGain(6, 2) - P.angleGain(4, 2)*P.controlGain(6, 2)/P.controlGain(4, 2));

    staticP = P;
    eta = [1 1 1];
    etaSource = "UNITY_FALLBACK";
    if options.StaticOverlay == "step8"
        se = select_condition_entry(options.Step8Entries, idx, k, nCond, nTotal);
        delta = [se.dC_el_alpha(:), se.dC_el_beta(:), se.dC_el_de(:), se.dC_el_da(:), se.dC_el_dr(:)];
        delta(:, 5) = [0; (se.eta_dr_caero - 1)*aero(2, 6); 0; ...
            (se.eta_dr_roll_caero - 1)*aero(4, 6); 0; (se.eta_dr_caero - 1)*aero(6, 6)];
        delta([2 4 6], [1 3]) = 0;
        delta([1 3 5], [2 4 5]) = 0;
        staticP.angleGain = P.angleGain + delta(:, 1:2);
        staticP.controlGain = P.controlGain + delta(:, 3:5);
        etaSource = "STEP8_NATIVE";
    elseif options.StaticOverlay == "ch4_surrogate" && ~isempty(surr)
        assert(~isempty(ch3Model), 'Ch5RT:StaticOverlay', 'Ch3Model is required for ch4_surrogate overlay.');
        mass = struct('bare_mass_kg', hw.bare_mass_kg, 'total_mass_kg', hw.total_mass_kg, ...
            'cg_bare_basic', hw.cg_bare_basic_m(:), 'cg_total_basic', hw.cg_total_basic_m(:), ...
            'I_total_frd', hw.I_total_frd_kg_m2);
        [staticP, ~, ~, si] = ch4_static_query(ch3Model, surr, options.X_m(:)', hw.x_s(:)', hw.x_w_m, k, 1, struct('nativeMass', mass));
        eta = [si.eta_de, si.eta_da, si.eta_dr];
        etaSource = "CH4_STATIC_SURROGATE";
    end

    entries{idx} = struct('mach', mach, 'condition', condition, 'seed', seed, ...
        'P', P, 'static_P', staticP, 'rigid', rigid, 'trim', trim, 'linear', lin, ...
        'static_metrics', metrics, 'CL_alpha', CLalpha, 'CL_de', CLde, ...
        'L_over_D', LD, 'K_A_mach', KA, 'eta_delta', eta, 'eta_source', etaSource, ...
        'origin', origin, 'reference', reference, 'cg_basic_m', hw.cg_total_basic_m, ...
        'aero_source', aeroSourceNote);
end

meta = struct('config', config, 'config_path', configPath, 'main_root', mainRoot, ...
    'ch3_model', ch3Model, 'surrogate', surr, 'scratch', scratch);
end

function item = select_condition_entry(arr, idx, k, nCond, nTotal)
nArr = numel(arr);
if nArr == 1
    item = arr(1);
elseif nArr == nTotal
    item = arr(k);
elseif nArr == nCond
    item = arr(idx);
else
    error('Ch5RT:InputLength', 'Unexpected array length %d (expected 1, %d, or %d).', nArr, nCond, nTotal);
end
end

function path = resolve_existing_file(path)
if ~isfile(path)
    error('Ch5RT:Config', 'Missing configuration file.');
end
info = dir(path);
assert(isscalar(info));
path = string(fullfile(info.folder, info.name));
end

function scratch = setup_scratch(localScratch, validate)
scratchRoot = strrep(char(localScratch), '\', '/');
if validate
    if ispc
        assert(strcmpi(scratchRoot, 'D:/SCRATCH/MA37B_RT_Ch5_ASE'));
    else
        assert(strcmp(scratchRoot, '/tmp/panx_ch5_rt_scratch'));
    end
end
scratch = string(fullfile(localScratch, 'tmp'));
if ~isfolder(scratch)
    mkdir(scratch);
end
setenv('TEMP', scratch);
setenv('TMP', scratch);
setenv('TMPDIR', scratch);
end

function mainRoot = resolve_main_root(ch4Root)
% Use ch4_root directly when it is the main repository root (contains matlab/rt_morph_coopt).
if isfolder(fullfile(ch4Root, 'matlab', 'rt_morph_coopt'))
    mainRoot = ch4Root;
else
    mainRoot = string(fullfile(fileparts(ch4Root), 'AeroCtrlStruc'));
end
end

function assert_modal_mass(hardware, basis, basisPath, nativeMsg, massMsg)
if isempty(basis)
    assert(strlength(basisPath) > 0, 'Ch5RT:Native', 'ModalBasis or ModalBasisPath is required.');
    basis = load(basisPath);
end
assert(logical(basis.native_basis_valid) && logical(basis.wrbm_native_valid), ...
    'Ch5RT:Native', '%s', nativeMsg);
assert(abs(double(basis.total_mass_kg) / double(hardware.total_mass_kg) - 1) < 1e-6 && ...
    norm(double(basis.cg_basic_m(:)) - double(hardware.cg_total_basic_m(:))) < 1e-6 && ...
    norm(double(basis.I_frd_kg_m2) - double(hardware.I_total_frd_kg_m2), 'fro') / ...
    norm(double(hardware.I_total_frd_kg_m2), 'fro') < 1e-6, ...
    'Ch5RT:Mass', '%s', massMsg);
end

function e = select_native_case(nativeCases, mach, configName, configPrefix)
names = string({nativeCases.config_name});
if strlength(configName) > 0
    matches = names == configName;
elseif strlength(configPrefix) > 0
    matches = startsWith(names, configPrefix);
else
    matches = true(1, numel(nativeCases));
end
ix = find(matches & abs([nativeCases.Mach] - mach) < 1e-8);
assert(isscalar(ix), 'Ch5RT:RigidSource', 'Missing unique native rigid record.');
e = nativeCases(ix);
end

function trim = solve_trim_single(P, seed)
% Five frozen-point balance equations with beta=0; no optimization toolbox.
y = [deg2rad(seed.native_trim_alpha_deg); 0; deg2rad(seed.native_trim_elevator_deg); 0; 0];
for iteration = 1:40
    residual = balance(y, P);
    if norm(residual, inf) < 1e-12
        break
    end
    J = zeros(5);
    for j = 1:5
        step = zeros(5, 1);
        step(j) = 1e-5;
        J(:, j) = (balance(y + step, P) - balance(y - step, P)) / (2e-5);
    end
    assert(rcond(J) > 1e-12, 'Ch5RT:Trim', 'Singular rigid trim Jacobian.');
    delta = J \ residual;
    fraction = 1;
    while norm(balance(y - fraction*delta, P)) > norm(residual) && fraction > 1/1024
        fraction = fraction / 2;
    end
    y = y - fraction*delta;
end
trim = struct('x', [y(1); 0; 0; 0; 0; y(2)], 'u', y(3:5));
trim.rhs_residual = norm(rtm_rhs(trim.x, trim.u, P), inf);
assert(trim.rhs_residual < 1e-8, 'Ch5RT:Trim', 'Candidate rigid trim did not close.');
end

function trim = solve_trim_multistart(P, seed)
starts = [seed.native_trim_alpha_deg 0 seed.native_trim_elevator_deg 0 0; ...
    -10 0 0 0 0; 0 0 0 0 0; 10 0 -10 0 0; 25 0 -10 0 0; 40 0 -20 0 0; 60 0 0 0 0];
best = [];
bestScore = Inf;
for start = 1:size(starts, 1)
    y = deg2rad(starts(start, :)');
    for iteration = 1:60
        residual = balance(y, P);
        if norm(residual, inf) < 1e-12, break; end
        J = zeros(5);
        for j = 1:5
            step = zeros(5, 1);
            step(j) = 1e-5;
            J(:, j) = (balance(y + step, P) - balance(y - step, P)) / 2e-5;
        end
        if rcond(J) < 1e-13, break; end
        delta = J \ residual;
        fraction = 1;
        while norm(balance(y - fraction*delta, P)) > norm(residual) && fraction > 1/1024
            fraction = fraction / 2;
        end
        y = y - fraction*delta;
        if any(~isfinite(y)) || any(abs(y) > pi), break; end
    end
    x = [y(1); 0; 0; 0; 0; y(2)];
    u = y(3:5);
    err = norm(rtm_rhs(x, u, P), inf);
    score = abs(y(1) - deg2rad(seed.native_trim_alpha_deg)) + 0.1*norm(u);
    if err < 1e-8 && y(1) > deg2rad(-30) && y(1) < deg2rad(70) && score < bestScore
        best = struct('x', x, 'u', u, 'rhs_residual', err);
        bestScore = score;
    end
end
assert(~isempty(best), 'Ch5RT:Trim', 'No exact unpowered rigid trim found.');
trim = best;
end

function residual = balance(y, P)
a = y(1);
phi = y(2);
u = y(3:5);
c = P.C0 + P.angleGain*[a; 0] + P.controlGain*u + P.rudderEvenGain*u(3)^2/deg2rad(15);
weight = P.mass * P.nz * P.g / P.qS;
residual = [c(3)*cos(a) - c(1)*sin(a) + weight*(sin(a)^2 + cos(phi)*cos(a)^2); ...
    c(2) + weight*sin(phi)*cos(a); c(4:6)];
end
