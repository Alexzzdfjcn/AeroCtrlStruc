classdef test_ch5_unpowered_ase < matlab.unittest.TestCase
    %TEST_CH5_UNPOWERED_ASE Self-contained unit tests for Stage 3 Ch5 ASE engine.
    %   Uses synthetic 10-mode analytical packets (0 Nastran calls, off-C cache).

    properties
        WorktreeRoot
        ScratchRoot
        Synthetic
    end

    methods (TestClassSetup)
        function setupPathsAndFixtures(testCase)
            here = fileparts(mfilename('fullpath'));
            testCase.WorktreeRoot = fileparts(fileparts(here));
            addpath(fullfile(testCase.WorktreeRoot, 'matlab', 'ch5_ase'), ...
                    fullfile(testCase.WorktreeRoot, 'matlab', 'rigid6dof'), ...
                    fullfile(testCase.WorktreeRoot, 'matlab'));
            testCase.ScratchRoot = 'D:/SCRATCH/MA37B_Ch5_ASE';
            testCase.Synthetic = buildSyntheticFixtures(testCase.WorktreeRoot);
        end
    end

    methods (Test)
        function testOffCDriveTempCacheGuard(testCase)
            testCase.verifyError(@() ch5_ase_temp_cache('C:/Temp/ShouldFail'), 'Ch5ASE:TempOnCDrive');
            [cObj, dirPath] = ch5_ase_temp_cache(testCase.ScratchRoot);
            testCase.verifyFalse(strncmpi(dirPath, 'C:', 2));
            testCase.verifyTrue(isfolder(dirPath));
            delete(cObj);
            testCase.verifyFalse(isfolder(dirPath));
        end

        function testStringListNormalizerHandlesNestedSavematCells(testCase)
            nested = {{'imu_fwd'}, {' imu_mid '}, {'imu_aft'}};
            out = ch5_ase_strlist(nested);
            testCase.verifyEqual(out, ["imu_fwd"; "imu_mid"; "imu_aft"]);
            mat = char('S1', 'S2', 'A1');
            testCase.verifyEqual(ch5_ase_strlist(mat), ["S1"; "S2"; "A1"]);
        end

        function testSymmetricWingtipBendingAndTwistRecovery(testCase)
            mb = testCase.Synthetic.modalBasis;
            mon = ch5_ase_wingtip_monitors(mb);
            testCase.verifyEqual(mon.source, "FULL_GRID_SYMMETRIC_LE_TE");
            testCase.verifyLessThan(mon.lePairSymmetryError_m, 1e-12);
            testCase.verifyLessThan(mon.tePairSymmetryError_m, 1e-12);
            % Mode 1 = symmetric upward bending (+0.05 m at tip vs 0 at root, zero twist)
            eta = zeros(10, 1); eta(1) = 1.0;
            testCase.verifyEqual(mon.leftUpwardModal_m * eta, 0.05, 'AbsTol', 1e-12);
            testCase.verifyEqual(mon.rightUpwardModal_m * eta, 0.05, 'AbsTol', 1e-12);
            testCase.verifyEqual(mon.leftTwistModal_rad * eta, 0.0, 'AbsTol', 1e-12);
            % Mode 2 = pure symmetric nose-up twist (LE z_FRD = -0.02, TE z_FRD = +0.02, chord = 2 m -> +0.02 rad)
            eta = zeros(10, 1); eta(2) = 1.0;
            testCase.verifyEqual(mon.leftTwistModal_rad * eta, 0.02, 'AbsTol', 1e-12);
            testCase.verifyEqual(mon.rightTwistModal_rad * eta, 0.02, 'AbsTol', 1e-12);
        end

        function testRigidDegenerationMatchesChapterThreeExactly(testCase)
            s = testCase.Synthetic;
            mRig = ch5_ase_parameters('Ma1p4', 'E05', 'EnableASE', false, ...
                'Packet', s.packet, 'ModalBasis', s.modalBasis, 'RigidStruct', s.rigidStruct);
            xc = [1 1 1];
            clRig = ch5_ase_closed_loop(mRig, xc, 'DesignBase', 'rigid', 'ComputeReturnPeaks', false);
            refDesign = unpowered_btt_lqi_design(s.rigidStruct.P, mRig.rigidTrim, s.rigidStruct.cfg, xc);
            testCase.verifyEqual(clRig.K, refDesign.K, 'AbsTol', 1e-12);
            testCase.verifyEqual(clRig.sigmaMaxCl, refDesign.sigmaMax, 'AbsTol', 1e-9);
            testCase.verifyEqual(clRig.GM_dB, refDesign.GM_dB, 'RelTol', 1e-6);
            testCase.verifyEqual(clRig.PM_deg, refDesign.PM_deg, 'RelTol', 1e-6);

            % Compare 2-second BTT maneuver against unpowered_btt_batch_simulate
            cfgShort = s.rigidStruct.cfg; cfgShort.duration_s = 2.0; cfgShort.command_times_s = [0.2 0.5 1.2 1.5];
            mRig.cfg = cfgShort;
            simCh5 = ch5_ase_simulate(mRig, clRig, 'DurationS', 2.0, 'RecordHistory', true);
            [refSum, refHist] = unpowered_btt_batch_simulate(s.rigidStruct.P, mRig.rigidTrim, {refDesign}, cfgShort);
            testCase.verifyLessThan(abs(simCh5.trials(1).J_active - refSum(1).J_active), 1e-10);
            testCase.verifyLessThan(max(abs(simCh5.trials(1).history.x_rigid - refHist(:, 1:6, 1)), [], 'all'), 1e-10);
        end

        function testHybridFlexTrimDCAndImuAngleRateCoupling(testCase)
            s = testCase.Synthetic;
            mFwd = ch5_ase_parameters('Ma1p4', 'E05', 'ImuStation', 'imu_fwd', 'EnableASE', true, ...
                'Packet', s.packet, 'ModalBasis', s.modalBasis, 'RigidStruct', s.rigidStruct);
            mMid = ch5_ase_parameters('Ma1p4', 'E05', 'ImuStation', 'imu_mid', 'EnableASE', true, ...
                'Packet', s.packet, 'ModalBasis', s.modalBasis, 'RigidStruct', s.rigidStruct);
            testCase.verifyEqual(mFwd.flexTrim.status, "CONVERGED");
            testCase.verifyLessThan(mFwd.dcAlphaRelDiff, 1e-12);
            testCase.verifyLessThan(mFwd.dcBetaRelDiff, 1e-12);
            testCase.verifyEqual(mFwd.gust.status, "NOT_RUN_NO_PHYSICAL_GUST_OPERATOR");

            % Verify IMU angle + rate matrices differ strongly between imu_fwd and imu_mid
            testCase.verifyGreaterThan(norm(mFwd.imu.C_angle_6x10), 5 * norm(mMid.imu.C_angle_6x10));
            testCase.verifyGreaterThan(norm(mFwd.imu.C_rate_6x10), 5 * norm(mMid.imu.C_rate_6x10));
            testCase.verifyGreaterThan(abs(mFwd.imu.C_angle_6x10(1, 3)), 15 * abs(mMid.imu.C_angle_6x10(1, 3)));
            testCase.verifyGreaterThan(abs(mFwd.imu.C_rate_6x10(4, 3)), 15 * abs(mMid.imu.C_rate_6x10(4, 3)));

            % Verify trim hold (zero reference perturbation stays at flex trim to < 1e-11)
            cl = ch5_ase_closed_loop(mFwd, [1 1 1], 'ComputeReturnPeaks', true);
            simZero = ch5_ase_simulate(mFwd, cl, 'DurationS', 1.0, 'ExternalCmdFcn', @(t) [0; 0], 'RecordHistory', true);
            dxHold = max(abs(simZero.trials(1).history.x_rigid - mFwd.flexTrim.x'), [], 'all');
            etaHold = max(abs(simZero.trials(1).history.eta_dyn), [], 'all');
            testCase.verifyLessThan(dxHold, 1e-11);
            testCase.verifyLessThan(etaHold, 1e-11);
        end

        function testFilterDesignReducesElasticReturnPeakAndVerdictLogic(testCase)
            s = testCase.Synthetic;
            mFlex = ch5_ase_parameters('Ma1p4', 'E05', 'ImuStation', 'imu_fwd', 'EnableASE', true, ...
                'Packet', s.packet, 'ModalBasis', s.modalBasis, 'RigidStruct', s.rigidStruct);
            clUnf = ch5_ase_closed_loop(mFlex, [1 1 1], 'ComputeReturnPeaks', true);
            F = ch5_ase_design_filter(mFlex, [1 1 1], 'LowpassOrder', 2, 'NotchTriggerDB', -20);
            testCase.verifyTrue(F.enabled);
            clFilt = ch5_ase_closed_loop(mFlex, [1 1 1], 'Filter', F, 'ComputeReturnPeaks', true);
            testCase.verifyLessThan(clFilt.elasticPeakMaxDB, clUnf.elasticPeakMaxDB);

            sim = ch5_ase_simulate(mFlex, clFilt, 'DurationS', 2.0, 'RecordHistory', false);
            % Verdict without pressure scan -> unverified (or infeasible if any hard limit fails)
            vNoQ = ch5_ase_evaluate_verdict(mFlex, clFilt, sim, []);
            testCase.verifyEqual(vNoQ.gust_status, "NOT_RUN_NO_PHYSICAL_GUST_OPERATOR");
            testCase.verifyTrue(ismember(vNoQ.status, ["unverified", "infeasible"]));

            % Verdict with passing pressure boundary
            pbPass = struct('status', "NO_CROSSING_WITHIN_SCAN_RANGE", 'q_F_pa', NaN, ...
                'q_F_ratio', NaN, 'q_max_scanned_ratio', 2.0, 'margin_1p44_pass', true);
            vPass = ch5_ase_evaluate_verdict(mFlex, clFilt, sim, pbPass);
            if clFilt.marginPass && clFilt.elasticPeakPass && sim.no_saturation
                testCase.verifyEqual(vPass.status, "feasible");
            end
        end

        function testPressureScanTracksNominalAndRefinesCrossing(testCase)
            s = testCase.Synthetic;
            mFlex = ch5_ase_parameters('Ma1p4', 'E05', 'ImuStation', 'imu_fwd', 'EnableASE', true, ...
                'Packet', s.packet, 'ModalBasis', s.modalBasis, 'RigidStruct', s.rigidStruct);
            cl = ch5_ase_closed_loop(mFlex, [1 1 1], 'ComputeReturnPeaks', false);
            ctrls = struct('name', "C2_test", 'K', cl.K, 'xc', cl.xc, 'filter', cl.filter);
            scan = ch5_ase_scan_pressure(mFlex, ctrls, 'QRatioGrid', [0.8, 1.0, 1.5], ...
                'Packet', s.packet, 'ModalBasis', s.modalBasis, 'RigidStruct', s.rigidStruct);
            testCase.verifyEqual(numel(scan.boundaries), 2);
            testCase.verifyTrue(all([scan.points.status] == "EVALUATED"));
        end
    end
end

function s = buildSyntheticFixtures(worktreeRoot)
% Build a clean, physically consistent 10-mode analytical test aircraft.
r1Cfg = jsondecode(fileread(fullfile(worktreeRoot, 'project_config_rigid_r1_closed_loop.json')));
r1Cfg.duration_s = 2.0;
r1Cfg.command_times_s = [0.2, 0.5, 1.2, 1.5];

rho = 0.265; a = 295.0; V = 1.4 * a; q = 0.5 * rho * V^2;
Sref = 78.73; Cref = 8.17; Bref = 14.36; tau = Cref / (2 * V);
mass = 35535.0;
Ibody = diag([1.54e5, 2.02e6, 2.08e6]);

P = struct( ...
    'mass', mass, 'g', 9.80665, 'nz', 1.0, 'rho', rho, 'speed0', V, 'soundSpeed', a, ...
    'altitude0', 13000.0, 'Sref', Sref, 'Cref', Cref, 'Bref', Bref, 'alphaRef', deg2rad(3.0), ...
    'Ibody', Ibody, 'armBody', [0; 0; 0], 'cgBasic', [16.65; 0; 0.33], ...
    'forceScale', diag([Sref, Sref, Sref, 0, 0, 0]), ...
    'momentScale', diag([0, 0, 0, Sref * Bref, Sref * Cref, Sref * Bref]), ...
    'C0', [-0.12; 0; -0.05; 0; -0.02; 0], ...
    'angleGain', [0, 0; 0, -0.55; -2.8, 0; 0, -0.08; -0.18, 0; 0, 0.12], ...
    'controlGain', [0, 0; 0, 0.04; -0.35, 0; 0, -0.14; -0.22, 0; 0, -0.02], ...
    'elevatorNegativeGain', [0; 0; -0.35; 0; -0.22; 0], ...
    'negativeSecantAvailable', true);
P.forceScale = [eye(3) * Sref, zeros(3)];
P.momentScale = [zeros(3), diag([Sref * Bref, Sref * Cref, Sref * Bref])];

% Dummy rows matching unpowered_btt_trim -> base_load_trim fields
row = table("M00_ref", 1.4, mass, Sref, Cref, Bref, 16.65, 0, 0.33, deg2rad(3.0), ...
    P.C0(1), P.angleGain(1, 1), P.controlGain(1, 1), ...
    P.C0(3), P.angleGain(3, 1), P.controlGain(3, 1), ...
    P.C0(5), P.angleGain(5, 1), P.controlGain(5, 1), ...
    P.angleGain(2, 2), P.controlGain(2, 2), ...
    P.angleGain(4, 2), P.controlGain(4, 2), ...
    P.angleGain(6, 2), P.controlGain(6, 2), ...
    rho, a, V, q, "true", P.nz, ...
    'VariableNames', {'case', 'Ma', 'mass (kg)', 'Sref (m2)', 'Cref (m)', 'Bref (m)', ...
    'Xref_A (m)', 'Yref_A (m)', 'Zref_A (m)', 'alpha0 (rad)', ...
    'CX0', 'CX_alpha', 'CX_delta_e', 'CZ0', 'CZ_alpha', 'CZ_delta_e', ...
    'Cm0', 'Cm_alpha', 'Cm_delta_e', 'CY_beta', 'CY_delta_a', ...
    'Cl_beta', 'Cl_delta_a', 'Cn_beta', 'Cn_delta_a', ...
    'rho (kg/m3)', 'a (m/s)', 'V (m/s)', 'q (Pa)', 'negative_available', 'n_z'});
% Adjust CX0/CZ0/Cm0 to be evaluated at alphaRef for base_load_trim
row.CZ0 = P.C0(3) + P.angleGain(3, 1) * P.alphaRef;
row.Cm0 = P.C0(5) + P.angleGain(5, 1) * P.alphaRef;
rows = [row; row];

% 10-mode elastic frequencies (7.4 .. 33 Hz) + consistent Roger matrices with exact DC match
freqHz = [7.4, 9.0, 16.8, 19.3, 33.0, 8.1, 9.9, 18.7, 19.4, 27.6]';
Ke = diag((2 * pi * freqHz).^2);
beta = [0.2; 1.0; 4.0];
nLag = numel(beta);
coeff = zeros(3 + nLag, 16, 18);

% Exact steady aero A0 & consistent plunge/sideslip D1 so V*tau*D1(:,3) == A0(:,5)
A0 = zeros(16, 18);
A0(3, 5) = -2.4 * Sref;   A0(5, 5) = -0.15 * Sref * Cref;
A0(2, 6) = 0.50 * Sref;   A0(4, 6) = 0.06 * Sref * Bref; A0(6, 6) = -0.10 * Sref * Bref;
% Mild elastic aero coupling & damping
A0(7:11, 5) = [12; -8; 5; -3; 2];          % alpha excites symmetric modes S1..S5
A0(12:16, 6) = [-10; 6; -4; 2; -1];        % beta excites antisymmetric A1..A5
A0(7:11, 17) = [4.0; -2.5; 1.8; -1.0; 0.5]; % elevator excites symmetric modes
A0(12:16, 18) = [5.0; -3.0; 1.5; -0.8; 0.4];% aileron excites antisymmetric modes
A0(3, 7:11) = [-15, 8, -4, 2, -1];         % symmetric modes create lift
A0(5, 7:11) = [-25, 14, -9, 4, -2];        % symmetric modes create pitching moment
A0(4, 12:16) = [-18, 10, -5, 3, -1];       % antisymmetric modes create rolling moment
A0(7:16, 7:16) = -diag(0.05 * diag(Ke) / q);

A1 = zeros(16, 18);
A1(5, 5) = -12.0; A1(4, 4) = -10.0; A1(6, 6) = -8.0;
A1(7:16, 7:16) = -diag(0.03 * (2 * pi * freqHz) / (q * tau)); % positive aero damping
% Put 80% of plunge/sideslip steady slope in A1 and 20% in first lag pole -> exact V*tau*D1 == A0!
Alag1 = zeros(16, 18);
A1(:, 3) = 0.8 * A0(:, 5) / (V * tau);
Alag1(:, 3) = 0.2 * beta(1) * A0(:, 5) / (V * tau);
A1(:, 2) = -0.8 * A0(:, 6) / (V * tau);
Alag1(:, 2) = -0.2 * beta(1) * A0(:, 6) / (V * tau);

coeff(1, :, :) = A0;
coeff(2, :, :) = A1;
coeff(4, :, :) = Alag1;

% Synthetic 6-node full-grid modal basis (2 tip LE, 2 tip TE, 2 wingroot)
xyz = [ ...
    18.0, -7.2, 0.0;   % 1: left tip LE
    18.0, +7.2, 0.0;   % 2: right tip LE
    20.0, -7.2, 0.0;   % 3: left tip TE
    20.0, +7.2, 0.0;   % 4: right tip TE
    19.0, -1.6, 0.0;   % 5: left root
    19.0, +1.6, 0.0];  % 6: right root
phiFrd = zeros(10, 6, 3);
% Mode 1 (S1): pure symmetric upward bending (-FRD_z = +0.05 m at tips)
phiFrd(1, 1:4, 3) = -0.05;
% Mode 2 (S2): pure symmetric nose-up twist (LE z=-0.02, TE z=+0.02 over 2 m chord -> +0.02 rad)
phiFrd(2, [1 2], 3) = -0.02;
phiFrd(2, [3 4], 3) = +0.02;
% Mode 6 (A1): antisymmetric bending
phiFrd(6, [1 3], 3) = -0.04;
phiFrd(6, [2 4], 3) = +0.04;

imuNames = {'imu_fwd', 'imu_mid', 'imu_aft'};
imuPhi = zeros(10, 3, 3);
imuPsi = zeros(10, 3, 3);
% Strong S3 pitch slope at imu_fwd (+1.7e-3) and opposite at imu_aft (-1.6e-3), tiny at imu_mid (-8e-5)
imuPsi(3, 1, 2) = +1.7e-3; imuPsi(3, 2, 2) = -8.0e-5; imuPsi(3, 3, 2) = -1.6e-3;
imuPsi(6, 1, 1) = +1.2e-3; imuPsi(6, 2, 1) = +2.0e-4; imuPsi(6, 3, 1) = -1.1e-3;
imuPhi(3, 1, 3) = -0.015;  imuPhi(3, 2, 3) = 0.001;   imuPhi(3, 3, 3) = +0.014;

modalBasis = struct( ...
    'grid_ids', (1:6)', 'xyz_basic_m', xyz, 'phi_frd', phiFrd, ...
    'monitor_names', {{'left_wingroot', 'right_wingroot'}}, ...
    'monitor_grid_ids', [5; 6], 'monitor_xyz_basic_m', xyz(5:6, :), ...
    'monitor_phi_frd', phiFrd(:, 5:6, :));

packet = struct( ...
    'validation_pass', true, 'alpha_E', 0.5, 'mach', 1.4, 'altitude_m', 13000.0, ...
    'rho', rho, 'speed', V, 'soundSpeed', a, 'qbar', q, 'tau', tau, ...
    'Sref', Sref, 'Cref', Cref, 'Bref', Bref, ...
    'physical_coefficients', coeff, 'beta', beta, ...
    'physical_stiffness', blkdiag(zeros(6), Ke), ...
    'mode_labels', {{'S1', 'S2', 'S3', 'S4', 'S5', 'A1', 'A2', 'A3', 'A4', 'A5'}}, ...
    'native_mode_ids', [7 9 12 15 22 8 10 14 16 18]', ...
    'imu_names', {imuNames}, 'imu_grid_ids', [101; 102; 103], ...
    'imu_xyz_basic_m', [6.6 0 -1.1; 17.3 0 -1.15; 24.4 0 -1.15], ...
    'imu_phi_frd', imuPhi, 'imu_psi_frd', imuPsi, ...
    'cg_basic_m', P.cgBasic', 'T_basic_to_frd', diag([-1 1 -1]), ...
    'mass_kg', mass, 'inertia_cg_frd_kg_m2', Ibody);

s = struct('packet', packet, 'modalBasis', modalBasis, ...
    'rigidStruct', struct('P', P, 'rows', rows, 'cfg', r1Cfg));
end
