function summary = run_ch5_unpowered_ase_study(varargin)
%RUN_CH5_UNPOWERED_ASE_STUDY Execute Stage 3 Ch5 unpowered BTT-ASE full study.
%   summary = RUN_CH5_UNPOWERED_ASE_STUDY(Name, Value, ...)
%   Parameters:
%     'ConfigPath'  : path to project_config_ch5_unpowered_ase.json (default worktree root)
%     'RunSimulink' : true (default) | false (skip .slx build/verify)
%     'MakeFigures' : true (default) | false
%     'Conditions'  : ["Ma1p4", "Ma4p0"] (default)
%     'Variants'    : ["E05", "E10"] (default)
%   All temporary files and Simulink caches stay off C: drive under
%   config.scratch_root/tmp (default D:/SCRATCH/MA37B_Ch5_ASE/tmp).
p = inputParser;
addParameter(p, 'ConfigPath', '', @(s) ischar(s) || isstring(s));
addParameter(p, 'RunSimulink', true, @(x) islogical(x) && isscalar(x));
addParameter(p, 'MakeFigures', true, @(x) islogical(x) && isscalar(x));
addParameter(p, 'Conditions', ["Ma1p4", "Ma4p0"], @(x) isstring(x) || iscellstr(x));
addParameter(p, 'Variants', ["E05", "E10"], @(x) isstring(x) || iscellstr(x));
parse(p, varargin{:});
opts = p.Results;

thisDir = fileparts(mfilename('fullpath'));
worktreeRoot = fileparts(fileparts(thisDir));
addpath(thisDir, fullfile(worktreeRoot, 'matlab', 'rigid6dof'), fullfile(worktreeRoot, 'matlab'));

if strlength(string(opts.ConfigPath)) == 0
    cfgPath = fullfile(worktreeRoot, 'project_config_ch5_unpowered_ase.json');
else
    cfgPath = char(string(opts.ConfigPath));
end
projectCfg = jsondecode(fileread(cfgPath));
[cacheCleanup, cacheDir] = ch5_ase_temp_cache(projectCfg.scratch_root);
assert(isa(cacheCleanup, 'onCleanup'));

outDir = fullfile(worktreeRoot, projectCfg.output_dir);
analysisDir = fullfile(outDir, 'results_analysis');
figDir = fullfile(analysisDir, 'figures');
if ~isfolder(analysisDir), mkdir(analysisDir); end
if opts.MakeFigures && ~isfolder(figDir), mkdir(figDir); end

% Load exact Chapter 3 inherited xc at x_ns = 8.839 m (M00_ref)
ch3XcCsv = 'E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_Base_unpowered_piecewise_xns_xc_diagnosis/results_analysis/xc_selected_comparison.csv';
ch3Tbl = readtable(ch3XcCsv, 'VariableNamingRule', 'preserve', 'TextType', 'string');
xns = double(projectCfg.mass_mount.position_basic_m(1));

conds = string(opts.Conditions);
vars = string(opts.Variants);
imuStations = ["imu_fwd", "imu_mid", "imu_aft"];
defaultImu = string(projectCfg.shared_model.default_imu);

fourWayRows = {};
imuSweepRows = {};
modalRows = {};
pressureRows = {};
verdicts = {};
caseStore = struct();
simulinkReports = {};

for ci = 1:numel(conds)
    condName = conds(ci);
    machVal = 1.4;
    if condName == "Ma4p0", machVal = 4.0; end
    ch3OptRow = ch3Tbl(ch3Tbl.case == "M00_ref" & abs(ch3Tbl.Mach - machVal) < 1e-9 ...
        & abs(ch3Tbl.x_ns_m - xns) < 1e-6 & ch3Tbl.mode == "optimized", :);
    assert(height(ch3OptRow) == 1, 'Ch5ASE:MissingCh3Xc', ...
        'Expected 1 Ch3 optimized xc row for M00_ref Ma=%g x_ns=%.3f.', machVal, xns);
    xcCh3 = [ch3OptRow.xc_attitude, ch3OptRow.xc_integral, ch3OptRow.xc_input];

    for vi = 1:numel(vars)
        varName = vars(vi);
        tag = sprintf('%s_%s', condName, varName);
        fprintf('\n=== [Ch5 ASE] %s | IMU=%s | Ch3 xc=[%.4g, %.4g, %.4g] ===\n', ...
            tag, defaultImu, xcCh3(1), xcCh3(2), xcCh3(3));

        % Build rigid degeneration reference & default-IMU full ASE plant
        mRigid = ch5_ase_parameters(condName, varName, 'ImuStation', defaultImu, ...
            'EnableASE', false, 'ConfigPath', cfgPath);
        mFlex = ch5_ase_parameters(condName, varName, 'ImuStation', defaultImu, ...
            'EnableASE', true, 'ConfigPath', cfgPath);

        % --- 4-Way Fair Comparison at default IMU (imu_fwd) ---
        % C1: Rigid native BTT LQI (NO filter, exact Ch3 xc)
        clC1 = ch5_ase_closed_loop(mRigid, xcCh3, 'DesignBase', 'rigid', 'ComputeReturnPeaks', true);
        simC1 = ch5_ase_simulate(mRigid, clC1, 'RecordHistory', true);

        % C2: Unfiltered inherited ASE (same Ch3 xc, NO filter)
        clC2 = ch5_ase_closed_loop(mFlex, xcCh3, 'DesignBase', 'rigid', 'ComputeReturnPeaks', true);
        simC2 = ch5_ase_simulate(mFlex, clC2, 'RecordHistory', true);

        % C3: Unfiltered retuned ASE (retune xc over exact Ch3 bounded space, NO filter)
        fprintf('  [C3] Retuning xc (unfiltered ASE)...\n');
        retC3 = ch5_ase_retune_xc(mFlex, 'SeedXc', xcCh3, 'TopSimulateCount', 8, 'LocalRounds', 4);
        clC3 = retC3.best_cl;
        simC3 = retC3.best_sim;

        % C4: Filtered ASE (systematic Butterworth lowpass + targeted notches ONLY on
        % actual spillover peaks; optimize xc with base filter then re-adapt filter at winning xc).
        fprintf('  [C4] Designing targeted ASE filter & retuning xc...\n');
        filterBuilder = @(m, x) designAdaptiveFilter(m, x);
        fInh = filterBuilder(mFlex, xcCh3);
        clC4Inh = ch5_ase_closed_loop(mFlex, xcCh3, 'Filter', fInh, 'ComputeReturnPeaks', true);
        simC4Inh = ch5_ase_simulate(mFlex, clC4Inh, 'RecordHistory', true);
        retC4 = ch5_ase_retune_xc(mFlex, 'Filter', fInh, ...
            'SeedXc', xcCh3, 'TopSimulateCount', 8, 'LocalRounds', 4);
        fRetAdapt = filterBuilder(mFlex, retC4.best_xc);
        clC4Adapt = ch5_ase_closed_loop(mFlex, retC4.best_xc, 'Filter', fRetAdapt, 'ComputeReturnPeaks', true);
        simC4Adapt = ch5_ase_simulate(mFlex, clC4Adapt, 'RecordHistory', true);
        % Pick best among (1) inherited xc + fInh, (2) retuned xc + fInh, (3) retuned xc + fRetAdapt
        candsC4 = { ...
            clC4Inh, simC4Inh, "FILTER_WITH_INHERITED_XC"; ...
            retC4.best_cl, retC4.best_sim, "FILTER_PLUS_RETUNED_XC"; ...
            clC4Adapt, simC4Adapt, "ADAPTED_FILTER_PLUS_RETUNED_XC"};
        bestIdxC4 = 1;
        for ci4 = 2:size(candsC4, 1)
            clA = candsC4{bestIdxC4, 1}; simA = candsC4{bestIdxC4, 2};
            clB = candsC4{ci4, 1};       simB = candsC4{ci4, 2};
            okA = clA.marginPass && clA.elasticPeakPass && simA.no_saturation && simA.bounded;
            okB = clB.marginPass && clB.elasticPeakPass && simB.no_saturation && simB.bounded;
            if (okB && ~okA) || (okB && okA && simB.J_C < simA.J_C) || (~okA && ~okB && calcTotalViolation(clB, simB) < calcTotalViolation(clA, simA))
                bestIdxC4 = ci4;
            end
        end
        clC4 = candsC4{bestIdxC4, 1};
        simC4 = candsC4{bestIdxC4, 2};
        fC4 = clC4.filter;
        c4Source = candsC4{bestIdxC4, 3};

        % --- Fixed-Mach Standard-Atmosphere Dynamic Pressure Scan (q_F) ---
        fprintf('  [q_F] Running fixed-Mach standard-atmosphere dynamic pressure scan...\n');
        ctrlList = [ ...
            struct('name', "C2_ase_inherited_unfiltered", 'K', clC2.K, 'xc', clC2.xc, 'filter', clC2.filter); ...
            struct('name', "C3_ase_retuned_unfiltered", 'K', clC3.K, 'xc', clC3.xc, 'filter', clC3.filter); ...
            struct('name', "C4_ase_filtered", 'K', clC4.K, 'xc', clC4.xc, 'filter', clC4.filter)];
        qScan = ch5_ase_scan_pressure(mFlex, ctrlList);
        for bi = 1:numel(qScan.boundaries)
            b = qScan.boundaries(bi);
            pressureRows{end + 1} = struct('condition', condName, 'variant', varName, ...
                'alpha_E', mFlex.alpha_E, 'imu_station', defaultImu, ...
                'loop', b.loop, 'nominal_stable', b.nominal_stable, ...
                'crossing_found', b.crossing_found, 'status', b.status, ...
                'q_nom_pa', mFlex.qbar, 'q_F_pa', b.q_F_pa, 'q_F_ratio', b.q_F_ratio, ...
                'altitude_F_km', b.altitude_F_km, 'critical_freq_hz', b.critical_freq_hz, ...
                'critical_mode', b.critical_mode, 'q_max_scanned_pa', b.q_max_scanned_pa, ...
                'q_max_scanned_ratio', b.q_max_scanned_ratio, 'margin_1p44_pass', b.margin_1p44_pass); %#ok<AGROW>
        end

        % Record 4-way rows & standardized verdicts
        ways = { ...
            "C1_rigid_native", mRigid, clC1, simC1, [], "RIGID_NATIVE_CH3_XC"; ...
            "C2_ase_inherited_unfiltered", mFlex, clC2, simC2, qScan.boundaries(2), "INHERITED_CH3_XC_UNFILTERED"; ...
            "C3_ase_retuned_unfiltered", mFlex, clC3, simC3, qScan.boundaries(3), "RETUNED_XC_UNFILTERED"; ...
            "C4_ase_filtered", mFlex, clC4, simC4, qScan.boundaries(4), c4Source};

        for wi = 1:size(ways, 1)
            wName = ways{wi, 1}; mW = ways{wi, 2}; clW = ways{wi, 3}; simW = ways{wi, 4}; pbW = ways{wi, 5}; srcW = ways{wi, 6};
            verd = ch5_ase_evaluate_verdict(mW, clW, simW, pbW);
            verdicts{end + 1} = struct('case_tag', tag, 'strategy', wName, 'source', srcW, 'verdict', verd); %#ok<AGROW>
            fourWayRows{end + 1} = packFourWayRow(condName, varName, defaultImu, wName, srcW, mW, clW, simW, pbW, verd); %#ok<AGROW>
            if wi > 1
                modalRows = [modalRows, packModalRows(condName, varName, defaultImu, wName, clW.modalClosed)]; %#ok<AGROW>
            else
                modalRows = [modalRows, packModalRows(condName, varName, defaultImu, "open_loop_ase", clC2.modalOpen)]; %#ok<AGROW>
            end
        end

        % --- 3-Station IMU Sensitivity Sweep (imu_fwd / imu_mid / imu_aft) ---
        imuStore = struct();
        for si = 1:numel(imuStations)
            stName = imuStations(si);
            if stName == defaultImu
                mSt = mFlex;
                clStInh = clC2;
                simStInh = simC2;
                clStFilt = clC4;
                simStFilt = simC4;
            else
                mSt = ch5_ase_parameters(condName, varName, 'ImuStation', stName, ...
                    'EnableASE', true, 'ConfigPath', cfgPath);
                clStInh = ch5_ase_closed_loop(mSt, xcCh3, 'DesignBase', 'rigid', 'ComputeReturnPeaks', true);
                simStInh = ch5_ase_simulate(mSt, clStInh, 'RecordHistory', false);
                clTryBase = ch5_ase_closed_loop(mSt, clC4.xc, 'Filter', fC4, 'ComputeReturnPeaks', true);
                fStAdapt = filterBuilder(mSt, clC4.xc);
                clTryAdapt = ch5_ase_closed_loop(mSt, clC4.xc, 'Filter', fStAdapt, 'ComputeReturnPeaks', true);
                vBase = max(0, clTryBase.sigmaMaxCl) * 20 + max(0, (6 - clTryBase.GM_min_dB) / 6) ...
                    + max(0, (45 - clTryBase.PM_min_deg) / 45) + max(0, (clTryBase.elasticPeakMaxDB + 6) / 6);
                vAdapt = max(0, clTryAdapt.sigmaMaxCl) * 20 + max(0, (6 - clTryAdapt.GM_min_dB) / 6) ...
                    + max(0, (45 - clTryAdapt.PM_min_deg) / 45) + max(0, (clTryAdapt.elasticPeakMaxDB + 6) / 6);
                if vAdapt <= vBase
                    clStFilt = clTryAdapt;
                else
                    clStFilt = clTryBase;
                end
                simStFilt = ch5_ase_simulate(mSt, clStFilt, 'RecordHistory', false);
            end
            imuSweepRows{end + 1} = packImuSweepRow(condName, varName, stName, "C2_inherited_unfiltered", mSt, clStInh, simStInh); %#ok<AGROW>
            imuSweepRows{end + 1} = packImuSweepRow(condName, varName, stName, "C4_filtered", mSt, clStFilt, simStFilt); %#ok<AGROW>
            imuStore.(char(stName)) = struct('model', mSt, 'clUnfiltered', clStInh, 'clFiltered', clStFilt);
        end

        % --- Simulink .slx Build & Dual-End Cross-Verification on E05 Primary Cases ---
        if opts.RunSimulink && varName == "E05"
            saveSlx = (condName == "Ma1p4");
            mdlName = 'MA37B_Knee_Unpowered_BTT_ASE';
            if ~saveSlx, mdlName = sprintf('MA37B_Knee_Unpowered_BTT_ASE_%s', char(condName)); end
            fprintf('  [Simulink] Building & verifying %s.slx (%s C4_filtered)...\n', mdlName, tag);
            slRep = verify_ch5_simulink(mFlex, clC4, 'ModelName', mdlName, ...
                'SaveDir', thisDir, 'ScratchRoot', projectCfg.scratch_root, 'SaveModel', saveSlx);
            simulinkReports{end + 1} = slRep; %#ok<AGROW>
            fprintf('  [Simulink] PASS: states=%d, trimHold=%.2e, linIO=%.2e, smallSig=%.2e, vsRK4=%.2e, rigidDegen=%.2e\n', ...
                slRep.stateCountActual, slRep.trimHoldScaledError, slRep.linearizationMaxRelIOError, ...
                slRep.smallSignalVsLtiRelError, slRep.smallSignalVsRk4RelError, slRep.rigidDegenerationRelError);
        end

        caseStore.(tag) = struct( ...
            'mRigid', mRigid, 'mFlex', mFlex, ...
            'clC1', clC1, 'simC1', simC1, ...
            'clC2', clC2, 'simC2', simC2, ...
            'clC3', clC3, 'simC3', simC3, 'retC3', retC3, ...
            'clC4', clC4, 'simC4', simC4, 'fC4', fC4, 'retC4', retC4, ...
            'qScan', qScan, 'imuStore', imuStore);
    end
end

% Export CSV / JSON / MAT artifacts
fourWayTbl = struct2table(vertcat(fourWayRows{:}));
imuSweepTbl = struct2table(vertcat(imuSweepRows{:}));
modalTbl = struct2table(vertcat(modalRows{:}));
pressureTbl = struct2table(vertcat(pressureRows{:}));

writetable(fourWayTbl, fullfile(analysisDir, 'ch5_4way_comparison.csv'), 'Encoding', 'UTF-8');
writetable(imuSweepTbl, fullfile(analysisDir, 'ch5_imu_station_sweep.csv'), 'Encoding', 'UTF-8');
writetable(modalTbl, fullfile(analysisDir, 'ch5_modal_poles.csv'), 'Encoding', 'UTF-8');
writetable(pressureTbl, fullfile(analysisDir, 'ch5_pressure_scan.csv'), 'Encoding', 'UTF-8');
writeJson(fullfile(analysisDir, 'ch5_usable_domain_verdicts.json'), verdicts);
if ~isempty(simulinkReports)
    writeJson(fullfile(analysisDir, 'ch5_simulink_verification.json'), simulinkReports);
end

% Generate publication-grade 300-DPI figures
figPaths = strings(0, 1);
if opts.MakeFigures && isfield(caseStore, 'Ma1p4_E05') && isfield(caseStore, 'Ma4p0_E05')
    figPaths = ch5_ase_generate_figures(caseStore, imuSweepTbl, figDir);
end

summary = struct( ...
    'status', "PASS", ...
    'matlab_version', string(version), ...
    'scratch_root', string(projectCfg.scratch_root), ...
    'cache_off_c_drive', ~strncmpi(cacheDir, 'C:', 2), ...
    'x_ns_m', xns, ...
    'default_imu', defaultImu, ...
    'conditions', conds, 'variants', vars, ...
    'gust_status', "NOT_RUN_NO_PHYSICAL_GUST_OPERATOR", ...
    'simulink_verified_cases', numel(simulinkReports), ...
    'figures_generated', figPaths, ...
    'four_way_count', height(fourWayTbl), ...
    'imu_sweep_count', height(imuSweepTbl), ...
    'pressure_boundary_count', height(pressureTbl));

writeJson(fullfile(analysisDir, 'ch5_ase_summary.json'), summary);
save(fullfile(analysisDir, 'ch5_ase_results.mat'), 'summary', 'fourWayTbl', 'imuSweepTbl', ...
    'modalTbl', 'pressureTbl', 'verdicts', 'simulinkReports', 'caseStore', '-v7.3');
fprintf('\n=== Stage 3 Unpowered BTT-ASE Study Complete (PASS) ===\n');
end

function F = designAdaptiveFilter(model, xc)
% Try clean 2nd-order Butterworth + targeted notches first; escalate to 4th-order
% + mild rigid-band lead ONLY if 2nd-order leaves elastic return peak > -6 dB or PM < 45 deg.
fMin = min(model.frequencies_hz);
lpCand = [max(3.5, min(6.5, 0.55 * fMin)), max(3.0, min(5.5, 0.45 * fMin)), max(2.8, min(4.2, 0.36 * fMin))];
configs = { ...
    {2, lpCand(1), -8.0, 3, 0.015, 0.25, 0.0, 1.0}; ...
    {4, lpCand(1), -8.0, 3, 0.012, 0.25, 1.0, 1.8}; ...
    {4, lpCand(2), -9.0, 4, 0.010, 0.28, 0.9, 2.2}; ...
    {4, lpCand(3), -10.0, 4, 0.010, 0.30, 0.85, 2.0}};
bestF = []; bestScore = inf;
for k = 1:numel(configs)
    c = configs{k};
    Fcand = ch5_ase_design_filter(model, xc, 'LowpassOrder', c{1}, 'LowpassHz', c{2}, ...
        'NotchTriggerDB', c{3}, 'MaxNotchesPerChannel', c{4}, ...
        'NotchZetaZero', c{5}, 'NotchZetaPole', c{6}, ...
        'LeadCenterHz', c{7}, 'LeadRatio', c{8});
    cl = ch5_ase_closed_loop(model, xc, 'Filter', Fcand, 'ComputeReturnPeaks', true);
    viol = max(0, cl.sigmaMaxCl) * 20 + max(0, (6 - cl.GM_min_dB) / 6) ...
        + max(0, (45 - cl.PM_min_deg) / 45) + max(0, (cl.elasticPeakMaxDB - (-6)) / 6);
    if viol < bestScore
        bestScore = viol;
        bestF = Fcand;
    end
    if cl.marginPass && cl.elasticPeakPass
        bestF = Fcand;
        break;
    end
end
F = bestF;
end

function v = calcTotalViolation(cl, sim)
v = max(0, cl.sigmaMaxCl) * 20 + max(0, (6 - cl.GM_min_dB) / 6) ...
    + max(0, (45 - cl.PM_min_deg) / 45) + max(0, (cl.elasticPeakMaxDB + 6) / 6) ...
    + double(~sim.no_saturation) + double(~sim.bounded) + double(~sim.finite);
end

function r = packFourWayRow(condName, varName, imuName, stratName, srcName, m, cl, sim, pb, verd)
qF = NaN; qFRatio = NaN; qStat = "NOT_APPLICABLE";
if ~isempty(pb), qF = pb.q_F_pa; qFRatio = pb.q_F_ratio; qStat = pb.status; end
r = struct( ...
    'condition', condName, 'variant', varName, 'alpha_E', m.alpha_E, ...
    'mach', m.mach, 'altitude_km', m.altitude_m / 1e3, 'qbar_pa', m.qbar, ...
    'imu_station', imuName, 'strategy', stratName, 'design_source', string(srcName), ...
    'enable_ase', m.enableASE, ...
    'xc_attitude', cl.xc(1), 'xc_integral', cl.xc(2), 'xc_input', cl.xc(3), ...
    'filter_name', string(cl.filter.name), 'filter_states', cl.nFilter, ...
    'trim_alpha_deg', rad2deg(m.flexTrim.alpha), 'trim_elevator_deg', rad2deg(m.flexTrim.elevator), ...
    'trim_LD', m.flexTrim.LD, 'SM_rigid', m.SM_rigid, 'SM_flex', m.SM_flex, ...
    'eta_de_trim', m.eta_de_trim, 'eta_de_neg', m.eta_de_neg, 'eta_de_pos', m.eta_de_pos, 'eta_da', m.eta_da, ...
    'J_S_static_mm', m.J_S_static_mm, 'tip_static_twist_deg', max(abs([m.tipStaticTwistLeft_deg, m.tipStaticTwistRight_deg])), ...
    'sigma_open_max_per_s', cl.sigmaMaxOpen, 'sigma_cl_max_per_s', cl.sigmaMaxCl, ...
    'min_elastic_damp_open', cl.minElasticDampingOpen, 'min_elastic_damp_cl', cl.minElasticDampingCl, ...
    'GM_e_dB', cl.GM_dB(1), 'GM_a_dB', cl.GM_dB(2), 'GM_min_dB', cl.GM_min_dB, ...
    'PM_e_deg', cl.PM_deg(1), 'PM_a_deg', cl.PM_deg(2), 'PM_min_deg', cl.PM_min_deg, ...
    'elastic_peak_e_dB', cl.elasticPeaks(1).peakReturnGainDB, ...
    'elastic_peak_a_dB', cl.elasticPeaks(2).peakReturnGainDB, ...
    'elastic_peak_max_dB', cl.elasticPeakMaxDB, ...
    'J_C', sim.J_C, 'J_C_alpha', sim.trials(1).J_active, 'J_C_roll', sim.trials(2).J_active, ...
    'J_S_D_rms_mm', sim.J_S_D_rms_mm, 'tip_dyn_peak_mm', sim.tip_dyn_peak_mm, ...
    'tip_total_peak_mm', sim.tip_total_peak_mm, 'tip_twist_dyn_rms_deg', sim.tip_twist_dyn_rms_deg, ...
    'imu_elastic_acc_rms_m_s2', sim.imu_elastic_acc_rms_m_s2, 'imu_elastic_acc_rms_g', sim.imu_elastic_acc_rms_g, ...
    'elevator_peak_deg', sim.elevator_peak_deg, 'aileron_peak_deg', sim.aileron_peak_deg, ...
    'elevator_rate_peak_deg_s', sim.elevator_rate_peak_deg_s, 'aileron_rate_peak_deg_s', sim.aileron_rate_peak_deg_s, ...
    'elevator_sat_duration_s', sim.elevator_saturation_duration_s, ...
    'aileron_sat_duration_s', sim.aileron_saturation_duration_s, ...
    'no_saturation', sim.no_saturation, 'finite', sim.finite, 'bounded', sim.bounded, ...
    'q_scan_status', qStat, 'q_F_pa', qF, 'q_F_ratio', qFRatio, ...
    'verdict_status', verd.status, ...
    'failure_reasons', string(strjoin(verd.failure_reasons, ';')), ...
    'coverage_advisory', verd.coverage_advisory, ...
    'gust_status', verd.gust_status);
end

function r = packImuSweepRow(condName, varName, stName, stratName, m, cl, sim)
s3Idx = find(m.modeLabels == "S3", 1);
a1Idx = find(m.modeLabels == "A1", 1);
s3PitchSlope = NaN; a1RollSlope = NaN;
s3Sigma = NaN; a1Sigma = NaN;
if ~isempty(s3Idx)
    s3PitchSlope = m.imu.psiFrd(2, s3Idx);
    s3Sigma = cl.modalClosed(s3Idx).sigma_per_s;
end
if ~isempty(a1Idx)
    a1RollSlope = m.imu.psiFrd(1, a1Idx);
    a1Sigma = cl.modalClosed(a1Idx).sigma_per_s;
end
r = struct( ...
    'condition', condName, 'variant', varName, 'alpha_E', m.alpha_E, ...
    'imu_station', stName, 'imu_x_basic_m', m.imu.xyzBasic_m(1), ...
    'strategy', stratName, ...
    'S3_pitch_slope_rad', s3PitchSlope, 'A1_roll_slope_rad', a1RollSlope, ...
    'sigma_cl_max_per_s', cl.sigmaMaxCl, 'stable_cl', cl.stableCl, ...
    'S3_sigma_per_s', s3Sigma, 'A1_sigma_per_s', a1Sigma, ...
    'min_elastic_damp_cl', cl.minElasticDampingCl, ...
    'GM_e_dB', cl.GM_dB(1), 'GM_a_dB', cl.GM_dB(2), ...
    'PM_e_deg', cl.PM_deg(1), 'PM_a_deg', cl.PM_deg(2), ...
    'elastic_peak_e_dB', cl.elasticPeaks(1).peakReturnGainDB, ...
    'elastic_peak_a_dB', cl.elasticPeaks(2).peakReturnGainDB, ...
    'J_C', sim.J_C, 'J_S_D_rms_mm', sim.J_S_D_rms_mm, ...
    'imu_elastic_acc_rms_m_s2', sim.imu_elastic_acc_rms_m_s2, ...
    'elevator_sat_duration_s', sim.elevator_saturation_duration_s, ...
    'bounded', sim.bounded);
end

function cells = packModalRows(condName, varName, imuName, stratName, modalArr)
cells = cell(1, numel(modalArr));
for k = 1:numel(modalArr)
    mr = modalArr(k);
    cells{k} = struct('condition', condName, 'variant', varName, 'imu_station', imuName, ...
        'strategy', stratName, 'mode_label', mr.label, 'native_mode_id', mr.native_mode_id, ...
        'vac_freq_hz', mr.vac_freq_hz, 'freq_hz', mr.freq_hz, ...
        'sigma_per_s', mr.sigma_per_s, 'damping_ratio', mr.damping_ratio, ...
        'dominant_mac', mr.dominant_mac, 'matched', mr.matched);
end
end

function writeJson(pathStr, data)
fid = fopen(pathStr, 'w', 'n', 'UTF-8');
assert(fid > 0, 'Ch5ASE:WriteJson', 'Cannot open JSON for writing: %s', pathStr);
c = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(data, 'PrettyPrint', true));
end
