function figPaths = ch5_ase_generate_figures(store, imuTbl, figDir)
%CH5_ASE_GENERATE_FIGURES Export 5 publication-grade 300-DPI Chapter 5 ASE figures.
if ~isfolder(figDir), mkdir(figDir); end
figPaths = strings(5, 1);
set(0, 'DefaultAxesFontName', 'SimHei');
set(0, 'DefaultTextFontName', 'SimHei');

% Figure 1: 4-way BTT time responses (Ma1p4_E05 & Ma4p0_E05)
f1 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1280 820]);
tags = ["Ma1p4_E05", "Ma4p0_E05"];
titles = ["Ma=1.4 / 13 km (E05)", "Ma=4.0 / 29 km (E05)"];
colors = [0.15 0.15 0.15; 0.85 0.20 0.15; 0.90 0.55 0.10; 0.10 0.45 0.80];
styles = {'--', '-', '-.', '-'};
for col = 1:2
    cs = store.(char(tags(col)));
    sims = {cs.simC1, cs.simC2, cs.simC3, cs.simC4};
    trims = {cs.mRigid.flexTrim, cs.mFlex.flexTrim, cs.mFlex.flexTrim, cs.mFlex.flexTrim};
    lbls = {'C1 刚性原生', 'C2 继承未滤波ASE', 'C3 重整定未滤波ASE', 'C4 滤波ASE'};
    % Row 1: alpha response (pitch trial)
    subplot(3, 2, col); hold on; grid on;
    for k = 1:4
        h = sims{k}.trials(1).history;
        plot(h.time_s, rad2deg(h.x_rigid(:, 1) - trims{k}.alpha), styles{k}, 'Color', colors(k, :), 'LineWidth', 1.4);
    end
    ylabel('\Delta\alpha (deg)'); title(titles(col));
    if col == 1, legend(lbls, 'Location', 'northeast', 'FontSize', 8); end
    % Row 2: elevator deflection (pitch trial)
    subplot(3, 2, 2 + col); hold on; grid on;
    for k = 1:4
        h = sims{k}.trials(1).history;
        plot(h.time_s, rad2deg(h.actuator(:, 1)), styles{k}, 'Color', colors(k, :), 'LineWidth', 1.4);
    end
    if col == 1
        ylim([-21.2, -8.2]);
        yline(-20, 'k:', '-20° 限幅', 'LabelHorizontalAlignment', 'right', ...
            'LabelVerticalAlignment', 'bottom', 'HandleVisibility', 'off');
    else
        ylim([-20.06, -19.72]);
        yline(-20, 'k:', '-20° 限幅', 'LabelHorizontalAlignment', 'right', ...
            'LabelVerticalAlignment', 'bottom', 'HandleVisibility', 'off');
    end
    ylabel('\delta_e (deg)');
    % Row 3: dynamic wingtip bending (pitch trial)
    subplot(3, 2, 4 + col); hold on; grid on;
    for k = 2:4
        h = sims{k}.trials(1).history;
        plot(h.time_s, 0.5 * (h.tip_dyn_left_mm + h.tip_dyn_right_mm), styles{k}, 'Color', colors(k, :), 'LineWidth', 1.4);
    end
    ylabel('翼尖动挠度 (mm)'); xlabel('时间 t (s)');
end
sgtitle('第五章无动力 BTT-ASE 四路公平对照时域响应 (imu\_fwd, E05)');
figPaths(1) = string(fullfile(figDir, 'fig1_4way_btt_time_responses.png'));
exportgraphics(f1, figPaths(1), 'Resolution', 300); close(f1);

% Figure 2: 3-Station IMU sensitivity (E05, C2 unfiltered vs C4 filtered)
f2 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1200 680]);
condList = ["Ma1p4", "Ma4p0"];
condTitles = ["Ma=1.4 / 13 km", "Ma=4.0 / 29 km"];
stOrder = ["imu_fwd", "imu_mid", "imu_aft"];
for ci = 1:2
    subE05 = imuTbl(imuTbl.condition == condList(ci) & imuTbl.variant == "E05", :);
    subplot(2, 2, ci); hold on; grid on;
    valsC2 = zeros(1, 3); valsC4 = zeros(1, 3);
    for si = 1:3
        r2 = subE05(subE05.imu_station == stOrder(si) & subE05.strategy == "C2_inherited_unfiltered", :);
        r4 = subE05(subE05.imu_station == stOrder(si) & subE05.strategy == "C4_filtered", :);
        valsC2(si) = r2.sigma_cl_max_per_s; valsC4(si) = r4.sigma_cl_max_per_s;
    end
    bTop = bar(1:3, [valsC2; valsC4]');
    yline(0, 'k--', 'LineWidth', 1.1, 'HandleVisibility', 'off');
    yTopMax = max([valsC2, 1.0]);
    yTopMin = min([valsC4, -0.25 * yTopMax]);
    ylim([min(yTopMin * 1.4, -0.35), yTopMax * 1.22]);
    for si = 1:3
        text(bTop(1).XEndPoints(si), valsC2(si) + 0.03 * yTopMax, sprintf('%+.2f', valsC2(si)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 8, 'Color', [0.05 0.30 0.65]);
        text(bTop(2).XEndPoints(si), min(valsC4(si), 0) - 0.03 * yTopMax, sprintf('%+.3f', valsC4(si)), ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', 'FontSize', 8, 'Color', [0.75 0.25 0.05]);
    end
    set(gca, 'XTick', 1:3, 'XTickLabel', {'imu\_fwd (6.6m)', 'imu\_mid (17.3m)', 'imu\_aft (24.4m)'});
    ylabel('闭环最大实部 \sigma_{max} (1/s)');
    title(sprintf('%s E05 三站位闭环极点实部', condTitles(ci)));
    if ci == 1
        legend(bTop, {'C2 未滤波', 'C4 滤波'}, 'Location', 'northeast', 'FontSize', 8);
    else
        legend(bTop, {'C2 未滤波', 'C4 滤波'}, 'Location', 'northwest', 'FontSize', 8);
    end

    subplot(2, 2, 2 + ci); hold on; grid on;
    pkE_C2 = zeros(1, 3); pkE_C4 = zeros(1, 3);
    for si = 1:3
        r2 = subE05(subE05.imu_station == stOrder(si) & subE05.strategy == "C2_inherited_unfiltered", :);
        r4 = subE05(subE05.imu_station == stOrder(si) & subE05.strategy == "C4_filtered", :);
        pkE_C2(si) = r2.elastic_peak_e_dB; pkE_C4(si) = r4.elastic_peak_e_dB;
    end
    bar(1:3, [pkE_C2; pkE_C4]');
    yline(-6, 'r--', 'LineWidth', 1.2, 'HandleVisibility', 'off');
    yBotMin = min([pkE_C4, -15]) - 5;
    yBotMax = max([pkE_C2, 10]) + 6;
    ylim([yBotMin, yBotMax]);
    text(0.55, -6.8, ' -6 dB 目标 ', 'Color', [0.80 0.05 0.05], 'FontSize', 8, ...
        'HorizontalAlignment', 'left', 'VerticalAlignment', 'top', ...
        'BackgroundColor', 'w', 'Margin', 0.5);
    set(gca, 'XTick', 1:3, 'XTickLabel', {'imu\_fwd', 'imu\_mid', 'imu\_aft'});
    ylabel('升降舵弹性带回差峰值 (dB)');
    title(sprintf('%s E05 纵向弹性耦合站位敏感性', condTitles(ci)));
end
sgtitle('IMU 站位对闭环极点稳定性与纵向弹性溢出峰值的敏感性');
figPaths(2) = string(fullfile(figDir, 'fig2_imu_station_sensitivity.png'));
exportgraphics(f2, figPaths(2), 'Resolution', 300); close(f2);

% Figure 3: Elastic-band loop return-ratio gain peaks (C2 vs C3 vs C4)
f3 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1200 720]);
chLbls = {'升降舵通道', '副翼通道'};
for ci = 1:2
    cs = store.(char(tags(ci)));
    for ch = 1:2
        subplot(2, 2, 2 * (ci - 1) + ch); hold on; grid on; set(gca, 'XScale', 'log');
        cls = {cs.clC2, cs.clC3, cs.clC4};
        cLbls = {'C2 继承未滤波', 'C3 重整定未滤波', 'C4 滤波ASE'};
        for k = 1:3
            pk = cls{k}.elasticPeaks(ch);
            plot(pk.omega / (2 * pi), pk.magnitudeDB, styles{k + 1}, 'Color', colors(k + 1, :), 'LineWidth', 1.4);
        end
        yline(-6, 'k--', 'LineWidth', 1.2, 'HandleVisibility', 'off');
        xlim([6.2, 40]);
        set(gca, 'XTick', [7 10 15 20 30 40], 'XTickLabel', {'7', '10', '15', '20', '30', '40'});
        text(12.2, -5.0, '-6 dB 目标', 'Color', [0.15 0.15 0.15], 'FontSize', 8, ...
            'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
            'BackgroundColor', 'w', 'Margin', 0.5);
        xlabel('频率 (Hz)'); ylabel('回路回差增益 |L(j\omega)| (dB)');
        title(sprintf('%s — %s', titles(ci), chLbls{ch}));
        if ci == 1 && ch == 1, legend(cLbls, 'Location', 'northwest', 'FontSize', 8); end
    end
end
sgtitle('弹性频带回路回差增益对比（其余通道闭合）');
figPaths(3) = string(fullfile(figDir, 'fig3_elastic_return_gain_and_margins.png'));
exportgraphics(f3, figPaths(3), 'Resolution', 300); close(f3);

% Figure 4: Dynamic pressure scan (E05 vs E10) — open-loop elastic flutter root vs C4 closed-loop
f4 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1200 540]);
varNamesPlot = ["E05", "E10"];
pColors = [0.10 0.45 0.80; 0.85 0.25 0.10];
for ci = 1:2
    subplot(1, 2, ci); hold on; grid on;
    hPlots = gobjects(0);
    yAll = [];
    for vi = 1:2
        vName = varNamesPlot(vi);
        vTag = sprintf('%s_%s', condList(ci), vName);
        if ~isfield(store, vTag), continue; end
        sc = store.(vTag).qScan;
        pts = sc.points([sc.points.status] == "EVALUATED");
        if isempty(pts), continue; end
        qr = [pts.q_ratio];
        sigOp = [pts.sigmaOpenMax];
        sigC4 = arrayfun(@(r) r.sigmaClosedMax(3), pts);
        yAll = [yAll; sigOp(:); sigC4(:)]; %#ok<AGROW>
        ls = '-'; if vi == 2, ls = '--'; end
        hPlots(end + 1) = plot(qr(:), sigOp(:), [ls 'o'], 'Color', pColors(1, :), 'LineWidth', 1.4, ...
            'DisplayName', sprintf('%s 开环弹性颤振根', vName)); %#ok<AGROW>
        hPlots(end + 1) = plot(qr(:), sigC4(:), [ls 's'], 'Color', pColors(2, :), 'LineWidth', 1.4, ...
            'DisplayName', sprintf('%s C4 闭环最大实部', vName)); %#ok<AGROW>
    end
    yMinP = min([yAll; -0.15]); yMaxP = max([yAll; 0.15]);
    ySpan = max(yMaxP - yMinP, 0.3);
    yLo = yMinP - 0.18 * ySpan;
    yHi = yMaxP + 0.22 * ySpan;
    ylim([yLo, yHi]);
    xlim([0.4, 3.1]);
    yline(0, 'r--', 'LineWidth', 1.1, 'HandleVisibility', 'off');
    xline(1.44, 'k:', 'LineWidth', 1.2, 'HandleVisibility', 'off');
    text(1.48, yHi - 0.06 * (yHi - yLo), '1.44 q_{nom}', 'Color', [0.2 0.2 0.2], ...
        'FontSize', 8, 'HorizontalAlignment', 'left', 'VerticalAlignment', 'top', ...
        'BackgroundColor', 'w', 'Margin', 0.5);
    if ci == 1
        text(3.02, 0.015 * (yHi - yLo), '失稳边界 \sigma=0', 'Color', [0.85 0.1 0.1], ...
            'FontSize', 8, 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom', ...
            'BackgroundColor', 'w', 'Margin', 0.5);
    else
        text(0.46, 0.025 * (yHi - yLo), '失稳边界 \sigma=0', 'Color', [0.85 0.1 0.1], ...
            'FontSize', 8, 'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', ...
            'BackgroundColor', 'w', 'Margin', 0.5);
    end
    xlabel('归一化动压 q / q_{nom}'); ylabel('最大特征根实部 \sigma_{max} (1/s)');
    title(sprintf('%s 定马赫标准大气动压扫描 (E05 vs E10)', condTitles(ci)));
    legend(hPlots, 'Location', 'northwest', 'FontSize', 8);
end
sgtitle('定马赫动压扫描与弹性模量刚度对照');
figPaths(4) = string(fullfile(figDir, 'fig4_pressure_scan_and_stiffness.png'));
exportgraphics(f4, figPaths(4), 'Resolution', 300); close(f4);

% Figure 5: Generalized coordinates, wingtip twist & IMU elastic acceleration (Ma1p4_E05)
f5 = figure('Visible', 'off', 'Color', 'w', 'Position', [80 80 1200 780]);
cs = store.Ma1p4_E05;
h2 = cs.simC2.trials(1).history;
h4 = cs.simC4.trials(1).history;
subplot(3, 1, 1); hold on; grid on;
p5 = gobjects(6, 1);
cModes = [0.85 0.20 0.15; 0.92 0.55 0.10; 0.55 0.25 0.65];
for mi = 1:3
    p5(mi) = plot(h2.time_s, h2.eta_dyn(:, mi), '--', 'Color', cModes(mi, :), 'LineWidth', 1.15);
    p5(3 + mi) = plot(h4.time_s, h4.eta_dyn(:, mi), '-', 'Color', cModes(mi, :), 'LineWidth', 1.45);
end
ylabel('对称广义坐标 \Delta\eta'); title('Ma=1.4 / 13 km E05 俯仰 BTT 机动下的前 3 阶对称模态响应 (S1-S3)');
legend(p5, {'C2 S1', 'C2 S2', 'C2 S3', 'C4 S1', 'C4 S2', 'C4 S3'}, 'NumColumns', 2, 'Location', 'northeast', 'FontSize', 8);

subplot(3, 1, 2); hold on; grid on;
tw2 = 0.5 * (h2.tip_twist_left_deg + h2.tip_twist_right_deg);
tw4 = 0.5 * (h4.tip_twist_left_deg + h4.tip_twist_right_deg);
plot(h2.time_s, tw2, '--', 'Color', colors(2, :), 'LineWidth', 1.3);
plot(h4.time_s, tw4, '-', 'Color', colors(4, :), 'LineWidth', 1.5);
twSpan = max(max([tw2; tw4]) - min([tw2; tw4]), 0.02);
ylim([min([tw2; tw4]) - 0.15 * twSpan, max([tw2; tw4]) + 0.15 * twSpan]);
ylabel('翼尖弹性扭转角 (deg)'); legend({'C2 未滤波', 'C4 滤波ASE'}, 'Location', 'northeast', 'FontSize', 8);

subplot(3, 1, 3); hold on; grid on;
acc2 = vecnorm(h2.imu_elastic_acc_frd_m_s2, 2, 2);
acc4 = vecnorm(h4.imu_elastic_acc_frd_m_s2, 2, 2);
plot(h2.time_s, acc2, '--', 'Color', colors(2, :), 'LineWidth', 1.3);
plot(h4.time_s, acc4, '-', 'Color', colors(4, :), 'LineWidth', 1.5);
accMax = max([acc2; acc4; 1.0]);
ylim([-0.06 * accMax, 1.24 * accMax]);
ylabel('IMU 弹性加速度幅值 |a_e| (m/s^2)'); xlabel('时间 t (s)');
legend({'C2 未滤波', 'C4 滤波ASE'}, 'Location', 'northwest', 'FontSize', 8);
text(0.98, 0.90, sprintf('C2 RMS = %.3f m/s^2  |  C4 RMS = %.2e m/s^2', ...
    cs.simC2.imu_elastic_acc_rms_m_s2, cs.simC4.imu_elastic_acc_rms_m_s2), ...
    'Units', 'normalized', 'HorizontalAlignment', 'right', 'FontSize', 8.5, ...
    'BackgroundColor', 'w', 'EdgeColor', [0.7 0.7 0.7]);
sgtitle('Ma=1.4 / 13 km E05 模态响应、翼尖扭转与 IMU 弹性加速度幅值');
figPaths(5) = string(fullfile(figDir, 'fig5_generalized_coords_and_wingtip.png'));
exportgraphics(f5, figPaths(5), 'Resolution', 300); close(f5);
end
