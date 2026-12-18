function F = ch5_ase_design_filter(model, xc, varargin)
%CH5_ASE_DESIGN_FILTER Synthesize a physically-justified 2-ch ASE filter.
%   F = CH5_ASE_DESIGN_FILTER(model, xc, Name, Value, ...)
%   Inspects the actual unfiltered ASE loop return ratio on elevator and
%   aileron channels across the elastic frequency band. Applies a smooth
%   lowpass roll-off below the lowest elastic mode and places targeted
%   notches ONLY at elastic peaks that actually exceed the spillover trigger
%   (never blindly notching every structural mode). Optionally adds mild
%   phase-lead below the lowpass corner to protect rigid phase margin.
p = inputParser;
addRequired(p, 'model', @isstruct);
addRequired(p, 'xc', @(x) isnumeric(x) && numel(x) == 3 && all(x > 0));
addParameter(p, 'LowpassOrder', 2, @(x) isnumeric(x) && isscalar(x) && ismember(x, [2 4]));
addParameter(p, 'LowpassHz', [], @(x) isempty(x) || (isnumeric(x) && isscalar(x) && x > 0));
addParameter(p, 'NotchTriggerDB', -8.0, @(x) isnumeric(x) && isscalar(x));
addParameter(p, 'MaxNotchesPerChannel', 3, @(x) isnumeric(x) && isscalar(x) && x >= 0);
addParameter(p, 'NotchZetaZero', 0.015, @(x) isnumeric(x) && isscalar(x) && x > 0);
addParameter(p, 'NotchZetaPole', 0.28, @(x) isnumeric(x) && isscalar(x) && x > 0);
addParameter(p, 'LeadCenterHz', 0.0, @(x) isnumeric(x) && isscalar(x) && x >= 0);
addParameter(p, 'LeadRatio', 1.0, @(x) isnumeric(x) && isscalar(x) && x >= 1);
addParameter(p, 'ChannelScale', [1.0, 1.0], @(x) isnumeric(x) && numel(x) == 2 && all(x > 0));
parse(p, model, xc, varargin{:});
opts = p.Results;

fMin = min(model.frequencies_hz);
fMax = max(model.frequencies_hz);
if isempty(opts.LowpassHz)
    % Place Butterworth cutoff safely below lowest elastic mode while keeping
    % rigid short-period / roll bandwidth (~0.3-1.2 Hz) intact.
    lpHz = max(3.5, min(9.0, 0.62 * fMin));
else
    lpHz = opts.LowpassHz;
end

% Evaluate unfiltered open-loop return ratio to detect actual spillover peaks.
clUnf = ch5_ase_closed_loop(model, xc, 'ComputeReturnPeaks', true);
loopUnf = ss(clUnf.Aloop, clUnf.Bloop, clUnf.Cloop, clUnf.Dloop);
bandHz = [0.85 * fMin, 1.15 * fMax];
wGrid = 2 * pi * logspace(log10(bandHz(1)), log10(bandHz(2)), 2500);

% Base Butterworth lowpass (unit DC gain).
lpTf = butterworthLowpass(lpHz, opts.LowpassOrder);
lpMagDB = 20 * log10(max(abs(squeeze(freqresp(lpTf, wGrid))), 1e-16))';

chSys = cell(1, 2);
notchSummary = cell(1, 2);
for ch = 1:2
    other = 3 - ch;
    sysCh = feedback(loopUnf, 1, other, other);
    sysCh = sysCh(ch, ch);
    magUnfDB = 20 * log10(max(abs(squeeze(freqresp(sysCh, wGrid))), 1e-16))';
    % Estimate post-lowpass magnitude to identify ONLY residual peaks exceeding trigger.
    postLpDB = magUnfDB + lpMagDB + 20 * log10(opts.ChannelScale(ch));
    [peakFreqs, peakVals] = findDistinctPeaks(wGrid / (2 * pi), postLpDB, opts.NotchTriggerDB, opts.MaxNotchesPerChannel);

    H = opts.ChannelScale(ch) * lpTf;
    for k = 1:numel(peakFreqs)
        H = H * secondOrderNotch(peakFreqs(k), opts.NotchZetaZero, opts.NotchZetaPole);
    end
    if opts.LeadCenterHz > 0 && opts.LeadRatio > 1.0
        H = H * phaseLead(opts.LeadCenterHz, opts.LeadRatio);
    end
    chSys{ch} = minreal(ss(H), 1e-9);
    notchSummary{ch} = struct('frequencies_hz', peakFreqs, 'preNotchPostLpDB', peakVals);
end

sys2 = minreal(append(chSys{1}, chSys{2}), 1e-9);
[Af, Bf, Cf, Df] = ssdata(sys2);
% Confirm filter itself is strictly stable and has expected DC gain.
assert(all(real(eig(Af)) < 0), 'Ch5ASE:FilterUnstable', 'Synthesized ASE filter is not Hurwitz.');
dcGain = diag(Df - Cf * (Af \ Bf))';

F = struct( ...
    'A', Af, 'B', Bf, 'C', Cf, 'D', Df, ...
    'enabled', true, ...
    'name', sprintf('LP%d_%.2fHz_TARGETED_NOTCH', opts.LowpassOrder, lpHz), ...
    'lowpassOrder', opts.LowpassOrder, ...
    'lowpassHz', lpHz, ...
    'notchTriggerDB', opts.NotchTriggerDB, ...
    'notchZetaZero', opts.NotchZetaZero, ...
    'notchZetaPole', opts.NotchZetaPole, ...
    'leadCenterHz', opts.LeadCenterHz, ...
    'leadRatio', opts.LeadRatio, ...
    'channelScale', opts.ChannelScale, ...
    'dcGain', dcGain, ...
    'elevatorNotches', notchSummary{1}, ...
    'aileronNotches', notchSummary{2}, ...
    'stateCount', size(Af, 1), ...
    'designNote', 'Butterworth lowpass + targeted notches placed only on actual post-lowpass elastic return peaks exceeding trigger.');
end

function H = butterworthLowpass(fcHz, order)
wc = 2 * pi * fcHz;
if order == 2
    H = tf(wc^2, [1, sqrt(2) * wc, wc^2]);
else
    p1 = [1, 2 * sin(pi / 8) * wc, wc^2];
    p2 = [1, 2 * cos(pi / 8) * wc, wc^2];
    H = tf(wc^4, conv(p1, p2));
end
end

function N = secondOrderNotch(fHz, zetaZ, zetaP)
w = 2 * pi * fHz;
N = tf([1, 2 * zetaZ * w, w^2], [1, 2 * zetaP * w, w^2]);
end

function L = phaseLead(fHz, ratio)
w = 2 * pi * fHz;
L = tf([sqrt(ratio) / w, 1], [1 / (sqrt(ratio) * w), 1]);
end

function [freqs, vals] = findDistinctPeaks(fGrid, magDB, triggerDB, maxCount)
freqs = [];
vals = [];
if maxCount <= 0 || numel(fGrid) < 3, return; end
loc = find(magDB(2:end - 1) > magDB(1:end - 2) & magDB(2:end - 1) >= magDB(3:end)) + 1;
loc = loc(magDB(loc) > triggerDB);
if isempty(loc), return; end
[~, order] = sort(magDB(loc), 'descend');
loc = loc(order);
for idx = loc(:)'
    fc = fGrid(idx);
    if isempty(freqs) || all(abs(fc - freqs) ./ max(freqs, 1.0) > 0.08)
        freqs(end + 1) = fc; %#ok<AGROW>
        vals(end + 1) = magDB(idx); %#ok<AGROW>
        if numel(freqs) >= maxCount, break; end
    end
end
[freqs, sIdx] = sort(freqs, 'ascend');
vals = vals(sIdx);
end
