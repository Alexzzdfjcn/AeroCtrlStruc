function monitors = ch5_ase_wingtip_monitors(modalBasis, varargin)
%CH5_ASE_WINGTIP_MONITORS Select symmetric wingtip LE/TE and root node pairs.
%   Recovers unbiased vertical bending deflection (J_S^S / J_S^D, FRD -z up)
%   and physical wingtip twist angle ((z_TE - z_LE) / chord) deducting root
%   reference motion, directly from full-grid Stage 1 modal_basis_*.mat.
p = inputParser;
addParameter(p, 'SpanToleranceM', 0.05, @(x) isnumeric(x) && isscalar(x) && x > 0);
addParameter(p, 'PairToleranceM', 0.08, @(x) isnumeric(x) && isscalar(x) && x > 0);
parse(p, varargin{:});
spanTol = p.Results.SpanToleranceM;
pairTol = p.Results.PairToleranceM;

hasFullGrid = isfield(modalBasis, 'grid_ids') && isfield(modalBasis, 'xyz_basic_m') ...
    && isfield(modalBasis, 'phi_frd');
if ~hasFullGrid
    monitors = fallbackFromMonitorSubset(modalBasis);
    return;
end

gridIds = double(modalBasis.grid_ids(:));
xyz = double(modalBasis.xyz_basic_m);   % [N_grid x 3], BASIC (x aft, y right, z up)
phiFrd = double(modalBasis.phi_frd);    % [10 x N_grid x 3]
assert(size(xyz, 1) == numel(gridIds) && size(phiFrd, 2) == numel(gridIds), ...
    'Ch5ASE:ModalBasisShape', 'Inconsistent full-grid modal basis dimensions.');

maxAbsY = max(abs(xyz(:, 2)));
tipMaskL = xyz(:, 2) <= -(maxAbsY - spanTol);
tipMaskR = xyz(:, 2) >= (maxAbsY - spanTol);
idxL = find(tipMaskL);
idxR = find(tipMaskR);
assert(~isempty(idxL) && ~isempty(idxR), 'Ch5ASE:TipNodes', 'No outer wingtip nodes found.');

[leL, leR, leErr] = matchExtremePair(xyz, idxL, idxR, 'min', pairTol);
[teL, teR, teErr] = matchExtremePair(xyz, idxL, idxR, 'max', pairTol);

% Use Stage 1 left/right wingroot monitors when symmetric; else pick symmetric root pair.
[rootPhiL, rootPhiR, rootIds, rootXyz, rootSource] = resolveWingroot(modalBasis, xyz, gridIds, phiFrd, pairTol);

phiLeL = squeeze(phiFrd(:, leL, :))'; % 3 x 10 (FRD)
phiLeR = squeeze(phiFrd(:, leR, :))';
phiTeL = squeeze(phiFrd(:, teL, :))';
phiTeR = squeeze(phiFrd(:, teR, :))';

phiMidL = 0.5 * (phiLeL + phiTeL);
phiMidR = 0.5 * (phiLeR + phiTeR);
relMidL = phiMidL - rootPhiL;
relMidR = phiMidR - rootPhiR;

chordL = xyz(teL, 1) - xyz(leL, 1);
chordR = xyz(teR, 1) - xyz(leR, 1);
assert(chordL > 0.1 && chordR > 0.1, 'Ch5ASE:TipChord', 'Degenerate wingtip chord (%.4f, %.4f m).', chordL, chordR);

% Positive nose-up elastic twist: in FRD (+z down), TE down minus LE down is
% positive nose-up twist (d_theta = (w_TE_FRD - w_LE_FRD) / chord).
twistModalL = (phiTeL(3, :) - phiLeL(3, :)) / chordL;
twistModalR = (phiTeR(3, :) - phiLeR(3, :)) / chordR;

% Upward vertical deflection in m (+up = -FRD_z).
upBendL = -relMidL(3, :);
upBendR = -relMidR(3, :);

monitors = struct( ...
    'source', "FULL_GRID_SYMMETRIC_LE_TE", ...
    'rootSource', string(rootSource), ...
    'maxAbsY_m', maxAbsY, ...
    'leftTipLeGridId', gridIds(leL), 'rightTipLeGridId', gridIds(leR), ...
    'leftTipTeGridId', gridIds(teL), 'rightTipTeGridId', gridIds(teR), ...
    'leftTipLeXyzBasic_m', xyz(leL, :), 'rightTipLeXyzBasic_m', xyz(leR, :), ...
    'leftTipTeXyzBasic_m', xyz(teL, :), 'rightTipTeXyzBasic_m', xyz(teR, :), ...
    'lePairSymmetryError_m', leErr, 'tePairSymmetryError_m', teErr, ...
    'leftTipChord_m', chordL, 'rightTipChord_m', chordR, ...
    'rootGridIds', rootIds, 'rootXyzBasic_m', rootXyz, ...
    'leftRelPhiFrd', relMidL, 'rightRelPhiFrd', relMidR, ...
    'leftUpwardModal_m', upBendL, 'rightUpwardModal_m', upBendR, ...
    'leftTwistModal_rad', twistModalL, 'rightTwistModal_rad', twistModalR);
end

function [iL, iR, symErr] = matchExtremePair(xyz, idxL, idxR, mode, pairTol)
if strcmp(mode, 'min')
    [~, orderL] = sort(xyz(idxL, 1), 'ascend');
else
    [~, orderL] = sort(xyz(idxL, 1), 'descend');
end
bestErr = inf;
iL = idxL(orderL(1));
iR = idxR(1);
maxSearch = min(numel(orderL), 40);
for k = 1:maxSearch
    candL = idxL(orderL(k));
    pL = xyz(candL, :);
    mirror = [pL(1), -pL(2), pL(3)];
    dists = vecnorm(xyz(idxR, :) - mirror, 2, 2);
    [dMin, jMin] = min(dists);
    if dMin < bestErr
        bestErr = dMin;
        iL = candL;
        iR = idxR(jMin);
    end
    if bestErr <= pairTol
        break;
    end
end
symErr = bestErr;
assert(symErr <= max(pairTol, 0.25), 'Ch5ASE:TipSymmetry', ...
    'Failed to pair symmetric wingtip %s nodes (min error %.4f m).', mode, symErr);
end

function [phiL, phiR, ids, rXyz, source] = resolveWingroot(mb, xyz, gridIds, phiFrd, pairTol)
if isfield(mb, 'monitor_names') && isfield(mb, 'monitor_phi_frd') && isfield(mb, 'monitor_xyz_basic_m')
    names = ch5_ase_strlist(mb.monitor_names);
    iL = find(strtrim(names) == "left_wingroot", 1);
    iR = find(strtrim(names) == "right_wingroot", 1);
    if ~isempty(iL) && ~isempty(iR)
        pL = double(mb.monitor_xyz_basic_m(iL, :));
        pR = double(mb.monitor_xyz_basic_m(iR, :));
        if norm([pL(1) - pR(1), pL(2) + pR(2), pL(3) - pR(3)]) <= max(pairTol, 0.25)
            phiL = squeeze(double(mb.monitor_phi_frd(:, iL, :)))';
            phiR = squeeze(double(mb.monitor_phi_frd(:, iR, :)))';
            ids = double([mb.monitor_grid_ids(iL), mb.monitor_grid_ids(iR)]);
            rXyz = [pL; pR];
            source = "STAGE1_WINGROOT_MONITORS";
            return;
        end
    end
end
% Fallback: symmetric root nodes near y = +-1.6 m, mid-wing x.
targetY = 1.6;
maskL = abs(xyz(:, 2) + targetY) < 0.25 & xyz(:, 1) > 15 & xyz(:, 1) < 25;
maskR = abs(xyz(:, 2) - targetY) < 0.25 & xyz(:, 1) > 15 & xyz(:, 1) < 25;
idxL = find(maskL); idxR = find(maskR);
[iL, iR] = matchExtremePair(xyz, idxL, idxR, 'min', pairTol);
phiL = squeeze(phiFrd(:, iL, :))';
phiR = squeeze(phiFrd(:, iR, :))';
ids = [gridIds(iL), gridIds(iR)];
rXyz = [xyz(iL, :); xyz(iR, :)];
source = "FALLBACK_SYMMETRIC_ROOT";
end

function monitors = fallbackFromMonitorSubset(mb)
% Used only by synthetic unit tests that supply pre-projected monitor arrays.
names = ch5_ase_strlist(mb.monitor_names);
iTipL = find(strtrim(names) == "left_wingtip", 1);
iTipR = find(strtrim(names) == "right_wingtip", 1);
rel = double(mb.wingtip_relative_phi_frd); % [10 x 2 x 3]
relL = squeeze(rel(:, 1, :))';
relR = squeeze(rel(:, 2, :))';
monitors = struct( ...
    'source', "SYNTHETIC_MONITOR_SUBSET", ...
    'rootSource', "STAGE1_WINGROOT_MONITORS", ...
    'maxAbsY_m', max(abs(double(mb.monitor_xyz_basic_m([iTipL iTipR], 2)))), ...
    'leftTipLeGridId', double(mb.monitor_grid_ids(iTipL)), ...
    'rightTipLeGridId', double(mb.monitor_grid_ids(iTipR)), ...
    'leftTipTeGridId', double(mb.monitor_grid_ids(iTipL)), ...
    'rightTipTeGridId', double(mb.monitor_grid_ids(iTipR)), ...
    'leftTipLeXyzBasic_m', double(mb.monitor_xyz_basic_m(iTipL, :)), ...
    'rightTipLeXyzBasic_m', double(mb.monitor_xyz_basic_m(iTipR, :)), ...
    'leftTipTeXyzBasic_m', double(mb.monitor_xyz_basic_m(iTipL, :)), ...
    'rightTipTeXyzBasic_m', double(mb.monitor_xyz_basic_m(iTipR, :)), ...
    'lePairSymmetryError_m', 0, 'tePairSymmetryError_m', 0, ...
    'leftTipChord_m', NaN, 'rightTipChord_m', NaN, ...
    'rootGridIds', [NaN NaN], 'rootXyzBasic_m', zeros(2, 3), ...
    'leftRelPhiFrd', relL, 'rightRelPhiFrd', relR, ...
    'leftUpwardModal_m', -relL(3, :), 'rightUpwardModal_m', -relR(3, :), ...
    'leftTwistModal_rad', zeros(1, size(relL, 2)), ...
    'rightTwistModal_rad', zeros(1, size(relR, 2)));
end
