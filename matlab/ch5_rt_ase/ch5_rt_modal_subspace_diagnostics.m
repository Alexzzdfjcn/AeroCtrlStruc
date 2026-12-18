function diag = ch5_rt_modal_subspace_diagnostics(cl, options)
%CH5_RT_MODAL_SUBSPACE_DIAGNOSTICS Dual-metric modal tracking: single-basis MAC vs cluster subspace & closed-vs-open MAC.
arguments
    cl (1,1) struct
    options.ClusterRelTol (1,1) double {mustBePositive} = 0.01
end
model = cl.model;
freq = model.frequency_Hz(:);
nModes = numel(freq);
assert(nModes >= 1);

[openShapes, openPoles, openMacMat, openAssign] = extract_and_assign( ...
    model.A, model.idx.eta, freq, model.idx.gust);
[closedShapes, closedPoles, closedMacMat, closedAssign] = extract_and_assign( ...
    cl.A, model.idx.eta, freq, model.idx.gust);

% Build frequency clusters by transitive closure on structural modal frequencies.
fSorted = sort(freq);
[~, sortIdx] = sort(freq);
clusterSorted = ones(nModes, 1);
for i = 2:nModes
    if (fSorted(i) - fSorted(i-1)) / max(fSorted(i-1), realmin) < options.ClusterRelTol
        clusterSorted(i) = clusterSorted(i-1);
    else
        clusterSorted(i) = clusterSorted(i-1) + 1;
    end
end
clusterId = zeros(nModes, 1);
clusterId(sortIdx) = clusterSorted;

subOpen = zeros(nModes, 1);
subClosed = zeros(nModes, 1);
singleOpen = zeros(nModes, 1);
singleClosed = zeros(nModes, 1);
for i = 1:nModes
    members = find(clusterId == clusterId(i));
    vO = openShapes(:, openAssign(i));
    vC = closedShapes(:, closedAssign(i));
    singleOpen(i) = openMacMat(i, openAssign(i));
    singleClosed(i) = closedMacMat(i, closedAssign(i));
    subOpen(i) = sum(abs(vO(members)).^2) / max(sum(abs(vO).^2), realmin);
    subClosed(i) = sum(abs(vC(members)).^2) / max(sum(abs(vC).^2), realmin);
end

% Direct closed-loop vs open-loop 12-DOF elastic eigenvector MAC.
psiO = openShapes(:, openAssign);
psiC = closedShapes(:, closedAssign);
wO = abs(imag(openPoles(openAssign)));
wC = abs(imag(closedPoles(closedAssign)));
normO = max(sum(abs(psiO).^2, 1), realmin);
normC = max(sum(abs(psiC).^2, 1), realmin);
clOlMacMat = abs(psiO' * psiC).^2 ./ (normO(:) * normC(:)');
freqCost = 0.02 * abs(log(max(wC(:)', realmin) ./ max(wO(:), realmin)));
clOlAssign = assign_min(1 - clOlMacMat + freqCost);
clOlMac = zeros(nModes, 1);
for i = 1:nModes
    clOlMac(i) = clOlMacMat(i, clOlAssign(i));
end

nClusters = max(clusterId);
clusters = cell(1, 0);
for cid = 1:nClusters
    members = find(clusterId == cid);
    if numel(members) > 1
        clusters{end+1} = struct('cluster_id', cid, 'mode_indices', members(:)', ...
            'frequencies_Hz', freq(members(:))', 'span_Hz', max(freq(members)) - min(freq(members))); %#ok<AGROW>
    end
end

diag = struct( ...
    'cluster_rel_tol', options.ClusterRelTol, ...
    'cluster_id', clusterId(:)', ...
    'degenerate_clusters', {clusters}, ...
    'single_open_mac', singleOpen(:)', ...
    'single_closed_mac', singleClosed(:)', ...
    'min_single_open_mac', min(singleOpen), ...
    'min_single_closed_mac', min(singleClosed), ...
    'subspace_open_mac', subOpen(:)', ...
    'subspace_closed_mac', subClosed(:)', ...
    'min_subspace_open_mac', min(subOpen), ...
    'min_subspace_closed_mac', min(subClosed), ...
    'cl_ol_mac', clOlMac(:)', ...
    'min_cl_ol_mac', min(clOlMac), ...
    'single_basis_tracking_pass', min([singleOpen; singleClosed]) >= 0.8, ...
    'physical_subspace_tracking_pass', min([subOpen; subClosed; clOlMac]) >= 0.8);
end

function [shapes, poles, macMat, assignment] = extract_and_assign(A, etaIndex, freq, gustIndex)
keep = setdiff(1:size(A,1), gustIndex);
[reduced, values] = eig(A(keep, keep));
vectors = zeros(size(A,1), size(reduced,2));
vectors(keep, :) = reduced;
allPoles = diag(values);
positive = find(imag(allPoles) > 1e-6);
poles = allPoles(positive);
shapes = vectors(etaIndex, positive);
macMat = abs(shapes).^2 ./ max(sum(abs(shapes).^2, 1), realmin);
cost = 1 - macMat + 0.02 * abs(log(abs(imag(poles)).' ./ (2*pi*freq)));
assignment = assign_min(cost);
end

function assignment = assign_min(cost)
[n, m] = size(cost);
u = zeros(n, 1);
v = zeros(m+1, 1);
p = zeros(m+1, 1);
way = zeros(m+1, 1);
for i = 1:n
    p(1) = i;
    j0 = 1;
    minv = inf(m+1, 1);
    used = false(m+1, 1);
    while true
        used(j0) = true;
        i0 = p(j0);
        delta = inf;
        j1 = 0;
        for j = 2:m+1
            if ~used(j)
                cur = cost(i0, j-1) - u(i0) - v(j);
                if cur < minv(j)
                    minv(j) = cur;
                    way(j) = j0;
                end
                if minv(j) < delta
                    delta = minv(j);
                    j1 = j;
                end
            end
        end
        for j = 1:m+1
            if used(j)
                u(p(j)) = u(p(j)) + delta;
                v(j) = v(j) - delta;
            else
                minv(j) = minv(j) - delta;
            end
        end
        j0 = j1;
        if p(j0) == 0
            break
        end
    end
    while true
        j1 = way(j0);
        p(j0) = p(j1);
        j0 = j1;
        if j0 == 1
            break
        end
    end
end
assignment = zeros(n, 1);
for j = 2:m+1
    if p(j) > 0
        assignment(p(j)) = j - 1;
    end
end
end
