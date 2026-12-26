function hull = ch4_build_hull(surr, ch3Model, source)
%CH4_BUILD_HULL Build normalized 3D morphing convex hull half-space model.
% source: "surr_61" (default, 61-config morph DOE in surr.Um61) or
% "ch3_all" (all samples in ch3Model.data.u).
if nargin < 3 || isempty(source), source = "surr_61"; end
source = string(source);
if source == "surr_61"
    if isfield(surr, 'Um61') && ~isempty(surr.Um61)
        U = double(surr.Um61);
    else
        U = double(ch3Model.data.u(1:min(61, size(ch3Model.data.u, 1)), :));
    end
elseif source == "ch3_all"
    U = double(ch3Model.data.u);
else
    error('Ch4:HullSource', 'Unsupported convex_hull_source: %s', source);
end
validateattributes(U, {'double'}, {'2d', 'ncols', 3, 'real', 'finite'});
assert(size(U, 1) >= 4, 'Ch4:HullSites', 'At least 4 non-coplanar sites are required.');

if isfield(surr, 'morph_lo') && isfield(surr, 'morph_hi')
    lo = double(reshape(surr.morph_lo, 1, 3));
    hi = double(reshape(surr.morph_hi, 1, 3));
else
    lo = double(reshape(ch3Model.data.lower, 1, 3));
    hi = double(reshape(ch3Model.data.upper, 1, 3));
end

K = convhulln(U);
c = mean(U, 1);
nFacets = size(K, 1);
normals = zeros(nFacets, 3);
offsets = zeros(nFacets, 1);
keep = false(nFacets, 1);
for f = 1:nFacets
    v1 = U(K(f, 1), :);
    v2 = U(K(f, 2), :);
    v3 = U(K(f, 3), :);
    nVec = cross(v2 - v1, v3 - v1);
    nrm = norm(nVec);
    if nrm > 1e-12
        nVec = nVec / nrm;
        if dot(nVec, c - v1) > 0
            nVec = -nVec;
        end
        normals(f, :) = nVec;
        offsets(f) = dot(nVec, v1);
        keep(f) = true;
    end
end
normals = normals(keep, :);
offsets = offsets(keep);
DT = delaunayTriangulation(U);

hull = struct( ...
    'source', source, ...
    'n_sites', size(U, 1), ...
    'sites_u', U, ...
    'sites_xm', lo + 0.5 .* (U + 1.0) .* (hi - lo), ...
    'centroid_u', c, ...
    'morph_lo', lo, ...
    'morph_hi', hi, ...
    'normals', normals, ...
    'offsets', offsets, ...
    'DT', DT ...
);
end
