function [inside, signedDist, xmProj] = ch4_check_hull(hull, xm, tol)
%CH4_CHECK_HULL Vectorized convex-hull containment and optional radial projection.
% Returns logical inside (N x 1), signedDist <= 0 inside (N x 1), and
% optional xmProj (N x 3) pulling outside points radially inside the hull.
if nargin < 3 || isempty(tol), tol = 1e-9; end
validateattributes(xm, {'double'}, {'2d', 'ncols', 3, 'real', 'finite'});

u = 2.0 .* (xm - hull.morph_lo) ./ (hull.morph_hi - hull.morph_lo) - 1.0;
signedDist = max(u * hull.normals' - hull.offsets', [], 2);
inside = signedDist <= tol;

if nargout >= 3
    xmProj = xm;
    outIdx = find(~inside);
    if ~isempty(outIdx)
        c = hull.centroid_u;
        slack = hull.offsets' - c * hull.normals';
        for ii = 1:numel(outIdx)
            r = outIdx(ii);
            ray = u(r, :) - c;
            denom = ray * hull.normals';
            pos = denom > 1e-12;
            if any(pos)
                tStar = min(slack(pos) ./ denom(pos));
                tStar = max(0.0, min(1.0, (1.0 - 1e-4) * tStar));
                uProj = c + tStar * ray;
            else
                uProj = c;
            end
            xmProj(r, :) = hull.morph_lo + 0.5 .* (uProj + 1.0) .* (hull.morph_hi - hull.morph_lo);
        end
    end
end
end
