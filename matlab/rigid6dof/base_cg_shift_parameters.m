function [rowOut, POut, info] = base_cg_shift_parameters(row, P, structMass, spec)
%BASE_CG_SHIFT_PARAMETERS Update mass, CG, inertia tensor and FRD moments.
%   [rowOut, POut, info] = base_cg_shift_parameters(row, P, structMass, spec)
%   supports two modes:
%   - spec.mode = "conm2": adds non-structural concentrated mass(es) at BASIC
%     coordinates spec.xyz_basic_m (N-by-3) with spec.mass_kg (N-by-1) and
%     optional local BASIC inertia spec.inertia_basic_kg_m2 (3-by-3-by-N),
%     applying the parallel-axis theorem from structMass.inertia_body_kg_m2.
%   - spec.mode = "pure_cg_shift": shifts only the moment reference point by
%     spec.delta_xyz_basic_m (3-by-1) while keeping mass and Ibody fixed.

T = diag([-1, 1, -1]);
mStruct = double(structMass.mass_kg);
cgStruct = double(structMass.cg_basic_m(:));
IBodyStruct = double(structMass.inertia_body_kg_m2);
assert(abs(double(P.mass) - mStruct) <= 1e-4 && norm(double(P.cgBasic(:)) - cgStruct) <= 1e-5, ...
    'BaseCG:StructMismatch', 'Supplied P mass/CG must match structMass.');
assert(isequal(size(IBodyStruct), [3 3]) && norm(IBodyStruct - IBodyStruct.', 'fro') < 1e-8 && ...
    all(eig(IBodyStruct) > 0), 'BaseCG:StructInertia', 'Structure inertia must be SPD.');

mode = string(spec.mode);
if mode == "conm2"
    mItems = double(spec.mass_kg(:));
    xyzItems = double(spec.xyz_basic_m);
    assert(~isempty(mItems) && size(xyzItems, 1) == numel(mItems) && size(xyzItems, 2) == 3, ...
        'BaseCG:Conm2Input', 'spec.mass_kg and spec.xyz_basic_m dimensions must align.');
    assert(all(isfinite(mItems) & mItems >= 0) && all(isfinite(xyzItems), 'all'), ...
        'BaseCG:Conm2Finite', 'Non-structural masses and coordinates must be finite and non-negative.');
    mNs = sum(mItems);
    mTot = mStruct + mNs;
    cgTot = (mStruct * cgStruct + (xyzItems.' * mItems)) / mTot;

    IBasicStruct = T.' * IBodyStruct * T;
    dS = cgStruct - cgTot;
    IBasicTot = IBasicStruct + mStruct * (dot(dS, dS) * eye(3) - (dS * dS.'));
    hasLocalI = isfield(spec, 'inertia_basic_kg_m2') && ~isempty(spec.inertia_basic_kg_m2);
    for idx = 1:numel(mItems)
        dI = xyzItems(idx, :).' - cgTot;
        IBasicTot = IBasicTot + mItems(idx) * (dot(dI, dI) * eye(3) - (dI * dI.'));
        if hasLocalI
            if ndims(spec.inertia_basic_kg_m2) == 3
                IBasicTot = IBasicTot + double(spec.inertia_basic_kg_m2(:, :, idx));
            else
                IBasicTot = IBasicTot + double(spec.inertia_basic_kg_m2);
            end
        end
    end
    IBodyTot = 0.5 * (T * IBasicTot * T.' + (T * IBasicTot * T.').');
elseif mode == "pure_cg_shift"
    dCg = double(spec.delta_xyz_basic_m(:));
    assert(numel(dCg) == 3 && all(isfinite(dCg)), 'BaseCG:PureShiftInput', 'delta_xyz_basic_m must be 3x1 finite.');
    mNs = 0;
    mTot = mStruct;
    cgTot = cgStruct + dCg;
    IBodyTot = IBodyStruct;
else
    error('BaseCG:UnsupportedMode', 'Unsupported mode: %s', mode);
end

assert(norm(IBodyTot - IBodyTot.', 'fro') < 1e-8 && all(eig(IBodyTot) > 0), ...
    'BaseCG:TotalInertia', 'Total CG inertia tensor must be symmetric positive definite.');

deltaCgBasic = cgTot - cgStruct; % new CG minus old CG in BASIC
dx = deltaCgBasic(1);
dy = deltaCgBasic(2);
dz = deltaCgBasic(3);

rowOut = row;
rowOut.('mass (kg)') = mTot;
rowOut.('Xref_A (m)') = cgTot(1);
rowOut.('Yref_A (m)') = cgTot(2);
rowOut.('Zref_A (m)') = cgTot(3);

Bref = double(row.('Bref (m)'));
Cref = double(row.('Cref (m)'));

% Longitudinal moments: M_new = M_old + cross(arm_FRD, F_FRD), arm_FRD = T*(r_old - r_new) = [dx; -dy; dz]
rowOut.Cm0 = row.Cm0 + (dz * row.CX0 - dx * row.CZ0) / Cref;
rowOut.Cm_alpha = row.Cm_alpha + (dz * row.CX_alpha - dx * row.CZ_alpha) / Cref;
rowOut.Cm_delta_e = row.Cm_delta_e + (dz * row.CX_delta_e - dx * row.CZ_delta_e) / Cref;

% Lateral-directional moments (zero symmetric baseline CX/CZ contribution on beta/da derivatives)
rowOut.Cl_beta = row.Cl_beta + (-dz * row.CY_beta) / Bref;
rowOut.Cl_delta_a = row.Cl_delta_a + (-dz * row.CY_delta_a) / Bref;
rowOut.Cn_beta = row.Cn_beta + (dx * row.CY_beta) / Bref;
rowOut.Cn_delta_a = row.Cn_delta_a + (dx * row.CY_delta_a) / Bref;

POut = P;
POut.mass = mTot;
POut.Ibody = IBodyTot;
POut.cgBasic = cgTot;
POut.refBasic = cgTot;
POut.armBody = zeros(3, 1);
POut.armCross = zeros(3);
POut.gravityNED = [0; 0; mTot * P.g];

POut.angleGain(4, 2) = rowOut.Cl_beta;
POut.angleGain(5, 1) = rowOut.Cm_alpha;
POut.angleGain(6, 2) = rowOut.Cn_beta;

POut.controlGain(4, 2) = rowOut.Cl_delta_a;
POut.controlGain(5, 1) = rowOut.Cm_delta_e;
POut.controlGain(6, 2) = rowOut.Cn_delta_a;

POut.Cref6 = [rowOut.CX0; 0; rowOut.CZ0; 0; rowOut.Cm0; 0];
POut.C0 = POut.Cref6 - POut.angleGain(:, 1) * POut.alphaRef;

% Exact offset in Cl0/Cn0 if dy ~= 0: keep lateral baseline zero only when dy == 0
if abs(dy) > 1e-12
    POut.C0(4) = POut.C0(4) - dy * POut.C0(3) / Bref;
    POut.C0(6) = POut.C0(6) + dy * POut.C0(1) / Bref;
    POut.angleGain(4, 1) = POut.angleGain(4, 1) - dy * POut.angleGain(3, 1) / Bref;
    POut.angleGain(6, 1) = POut.angleGain(6, 1) + dy * POut.angleGain(1, 1) / Bref;
    POut.controlGain(4, 1) = POut.controlGain(4, 1) - dy * POut.controlGain(3, 1) / Bref;
    POut.controlGain(6, 1) = POut.controlGain(6, 1) + dy * POut.controlGain(1, 1) / Bref;
    POut.Cref6 = POut.C0 + POut.angleGain(:, 1) * POut.alphaRef;
end

info = struct( ...
    'mode', mode, ...
    'm_struct_kg', mStruct, ...
    'm_ns_kg', mNs, ...
    'm_total_kg', mTot, ...
    'cg_struct_basic_m', cgStruct, ...
    'cg_total_basic_m', cgTot, ...
    'delta_cg_basic_m', deltaCgBasic, ...
    'I_body_struct', IBodyStruct, ...
    'I_body_total', IBodyTot, ...
    'Izz_Ixx_ratio', IBodyTot(3, 3) / IBodyTot(1, 1));
end
