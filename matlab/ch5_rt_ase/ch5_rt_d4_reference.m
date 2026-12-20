function references = ch5_rt_d4_reference(configPath, shapeName, options)
%CH5_RT_D4_REFERENCE Own hardware, exact calibrated rigid aero and multistart trim.
arguments
    configPath (1,1) string
    shapeName (1,1) string
    options.RequireModal (1,1) logical = true
end
info = dir(configPath);
assert(isscalar(info));
configPath = string(fullfile(info.folder, info.name));
config = jsondecode(fileread(configPath));
assert(~isempty(regexp(shapeName, '^(M00_ref|M\d{2}|PF_D_star|PM_D_star_Ma(0p6|1p4|4p0|8p0|12p0)|BND_\w+)$', 'once')));
root = fullfile(fileparts(configPath), 'output/MA37B_RT_Ch5_ASE');
lock = jsondecode(fileread(fullfile(root, 'm3_hardware_screening/results_analysis/selected_d3_hardware.json')));
assert(string(lock.selected_candidate) == "D3_04" && isequal(lock.x_s_D_star(:)', [1.0543 .5186 1.0091 1.5]) && lock.x_w_D_star_m == 8.457);
folder = fullfile(root, 'm4_morph_coopt', shapeName);
analysis = fullfile(folder, 'results_analysis');
meta = jsondecode(fileread(fullfile(folder, 'shape_metadata.json')));
hardware = jsondecode(fileread(fullfile(folder, 'hardware_mass_properties.json')));
assert(all(meta.x_m(:)' >= [-40 -15 0]) && all(meta.x_m(:)' <= [40 15 2500]));
assert(isequal(hardware.x_s(:), lock.x_s_D_star(:)) && hardware.x_w_m == lock.x_w_D_star_m);
handoff = jsondecode(fileread(config.handoff));
seed = handoff.strategies.M00_ref_on_S.per_mach;
entries = ch5_rt_build_reference(config, Hardware=hardware, SeedEntries=seed, X_m=meta.x_m(:)', ...
    AeroSource="surrogate", TrimMode="multistart", StaticOverlay="ch4_surrogate", ...
    RequireReferenceLD=true, ...
    RequireModal=options.RequireModal, ModalBasisPath=string(fullfile(analysis, 'modal_basis.mat')), ...
    NativeErrorMessage="Own basis must pass.", ...
    MassErrorMessage="Own modal and hardware mass contracts differ.");
references = cell(1, 5);
records = cell(1, 5);
for k = 1:5
    e = entries{k};
    references{k} = struct('case_name', shapeName, 'mach', e.mach, 'x_m', meta.x_m, 'machs', meta.machs, ...
        'rigid', e.rigid, 'weights', e.seed.weights(:)', 'K', e.seed.K_3_by_8, 'condition', e.condition, ...
        'static_P', e.static_P, 'static_metrics', e.static_metrics, 'eta_delta', e.eta_delta, ...
        'K_A_mach', e.K_A_mach, 'L_over_D', e.L_over_D);
    records{k} = struct('mach', e.mach, 'trim_alpha_deg', rad2deg(e.trim.x(1)), 'trim_deg', rad2deg(e.trim.u(:))', ...
        'trim_residual', e.trim.rhs_residual, 'aero_origin_basic_m', e.origin, 'cg_basic_m', e.cg_basic_m, ...
        'sref_m2', e.reference(1), 'cref_m', e.reference(2), 'bref_m', e.reference(3), ...
        'CL_alpha', e.CL_alpha, 'CL_de', e.CL_de, 'K_A_mach', e.K_A_mach, 'L_over_D', e.L_over_D, ...
        'eta_delta', e.eta_delta, 'eta_source', e.eta_source, 'static_metrics', e.static_metrics);
end
if ~isfolder(analysis), mkdir(analysis); end
fid = fopen(fullfile(analysis, 'hardware_rigid_reference.json'), 'w', 'n', 'UTF-8');
assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(records, PrettyPrint=true));
end
