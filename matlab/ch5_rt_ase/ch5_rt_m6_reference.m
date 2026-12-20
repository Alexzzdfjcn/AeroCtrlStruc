function references = ch5_rt_m6_reference(configPath, m6Dir, shapeName, options)
%CH5_RT_M6_REFERENCE Exact rigid aero transfer and trim for m6 symmetric D3_04 shapes.
arguments
    configPath (1,1) string
    m6Dir (1,1) string
    shapeName (1,1) string
    options.RequireModal (1,1) logical = true
end
info = dir(configPath);
assert(isscalar(info));
configPath = string(fullfile(info.folder, info.name));
config = jsondecode(fileread(configPath));
assert(~isempty(regexp(shapeName, '^(PF_D_star|PM_D_star_Ma(0p6|1p4|4p0|8p0|12p0))$', 'once')));
folder = fullfile(m6Dir, shapeName);
analysis = fullfile(folder, 'results_analysis');
meta = jsondecode(fileread(fullfile(folder, 'shape_metadata.json')));
hardware = jsondecode(fileread(fullfile(folder, 'hardware_mass_properties.json')));
handoff = jsondecode(fileread(config.handoff));
seed = handoff.strategies.M00_ref_on_S.per_mach;
entries = ch5_rt_build_reference(config, Hardware=hardware, SeedEntries=seed, X_m=meta.x_m(:)', ...
    AeroSource="surrogate", TrimMode="multistart", StaticOverlay="ch4_surrogate", ...
    RequireReferenceLD=true, ...
    RequireModal=options.RequireModal, ModalBasisPath=string(fullfile(analysis, 'modal_basis.mat')), ...
    NativeErrorMessage="Own symmetric modal basis and WRBM must pass.", ...
    MassErrorMessage="Symmetric modal and hardware mass contracts differ.", ...
    ValidateScratch=false);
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
        'eta_delta', e.eta_delta, 'eta_source', e.eta_source, ...
        'rigid_moment_per_ctrl_Nm_rad', e.rigid.I * e.linear.B(3:5, :), 'static_metrics', e.static_metrics);
end
if ~isfolder(analysis), mkdir(analysis); end
fid = fopen(fullfile(analysis, 'hardware_rigid_reference.json'), 'w', 'n', 'UTF-8');
assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(records, PrettyPrint=true));
end
