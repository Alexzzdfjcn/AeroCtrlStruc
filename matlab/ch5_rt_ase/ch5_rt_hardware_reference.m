function references = ch5_rt_hardware_reference(configPath, candidateId, options)
%CH5_RT_HARDWARE_REFERENCE Exact rigid aero transfer and trim for D3 hardware.
arguments
    configPath (1,1) string
    candidateId (1,1) string
    options.Geom (1,1) string {mustBeMember(options.Geom,["M00","PF_S_star"])} = "M00"
end
if ~isfile(configPath)
    error('Ch5RT:Config', 'Missing configuration file.');
end
info = dir(configPath);
assert(isscalar(info));
configPath = string(fullfile(info.folder, info.name));
config = jsondecode(fileread(configPath));
root = fileparts(configPath);
if isfield(config, 'm3_output_dir')
    output = fullfile(root, config.m3_output_dir);
else
    output = fullfile(root, 'output/MA37B_RT_Ch5_ASE/m3_hardware_screening');
end
assert(any(candidateId == compose("D3_%02d", 1:10)), 'Ch5RT:Hardware', 'Unknown candidate.');
caseName = candidateId;
if options.Geom == "PF_S_star"
    caseName = candidateId + "_PF_S_star";
end
folder = fullfile(output, caseName);
hardware = jsondecode(fileread(fullfile(folder, 'hardware_mass_properties.json')));
assert(string(hardware.geom) == options.Geom && string(hardware.candidate_id) == candidateId);
handoff = jsondecode(fileread(config.handoff));
basisPath = string(fullfile(folder, 'results_analysis/modal_basis.mat'));
if options.Geom == "M00"
    inherited = handoff.strategies.M00_ref_on_S.per_mach;
    entries = ch5_rt_build_reference(config, Hardware=hardware, SeedEntries=inherited, X_m=[0 0 0], ...
        AeroSource="surrogate", TrimMode="single", StaticOverlay="none", ...
        RequireModal=true, ModalBasisPath=basisPath, ...
        NativeErrorMessage="Own modal basis and WRBM must pass.", ...
        MassErrorMessage="Hardware truth and modal packet disagree.");
else
    native = jsondecode(fileread(fullfile(config.ch4_root, ...
        'output/MA37B_RT_Ch4_Static_Aeroelastic/step9_aero_backsub/results_analysis/step9_stage_b_matlab_input.json')));
    inherited = handoff.strategies.P_F_S_star_knee.per_mach;
    entries = ch5_rt_build_reference(config, Hardware=hardware, SeedEntries=inherited, ...
        AeroSource="native_fluent", NativeCases=native.cases, NativeConfigName="PF_S_star", ...
        TrimMode="single", StaticOverlay="none", ...
        RequireModal=true, ModalBasisPath=basisPath, ...
        NativeErrorMessage="Own modal basis and WRBM must pass.", ...
        MassErrorMessage="Hardware truth and modal packet disagree.");
end
references = cell(1, 5);
records = cell(1, 5);
for k = 1:5
    e = entries{k};
    references{k} = struct('case_name', caseName, 'candidate_id', candidateId, 'geom', options.Geom, 'mach', e.mach, ...
        'rigid', e.rigid, 'weights', e.seed.weights(:)', 'K', e.seed.K_3_by_8, ...
        'condition', e.condition, 'static_P', e.static_P, 'static_metrics', e.static_metrics, 'eta_delta', [1 1 1]);
    records{k} = struct('mach', e.mach, 'trim_alpha_deg', rad2deg(e.trim.x(1)), 'trim_deg', rad2deg(e.trim.u), ...
        'trim_residual', e.trim.rhs_residual, 'aero_origin_basic_m', e.origin, 'cg_basic_m', e.cg_basic_m, ...
        'SM', e.static_metrics.SM, 'Cn_beta_dyn', e.static_metrics.Cn_beta_dyn, 'LCDP', e.static_metrics.LCDP);
end
fid = fopen(fullfile(folder, 'results_analysis/hardware_rigid_reference.json'), 'w', 'n', 'UTF-8');
assert(fid >= 0);
cleanup = onCleanup(@() fclose(fid));
fprintf(fid, '%s\n', jsonencode(records, PrettyPrint=true));
end
