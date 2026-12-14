function cfg = rt_options(options)
%RT_OPTIONS Fixed study settings and the two public execution options.
cfg.project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
cfg.output_dir=fullfile(cfg.project,'output','MA37B_RT_Base_fixed_4d_optimization');
cfg.smoke_mode=false;
allowed=["output_dir","smoke_mode"];
for name=string(fieldnames(options))'
    assert(any(name==allowed),'RT:Option','Unknown option %s.',name);
    cfg.(name)=options.(name);
end
validateattributes(cfg.smoke_mode,{'logical'},{'scalar'});
cfg.output_dir=char(cfg.output_dir);
cfg.source=fullfile(fileparts(cfg.project),'ModelDesign','Aerodynamic_calculation');
cfg.low_csv=fullfile(cfg.source,'MA37B_RT_DOE_Base_61','results_analysis','rt_base_61_cbaero_model_coefficients.csv');
cfg.mass_csv=fullfile(cfg.source,'MA37B_RT_DOE_Base_61','results_analysis','structure_mass_properties.csv');
cfg.high_csv=fullfile(cfg.source,'MA37B_RT_Base_Fluent_5Mach_6states','results_analysis', ...
    'MA37B_RT_Base_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv');
cfg.manifest=fullfile(cfg.source,'MA37B_RT_Base_Fluent_5Mach_6states','cases_manifest.json');
cfg.mach=[.6 1.4 4 8 12]; cfg.height=[5 13 29 44 52]; cfg.nz=[1 1 1 .89 .75];
cfg.names=["CX0","CZ0","Cm0","CX_alpha","CZ_alpha","Cm_alpha", ...
    "CY_beta","Cl_beta","Cn_beta","CX_delta_e","CZ_delta_e","Cm_delta_e", ...
    "CY_delta_a","Cl_delta_a","Cn_delta_a","CX_dr","CY_dr","CZ_dr","Cl_dr","Cm_dr","Cn_dr"];
cfg.lower=[-1000 0 -500 6.839]; cfg.upper=[1000 500 500 13.339];
cfg.seeds=[11 23 37 53 71]; cfg.population_size=80; cfg.generations=49;
cfg.dt=.002; cfg.duration=15;
if cfg.smoke_mode, cfg.seeds=11; cfg.population_size=8; cfg.generations=1; end
end
