function o = rtm_options(options)
%RTM_OPTIONS Public options; fixed sources and output are confined to this study.
if nargin==0, options=struct; end
assert(isstruct(options) && isscalar(options));
o=struct('smoke_mode',false,'pf_max_candidates',72,'pm_max_candidates_per_mach',72, ...
    'refine_rounds',2,'static_pool_size',6000,'static_local_starts',4, ...
    'static_local_steps',16,'joint_refine_seeds',3,'verbose',true);
assert(all(ismember(fieldnames(options),fieldnames(o))),'RTM:Option','Unknown option.');
for name=string(fieldnames(options))', o.(name)=options.(name); end
validateattributes(o.smoke_mode,{'logical'},{'scalar'});
validateattributes(o.verbose,{'logical'},{'scalar'});
if o.smoke_mode
    names=["pf_max_candidates","pm_max_candidates_per_mach","refine_rounds", ...
        "static_pool_size","static_local_starts","static_local_steps","joint_refine_seeds"];
    values=[3 3 0 32 1 2 1];
    for j=1:numel(names), if ~isfield(options,names(j)), o.(names(j))=values(j); end, end
end
for name=["pf_max_candidates","pm_max_candidates_per_mach","static_pool_size", ...
        "static_local_starts","static_local_steps","joint_refine_seeds"]
    validateattributes(o.(name),{'double'},{'scalar','integer','positive','finite'});
end
validateattributes(o.refine_rounds,{'double'},{'scalar','integer','nonnegative','finite'});
o.project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
o.output_dir=fullfile(o.project,'output','MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt','results_analysis');
o.source=fullfile(fileparts(o.project),'ModelDesign','Aerodynamic_calculation');
o.low_csv=fullfile(o.source,'MA37B_RT_Morph_DOE_61','results_analysis','rt_morph_61_cbaero_model_coefficients.csv');
o.mass_csv=fullfile(o.source,'MA37B_RT_Morph_DOE_61','results_analysis','structure_mass_properties.csv');
o.high_csv=fullfile(o.source,'MA37B_RT_Morph_DOE_Fluent_5Mach_6states','results_analysis', ...
    'MA37B_RT_Morph_DOE_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv');
o.manifest=fullfile(o.source,'MA37B_RT_Morph_DOE_Fluent_5Mach_6states','cases_manifest.json');
o.baseline=fullfile(o.project,'output','MA37B_RT_Base_knee_backsubstitution','results_analysis','x_b_star_rt.json');
o.dt=.002;
end
