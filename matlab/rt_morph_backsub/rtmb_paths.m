function p = rtmb_paths(options)
%RTMB_PATHS Isolated outputs and read-only Chapter 3 dynamics/surrogate cache.
if nargin==0, options=struct; end
assert(isstruct(options) && isscalar(options));
p.project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(p.project,'matlab','rt_morph_coopt'));
addpath(fullfile(p.project,'matlab','rigid6dof'));
p.output=fullfile(p.project,'output','MA37B_RT_Morph_Knee_backsubstitution','results_analysis');
p.source=fullfile(p.project,'output','MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt','results_analysis');
p.allow_limit_cases=false;
if isfield(options,'output_dir'), p.output=char(string(options.output_dir)); end
if isfield(options,'source_dir'), p.source=char(string(options.source_dir)); end
if isfield(options,'allow_limit_cases'), p.allow_limit_cases=logical(options.allow_limit_cases); end
p.mass_csv=fullfile(p.output,'structure_mass_properties.csv');
if isfield(options,'mass_csv'), p.mass_csv=char(string(options.mass_csv)); end
p.adopted=jsondecode(fileread(fullfile(p.source,'chapter3_rt_adopted_morph_strategies.json')));
cached=load(fullfile(p.source,'rtm_surrogates.mat'),'model'); p.model=cached.model;
p.mass=readtable(p.mass_csv,VariableNamingRule='preserve');
end
