function p = rtmb_paths
%RTMB_PATHS Isolated outputs and read-only Chapter 3 dynamics/surrogate cache.
p.project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
addpath(fullfile(p.project,'matlab','rt_morph_coopt'));
addpath(fullfile(p.project,'matlab','rigid6dof'));
p.output=fullfile(p.project,'output','MA37B_RT_Morph_Knee_backsubstitution','results_analysis');
p.source=fullfile(p.project,'output','MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt','results_analysis');
p.adopted=jsondecode(fileread(fullfile(p.source,'chapter3_rt_adopted_morph_strategies.json')));
cached=load(fullfile(p.source,'rtm_surrogates.mat'),'model'); p.model=cached.model;
p.mass=readtable(fullfile(p.output,'structure_mass_properties.csv'),VariableNamingRule='preserve');
end
