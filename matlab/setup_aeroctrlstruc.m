function setup_aeroctrlstruc()
%SETUP_AEROCTRLSTRUC Add the active MA37B_RT MATLAB modules without results or tests.
% Run after adding this file's folder to the MATLAB path. Existing module-only
% addpath calls remain supported; private folders resolve through their owner.
folder = fileparts(mfilename('fullpath'));
addpath(folder,fullfile(folder,'rt_base_opt'),fullfile(folder,'rt_morph_coopt'), ...
    fullfile(folder,'rt_morph_backsub'),fullfile(folder,'ch4_static'), ...
    fullfile(folder,'ch5_rt_ase'),fullfile(folder,'rigid6dof'), ...
    fullfile(folder,'ma37b_multifidelity'));
end
