function setup_aeroctrlstruc()
%SETUP_AEROCTRLSTRUC Add the public MATLAB modules without results or tests.
% Run after adding this file's folder to the MATLAB path. Existing module-only
% addpath calls remain supported; private folders resolve through their owner.
folder = fileparts(mfilename('fullpath'));
addpath(folder,fullfile(folder,'ase_performance'),fullfile(folder,'sixdof'), ...
    fullfile(folder,'rigid6dof'),fullfile(folder,'ase_5s5a'), ...
    fullfile(folder,'ma37b_multifidelity'));
end
