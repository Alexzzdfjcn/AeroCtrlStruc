function [P,L,E,S] = open_ase5_baseline()
%OPEN_ASE5_BASELINE Load the checked native data and open the nominal ASE model.
% This function does not submit Nastran or perform a new aerodynamic solve.
[P,L,E,S]=ase5_hybrid_parameters();folder=fileparts(mfilename('fullpath'));
mdl='MAX37B_Locked0_ASE_Ma4';open_system(fullfile(folder,[mdl '.slx']));
w=get_param(mdl,'ModelWorkspace');w.assignin('P',P);w.assignin('L',L);w.assignin('E',E);
open_system(fullfile(folder,'MAX37B_ASE_Actuator.slx'));
aw=get_param('MAX37B_ASE_Actuator','ModelWorkspace');aw.assignin('A5',E.actuator);
aw.assignin('A5rateLimit',E.actuator.rateLimit);aw.assignin('A5positionLimit',E.actuator.positionLimit);
open_system(mdl);
end
