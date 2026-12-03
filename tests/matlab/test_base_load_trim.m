function tests = test_base_load_trim
%TEST_BASE_LOAD_TRIM Analytic lift-load and pitch-balance regression fixtures.
tests=functiontests(localfunctions);
end

function testKnownLoadAndPitchEquilibrium(t)
[row,options]=fixture(); result=base_load_trim(row,options);
verifyEqual(t,result.status,"LIFT_AND_PITCH_BALANCED");
verifyEqual(t,result.alpha_deg,rad2deg(.1),'AbsTol',1e-10);
verifyEqual(t,result.elevator_deg,rad2deg(.02),'AbsTol',1e-10);
verifyEqual(t,result.lift_N,.89*100*9.80665,'AbsTol',1e-8);
verifyLessThan(t,abs(result.Cm),1e-12);
end

function testLoadFactorChangesSolvedCondition(t)
[row,options]=fixture(); first=base_load_trim(row,options);
row.n_z=.75; second=base_load_trim(row,options);
verifyEqual(t,second.lift_N,.75*100*9.80665,'AbsTol',1e-8);
verifyGreaterThan(t,abs(second.alpha_deg-first.alpha_deg),1);
verifyGreaterThan(t,abs(second.elevator_deg-first.elevator_deg),.1);
end

function testFixedAlphaComparisonDoesNotClaimLiftBalance(t)
[row,options]=fixture(); row.CZ_delta_e=-.5;
result=base_load_trim(row,options);
verifyEqual(t,result.fixed_alpha_elevator_deg,rad2deg(.02),'AbsTol',1e-12);
verifyGreaterThan(t,abs(result.fixed_alpha_load_ratio-row.n_z),1e-3);
verifyLessThan(t,abs(result.scaled_lift_residual),1e-12);
verifyGreaterThan(t,abs(result.alpha_deg-rad2deg(row.('alpha0 (rad)'))),1e-3);
end

function testOutOfLimitRequiredDeflectionIsRetained(t)
[row,options]=fixture(); row.Cm0=.5*deg2rad(40);
result=base_load_trim(row,options);
verifyEqual(t,result.elevator_deg,40,'AbsTol',1e-10);
verifyGreaterThan(t,abs(result.elevator_deg),30);
end

function testMissingPitchAuthorityHasExplicitStatus(t)
[row,options]=fixture(); row.Cm_delta_e=0;
result=base_load_trim(row,options);
verifyEqual(t,result.status,"NO_ELEVATOR_PITCH_AUTHORITY");
verifyTrue(t,isnan(result.elevator_deg));
end

function testUnreachableLiftHasNoInventedRoot(t)
[row,options]=fixture(); row.CX0=0; row.CX_alpha=0;
row.CZ0=0; row.CZ_alpha=0; row.CZ_delta_e=0;
result=base_load_trim(row,options);
verifyEqual(t,result.status,"NO_ALPHA_ROOT");
verifyTrue(t,isnan(result.alpha_deg)); verifyEqual(t,result.root_count,0);
end

function [row,options] = fixture()
names={'mass (kg)','Sref (m2)','Cref (m)','q (Pa)','alpha0 (rad)', ...
    'n_z','CX0','CX_alpha','CX_delta_e','CZ0','CZ_alpha','CZ_delta_e', ...
    'Cm0','Cm_alpha','Cm_delta_e'};
row=array2table([100,1,2,100*9.80665,.1,.89,0,0,0,-.89/cos(.1),-4,0,.01,-.2,-.5], ...
    'VariableNames',names);
options=struct('pitch_authority_tolerance',1e-10,'alpha_search_bounds_deg',[-89 89], ...
    'trim_residual_tolerance',1e-8);
end
