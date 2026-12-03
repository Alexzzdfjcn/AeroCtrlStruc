function summary = morph_screening_json_summary(summary)
%MORPH_SCREENING_JSON_SUMMARY Preserve the two numeric matrices as JSON-safe fields.
replay=summary.old_2B_hardware_replay;
errors=replay.errors_by_Mach;
assert(isequal(size(errors),[5 numel(replay.metric_names)]), ...
    'Morph:ReplayJsonShape','Expected five Mach rows and one value per metric.');
replay.errors_by_Mach=struct('Mach',num2cell([.6;1.4;4;8;12]), ...
    'metric_errors',num2cell(errors,2));
summary.old_2B_hardware_replay=replay;
I=summary.stage3A_minus_stage2B_bare_inertia_FRD_kg_m2;
assert(isequal(size(I),[3 3]) && all(isfinite(I),'all') && norm(I-I','inf')<1e-8, ...
    'Morph:InertiaJsonShape','Expected a finite symmetric FRD inertia difference.');
summary.stage3A_minus_stage2B_bare_inertia_FRD_kg_m2=struct( ...
    'Ixx',I(1,1),'Iyy',I(2,2),'Izz',I(3,3),'Ixy',I(1,2),'Ixz',I(1,3),'Iyz',I(2,3));
end
