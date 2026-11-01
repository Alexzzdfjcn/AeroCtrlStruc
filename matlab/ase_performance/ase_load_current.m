function [model, provenance] = ase_load_current(sourceDirectory)
%ASE_LOAD_CURRENT Read the accepted SI ASE artifact and its physical pole map.
% Python pole indices start at zero; match the index field, never row numbers.
summaryFile = fullfile(sourceDirectory,'analysis_summary.json');
summary = jsondecode(fileread(summaryFile));
data = load(fullfile(sourceDirectory,'ase_state_space.mat'));
assert(summary.ASE_STATE_SPACE_VALIDATED && data.validated && ...
    startsWith(string(summary.ase_status),"ASE_VALIDATED"), ...
    'ASE:UnvalidatedSource','Source ASE has not passed its own numerical checks.');
assert(size(data.A,1)==summary.ase.state_count && ...
    abs(data.dynamic_pressure_pa/summary.flight.dynamic_pressure_pa-1)<1e-12, ...
    'ASE:SourceConsistency','ASE matrices and source condition differ.');
model = struct('A',data.A,'B',data.B,'C',data.C,'D',data.D, ...
    'velocity',summary.flight.velocity_m_s,'dynamicPressure',data.dynamic_pressure_pa, ...
    'basisID',"native_basis:"+string(sourceDirectory),'trackingIndices',1:min(100,size(data.A,1)));
poles = readtable(fullfile(sourceDirectory,'state_space_poles.csv'),'TextType','string','VariableNamingRule','preserve');
comparison = readtable(fullfile(sourceDirectory,'native_pole_comparison.csv'),'TextType','string','VariableNamingRule','preserve');
assert(all(comparison.status=="PASS"),'ASE:SourcePoleMatch','Source pole checks are incomplete.');
reference = complex(zeros(0,1)); kinds = strings(0,1);
for k = 1:height(comparison)
    row = find(poles.index==comparison.state_space_index(k));
    assert(isscalar(row),'ASE:SourcePoleIndex','Missing or duplicate zero-based pole index.');
    value = complex(poles.eigenvalue_real(row),poles.eigenvalue_imag(row));
    label = string(comparison.native_class(k)); kind = "UNKNOWN";
    if startsWith(label,"RIGID")
        kind = "RIGID";
    elseif startsWith(label,"ELASTIC")
        kind = "ELASTIC";
    elseif contains(label,"MIXED")
        kind = "COUPLED";
    end
    reference(end+1,1) = value; kinds(end+1,1) = kind; %#ok<AGROW>
    if abs(imag(value))>1e-9
        reference(end+1,1) = conj(value); kinds(end+1,1) = kind; %#ok<AGROW>
    end
end
assert(numel(reference)==summary.ase.native_pole_count && numel(unique(reference))==numel(reference), ...
    'ASE:PhysicalCoverage','The physical-pole reference must cover all accepted poles exactly once.');
model.referencePoles = reference; model.referenceKinds = kinds; model.unmatchedAreAuxiliary = true;
model.validFrequencyRadS = [summary.ase.band_k_min,summary.ase.band_k_max]/data.tau_s;
model.trimElevatorRad = data.trim_elevator_rad;
model.trimElevatorRateRadS = 0; % Steady SOL144 reference: no actuator rate bias.
io = readtable(fullfile(sourceDirectory,'input_output_index.csv'),'TextType','string','VariableNamingRule','preserve');
model.inputNames = io.name(io.kind=="INPUT"); model.outputNames = io.name(io.kind=="OUTPUT");
model.outputUnits = io.units(io.kind=="OUTPUT");
state = readtable(fullfile(sourceDirectory,'state_index.csv'),'TextType','string','VariableNamingRule','preserve');
model.deflectionIndices = state.index(state.state=="elevator_angle_increment");
model.rateIndices = state.index(state.state=="elevator_rate");
provenance = struct('sourceDirectory',string(sourceDirectory),'sourceSummary',string(summaryFile), ...
    'sourceASEStatus',string(summary.ase_status),'flight',summary.flight,'aeroBoxes',summary.aero_boxes, ...
    'massKg',summary.mass_properties.mass_kg,'structuralQualification',string(summary.structural_qualification), ...
    'trimEngineeringStatus',string(summary.trim_engineering_status),'actuatorStatus',string(summary.ase.actuator_status), ...
    'fullFlightValidation',string(summary.ase.full_flight_or_closed_loop_validation));
end
