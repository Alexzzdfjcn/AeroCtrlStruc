function model = base_fixed_model(project,cfg)
%BASE_FIXED_MODEL Build the coefficient surrogate from the assessed DOE nodes.
file = fullfile(project,cfg.assessment_mat);
source = load(file,'models','inputs','cfg');
assessment = dir(file);
dependencies = [dir(source.cfg.workbook); dir(fullfile(project,source.cfg.inertia_source))];
assert(all([dependencies.datenum] <= assessment.datenum), ...
    'BaseFixed:StaleAssessment','Run run_base_fusion_assessment after changing its inputs.');

inputs = source.inputs;
ids = unique(inputs.shape_id);
flight = unique([inputs.H_km inputs.Mach],'rows');
[indexed,order] = sortrows([inputs.shape_id inputs.H_km inputs.Mach]);
[nShape,nFlight] = deal(numel(ids),size(flight,1));
expected = [repelem(ids,nFlight) repmat(flight,nShape,1)];
assert(nFlight == 5 && isequal(indexed,expected), ...
    'BaseFixed:Coverage','The assessment must contain one row per geometry and each of five flight points.');
rows = reshape(order,nFlight,nShape).';
entries = source.models(rows);
assert(isequal([entries.shapeID].',inputs.shape_id(rows(:))) && ...
    isequal([entries.Mach].',inputs.Mach(rows(:))) && ...
    isequal([entries.Hkm].',inputs.H_km(rows(:))), ...
    'BaseFixed:Alignment','Assessment models and input rows are misaligned.');
x = inputs{rows(:,1),{'Lhead_mm','Hbody_mm','Wbody_mm'}};
assert(isequal(inputs{rows(:),{'Lhead_mm','Hbody_mm','Wbody_mm'}},repmat(x,nFlight,1)), ...
    'BaseFixed:Geometry','Geometry must be identical across the five conditions.');
z = (x-cfg.lower_bounds_mm)./(cfg.upper_bounds_mm-cfg.lower_bounds_mm);
assert(all(isfinite(z) & z >= 0 & z <= 1,'all') && size(unique(z,'rows'),1) == nShape, ...
    'BaseFixed:Geometry','DOE geometries must be unique and inside the configured bounds.');

% Pack Sref, Cref, Bref and alphaRef, then the dimensional load matrix
% [Fx; Fz; My] = load0 + loadAlpha * alpha + loadElevator * elevator.
data = nan(nShape,13,nFlight);
alphaBounds = nan(nShape,2,nFlight);
nodeLD = nan(nShape,nFlight);
nodeElevator = nan(nShape,nFlight);
templates = [entries(1,:).P];
components = [1 3 5];
for s = 1:nShape
    for k = 1:nFlight
        entry = entries(s,k);
        P = entry.P;
        standard = templates(k);
        assert(P.mass == standard.mass && isequal(P.Ibody,standard.Ibody) && ...
            isequal(P.cgBasic,standard.cgBasic) && ~any(P.armBody) && ...
            P.qReference == standard.qReference && P.rho == standard.rho && ...
            P.speed0 == standard.speed0 && P.g == standard.g, ...
            'BaseFixed:FlightReference','The DOE must share mass, CG, inertia and same-point flight data.');
        scale = P.qReference*P.Sref*[1;1;P.Cref];
        loads = scale.*[P.C0(components),P.angleGain(components,1),P.controlGain(components,1)];
        data(s,:,k) = [P.Sref P.Cref P.Bref P.alphaRef loads(:).'];
        alphaBounds(s,:,k) = inputs{rows(s,k),{'alpha_low_deg','alpha_high_deg'}};
        if ~isempty(entry.metrics)
            cl = entry.metrics.trimCL;
            cd = entry.metrics.trimCD;
            if cl > 0 && cd > 0
                nodeLD(s,k) = cl/cd;
            end
        end
        nodeElevator(s,k) = rad2deg(entry.trim.elevator);
    end
end
assert(all(isfinite(data),'all') && all(data(:,1:3,:) > 0,'all') && ...
    all(isfinite(alphaBounds),'all') && all(alphaBounds(:,2,:) >= alphaBounds(:,1,:),'all'), ...
    'BaseFixed:ModelData','Nonfinite coefficients or invalid reference dimensions or alpha bounds.');

model = struct('IDs',ids,'flight',flight,'z',z,'tri',delaunayTriangulation(z), ...
    'data',data,'alphaBounds',alphaBounds,'P',templates,'nodeLD',nodeLD, ...
    'nodeElevator',nodeElevator,'trimOptions',source.cfg, ...
    'file',string(file),'workbook',string(source.cfg.workbook));
assert(~isempty(model.tri.ConnectivityList),'BaseFixed:Hull','The DOE needs a three-dimensional hull.');
model.certificate = trimCertificate(model);
end

function certificate = trimCertificate(model)
% For positive pitch slopes, |elevator| <= limit gives an upper alpha bound
% on any pitch equilibrium. The lower bound on Z+W*cos(alpha) is concave
% over the physical interval, so the endpoints give its minimum at each node.
n = size(model.flight,1);
certificate = table(model.flight(:,1),model.flight(:,2),nan(n,1),nan(n,1),false(n,1), ...
    'VariableNames',{'H_km','Mach','pitch_alpha_upper_deg','vertical_residual_lower_N','infeasible_within_actuator_limit'});
physical = deg2rad(model.trimOptions.physical_alpha_bounds_deg(:)).';
limit = deg2rad(model.trimOptions.control_limit_deg);
for k = 1:n
    a = model.data(:,:,k);
    if any(a(:,10) <= 0) || any(abs(physical) > pi/2)
        continue
    end
    pitchUpper = max((abs(a(:,13))*limit-a(:,7))./a(:,10));
    certificate.pitch_alpha_upper_deg(k) = rad2deg(pitchUpper);
    if pitchUpper < physical(1)
        certificate.infeasible_within_actuator_limit(k) = true;
        continue
    end
    alpha = [physical(1) min(pitchUpper,physical(2))];
    W = model.P(k).mass*model.P(k).g;
    lowerZ = a(:,6) + a(:,9)*alpha - abs(a(:,12))*limit;
    lowerResidual = min(lowerZ+W*cos(alpha),[],'all');
    certificate.vertical_residual_lower_N(k) = lowerResidual;
    certificate.infeasible_within_actuator_limit(k) = lowerResidual > W*1e-8;
end
end
