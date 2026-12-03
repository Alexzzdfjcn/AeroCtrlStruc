function summary = run_base_fixed_optimization(configFile)
%RUN_BASE_FIXED_OPTIMIZATION Compare fixed-geometry PSO and NSGA-II.
% One [Lhead Hbody Wbody] in mm is evaluated at all five flight points.
project = fileparts(fileparts(fileparts(mfilename('fullpath'))));
if nargin == 0
    configFile = fullfile(project,'project_config_base_fixed_optimization.json');
end
cfg = jsondecode(fileread(configFile));
cfg.lower_bounds_mm = cfg.lower_bounds_mm(:).';
cfg.upper_bounds_mm = cfg.upper_bounds_mm(:).';
cfg.weights = cfg.weights(:).';
cfg.minimum_ld_ratios = cfg.minimum_ld_ratios(:).';
assert(numel(cfg.lower_bounds_mm) == 3 && numel(cfg.upper_bounds_mm) == 3 && ...
    all(isfinite([cfg.lower_bounds_mm cfg.upper_bounds_mm])) && ...
    all(cfg.upper_bounds_mm > cfg.lower_bounds_mm), ...
    'BaseFixed:Bounds','Set three increasing finite design-variable bounds in mm.');
assert(numel(cfg.weights) == 5 && all(cfg.weights > 0) && abs(sum(cfg.weights)-1) < 1e-12 && ...
    numel(cfg.minimum_ld_ratios) == 5 && all(isfinite(cfg.minimum_ld_ratios) & cfg.minimum_ld_ratios > 0), ...
    'BaseFixed:Weights','Set five positive weights summing to one and five positive L/D floors.');
validateattributes(cfg.population_size,{'numeric'},{'scalar','integer','positive','even'});
validateattributes(cfg.generations,{'numeric'},{'scalar','integer','positive'});
validateattributes(cfg.seeds,{'numeric'},{'vector','nonempty','integer','nonnegative','<',2^32});
validateattributes(cfg.require_covered_trim,{'logical'},{'scalar'});
assert(numel(unique(cfg.seeds)) == numel(cfg.seeds),'BaseFixed:Seeds','Use distinct seeds.');

model = base_fixed_model(project,cfg);
iRef = find(model.IDs == cfg.reference_shape_id,1);
assert(~isempty(iRef),'BaseFixed:Reference','The requested reference geometry is missing.');
doe = base_fixed_trim(model.z,model);
referenceLD = doe.LD(iRef,:);
assert(all(isfinite(referenceLD)) && all(doe.thrust(iRef,:) >= 0), ...
    'BaseFixed:Reference','The reference needs a positive finite mathematical trim L/D at every flight point.');
validation = validateSurrogate(model,doe,referenceLD);
[doeRatio,doeViolation] = criteria(doe,cfg,referenceLD);
score = @(z) criteria(base_fixed_trim(z,model),cfg,referenceLD);

methods = ["PSO","NSGA-II"];
archives = cell(numel(cfg.seeds),numel(methods));
seconds = nan(size(archives));
rngBefore = rng;
restoreRng = onCleanup(@()rng(rngBefore));
certified = any(model.certificate.infeasible_within_actuator_limit);
if ~(cfg.require_covered_trim && certified)
    nExtra = cfg.population_size-1;
    tet = model.tri.ConnectivityList;
    origin = model.z(tet(:,1),:);
    a = model.z(tet(:,2),:)-origin;
    b = model.z(tet(:,3),:)-origin;
    c = model.z(tet(:,4),:)-origin;
    volume = abs(dot(a,cross(b,c,2),2));
    probability = cumsum(volume);
    probability = probability/probability(end);
    for s = 1:numel(cfg.seeds)
        seed = cfg.seeds(s);
        rng(seed,'twister');
        % Use the reference and uniform hull samples, independent of DOE scores.
        ids = tet(1+sum(rand(nExtra,1) > probability.',2),:);
        w = -log(rand(nExtra,4));
        w = w./sum(w,2);
        extra = zeros(nExtra,3);
        for d = 1:3
            column = model.z(:,d);
            extra(:,d) = sum(w.*column(ids),2);
        end
        initial = [model.z(iRef,:);extra];
        for m = 1:numel(methods)
            rng(seed,'twister');
            elapsed = tic;
            archives{s,m} = base_fixed_search(initial,score,cfg.weights,cfg.generations,methods(m));
            seconds(s,m) = toc(elapsed);
            fprintf('%s seed %d: %d candidates, %.2f s.\n',methods(m),seed, ...
                numel(archives{s,m}.violation),seconds(s,m));
        end
    end
end
results = struct('archives',{archives},'methods',methods,'seconds',seconds, ...
    'referenceIndex',iRef,'doeRatio',doeRatio,'doeViolation',doeViolation, ...
    'coveredDoeCount',nnz(all(doe.coveredTrim,2)), ...
    'validation',validation);
summary = base_fixed_results(project,cfg,configFile,model,results);
fprintf('BASE_FIXED_OPTIMIZATION: %s\n',summary.status);
end

function [ratio,violation,inside] = criteria(trim,cfg,referenceLD)
ratio = trim.LD./referenceLD;
inside = trim.inside;
valid = inside & all(isfinite(ratio) & trim.thrust >= 0,2);
if cfg.require_covered_trim
    valid = valid & all(trim.coveredTrim,2);
end
violation = sum(max(0,cfg.minimum_ld_ratios-ratio),2);
violation(~valid) = 1+sum(cfg.minimum_ld_ratios);
end

function validation = validateSurrogate(model,doe,referenceLD)
assert(all(doe.inside) && isequal(isfinite(doe.LD),isfinite(model.nodeLD)), ...
    'BaseFixed:NodeValidation','Trim availability differs from the assessment at a DOE node.');
ldError = max(abs(doe.LD-model.nodeLD),[],'all','omitnan');
elevatorError = max(abs(doe.elevator-model.nodeElevator),[],'all','omitnan');
assert(ldError < 1e-8 && elevatorError < 1e-7, ...
    'BaseFixed:NodeValidation','The DOE-node trim failed to reproduce the assessed results.');

% Leave-one-out only scores geometries inside the reduced training hull.
n = size(model.z,1);
errors = nan(size(doe.LD));
inDomain = false(n,1);
reduced = model;
for s = 1:n
    keep = (1:n) ~= s;
    reduced.tri = delaunayTriangulation(model.z(keep,:));
    reduced.data = model.data(keep,:,:);
    reduced.alphaBounds = model.alphaBounds(keep,:,:);
    r = base_fixed_trim(model.z(s,:),reduced);
    inDomain(s) = r.inside;
    errors(s,:) = (r.LD-doe.LD(s,:))./referenceLD;
end
validation = struct('max_node_ld_error',ldError,'max_node_elevator_error_deg',elevatorError, ...
    'loo_inside_count',nnz(inDomain),'loo_total_count',n, ...
    'loo_valid_trim_count',sum(isfinite(errors),1), ...
    'loo_rmse_relative_to_reference_ld',sqrt(mean(errors.^2,1,'omitnan')));
end
