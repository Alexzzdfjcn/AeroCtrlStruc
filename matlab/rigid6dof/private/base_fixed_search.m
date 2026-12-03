function archive = base_fixed_search(initial,score,weights,generations,method)
%BASE_FIXED_SEARCH Run either algorithm with one new population per generation.
[n,d] = size(initial);
nEval = n*(generations+1);
archive = struct('z',nan(nEval,d),'ratio',nan(nEval,numel(weights)), ...
    'violation',nan(nEval,1),'inside',false(nEval,1));
z = initial;
[ratio,v,inside] = score(z);
record(1:n,z,ratio,v,inside);
if method == "PSO"
    bestZ = z;
    bestV = v;
    bestKA = ratio*weights.';
    velocity = 0.2*(2*rand(n,d)-1);
else
    [rank,crowding] = rankPopulation(ratio,v);
end

for g = 1:generations
    if method == "PSO"
        [~,order] = sortrows([bestV,-bestKA],[1 2]);
        leader = bestZ(order(1),:);
        inertia = 0.9-0.5*(g-1)/max(1,generations-1);
        velocity = inertia*velocity + 1.5*rand(n,d).*(bestZ-z) + ...
            1.5*rand(n,d).*(leader-z);
        velocity = min(0.2,max(-0.2,velocity));
        next = z+velocity;
        velocity(next < 0 | next > 1) = 0;
        next = min(1,max(0,next));
    else
        a = randi(n,n,1);
        b = randi(n,n,1);
        chooseB = rank(b) < rank(a) | (rank(a) == rank(b) & crowding(b) > crowding(a));
        a(chooseB) = b(chooseB);
        next = offspring(z(a,:));
    end

    [nextRatio,nextV,nextInside] = score(next);
    record(g*n+(1:n),next,nextRatio,nextV,nextInside);
    if method == "PSO"
        ka = nextRatio*weights.';
        improved = nextV < bestV | (nextV == 0 & bestV == 0 & ka > bestKA);
        bestV(improved) = nextV(improved);
        bestKA(improved) = ka(improved);
        bestZ(improved,:) = next(improved,:);
        z = next;
    else
        % Elitist environmental selection from the combined parent/child pool.
        pool = [z;next];
        poolRatio = [ratio;nextRatio];
        poolV = [v;nextV];
        [rank,crowding] = rankPopulation(poolRatio,poolV);
        [~,order] = sortrows([rank,-crowding,rand(2*n,1)],[1 2 3]);
        keep = order(1:n);
        z = pool(keep,:);
        ratio = poolRatio(keep,:);
        v = poolV(keep);
        rank = rank(keep);
        crowding = crowding(keep);
    end
end

    function record(rows,positions,ratios,violations,inHull)
        archive.z(rows,:) = positions;
        archive.ratio(rows,:) = ratios;
        archive.violation(rows) = violations;
        archive.inside(rows) = inHull;
    end
end

function children = offspring(parents)
% Real-coded SBX with box clipping, followed by bounded polynomial mutation.
p = parents(1:2:end,:);
q = parents(2:2:end,:);
u = rand(size(p));
beta = (2*u).^(1/16);
right = u > 0.5;
beta(right) = (0.5./(1-u(right))).^(1/16);
cross = rand(size(p,1),1) < 0.9 & rand(size(p)) < 0.5;
beta(~cross) = 1;
mid = (p+q)/2;
spread = beta.*(p-q)/2;
children = min(1,max(0,[mid+spread;mid-spread]));

mutate = rand(size(children)) < 1/size(children,2);
x = children(mutate);
u = rand(size(x));
left = u <= 0.5;
dx = zeros(size(x));
dx(left) = (2*u(left)+(1-2*u(left)).*(1-x(left)).^21).^(1/21)-1;
dx(~left) = 1-(2*(1-u(~left))+(2*u(~left)-1).*x(~left).^21).^(1/21);
children(mutate) = min(1,max(0,x+dx));
end

function [rank,crowding] = rankPopulation(ratio,violation)
% Constrained domination: smaller violation or, between feasible points,
% greater ratios in at least one condition with no loss in any condition.
n = numel(violation);
dominates = violation < violation.';
bothFeasible = violation == 0 & violation.' == 0;
if nnz(violation == 0) > 1
    noWorse = bothFeasible;
    better = false(n);
    for k = 1:size(ratio,2)
        r = ratio(:,k);
        noWorse = noWorse & r >= r.';
        better = better | r > r.';
    end
    dominates = dominates | (noWorse & better);
end
remaining = sum(dominates,1).';
rank = zeros(n,1);
crowding = zeros(n,1);
front = find(remaining == 0);
level = 1;
while ~isempty(front)
    rank(front) = level;
    if violation(front(1)) == 0
        crowding(front) = crowdingDistance(ratio(front,:));
    end
    remaining(front) = -1;
    remaining = remaining - sum(dominates(front,:),1).';
    front = find(remaining == 0);
    level = level+1;
end
end

function distance = crowdingDistance(ratio)
n = size(ratio,1);
distance = zeros(n,1);
if n <= 2
    distance(:) = inf;
    return
end
for k = 1:size(ratio,2)
    [r,order] = sort(ratio(:,k));
    span = r(end)-r(1);
    if span > 0
        distance(order([1 end])) = inf;
        interior = order(2:end-1);
        distance(interior) = distance(interior)+(r(3:end)-r(1:end-2))/span;
    end
end
end
