function runs = base_fixed_4d_search(models,data,cfg,reference)
%BASE_FIXED_4D_SEARCH Paired-start constrained PSO and elitist NSGA-II.
DT=delaunayTriangulation(data.X); n=cfg.population_size;
lower=cfg.lower_bounds(:)'; upper=cfg.upper_bounds(:)'; width=upper-lower;
runs=cell(2*numel(cfg.seeds),1);
for s=1:numel(cfg.seeds)
    seed=cfg.seeds(s); rng(seed,'twister'); initial=zeros(n,4);
    initial(1,:)=[data.X(1,:),lower(4)]; filled=1;
    while filled<n
        proposal=lower+rand(n,4).*width;
        proposal=proposal(~isnan(pointLocation(DT,proposal(:,1:3))),:);
        take=min(size(proposal,1),n-filled);
        initial(filled+(1:take),:)=proposal(1:take,:); filled=filled+take;
    end
    for method=1:2
        rng(seed+1000,'twister'); timer=tic; X=initial;
        score=evaluate(X); allX=zeros(n*(cfg.generations+1),4); allScore=zeros(size(allX,1),3);
        allX(1:n,:)=X; allScore(1:n,:)=score;
        history=zeros(cfg.generations+1,4); history(1,:)=record(score,n);
        personal=X; ps=score; velocity=zeros(n,4);
        for generation=1:cfg.generations
            if method==1
                [~,order]=sortrows([ps(:,3),-ps(:,1)],[1 2]); best=personal(order(1),:);
                omega=.9-.5*(generation-1)/max(1,cfg.generations-1);
                velocity=omega*velocity+1.7*rand(n,4).*(personal-X)+1.7*rand(n,4).*(best-X);
                velocity=max(-.25*width,min(.25*width,velocity));
                child=max(lower,min(upper,X+velocity)); childScore=evaluate(child);
                improve=childScore(:,3)<ps(:,3) | (childScore(:,3)==ps(:,3) & childScore(:,1)>ps(:,1));
                personal(improve,:)=child(improve,:); ps(improve,:)=childScore(improve,:);
                X=child; score=childScore;
            else
                [rank,crowd]=ranking(score); child=zeros(n,4);
                for j=1:2:n
                    p=tournament(rank,crowd); q=tournament(rank,crowd);
                    u=rand(1,4); beta=(2*u).^(1/16);
                    mask=u>.5; beta(mask)=(1./(2*(1-u(mask)))).^(1/16);
                    a=.5*((1+beta).*X(p,:)+(1-beta).*X(q,:));
                    b=.5*((1-beta).*X(p,:)+(1+beta).*X(q,:));
                    child(j,:)=mutate(a); child(j+1,:)=mutate(b);
                end
                childScore=evaluate(child); combined=[score;childScore];
                [rank,crowd]=ranking(combined); [~,order]=sortrows([rank,-crowd],[1 2]);
                combinedX=[X;child]; X=combinedX(order(1:n),:); score=combined(order(1:n),:);
            end
            ix=generation*n+(1:n); allX(ix,:)=child; allScore(ix,:)=childScore;
            history(generation+1,:)=record(allScore(1:ix(end),:),ix(end));
        end
        [~,order]=sortrows([allScore(:,3),-allScore(:,1)],[1 2]);
        feasible=find(allScore(:,3)==0); front=[];
        if ~isempty(feasible)
            f=allScore(feasible,:); keep=true(size(feasible));
            for j=1:numel(feasible)
                keep(j)=~any(f(:,1)>=f(j,1) & f(:,2)<=f(j,2) & (f(:,1)>f(j,1) | f(:,2)<f(j,2)));
            end
            front=feasible(keep);
        end
        label=["PSO","NSGA2"];
        runs{2*(s-1)+method}=struct('method',label(method),'seed',seed,'initial',initial, ...
            'X',allX,'score',allScore,'best_index',order(1),'front_indices',front, ...
            'history',history,'evaluations',size(allX,1),'elapsed_seconds',toc(timer));
        fprintf('%s seed %d: %d evaluations, best KA %.9f, V %.3g, %.1f s\n', ...
            label(method),seed,size(allX,1),allScore(order(1),1),allScore(order(1),3),toc(timer));
    end
end

    function score = evaluate(points)
        inside=~isnan(pointLocation(DT,points(:,1:3)));
        score=repmat([-1e6,1e6,1e6],size(points,1),1);
        if any(inside)
            Y=base_fixed_4d_predict(models,points(inside,1:3));
            result=base_fixed_4d_evaluate(Y,points(inside,4),data,cfg,reference,cfg.nonstructural_mass_kg);
            score(inside,:)=[result.KA,result.peak,result.V];
        end
    end
    function c = mutate(c)
        c=max(lower,min(upper,c)); selected=rand(1,4)<.25; u=rand(1,4);
        delta=(2*u).^(1/21)-1; mask=u>.5; delta(mask)=1-(2*(1-u(mask))).^(1/21);
        c=max(lower,min(upper,c+selected.*delta.*width));
    end
end

function [rank,crowd] = ranking(score)
n=size(score,1); dominates=false(n);
for i=1:n
    dominates(i,:)=((score(i,3)<score(:,3)) | (score(i,3)==score(:,3) & ...
        score(i,1)>=score(:,1) & score(i,2)<=score(:,2) & ...
        (score(i,1)>score(:,1) | score(i,2)<score(:,2))))';
end
remaining=sum(dominates,1)'; rank=zeros(n,1); crowd=zeros(n,1); level=1;
while any(rank==0)
    front=find(remaining==0 & rank==0); assert(~isempty(front)); rank(front)=level;
    for j=1:2
        [v,order]=sort(score(front,j)); crowd(front(order([1 end])))=Inf;
        if numel(front)>2 && v(end)>v(1)
            mid=front(order(2:end-1)); crowd(mid)=crowd(mid)+(v(3:end)-v(1:end-2))/(v(end)-v(1));
        end
    end
    remaining=remaining-sum(dominates(front,:),1)'; level=level+1;
end
end

function idx = tournament(rank,crowd)
p=randi(numel(rank),1,2); idx=p(1);
if rank(p(2))<rank(idx) || (rank(p(2))==rank(idx) && crowd(p(2))>crowd(idx)), idx=p(2); end
end

function r = record(score,count)
ok=score(:,3)==0;
if any(ok), ka=max(score(ok,1)); peak=min(score(ok,2)); else, ka=NaN; peak=NaN; end
r=[count,ka,peak,mean(ok)];
end
