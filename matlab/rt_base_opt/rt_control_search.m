function [best,design,details] = rt_control_search(P,trim,cfg,warm)
%RT_CONTROL_SEARCH Deterministic log-weight coarse grid and coordinate refinement.
if nargin<4, warm=[]; end
model=rt_linearize(P,trim);
lower=[-2 -2 -2 0 -2 -2 -3 -2]; upper=[3 4 2 4 4 2 3 3];
betaLimit=1.5; if P.mach==.6, betaLimit=.99; end
base=[1 10 1 1 10 1 1 1];
if isempty(warm)
    W=zeros(128,8); primes=[2 3 5 7 11 13 17 19];
    for j=1:8
        for i=1:128
            value=0; factor=1/primes(j); index=i;
            while index>0, value=value+factor*mod(index,primes(j)); index=floor(index/primes(j)); factor=factor/primes(j); end
            W(i,j)=lower(j)+(upper(j)-lower(j))*value;
        end
    end
    W=[log10(base);zeros(1,8);W];
else
    W=[log10(warm);log10(base)];
    for step=[-.5 .5]
        W=[W;log10(warm)+step*eye(8)]; %#ok<AGROW>
    end
end
W=max(lower,min(upper,W));
if cfg.smoke_mode, W=W(1:min(4,size(W,1)),:); end
[best,design,details]=evaluate(W);
if P.mach>=8 && ~cfg.smoke_mode
    % Recombine lateral damping seeds with the independently selected pitch weights.
    lateral=[50 10 1 .06 10;20 2 .5 .06 .5;20 2 1 .06 1;20 2 2 .06 2; ...
        10 2 .5 .02 .5;10 10 2 .06 2;50 10 .5 .06 25;50 50 2 .15 10; ...
        200 50 15 .15 25;200 10 2 .02 2;50 2 2 .15 .5;10 50 15 .02 10];
    W=[log10(design.weights);log10([repmat(design.weights(1:3),size(lateral,1),1),lateral])];
    [candidate,next,part]=evaluate(W); details=[details;part];
    if key(candidate)<key(best), best=candidate; design=next; end
end
iterations=3; if P.mach>=8, iterations=5; end
if cfg.smoke_mode, iterations=0; end
for iteration=1:iterations
    step=.5/2^(iteration-1); center=log10(design.weights);
    W=[center;center+step*eye(8);center-step*eye(8)]; W=max(lower,min(upper,W));
    [candidate,next,part]=evaluate(W); details=[details;part]; %#ok<AGROW>
    if key(candidate)<key(best), best=candidate; design=next; end
end
best.controller_evaluations=height(details);

    function [chosen,selected,records]=evaluate(logWeights)
        logWeights=max(lower,min(upper,logWeights));
        logWeights=unique(logWeights,'rows','stable'); count=size(logWeights,1); designs=cell(count,1);
        K=zeros(3,8,count);
        for q=1:count, designs{q}=rt_lqi(model,10.^logWeights(q,:),false); K(:,:,q)=designs{q}.K; end
        s=rt_simulate(P,trim,K,cfg); metrics=cell(count,1); rank=zeros(count,1);
        for q=1:count
            metrics{q}=rt_metrics(s(2*q-1:2*q,:),designs{q},betaLimit,P.mach);
            rank(q)=key(metrics{q});
        end
        [~,order]=sort(rank); selected=[]; chosen=[];
        for q=order'
            d=rt_lqi(model,10.^logWeights(q,:),true); r=rt_metrics(s(2*q-1:2*q,:),d,betaLimit,P.mach);
            if isempty(selected), selected=d; chosen=r; end
            if r.r1_pass, chosen=r; selected=d; break; end
            if key(r)<key(chosen), chosen=r; selected=d; end
        end
        records=array2table([10.^logWeights,rank],VariableNames= ...
            ["q_att_lon","q_int_lon","r_de","q_beta","q_int_lat","r_da","r_dr","q_phi","rank_score"]);
    end
end

function score=key(r)
score=1e4*r.quality_violation+r.J_rank+1e3*(r.sigma_max>=0);
if isfield(r,'r1_pass') && ~r.r1_pass, score=score+100; end
end
