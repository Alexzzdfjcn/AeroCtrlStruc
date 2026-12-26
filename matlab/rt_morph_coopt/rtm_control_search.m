function [best,design,details] = rtm_control_search(P,trim,cfg,warm,objective)
%RT_CONTROL_SEARCH Deterministic log-weight coarse grid and coordinate refinement.
if nargin<4, warm=[]; end
if nargin<5, objective="rank"; end
assert(any(objective==["rank","JC"]));
model=rtm_linearize(P,trim);
lower=[-2 -2 -2 0 -2 -2 -3 -2]; upper=[3 4 2 4 4 2 3 3];
betaLimit=1.5; if P.mach==.6, betaLimit=.99; end
base=[1 10 1 1 10 1 1 1];
W=zeros(48,8); primes=[2 3 5 7 11 13 17 19];
for j=1:8
    for i=1:48
        value=0; factor=1/primes(j); index=i;
        while index>0, value=value+factor*mod(index,primes(j)); index=floor(index/primes(j)); factor=factor/primes(j); end
        W(i,j)=lower(j)+(upper(j)-lower(j))*value;
    end
end
W=[log10(base);zeros(1,8);W];
warmGrid=[];
if ~isempty(warm)
    W=[log10(warm);W];
    if ~cfg.smoke_mode, warmGrid=warmNeighborhood(warm); end
end
W=max(lower,min(upper,W));
if cfg.smoke_mode, W=W(1:min(4,size(W,1)),:); end
[best,design,details]=evaluate(W);
warmBest=[]; warmDesign=[];
if ~cfg.smoke_mode && ~isempty(warmGrid)
    [warmBest,warmDesign,part]=evaluate(warmGrid); details=[details;part];
    if better(warmBest,best,objective), best=warmBest; design=warmDesign; end
end
if ~cfg.smoke_mode
    % Recombine lateral damping seeds with the independently selected pitch weights.
    lateral=[50 10 1 .06 10;20 2 .5 .06 .5;20 2 1 .06 1;20 2 2 .06 2; ...
        10 2 .5 .02 .5;10 10 2 .06 2;50 10 .5 .06 25;50 50 2 .15 10; ...
        200 50 15 .15 25;200 10 2 .02 2;50 2 2 .15 .5;10 50 15 .02 10];
    W=[log10(design.weights);log10([repmat(design.weights(1:3),size(lateral,1),1),lateral])];
    [candidate,next,part]=evaluate(W); details=[details;part];
    if better(candidate,best,objective), best=candidate; design=next; end
end
if ~cfg.smoke_mode
    maxSteps=8; if P.mach>=8, maxSteps=10; end
    starts={{best,design,0.5}};
    if ~isempty(warmDesign) && max(abs(log10(warmDesign.weights)-log10(design.weights)))>1e-4
        starts{end+1}={warmBest,warmDesign,0.25};
    end
    for sIdx=1:numel(starts)
        curBest=starts{sIdx}{1}; curDesign=starts{sIdx}{2}; step=starts{sIdx}{3};
        for iteration=1:maxSteps
            center=log10(curDesign.weights);
            W=[center;center+step*eye(8);center-step*eye(8)]; W=max(lower,min(upper,W));
            [candidate,next,part]=evaluate(W); details=[details;part]; %#ok<AGROW>
            if better(candidate,curBest,objective)
                curBest=candidate; curDesign=next;
            else
                step=step/2;
                if step<0.015, break; end
            end
        end
        if better(curBest,best,objective), best=curBest; design=curDesign; end
    end
end
best.controller_evaluations=height(details);

    function logW=warmNeighborhood(seeds)
        rScales=[1.25 1.5 2 3 5];
        rows=zeros(0,8);
        for sRow=1:size(seeds,1)
            w0=seeds(sRow,:);
            rows=[rows;w0]; %#ok<AGROW>
            for sc=rScales
                w=w0; w([3 6 7])=w([3 6 7])*sc; rows=[rows;w]; %#ok<AGROW>
                for ch=[3 6 7]
                    w=w0; w(ch)=w(ch)*sc; rows=[rows;w]; %#ok<AGROW>
                end
            end
            for qb=[0.5 0.8 1.25 1.5]
                for sc=[1 2]
                    w=w0; w(4)=w(4)*qb; w([3 6 7])=w([3 6 7])*sc; rows=[rows;w]; %#ok<AGROW>
                end
            end
            for qa=[0.5 2]
                for sc=[1 2]
                    w=w0; w(1)=w(1)*qa; w([3 6 7])=w([3 6 7])*sc; rows=[rows;w]; %#ok<AGROW>
                end
            end
            for qi=[0.5 0.7]
                for sc=[1.5 2]
                    w=w0; w([2 5])=w([2 5])*qi; w([3 6 7])=w([3 6 7])*sc; rows=[rows;w]; %#ok<AGROW>
                end
            end
        end
        logW=unique(max(lower,min(upper,log10(rows))),'rows','stable');
    end

    function [chosen,selected,records]=evaluate(logWeights)
        logWeights=max(lower,min(upper,logWeights));
        logWeights=unique(logWeights,'rows','stable'); count=size(logWeights,1); designs=cell(count,1);
        K=zeros(3,8,count);
        for q=1:count, designs{q}=rtm_lqi(model,10.^logWeights(q,:),false); K(:,:,q)=designs{q}.K; end
        s=rtm_simulate(P,trim,K,cfg); metrics=cell(count,1); rank=zeros(count,1);
        for q=1:count
            metrics{q}=rtm_metrics(s(2*q-1:2*q,:),designs{q},betaLimit,P.mach);
            rank(q)=key(metrics{q},objective);
        end
        [~,order]=sort(rank); selected=[]; chosen=[];
        for q=order'
            d=rtm_lqi(model,10.^logWeights(q,:),true); r=rtm_metrics(s(2*q-1:2*q,:),d,betaLimit,P.mach);
            if isempty(selected), selected=d; chosen=r; end
            if r.r1_pass, chosen=r; selected=d; break; end
            if key(r,objective)<key(chosen,objective), chosen=r; selected=d; end
        end
        records=array2table([10.^logWeights,rank],VariableNames= ...
            ["q_att_lon","q_int_lon","r_de","q_beta","q_int_lat","r_da","r_dr","q_phi","rank_score"]);
    end
end

function tf=better(cand,curr,objective)
if isempty(curr), tf=true; return; end
if cand.r1_pass~=curr.r1_pass, tf=cand.r1_pass; return; end
tf=key(cand,objective)<key(curr,objective);
end

function score=key(r,objective)
cost=r.J_rank; if objective=="JC", cost=r.J_Ck; end
score=1e4*r.quality_violation+cost+1e3*(r.sigma_max>=0);
if objective=="JC", score=score+100*(~r.r1_pass); end

end
