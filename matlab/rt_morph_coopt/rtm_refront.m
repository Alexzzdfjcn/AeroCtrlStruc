function result = rtm_refront(result)
%RTM_REFRONT Exact objective fronts on the evaluated set after JC polishing.
records=result.records; map=containers.Map('KeyType','char','ValueType','any');
nSamples=result.n_samples;
discrete=zeros(nSamples,5); local=cell(1,5); discreteLocal=local;
for id=1:numel(records)
    r=records{id}; key=reshape(num2hex(r.x(:))',1,[]); ids=zeros(1,5);
    if isKey(map,key), ids=map(key); end
    ids(r.k)=id; map(key)=ids;
    if r.base.nearest_distance_u<1e-10, discrete(r.base.nearest_sample_id+1,r.k)=id; end
end
fixed=empty(); discFixed=empty();
for key=string(keys(map)), fixed=[fixed;aggregate(map(char(key)))]; end %#ok<AGROW>
for j=1:nSamples, discFixed=[discFixed;aggregate(discrete(j,:))]; end %#ok<AGROW>
fixed=fixed(rtm_pareto(fixed.K_A,fixed.J_C),:);
discFixed=discFixed(rtm_pareto(discFixed.K_A,discFixed.J_C),:);
for k=1:5
    ids=find(cellfun(@(r)r.k==k && r.selected.all_feasible,records));
    local{k}=localFront(ids); discreteLocal{k}=localFront(nonzeros(discrete(:,k)));
end
morph=rtm_minkowski(local,ones(1,5)/5); discMorph=rtm_minkowski(discreteLocal,ones(1,5)/5);
objectives=[fixed(:,{'K_A','J_C'});morph(:,{'K_A','J_C'})];
scaling=[min(objectives.K_A) max(objectives.K_A);min(objectives.J_C) max(objectives.J_C)];
result.strategies(5).ids=pick(fixed,"knee"); result.strategies(6).ids=pick(morph,"knee");
result.strategies(7).ids=pick(morph,"max"); result.strategies(8).ids=pick(morph,"min");
result.strategies(9).ids=pick(discFixed,"knee"); result.strategies(10).ids=pick(discMorph,"knee");
result.pareto_PF=fixed; result.pareto_PM=morph; result.pareto_PM_per_mach=local;
result.pareto_PF_discrete=discFixed; result.pareto_PM_discrete=discMorph;
result.objective_scaling=scaling;
result.controller_evaluations=sum(cellfun(@(r)r.controller_evaluations,records));

    function T=aggregate(ids)
        T=empty(); if any(ids==0), return; end
        a=zeros(1,5); b=a;
        for kk=1:5
            r=records{ids(kk)}.selected; if ~r.all_feasible, return; end
            a(kk)=r.LD_ratio; b(kk)=r.J_Ck;
        end
        T=table(mean(a),mean(b),ids,VariableNames=["K_A","J_C","candidate_ids"]);
    end
    function T=localFront(ids)
        T=table(zeros(0,1),zeros(0,1),zeros(0,1),VariableNames=["candidate_id","K_A","J_C"]);
        for ii=reshape(ids,1,[])
            r=records{ii}.selected;
            if r.all_feasible, T=[T;table(ii,r.LD_ratio,r.J_Ck,VariableNames=T.Properties.VariableNames)]; end %#ok<AGROW>
        end
        T=T(rtm_pareto(T.K_A,T.J_C),:);
    end
    function ids=pick(F,mode)
        ids=zeros(1,5); if isempty(F), return; end
        if mode=="max", [~,index]=max(F.K_A);
        elseif mode=="min", [~,index]=min(F.J_C);
        else
            ranges=max(scaling(:,2)-scaling(:,1),1e-12);
            distance=((scaling(1,2)-F.K_A)/ranges(1)).^2+((F.J_C-scaling(2,1))/ranges(2)).^2;
            [~,index]=min(distance);
        end
        ids=F.candidate_ids(index,:);
    end
end

function T=empty()
T=table(zeros(0,1),zeros(0,1),zeros(0,5),VariableNames=["K_A","J_C","candidate_ids"]);
end
