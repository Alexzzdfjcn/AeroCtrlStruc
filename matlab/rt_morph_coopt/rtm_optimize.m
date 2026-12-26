function result = rtm_optimize(model)
%MORPH_CH3_OPTIMIZE Fair finite-budget continuous/discrete PF and PM searches.
d=model.data; o=d.options; w=ones(1,5); w=w/sum(w);
cache=containers.Map('KeyType','char','ValueType','double'); records=cell(0,1);
u=rtm_halton(o.static_pool_size); pool=[d.x;d.lower+(u+1).*(d.upper-d.lower)/2];
screen=rtm_screen(model,pool);
pfSeq=staticSearch(0); pmSeq=zeros(5,3);
for k=1:5, pmSeq(k,:)=staticSearch(k); end
pool=[pool;pfSeq;pmSeq]; screen=rtm_screen(model,pool);
note('Static pool: %d points; %d fixed feasible.',size(pool,1),sum(all(screen.valid,2)));
baseline=zeros(1,5); pfSequential=baseline; pmSequential=baseline;
for k=1:5
    baseline(k)=evaluate([0 0 0],k); pfSequential(k)=evaluate(pfSeq,k); pmSequential(k)=evaluate(pmSeq(k,:),k);
end
% All statically feasible discrete points share the same cold/warm rule.
nSamples=size(d.x,1);
discrete=zeros(nSamples,5);
last=nSamples; if o.smoke_mode, last=1; end
for j=1:last
    for k=1:5
        if screen.valid(j,k), discrete(j,k)=evaluate(d.x(j,:),k); end
    end
end
PF=emptyFront();
indices=representatives(all(screen.valid,2),o.pf_max_candidates,0);
for j=reshape(indices,1,[]), addFixed(pool(j,:)); end
addFixed(pfSeq);
for round=1:o.refine_rounds
    front=PF(rtm_pareto(PF.K_A,PF.J_C),:); seeds=frontSeeds(front);
    for j=reshape(seeds,1,[])
        x=records{front.candidate_ids(j,1)}.x; neighbours=neighbourhood(x,.1/2^(round-1));
        for q=1:size(neighbours,1), addFixed(neighbours(q,:)); end
    end
end
PF=deduplicate(PF); pfFront=PF(rtm_pareto(PF.K_A,PF.J_C),:);
perMach=cell(1,5); discreteFronts=cell(1,5);
for k=1:5
    indices=representatives(screen.valid(:,k),o.pm_max_candidates_per_mach,k);
    mandatory=[pmSeq(k,:);pfSeq];
    if ~isempty(PF)
        mandatory=[mandatory;cell2mat(cellfun(@(ids)records{ids(k)}.x,num2cell(PF.candidate_ids,2),'UniformOutput',false))]; %#ok<AGROW>
    end
    candidates=unique([pool(indices,:);mandatory],'rows','stable'); ids=zeros(size(candidates,1),1);
    for j=1:size(candidates,1), ids(j)=evaluate(candidates(j,:),k); end
    ids=unique([ids;nonzeros(discrete(:,k));pmSequential(k);pfSequential(k)]);
    F=localFront(ids);
    for round=1:o.refine_rounds
        seeds=frontSeeds(F); extra=zeros(numel(seeds)*6,1); count=0;
        for j=reshape(seeds,1,[])
            neighbours=neighbourhood(records{F.candidate_id(j)}.x,.1/2^(round-1));
            for q=1:size(neighbours,1), count=count+1; extra(count)=evaluate(neighbours(q,:),k); end
        end
        ids=unique([ids;extra(1:count)]); F=localFront(ids);
    end
    perMach{k}=F; discreteFronts{k}=localFront(nonzeros(discrete(:,k)));
    note('Ma %g: %d non-dominated choices; %d cached cases total.',d.machs(k),height(F),numel(records));
end
pmFront=rtm_minkowski(perMach,w);
discPM=rtm_minkowski(discreteFronts,w);
discPF=emptyFront();
for j=1:nSamples
    ids=discrete(j,:);
    if all(ids>0), discPF=[discPF;aggregate(ids)]; end %#ok<AGROW>
end
discPF=discPF(rtm_pareto(discPF.K_A,discPF.J_C),:);
objectivePool=[pfFront(:,{'K_A','J_C'});pmFront(:,{'K_A','J_C'})];
scaling=[min(objectivePool.K_A) max(objectivePool.K_A);min(objectivePool.J_C) max(objectivePool.J_C)];
if isempty(objectivePool), scaling=[0 1;0 1]; end
strategies=struct('name',{},'ids',{},'mode',{});
push("P_F,A^R* (default xc)",baseline,"default"); push("P_F,A^R* (optimized xc)",baseline,"optimized");
push("P_F,seq^R*",pfSequential,"optimized"); push("P_M,seq^R*",pmSequential,"optimized");
push("P_F^R* (Knee)",pick(pfFront,"knee"),"optimized");
push("P_M^R* (Knee)",pick(pmFront,"knee"),"optimized");
push("P_M^R (max_KA)",pick(pmFront,"max"),"optimized"); push("P_M^R (min_JC)",pick(pmFront,"min"),"optimized");
push("P_F,disc61^R*",pick(discPF,"knee"),"optimized"); push("P_M,disc61^R*",pick(discPM,"knee"),"optimized");
result=struct('records',{records},'strategies',strategies,'pareto_PF',pfFront,'pareto_PM',pmFront, ...
    'pareto_PM_per_mach',{perMach},'pareto_PF_discrete',discPF,'pareto_PM_discrete',discPM, ...
    'PF_evaluated',PF,'baseline_ids',baseline,'PF_seq_x',pfSeq,'PM_seq_x',pmSeq, ...
    'objective_scaling',scaling,'weights',w,'n_samples',nSamples,'static_pool_points',size(pool,1), ...
    'controller_cases',numel(records),'controller_evaluations',sum(cellfun(@(r)r.controller_evaluations,records)));

    function id=evaluate(x,k)
        key=[sprintf('%d/',k) reshape(num2hex(x(:))',1,[])];
        if isKey(cache,key), id=cache(key); return; end
        record=rtm_coopt_case(model,x,k); id=numel(records)+1; record.id=id;
        records{id,1}=record; cache(key)=id;
        if mod(id,10)==0, note('Evaluated %d geometry/Ma controller cases.',id); end
    end

    function T=aggregate(ids)
        T=emptyFront(); if any(ids==0), return; end
        chosen=cellfun(@(id)records{id}.selected,num2cell(ids),'UniformOutput',false);
        if ~all(cellfun(@(r)r.all_feasible,chosen)), return; end
        ka=0; jc=0;
        for kk=1:5, ka=ka+w(kk)*chosen{kk}.LD_ratio; jc=jc+w(kk)*chosen{kk}.J_Ck; end
        T=table(ka,jc,ids,'VariableNames',{'K_A','J_C','candidate_ids'});
    end

    function addFixed(x)
        s=rtm_screen(model,x); if ~all(s.valid), return; end
        ids=zeros(1,5); for kk=1:5, ids(kk)=evaluate(x,kk); end
        PF=[PF;aggregate(ids)];
    end

    function F=localFront(ids)
        F=table(zeros(0,1),zeros(0,1),zeros(0,1),'VariableNames',{'candidate_id','K_A','J_C'});
        for ii=reshape(ids,1,[])
            r=records{ii}.selected;
            if r.all_feasible
                F=[F;table(ii,r.LD_ratio,r.J_Ck,'VariableNames',F.Properties.VariableNames)]; %#ok<AGROW>
            end
        end
        F=F(rtm_pareto(F.K_A,F.J_C),:);
    end

    function indices=representatives(valid,quota,k)
        eligible=find(valid); mandatory=eligible(eligible<=nSamples);
        if o.smoke_mode, mandatory=eligible(eligible==1); end
        if k==0, score=screen.ratio*w'; control=max(abs(screen.elevator),[],2);
        else, score=screen.ratio(:,k); control=abs(screen.elevator(:,k)); end
        indices=mandatory; limit=max(quota,numel(indices));
        [~,high]=sort(score(eligible),'descend'); [~,low]=sort(control(eligible));
        n=max(1,floor(quota/3));
        indices=unique([indices;eligible(high(1:min(n,end)));eligible(low(1:min(n,end)))],'stable');
        if numel(indices)>limit, indices=indices(1:limit); end
        coordinates=2*(pool-d.lower)./(d.upper-d.lower)-1;
        while numel(indices)<min(limit,numel(eligible))
            if isempty(indices), indices=eligible(1); continue; end
            distance=inf(numel(eligible),1);
            for ii=reshape(indices,1,[]), distance=min(distance,sum((coordinates(eligible,:)-coordinates(ii,:)).^2,2)); end
            [~,ii]=max(distance); indices(end+1,1)=eligible(ii); %#ok<AGROW>
        end
    end

    function x=staticSearch(k)
        if k==0, objective=screen.ratio*w'; feasible=all(screen.valid,2); violation=sum(screen.violation,2);
        else, objective=screen.ratio(:,k); feasible=screen.valid(:,k); violation=screen.violation(:,k); end
        [~,order]=sortrows([~feasible violation -objective],[1 2 3]);
        points=pool(order(1:min(o.static_local_starts,end)),:); step=.2*ones(size(points,1),1);
        for iteration=1:o.static_local_steps
            for jj=1:size(points,1)
                candidates=[points(jj,:);neighbourhood(points(jj,:),step(jj))]; s=rtm_screen(model,candidates);
                if k==0, obj=s.ratio*w'; ok=all(s.valid,2); v=sum(s.violation,2);
                else, obj=s.ratio(:,k); ok=s.valid(:,k); v=s.violation(:,k); end
                [~,ranked]=sortrows([~ok v -obj],[1 2 3]);
                if ranked(1)==1, step(jj)=step(jj)/2; else, points(jj,:)=candidates(ranked(1),:); end
            end
        end
        candidates=[pool;points]; s=rtm_screen(model,candidates);
        if k==0, obj=s.ratio*w'; ok=all(s.valid,2); v=sum(s.violation,2);
        else, obj=s.ratio(:,k); ok=s.valid(:,k); v=s.violation(:,k); end
        [~,order]=sortrows([~ok v -obj],[1 2 3]); x=candidates(order(1),:);
    end

    function seeds=frontSeeds(F)
        if isempty(F), seeds=[]; return; end
        normalization=[min(F.K_A) max(F.K_A);min(F.J_C) max(F.J_C)];
        [~,knee]=min(utopia(F,normalization)); [~,a]=max(F.K_A); [~,b]=min(F.J_C);
        seeds=unique([knee a b],'stable'); seeds=seeds(1:min(o.joint_refine_seeds,end));
    end

    function ids=pick(F,mode)
        ids=zeros(1,5); if isempty(F), return; end
        if mode=="knee"
            [~,index]=min(utopia(F,scaling));
        elseif mode=="max"
            [~,index]=max(F.K_A);
        else
            [~,index]=min(F.J_C);
        end
        ids=F.candidate_ids(index,:);
    end

    function push(name,ids,mode)
        strategies(end+1)=struct('name',name,'ids',ids,'mode',mode);
    end

    function note(varargin)
        if o.verbose, fprintf('RTM '); fprintf(varargin{:}); fprintf('\n'); end
    end
end

function T=emptyFront()
T=table(zeros(0,1),zeros(0,1),zeros(0,5),'VariableNames',{'K_A','J_C','candidate_ids'});
end

function T=deduplicate(T)
if isempty(T), return; end
[~,indices]=unique(T.candidate_ids,'rows','stable'); T=T(indices,:);
end

function x=neighbourhood(centre,step)
lower=[-40 -15 0]; upper=[40 15 2500]; directions=[eye(3);-eye(3)];
x=max(lower,min(upper,centre+step*(upper-lower)/2.*directions)); x=unique(x,'rows','stable');
end

function distance=utopia(F,scaling)
range=scaling(:,2)-scaling(:,1); range(range==0)=1;
benefit=(F.K_A-scaling(1,1))/range(1); cost=(F.J_C-scaling(2,1))/range(2);
if scaling(1,1)==scaling(1,2), benefit(:)=1; end
distance=(1-benefit).^2+cost.^2;
end

