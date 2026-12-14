function result = rtm_polish(model,result)
%RTM_POLISH Cold plus warm JC refinement for every front/adopted controller.
d=model.data; ids=result.pareto_PF.candidate_ids(:);
for k=1:5, ids=[ids;result.pareto_PM_per_mach{k}.candidate_id]; end %#ok<AGROW>
for strategy=result.strategies, ids=[ids;strategy.ids(:)]; end %#ok<AGROW>
ids=unique(nonzeros(ids)); names=string(d.baseline.control.weight_order);
for index=1:numel(ids)
    id=ids(index); r=result.records{id}; cfg=rtm_profile(d.options,d.machs(r.k));
    w=zeros(1,8); for j=1:8, w(j)=d.baseline.control.controllers(r.k).weights.(names(j)); end
    [metrics,design,audit]=rtm_control_search(r.P,r.trim,cfg,[w;r.design.weights],"JC");
    if metrics.r1_pass && (~r.selected.all_feasible || metrics.J_Ck<=r.selected.J_Ck)
        r.design=design; r.selected=struct2table(rtm_controller_row(r.base,metrics,design));
    end
    r.xc_evaluations=[r.xc_evaluations;audit]; r.controller_evaluations=r.controller_evaluations+height(audit);
    r.selected.controller_evaluations=r.controller_evaluations;
    result.records{id}=r;
    if mod(index,10)==0, fprintf('RTM JC polish %d/%d front/adopted cases\n',index,numel(ids)); end
end
result=rtm_refront(result);
end
