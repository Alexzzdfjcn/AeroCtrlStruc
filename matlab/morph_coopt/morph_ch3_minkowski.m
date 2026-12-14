function front = morph_ch3_minkowski(fronts,weights)
%MORPH_CH3_MINKOWSKI Exact finite-set sum with strict Pareto pruning per stage.
% Each front table has candidate_id, K_A and J_C. IDs reconstruct each Ma.
assert(numel(fronts)==numel(weights) && all(weights>0) && abs(sum(weights)-1)<1e-12);
front=table(0,0,zeros(1,numel(fronts)),'VariableNames',{'K_A','J_C','candidate_ids'});
for k=1:numel(fronts)
    F=fronts{k};
    if isempty(F), front=front([],:); return; end
    % Incremental block pruning bounds memory without approximating the set.
    accumulated=front([],:);
    for start=1:256:height(front)
        a=start:min(start+255,height(front)); [ii,jj]=ndgrid(a,1:height(F)); ii=ii(:); jj=jj(:);
        T=front(ii,:); T.K_A=T.K_A+weights(k)*F.K_A(jj); T.J_C=T.J_C+weights(k)*F.J_C(jj);
        T.candidate_ids(:,k)=F.candidate_id(jj);
        accumulated=[accumulated;T]; %#ok<AGROW>
        accumulated=accumulated(morph_ch3_pareto(accumulated.K_A,accumulated.J_C),:);
    end
    front=accumulated;
end
end
