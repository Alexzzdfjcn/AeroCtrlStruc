function indices = morph_ch3_pareto(KA,JC)
%MORPH_CH3_PARETO Strict, deterministic dominance: maximize KA, minimize JC.
% Equal objective pairs keep the first input identity. No epsilon pruning.
KA=KA(:); JC=JC(:); valid=find(isfinite(KA) & isfinite(JC));
[~,order]=sortrows([-KA(valid) JC(valid) valid],[1 2 3]); order=valid(order);
keep=false(numel(KA),1); best=Inf;
for j=1:numel(order)
    index=order(j);
    if JC(index)<best, keep(index)=true; best=JC(index); end
end
indices=find(keep);
[~,order]=sort(KA(indices)); indices=indices(order);
end
