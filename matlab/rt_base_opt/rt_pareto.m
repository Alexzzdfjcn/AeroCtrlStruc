function keep = rt_pareto(objectives)
%RT_PARETO Maximize column one and minimize column two, retaining ties.
n=size(objectives,1); keep=true(n,1);
for j=1:n
    keep(j)=~any(objectives(:,1)>=objectives(j,1) & objectives(:,2)<=objectives(j,2) ...
        & (objectives(:,1)>objectives(j,1) | objectives(:,2)<objectives(j,2)));
end
end
