function index = rt_knee(KA,peak,xns)
%RT_KNEE Normalized Pareto distance to the ideal point; station breaks ties.
keep=rt_pareto([KA peak]); candidates=find(keep);
u=(KA-max(KA))/max(range(KA),eps); v=(peak-min(peak))/max(range(peak),eps);
[~,order]=sortrows([hypot(u(candidates),v(candidates)),xns(candidates)],[1 2]);
index=candidates(order(1));
end
