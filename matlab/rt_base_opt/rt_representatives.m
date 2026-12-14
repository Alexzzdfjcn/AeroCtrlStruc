function [representatives,front] = rt_representatives(runs,data,reference,models,cfg)
%RT_REPRESENTATIVES Independent full-budget fronts and end-to-end LOO replay.
X=[]; score=[]; methods=strings(0,1); seeds=[];
for j=1:numel(runs)
    r=runs{j}; X=[X;r.X]; score=[score;r.score]; %#ok<AGROW>
    methods=[methods;repmat(r.method,size(r.X,1),1)]; seeds=[seeds;repmat(r.seed,size(r.X,1),1)]; %#ok<AGROW>
end
T=array2table([X score],VariableNames=["Lhead_mm","Hbody_mm","Wbody_mm","x_ns_m","KA","peak_de_deg","violation"]);
T.method=methods; T.seed=seeds;
writetable(T,fullfile(cfg.output_dir,'stage2_4d_kriging','all_search_evaluations.csv'));
ix=find(score(:,3)==0 & methods=="NSGA2"); assert(~isempty(ix),'RT:NoStaticFeasible','No static feasible NSGA-II point.');
keep=rt_pareto(score(ix,1:2)); front=T(ix(keep),:);
front=sortrows(unique(front(:,1:7),'rows'),{'KA','peak_de_deg'});
[~,high]=max(front.KA); [~,low]=min(front.peak_de_deg); knee=rt_knee(front.KA,front.peak_de_deg,front.x_ns_m);
ip=find(score(:,3)==0 & methods=="PSO"); [~,j]=max(score(ip,1)); pso=X(ip(j),:);
points=[data.X(1,:),data.mass.cg_x_m(1);pso;front{high,1:4};front{knee,1:4};front{low,1:4}];
labels=["Shape0_ref","PSO_max_KA","NSGA2_max_KA","NSGA2_Knee","NSGA2_min_peak_de"]';
representatives=array2table(points,VariableNames=T.Properties.VariableNames(1:4)); representatives.strategy=labels;
Y=rt_predict(models,points(:,1:3)); cy=rt_cg_y(data,points(:,1:3)); r=rt_evaluate(Y,points(:,4),data,reference,cy);
representatives.KA=r.KA; representatives.peak_de_deg=r.peak; representatives.static_feasible=r.V==0;
folder=fullfile(cfg.output_dir,'stage2_4d_kriging');
writetable(representatives,fullfile(folder,'static_representatives.csv')); writetable(front,fullfile(folder,'pareto_front.csv'));
% UK LOO keeps fitted hyperparameters fixed, then replays every physical step.
loo=zeros(61,117); for j=1:117, loo(:,j)=models{j}.loo_pred; end
station=9*ones(61,1); exact=rt_evaluate(data.Y,station,data,reference,data.mass.cg_y_m);
pred=rt_evaluate(loo,station,data,reference,data.mass.cg_y_m);
errors=table((0:60)',exact.KA,pred.KA,exact.peak,pred.peak,pred.KA-exact.KA,pred.peak-exact.peak, ...
    VariableNames=["shape_id","KA_exact","KA_LOO","peak_exact","peak_LOO","KA_error","peak_error_deg"]);
writetable(errors,fullfile(folder,'loo_end_to_end.csv'));
replayError=0;
for j=1:height(representatives)
    independent=rt_replay(Y(j,:),points(j,4),cy(j),data,reference);
    replayError=max(replayError,max(abs([independent.KA-r.KA(j),independent.peak-r.peak(j),independent.LD-r.LD(j,:)])));
end
assert(replayError<1e-10,'RT:Replay','Independent scalar replay mismatch %.3g.',replayError);
writestruct(struct('maximum_absolute_error',replayError,'threshold',1e-10,'status',"PASSED"),fullfile(folder,'batch_replay.json'));
end
