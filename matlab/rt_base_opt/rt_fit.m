function [models,accuracy] = rt_fit(data,cfg)
%RT_FIT The 117 three-geometry surrogates used by the four-design evaluator.
models=cell(117,1); rows=cell(117,1); loo=zeros(size(data.Y));
for j=1:117
    models{j}=universal_kriging_fit(data.X,data.Y(:,j));
    m=models{j}; loo(:,j)=m.loo_pred;
    rows{j}=table(data.names(j),m.loo_rmse,m.loo_r2, ...
        m.loo_rmse/max(range(data.Y(:,j)),eps),VariableNames=["quantity","LOO_RMSE","LOO_Q2","LOO_NRMSE"]);
    if mod(j,10)==0, fprintf('UK %d/117\n',j); end
end
accuracy=vertcat(rows{:}); out=fullfile(cfg.output_dir,'stage2_4d_kriging');
writetable(accuracy,fullfile(out,'kriging_accuracy.csv'));
writetable(array2table(loo,VariableNames=matlab.lang.makeValidName(data.names)),fullfile(out,'loo_predictions.csv'));
end
