function Y = rt_predict(models,X)
%RT_PREDICT Vectorized shared-geometry predictions for four-design search.
Y=zeros(size(X,1),numel(models));
for j=1:numel(models), Y(:,j)=universal_kriging_predict(models{j},X); end
end
