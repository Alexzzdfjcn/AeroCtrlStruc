function [Y,uncertainty,stdValues] = base_fixed_4d_predict(models,X)
%BASE_FIXED_4D_PREDICT The 87 independent scalar models share geometry only.
Y=zeros(size(X,1),87); uncertainty=zeros(size(X,1),1); stdValues=zeros(size(Y));
for j=1:87
    if nargout>1
        [Y(:,j),sd]=universal_kriging_predict(models{j},X);
        stdValues(:,j)=sd;
        if ~models{j}.constant, uncertainty=max(uncertainty,sd/models{j}.y_std); end
    else
        Y(:,j)=universal_kriging_predict(models{j},X);
    end
end
end
