function [regressor, prediction, selection] = rt_fit_correction(x,low,y,isFusion)
%MA37B_FIT_CORRECTION Select and refit a training-only correction model.
% Candidate selection uses only fitting geometries. Fold scaling is refitted.
candidates=repmat(candidate("mean",[],0,1),1,12); count=0;
if isFusion, count=count+1; candidates(count)=candidate("identity",[],0,1); end
count=count+1; candidates(count)=candidate("mean",[],0,1);
count=count+1; candidates(count)=candidate("median",[],0,1);
for lambda=[0.1,1,10]
    count=count+1; candidates(count)=candidate("affine",1:3,lambda,1);
end
if isFusion
    count=count+1; candidates(count)=candidate("affine",4,0.1,1);
    count=count+1; candidates(count)=candidate("affine",1:4,1,1);
end
for ell=[1,3]
    for lambda=[0.1,1]
        count=count+1; candidates(count)=candidate("rbf",1:3,lambda,ell);
    end
end
candidates=candidates(1:count);
cv=nan(numel(y),numel(candidates));
for k=1:numel(candidates)
    for i=1:numel(y)
        keep=true(numel(y),1); keep(i)=false;
        r=fitRegressor(x(keep,:),low(keep),y(keep),candidates(k));
        cv(i,k)=ma37b_predict_correction(r,x(i,:),low(i));
    end
end
scores=sqrt(mean((cv-y).^2,1));
[~,best]=min(scores);
regressor=fitRegressor(x,low,y,candidates(best));
regressor.selection_cv_rmse=scores(best);
prediction=cv(:,best);
selection=table((1:numel(candidates))',string({candidates.type})', ...
    string(arrayfun(@(c)mat2str(c.feature_index),candidates,UniformOutput=false))', ...
    [candidates.lambda]',[candidates.length_scale]',scores', ...
    (1:numel(candidates))'==best, ...
    VariableNames=["candidate_id","type","feature_index","lambda","length_scale","selection_LOOCV_RMSE","selected"]);
end

function c = candidate(type,indices,lambda,ell)
c=struct('type',type,'feature_index',indices,'lambda',lambda,'length_scale',ell);
end

function r = fitRegressor(x,low,y,c)
r=c;
r.n_train=numel(y);
r.offset=mean(y);
if c.type=="identity", return; end
if c.type=="mean", return; end
if c.type=="median", r.offset=median(y); return; end
features=[x,low]; features=features(:,c.feature_index);
r.center=mean(features,1); r.scale=std(features,0,1); r.scale(r.scale<1e-12)=1;
z=(features-r.center)./r.scale;
if c.type=="affine"
    design=[ones(numel(y),1),z]; penalty=diag([0,ones(1,size(z,2))]);
    r.beta=(design'*design+c.lambda*penalty)\(design'*y);
else
    r.z_train=z;
    d2=max(0,sum(z.^2,2)+sum(z.^2,2)'-2*(z*z'));
    kernel=exp(-d2/(2*c.length_scale^2));
    r.weights=(kernel+c.lambda*eye(numel(y)))\(y-r.offset);
end
end
