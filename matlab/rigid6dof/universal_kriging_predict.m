function [yPred,yStd] = universal_kriging_predict(mdl,X)
%UNIVERSAL_KRIGING_PREDICT Vectorized latent mean and universal-kriging SD.
validateattributes(X,{'double'},{'2d','ncols',3,'finite'});
if mdl.constant
    yPred=repmat(mdl.y_mean,size(X,1),1); yStd=zeros(size(yPred)); return
end
Z=(X-mdl.x_mean)./mdl.x_std; F=[ones(size(X,1),1),Z];
% Dimension expansion computes all batch-to-training distances together.
delta=(reshape(Z,size(Z,1),1,3)-reshape(mdl.Z,1,size(mdl.Z,1),3)) ...
    ./reshape(exp(mdl.log_theta(1:3)),1,1,3);
d=sum(delta.^2,3); r=sqrt(max(0,d));
k=(1+sqrt(5)*r+5*d/3).*exp(-sqrt(5)*r);
yPred=mdl.y_mean+mdl.y_std*(F*mdl.beta+k*mdl.gamma);
if nargout>1
    v=mdl.L\k'; u=F-k*mdl.RiF;
    variance=1-sum(v.^2,1)'+sum((u/mdl.G).*u,2);
    yStd=mdl.y_std*sqrt(mdl.sigma2*max(0,variance));
end
end
