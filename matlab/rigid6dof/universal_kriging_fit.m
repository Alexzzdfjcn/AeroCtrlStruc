function mdl = universal_kriging_fit(X,y)
%UNIVERSAL_KRIGING_FIT Linear-trend Matern 5/2 ARD, concentrated REML.
% Uses base MATLAB only. LOO holds the fitted hyperparameters fixed.
validateattributes(X,{'double'},{'2d','ncols',3,'finite'});
validateattributes(y,{'double'},{'column','numel',size(X,1),'finite'});
assert(size(X,1)>4,'UK:SampleCount','At least five samples are required.');
mx=mean(X); sx=std(X); assert(all(sx>0),'UK:Design','Constant input dimension.');
Z=(X-mx)./sx; F=[ones(size(X,1),1),Z];
assert(rank(F)==4,'UK:TrendRank','Linear trend must have full column rank.');
my=mean(y); sy=std(y);
mdl=struct('X',X,'y',y,'x_mean',mx,'x_std',sx,'Z',Z,'F',F, ...
    'y_mean',my,'y_std',sy,'constant',sy<=32*eps(max(1,max(abs(y)))), ...
    'log_theta',zeros(1,4),'L',[],'beta',[],'gamma',[],'RiF',[], ...
    'G',[],'sigma2',0,'reml',0,'loo_pred',y,'loo_rmse',0,'loo_r2',NaN);
if mdl.constant, mdl.loo_pred(:)=my; return; end
z=(y-my)/sy; lower=[-3 -3 -3 -16]; upper=[5 5 5 -1];
starts=[0 0 0 -10;2 2 2 -12;-1 1 0 -6;4 3 2 -14];
best=Inf; theta=starts(1,:);
options=optimset('Display','off','MaxIter',300,'MaxFunEvals',650, ...
    'TolX',2e-5,'TolFun',1e-7);
for j=1:size(starts,1)
    u0=log((starts(j,:)-lower)./(upper-starts(j,:)));
    [u,value]=fminsearch(@(u) likelihood(lower+(upper-lower)./(1+exp(-u)),Z,F,z),u0,options);
    if value<best, best=value; theta=lower+(upper-lower)./(1+exp(-u)); end
end
[value,L,beta,gamma,RiF,G,sigma2,R]=likelihood(theta,Z,F,z);
assert(isfinite(value),'UK:Fit','No positive definite REML solution.');
% The top-left inverse KKT block is the universal-kriging residual precision.
n=size(X,1); K=[R,F;F',zeros(4)];
Ki=K\eye(n+4); diagonal=diag(Ki(1:n,1:n));
assert(all(diagonal>0),'UK:LOO','Nonpositive Dubrule denominator.');
loo=my+sy*(z-gamma./diagonal);
mdl.log_theta=theta; mdl.L=L; mdl.beta=beta; mdl.gamma=gamma;
mdl.RiF=RiF; mdl.G=G; mdl.sigma2=sigma2; mdl.reml=value;
mdl.loo_pred=loo; mdl.loo_rmse=sqrt(mean((loo-y).^2));
mdl.loo_r2=1-sum((loo-y).^2)/sum((y-my).^2);
end

function [value,L,beta,gamma,RiF,G,sigma2,R] = likelihood(t,Z,F,y)
n=size(Z,1); d=zeros(n);
for j=1:3, d=d+((Z(:,j)-Z(:,j)')./exp(t(j))).^2; end
r=sqrt(max(d,0)); R=(1+sqrt(5)*r+5*d/3).*exp(-sqrt(5)*r)+exp(t(4))*eye(n);
[L,flag]=chol(R,'lower'); value=Inf;
beta=[]; gamma=[]; RiF=[]; G=[]; sigma2=NaN;
if flag~=0, return; end
RiF=L'\(L\F); G=F'*RiF; [LG,flag]=chol(G,'lower');
if flag~=0, return; end
beta=LG'\(LG\(RiF'*y)); residual=y-F*beta;
gamma=L'\(L\residual); sigma2=max((residual'*gamma)/(n-4),realmin);
value=.5*((n-4)*log(sigma2)+2*sum(log(diag(L)))+2*sum(log(diag(LG))));
end
