function varargout = rtm_regression(action,varargin)
%MORPH_CH3_REGRESSION Fold-local scaling, honest LOO selection and prediction.
% [bundle,metrics]=rtm_regression('fit',u,y,low,mode), mode is
% 'correction', 'fluent_only' or 'smooth'. Prediction has no target input:
% y=rtm_regression('predict',bundle,u,low).
if action=="predict"
    b=varargin{1}; x=varargin{2}; low=varargin{3};
    if isempty(low), low=zeros(size(x,1),1); end
    y=zeros(size(x,1),numel(b.choice));
    for j=1:numel(b.models)
        columns=find(b.choice==j); if isempty(columns), continue; end
        values=predict(b.models{j},x,low); y(:,columns)=values(:,columns);
    end
    varargout={y}; return
end
assert(action=="fit");
x=varargin{1}; y=varargin{2}; low=varargin{3}; mode=string(varargin{4});
n=size(x,1); q=size(y,2);
if isempty(low), low=zeros(n,1); end
assert(all(isfinite(x),'all') && all(isfinite(y),'all') && n==size(y,1));
specs=candidates(mode); count=numel(specs);
errors=zeros(count,q); predictions=zeros(n,q,count);
for j=1:count
    for fold=1:n
        train=true(n,1); train(fold)=false;
        model=trainModel(x(train,:),y(train,:),low(train,:),specs(j));
        predictions(fold,:,j)=predict(model,x(fold,:),low(fold,:));
    end
    errors(j,:)=sqrt(mean((predictions(:,:,j)-y).^2,1));
end
[rmse,choice]=min(errors,[],1); models=cell(count,1); fitted=zeros(n,q); loo=fitted;
labels=strings(q,1); lambda=zeros(q,1); ell=lambda;
for j=1:count
    columns=find(choice==j); if isempty(columns), continue; end
    models{j}=trainModel(x,y,low,specs(j)); values=predict(models{j},x,low);
    fitted(:,columns)=values(:,columns); loo(:,columns)=predictions(:,columns,j);
    labels(columns)=specs(j).name; lambda(columns)=specs(j).lambda; ell(columns)=specs(j).ell;
end
b=struct('models',{models},'choice',choice,'loo_predictions',loo,'candidate_rmse',errors, ...
    'specs',specs,'training_count',n,'mode',mode);
metrics=table((1:q)',labels,lambda,ell,rmse',sqrt(mean((fitted-y).^2,1))',repmat(n,q,1), ...
    'VariableNames',{'target_index','selected_model','ridge_lambda','kernel_length','loo_rmse','training_rmse','training_count'});
varargout={b,metrics};
end

function specs=candidates(mode)
specs=struct('name',{},'input',{},'kind',{},'trend',{},'lambda',{},'ell',{});
if mode=="smooth"
    for lambda=[1e-8 1e-4 .1], append("full_quadratic_ridge","u","linear",2,lambda,0); end
    for trend=1:2
        for ell=[.5 1 2]
            for lambda=[1e-8 1e-4 .1]
                append("gaussian_rbf_trend"+trend,"u","rbf",trend,lambda,ell);
            end
        end
    end
else
    append("identity","u","zero",0,0,0);
    append("mean","u","mean",0,0,0); append("median","u","median",0,0,0);
    append("affine(u)","u","linear",1,1e-10,0);
    if mode=="correction"
        append("affine(low)","low","linear",1,1e-10,0);
        append("affine([u,low])","both","linear",1,1e-10,0);
    end
    for lambda=[1e-8 1e-3 .1], append("quad_diag_ridge([u,u.^2])","u2","linear",1,lambda,0); end
    inputs="u"; if mode=="correction", inputs=["u","both"]; end
    for input=inputs
        for ell=[.5 1 2]
            for lambda=[1e-6 .01], append("rbf("+input+")",input,"rbf",1,lambda,ell); end
        end
    end
end

    function append(name,input,kind,trend,lambda,ell)
        specs(end+1)=struct('name',name,'input',input,'kind',kind,'trend',trend,'lambda',lambda,'ell',ell);
    end
end

function m=trainModel(x,y,low,spec)
raw=inputs(x,low,spec.input); centre=mean(raw,1); scale=std(raw,0,1); scale(scale<1e-12)=1;
yc=mean(y,1); ys=std(y,0,1); ys(ys<1e-12)=1;
z=(raw-centre)./scale; response=(y-yc)./ys;
m=struct('spec',spec,'centre',centre,'scale',scale,'yc',yc,'ys',ys,'z',z, ...
    'beta',[],'gamma',[]);
if spec.kind=="zero", return; end
if spec.kind=="mean", m.beta=mean(y,1); return; end
if spec.kind=="median", m.beta=median(y,1); return; end
F=trendMatrix(z,spec.trend);
if spec.kind=="linear"
    penalty=spec.lambda*eye(size(F,2)); penalty(1,1)=0;
    m.beta=(F'*F+penalty)\(F'*response);
else
    K=kernel(z,z,spec.ell); A=K+spec.lambda*eye(size(K)); R=chol(A);
    invF=R\(R'\F); invY=R\(R'\response);
    m.beta=(F'*invF+1e-10*eye(size(F,2)))\(F'*invY);
    m.gamma=R\(R'\(response-F*m.beta));
end
end

function y=predict(m,x,low)
n=size(x,1); kind=m.spec.kind;
if kind=="zero", y=zeros(n,numel(m.yc)); return; end
if kind=="mean" || kind=="median", y=repmat(m.beta,n,1); return; end
z=(inputs(x,low,m.spec.input)-m.centre)./m.scale;
y=trendMatrix(z,m.spec.trend)*m.beta;
if kind=="rbf", y=y+kernel(z,m.z,m.spec.ell)*m.gamma; end
y=y.*m.ys+m.yc;
end

function raw=inputs(x,low,kind)
switch kind
    case "u", raw=x;
    case "low", raw=low;
    case "both", raw=[x low];
    case "u2", raw=[x x.^2];
    otherwise, error('MorphCh3:Regressor','Unknown regressor.');
end
end

function F=trendMatrix(z,order)
F=[ones(size(z,1),1) z];
if order==2
    F=[F z.^2 z(:,1).*z(:,2) z(:,1).*z(:,3) z(:,2).*z(:,3)];
end
end

function K=kernel(x,z,ell)
distance=max(0,sum(x.^2,2)+sum(z.^2,2)'-2*x*z');
K=exp(-distance/(2*ell^2));
end
