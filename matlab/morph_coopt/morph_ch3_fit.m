function model = morph_ch3_fit(d)
%MORPH_CH3_FIT Twelve-ID fusion, 61-point smooth model and 57-point holdout.
fit=d.fit_ids+1; val=d.val_ids+1; nTargets=size(d.low,2);
correction=cell(nTargets,1); fluent=correction; metrics=cell(nTargets,1);
corrected=zeros(size(d.low)); fluentOnly=corrected;
for j=1:nTargets
    [correction{j},m]=morph_ch3_regression("fit",d.u(fit,:),d.high(fit,j)-d.low(fit,j),d.low(fit,j),"correction");
    corrected(:,j)=d.low(:,j)+morph_ch3_regression("predict",correction{j},d.u,d.low(:,j));
    [fluent{j},fm]=morph_ch3_regression("fit",d.u(fit,:),d.high(fit,j),zeros(numel(fit),0),"fluent_only");
    fluentOnly(:,j)=morph_ch3_regression("predict",fluent{j},d.u,zeros(size(d.u,1),0));
    m.target_index=j; m.Mach=d.machs(ceil(j/18)); m.coefficient=d.targets(mod(j-1,18)+1);
    m.validation_rmse=sqrt(mean((corrected(val,j)-d.high(val,j)).^2));
    m.fluent_only_model=fm.selected_model; m.fluent_only_loo_rmse=fm.loo_rmse;
    m.fluent_only_validation_rmse=sqrt(mean((fluentOnly(val,j)-d.high(val,j)).^2));
    m.fit_ids=join(string(d.fit_ids),';'); m.validation_ids=join(string(d.val_ids),';'); metrics{j}=m;
end
[smooth,stage2]=morph_ch3_regression("fit",d.u,[corrected d.geometry],zeros(61,0),"smooth");
train=true(61,1); train(val)=false;
[holdout,holdMetrics]=morph_ch3_regression("fit",d.u(train,:),[corrected(train,:) d.geometry(train,:)],zeros(57,0),"smooth");
stage2.Mach=[repelem(d.machs,18) zeros(1,12)]';
stage2.coefficient=[repmat(d.targets,1,5) d.geometry_names]';
stage2.holdout57_loo_rmse=holdMetrics.loo_rmse;
pred=morph_ch3_regression("predict",holdout,d.u(val,:),zeros(4,0));
truth=[d.high(val,:) d.geometry(val,:)];
stage2.holdout57_validation_rmse=sqrt(mean((pred-truth).^2,1))';
model=struct('data',d,'stage1',{correction},'fluent_only_models',{fluent},'corrected',corrected, ...
    'fluent_only',fluentOnly,'smooth',smooth,'holdout',holdout,'holdout_training_ids',d.ids(train), ...
    'stage1_metrics',vertcat(metrics{:}),'stage2_metrics',stage2);
end
