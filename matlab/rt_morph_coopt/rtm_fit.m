function model = rtm_fit(d)
%RTM_FIT Low-fidelity UK plus fitting-only LOOCV-selected MF/direct-HF models.
addpath(fullfile(d.options.project,'matlab','rigid6dof'));
nSamples=size(d.u,1); nVal=numel(d.val_ids); allowDHF=d.options.allow_direct_hf_competition;
train=true(nSamples,1); train(d.val_ids+1)=false;
low=cell(105,1); independent=low; correction=low; validationCorrection=low;
selectedBranch=strings(105,1); validationBranch=strings(105,1);
geometry=cell(12,1); holdGeometry=geometry; rows=cell(105,1); sensitivity=cell(42,1);
holdPred=zeros(nVal,105); productionPred=holdPred; lowPred=holdPred; corrected=zeros(nSamples,105);
for j=1:105
    k=ceil(j/21); coefficient=d.names(mod(j-1,21)+1); fit=d.fit_ids+1; val=d.val_ids+1;
    low{j}=universal_kriging_fit(d.u,d.low(:,j));
    independent{j}=universal_kriging_fit(d.u(train,:),d.low(train,j));
    lf=universal_kriging_predict(low{j},d.u);
    ilf=universal_kriging_predict(independent{j},d.u);
    [corrMF,mMF]=rtm_regression("fit",d.u(fit,:),d.high(fit,j)-lf(fit),lf(fit),"correction");
    branch="mf_correction"; correction{j}=corrMF; m=mMF; dhfRmse=nan;
    if allowDHF
        [corrDHF,mDHF]=rtm_regression("fit",d.u(fit,:),d.high(fit,j),[],"fluent_only");
        dhfRmse=mDHF.loo_rmse;
        if mDHF.loo_rmse<mMF.loo_rmse
            branch="direct_hf"; correction{j}=corrDHF; m=mDHF;
        end
    end
    selectedBranch(j)=branch;
    if branch=="direct_hf"
        corrected(:,j)=rtm_regression("predict",correction{j},d.u,[]);
    else
        corrected(:,j)=lf+rtm_regression("predict",correction{j},d.u,lf);
    end
    [vCorrMF,vmMF]=rtm_regression("fit",d.u(fit,:),d.high(fit,j)-ilf(fit),ilf(fit),"correction");
    vBranch="mf_correction"; validationCorrection{j}=vCorrMF;
    if allowDHF
        [vCorrDHF,vmDHF]=rtm_regression("fit",d.u(fit,:),d.high(fit,j),[],"fluent_only");
        if vmDHF.loo_rmse<vmMF.loo_rmse
            vBranch="direct_hf"; validationCorrection{j}=vCorrDHF;
        end
    end
    validationBranch(j)=vBranch;
    if vBranch=="direct_hf"
        holdPred(:,j)=rtm_regression("predict",validationCorrection{j},d.u(val,:),[]);
    else
        holdPred(:,j)=ilf(val)+rtm_regression("predict",validationCorrection{j},d.u(val,:),ilf(val));
    end
    productionPred(:,j)=corrected(val,j); lowPred(:,j)=ilf(val);
    truth=d.high(val,j); m.Mach=d.machs(k); m.coefficient=coefficient;
    m.selected_branch=branch; m.validation_branch=vBranch;
    m.mf_loo_rmse=mMF.loo_rmse; m.direct_hf_loo_rmse=dhfRmse;
    m.low_UK_LOO_RMSE=low{j}.loo_rmse; m.low_UK_LOO_Q2=low{j}.loo_r2;
    m.holdout_low_RMSE=sqrt(mean((ilf(val)-truth).^2));
    m.holdout_stage1_RMSE=sqrt(mean((productionPred(:,j)-truth).^2));
    m.holdout_stage2_RMSE=sqrt(mean((holdPred(:,j)-truth).^2)); rows{j}=m;
    if k==2 || k==3
        excluded=[7 19 49]; if k==3, excluded=40; end
        reduced=fit(~ismember(fit-1,excluded));
        small=rtm_regression("fit",d.u(reduced,:),d.high(reduced,j)-ilf(reduced),ilf(reduced),"correction");
        prediction=ilf(val)+rtm_regression("predict",small,d.u(val,:),ilf(val));
        n=(k-2)*21+mod(j-1,21)+1;
        sensitivity{n}=table(d.machs(k),coefficient,join(string(excluded),';'),numel(fit),numel(reduced), ...
            sqrt(mean((holdPred(:,j)-truth).^2)),sqrt(mean((prediction-truth).^2)), ...
            VariableNames=["Mach","coefficient","excluded_fit_groups","fit_count_with","fit_count_without", ...
            "holdout_RMSE_with","holdout_RMSE_without"]);
    end
    if mod(j,21)==0, fprintf('RTM fitted %d/105 aero targets\n',j); end
end
for j=1:12
    geometry{j}=universal_kriging_fit(d.u,d.geometry(:,j));
    holdGeometry{j}=universal_kriging_fit(d.u(train,:),d.geometry(train,j));
end
model=struct('data',d,'low',{low},'independent',{independent},'correction',{correction}, ...
    'validation_correction',{validationCorrection},'selected_branch',selectedBranch, ...
    'validation_branch',validationBranch,'geometry',{geometry},'hold_geometry',{holdGeometry}, ...
    'stage1_metrics',vertcat(rows{:}),'hold_predictions',holdPred,'stage1_predictions',productionPred, ...
    'hold_low',lowPred,'corrected',corrected,'sensitivity',vertcat(sensitivity{:}));
end
