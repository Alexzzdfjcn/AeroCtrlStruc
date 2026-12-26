function holdout = rtm_holdout(model)
%RTM_HOLDOUT Strict low/high holdout validation and paired identical-weight replays.
d=model.data; nSamples=size(d.u,1); nVal=numel(d.val_ids);
aero=cell(105,1); closed=cell(5*nVal,1); parity=cell(5,1);
for j=1:105
    k=ceil(j/21); truth=d.high(d.val_ids+1,j);
    aero{j}=table(d.val_ids',repmat(d.machs(k),nVal,1),repmat(d.names(mod(j-1,21)+1),nVal,1), ...
        truth,model.hold_low(:,j),model.stage1_predictions(:,j),model.hold_predictions(:,j), ...
        model.hold_predictions(:,j)-truth,VariableNames=["geometry_id","Mach","coefficient", ...
        "truth","low_UK","stage1_prediction","stage2_prediction","error"]);
end
for k=1:5
    [Y,~,cy]=rtm_predict(model,[0 0 0]); [N,~,ncy]=rtm_predict(model,[0 0 0],"true");
    sp=rtm_evaluate(Y,d.x_ns_m,d,d.referenceLD,cy); sn=rtm_evaluate(N,d.x_ns_m,d,d.referenceLD,ncy);
    parity{k}=table(d.machs(k),max(abs(Y(12+(k-1)*21+(1:21))-N(12+(k-1)*21+(1:21)))), ...
        sp.LD(k),sn.LD(k),sp.elevator(k),sn.elevator(k),sp.SM(k),sn.SM(k), ...
        VariableNames=["Mach","aero_max_abs_error","surrogate_LD","native_LD", ...
        "surrogate_de_deg","native_de_deg","surrogate_SM","native_SM"]);
    [P0,t0]=rtm_query_case(model,[0 0 0],k); [N0,n0]=rtm_query_case(model,[0 0 0],k,"true");
    names=string(d.baseline.control.weight_order); weights=zeros(1,8);
    for a=1:8, weights(a)=d.baseline.control.controllers(k).weights.(names(a)); end
    cp=rtm_lqi(rtm_linearize(P0,t0),weights,true); cn=rtm_lqi(rtm_linearize(N0,n0),weights,true);
    cfg=rtm_profile(d.options,d.machs(k)); beta=1.5; if k==1, beta=.99; end
    rp=rtm_metrics(rtm_simulate(P0,t0,cp.K,cfg),cp,beta,d.machs(k));
    rn=rtm_metrics(rtm_simulate(N0,n0,cn.K,cfg),cn,beta,d.machs(k));
    for field=["J_Ck","pitch_t90_s","roll_t90_s","roll_undershoot_deg","roll_end_error_pct", ...
            "GM_e_dB","GM_a_dB","GM_r_dB","PM_e_deg","PM_a_deg","PM_r_deg","r1_pass"]
        parity{k}.("surrogate_"+field)=rp.(field); parity{k}.("native_"+field)=rn.(field);
    end
    for j=1:nVal
        x=d.x(d.val_ids(j)+1,:); [P,tr,base]=rtm_query_case(model,x,k,"holdout");
        [N,nt,nb]=rtm_query_case(model,x,k,"true"); cfg=rtm_profile(d.options,P.mach);
        names=string(d.baseline.control.weight_order); w=zeros(1,8);
        for a=1:8, w(a)=d.baseline.control.controllers(k).weights.(names(a)); end
        design=rtm_lqi(rtm_linearize(P,tr),w,true);
        native=rtm_lqi(rtm_linearize(N,nt),w,true);
        s=rtm_simulate(P,tr,design.K,cfg); ns=rtm_simulate(N,nt,native.K,cfg);
        beta=1.5; if k==1, beta=.99; end
        r=rtm_controller_row(base,rtm_metrics(s,design,beta,P.mach),design);
        nr=rtm_controller_row(nb,rtm_metrics(ns,native,beta,P.mach),native);
        fields=["J_Ck","pitch_t90_s","pitch_overshoot_pct","pitch_hold_error_pct", ...
            "roll_t90_s","roll_overshoot_pct","roll_hold_error_pct","roll_end_error_pct", ...
            "roll_beta_peak_deg","roll_undershoot_deg","GM_e_dB","GM_a_dB","GM_r_dB", ...
            "PM_e_deg","PM_a_deg","PM_r_deg","sigma_max"];
        T=table(d.val_ids(j),P.mach,r.all_feasible,nr.all_feasible, ...
            VariableNames=["geometry_id","Mach","predicted_feasible","native_feasible"]);
        for field=fields
            T.("pred_"+field)=r.(field); T.("true_"+field)=nr.(field);
            T.("error_"+field)=r.(field)-nr.(field);
        end
        closed{(k-1)*nVal+j}=T;
    end
end
encoded=zeros(nSamples,12);
for j=1:12, encoded(:,j)=model.geometry{j}.loo_pred; end
inertia=zeros(nSamples,6);
for j=1:nSamples
    a=encoded(j,4:9); L=[exp(a(1)) 0 0;a(4) exp(a(2)) 0;a(5) a(6) exp(a(3))]; I=L*L';
    assert(all(eig(I)>0));
    inertia(j,:)=[I(1,1) I(2,2) I(3,3) I(1,2) I(1,3) I(2,3)];
end
truth=[d.bare_mass_kg+zeros(nSamples,1),d.total_mass_kg+zeros(nSamples,1),d.geometry(:,1:3),d.raw_inertia,d.geometry(:,10:12)];
prediction=[truth(:,1:2),encoded(:,1:3),inertia,encoded(:,10:12)];
quantities=["bare_mass_kg","total_mass_kg","cg_x_m","cg_y_m","cg_z_m", ...
    "Ixx","Iyy","Izz","Ixy","Ixz","Iyz","sref","cref","bref"];
error=prediction-truth; scale=max(abs(truth),[],1); scale=max(scale,eps);
massRows=table(quantities',sqrt(mean(error.^2,1))',max(abs(error),[],1)', ...
    (sqrt(mean(error.^2,1))./scale)',VariableNames=["quantity","LOO_RMSE", ...
    "LOO_max_abs_error","LOO_RMSE_normalized_by_max_abs"]);
holdout=struct('aero',vertcat(aero{:}),'closedloop',vertcat(closed{:}), ...
    'parity',vertcat(parity{:}),'mass',massRows);
end
