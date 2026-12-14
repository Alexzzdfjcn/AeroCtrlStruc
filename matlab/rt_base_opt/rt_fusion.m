function [data,models] = rt_fusion(cfg)
%RT_FUSION Training-only correction selection with geometry-level holdouts.
read=@(p)readtable(p,Encoding='UTF-8',TextType='string',VariableNamingRule='preserve');
low=sortrows(read(cfg.low_csv),{'mach','shape_id'}); mass=sortrows(read(cfg.mass_csv),'shape_id');
high=sortrows(read(cfg.high_csv),{'mach','geometry_id'});
manifest=jsondecode(fileread(cfg.manifest)); cases=manifest.cases;
assert(height(low)==305 && height(mass)==61 && height(high)==80 && numel(cases)==480);
assert(isequal(mass.shape_id,(0:60)') && all(string(high.complete_six_states)=="True"));
states=["REF","ALPHA_p5","BETA_p5","DE_p15","DA_p10","DR_p15"];
for s=states, assert(all(high.(s+"_status")=="MONITOR_CONVERGED")); end
train=[0 26 40 19 23 27 41 52 55 56 58 60]; test=[32 44 22 36];
X=mass{:,{'Lhead','Hbody','Wbody'}};
Y=zeros(61,117); Y(:,1:3)=mass{:,{'bare_mass_kg','cg_x_m','cg_z_m'}};
raw=mass{:,{'Ixx_kg_m2','Iyy_kg_m2','Izz_kg_m2','Ixy_kg_m2','Ixz_kg_m2','Iyz_kg_m2'}};
% pyNastran exports positive products; FRD tensor has [Ixy,-Ixz,Iyz].
raw(:,5)=-raw(:,5); Y(:,7:12)=raw;
names=["bare_mass_kg","cg_x_m","cg_z_m","sref","cref","bref","Ixx","Iyy","Izz","Ixy","Ixz","Iyz"];
alpha=zeros(1,5); q=alpha; speed=alpha; rho=alpha;
models=cell(5,21); comparison=cell(105,1); residual=cell(105,1); corrected=cell(5,1);
conditions=cell(5,1); leakage=0; matchError=0;
for k=1:5
    l=low(low.mach==cfg.mach(k),:); h=high(high.mach==cfg.mach(k),:);
    assert(isequal(l.shape_id,(0:60)') && height(h)==16);
    fit=h.sample_use=="拟合"; hold=h.sample_use=="独立验证";
    assert(isequal(sort(h.geometry_id(fit)),sort(train(:))) && isequal(sort(h.geometry_id(hold)),sort(test(:))));
    assert(isequal(l{:,{'Lhead','Hbody','Wbody'}},X));
    assert(isequal(l{:,{'bare_mass_kg','cg_x_m','cg_y_m','cg_z_m'}}, ...
        mass{:,{'bare_mass_kg','cg_x_m','cg_y_m','cg_z_m'}}));
    assert(all(l.height_km==cfg.height(k)) && all(l.load_factor==cfg.nz(k)));
    for i=1:height(h)
        row=l(l.shape_id==h.geometry_id(i),:);
        assert(isequal(row{:,{'Lhead','Hbody','Wbody','alpha_ref_deg','total_mass_kg','load_factor'}}, ...
            h{i,{'lhead_mm','hbody_mm','wbody_mm','alpha_ref_deg','mass_kg','load_factor'}}));
        c=cases([cases.geometry_id]==h.geometry_id(i) & [cases.mach]==cfg.mach(k));
        assert(numel(c)==6 && isequal(sort(string({c.state})),sort(states)));
        for j=1:6
            assert(isequal([c(j).sref_m2 c(j).cref_m c(j).bref_m c(j).q_pa],row{1,{'sref','cref','bref','q_pa'}}));
            assert(isequal(c(j).moment_origin_basic_m(:)',row{1,{'cg_x_m','cg_y_m','cg_z_m'}}));
            assert(isequal([c(j).lhead_mm c(j).hbody_mm c(j).wbody_mm c(j).alpha_ref_deg c(j).mass_kg c(j).load_factor], ...
                row{1,{'Lhead','Hbody','Wbody','alpha_ref_deg','total_mass_kg','load_factor'}}));
        end
    end
    ref=cases(find([cases.mach]==cfg.mach(k),1));
    q(k)=ref.q_pa; speed(k)=ref.velocity_m_s; rho(k)=ref.density_kg_m3;
    matchError=max(matchError,abs(.5*rho(k)*speed(k)^2/q(k)-1));
    alpha(k)=median(deg2rad(l.alpha_ref_deg));
    if k==1, Y(:,4:6)=l{:,{'sref','cref','bref'}}; end
    assert(isequal(Y(:,4:6),l{:,{'sref','cref','bref'}}));
    values=l{:,cfg.names}; out=l(:,["shape_id","mach","alpha_ref_deg","Lhead","Hbody","Wbody"]);
    for j=1:21
        name=cfg.names(j); hf=name; if ~endsWith(name,"0"), hf=name+"_per_rad"; end
        lo=values(h.geometry_id+1,j); truth=h.(hf); delta=truth-lo;
        [model,cv,selection]=rt_fit_correction(X(h.geometry_id(fit)+1,:)/1000,lo(fit),delta(fit),true);
        prediction=lo+ma37b_predict_correction(model,X(h.geometry_id+1,:)/1000,lo);
        values(:,j)=values(:,j)+ma37b_predict_correction(model,X/1000,values(:,j));
        % Refit after perturbing only held-out values: model must be identical.
        altered=delta; altered(hold)=altered(hold)+12345;
        check=rt_fit_correction(X(h.geometry_id(fit)+1,:)/1000,lo(fit),altered(fit),true);
        leakage=max(leakage,double(~isequaln(model,check)));
        n=(k-1)*21+j; e=prediction(hold)-truth(hold); el=lo(hold)-truth(hold);
        comparison{n}=table(cfg.mach(k),name,sqrt(mean(el.^2)),sqrt(mean(e.^2)), ...
            model.selection_cv_rmse,string(model.type),VariableNames= ...
            ["Mach","coefficient","RMSE_CBAERO","RMSE_corrected","training_LOOCV_RMSE","model"]);
        r=table(h.geometry_id,h.sample_use,repmat(cfg.mach(k),16,1),repmat(name,16,1), ...
            lo,truth,prediction,prediction-truth,VariableNames= ...
            ["geometry_id","sample_use","Mach","coefficient","low","truth","prediction","residual"]);
        r.training_cv_prediction=nan(16,1); r.training_cv_prediction(fit)=lo(fit)+cv;
        residual{n}=r; models{k,j}=struct('model',model,'selection',selection);
    end
    corrected{k}=[out,array2table(values,VariableNames=cfg.names)];
    shift=alpha(k)-deg2rad(l.alpha_ref_deg);
    values(:,1:3)=values(:,1:3)+values(:,4:6).*shift;
    Y(:,12+(k-1)*21+(1:21))=values;
    names=[names,"Ma"+string(cfg.mach(k))+"_"+cfg.names]; %#ok<AGROW>
    c=vertcat(comparison{(k-1)*21+(1:21)});
    conditions{k}=table(cfg.mach(k),12,4,sum(c.RMSE_corrected<c.RMSE_CBAERO), ...
        VariableNames=["Mach","training_geometries","holdout_geometries","improved_coefficients"]);
end
assert(leakage==0 && matchError<1e-12 && all(isfinite(Y),'all'));
out=fullfile(cfg.output_dir,'stage1_multifidelity');
writetable(vertcat(comparison{:}),fullfile(out,'holdout_comparison.csv'));
writetable(vertcat(residual{:}),fullfile(out,'predictions_and_residuals.csv'));
writetable(vertcat(corrected{:}),fullfile(out,'corrected_all_geometries.csv'));
writetable(vertcat(conditions{:}),fullfile(out,'condition_summary.csv'));
data=struct('X',X,'Y',Y,'names',names,'alpha',alpha,'q',q,'speed',speed,'rho',rho, ...
    'nz',cfg.nz,'mach',cfg.mach,'mass',mass,'DT',delaunayTriangulation(X), ...
    'max_abs_cg_y_m',max(abs(mass.cg_y_m)),'validation_target_leakage',leakage,'q_relative_error',matchError);
end
