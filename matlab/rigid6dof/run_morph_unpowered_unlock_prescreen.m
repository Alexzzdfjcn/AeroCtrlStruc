function summary = run_morph_unpowered_unlock_prescreen(requestFile)
%RUN_MORPH_UNPOWERED_UNLOCK_PRESCREEN Read-only aerodynamic and hardware screening.
request=jsondecode(fileread(requestFile)); project=request.project_dir; out=request.results_dir;
models=readtable(request.model_csv,'VariableNamingRule','preserve','TextType','string');
actual=readtable(request.calibration_model_csv,'VariableNamingRule','preserve','TextType','string');
geometry=readtable(request.geometry_csv,'VariableNamingRule','preserve','TextType','string');
cfg=jsondecode(fileread(fullfile(project,'project_config_rigid_r1_closed_loop.json')));
source=load(fullfile(project,'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat'),'reference');
atm=load(fullfile(project,'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat'),'cases','records');
oldScan=readtable(request.step1b_scan_csv,'TextType','string','VariableNamingRule','preserve');
oldSelected=readtable(request.step1b_selected_csv,'TextType','string','VariableNamingRule','preserve');
machs=[.6 1.4 4 8 12]; environment=zeros(5,3); variants=["single_sided_delta","central_delta"];
for k=1:5
    j=find(atm.cases.source=="Native_Fluent_exact_structure" & atm.cases.Mach==machs(k),1);
    P=atm.records{j}.P; environment(k,:)=[P.rho P.soundSpeed P.speed0];
end
names=geometry.case; massError=0; continuity=0; roundtrip=0;
for name=names'
    for k=1:5
        [P,~,c]=morph_unpowered_prescreen_parameters(models,geometry,environment(k,:),name,machs(k),7.35);
        continuity=max(continuity,c.zero_continuity_error); roundtrip=max(roundtrip,c.reference_roundtrip_error);
        h=geometry(geometry.case==name,:); v=h{1,{'combined_Ixx_tensor_kg_m2','combined_Iyy_tensor_kg_m2', ...
            'combined_Izz_tensor_kg_m2','combined_Ixy_tensor_kg_m2','combined_Ixz_tensor_kg_m2','combined_Iyz_tensor_kg_m2'}};
        expected=[v(1) v(4) v(5);v(4) v(2) v(6);v(5) v(6) v(3)];
        cg=h{1,{'combined_cg_basic_x_m','combined_cg_basic_y_m','combined_cg_basic_z_m'}}';
        massError=max(massError,max([abs(P.Ibody(:)-expected(:));abs(P.cgBasic-cg);abs(P.mass-h.combined_mass_kg)]));
    end
end
assert(massError<1e-8 && continuity<1e-12 && roundtrip<1e-12,'MorphPrescreen:Regression','Mass/reference failed.');
coarse=unique(round([6.839:.25:13.339,13.339,7.35,8.839,unique(oldScan.x_ns_m)'],9));
scans=scan(coarse,"coarse_and_Step1B"); envelope=strategies(scans); fine=[];
for variant=variants
    for strategy=["P_F_M00","P_M_discrete_10pt"]
        a=envelope(envelope.model_variant==variant & envelope.strategy==strategy & envelope.Mach==.6,:);
        for field=["static_5Mach_feasible","zero_elevator_extrapolation"]
            indices=find(diff(a.(field))~=0);
            for j=indices'
                lo=max(6.839,a.x_ns_m(j)-.25); hi=min(13.339,a.x_ns_m(j+1)+.25);
                fine=[fine,6.839+.05*(ceil((lo-6.839)/.05):floor((hi-6.839)/.05))]; %#ok<AGROW>
            end
        end
    end
end
fine=setdiff(unique(round(fine,9)),coarse); scans=[scans;scan(fine,"boundary_0p05m")];
scans=sortrows(scans,{'model_variant','x_ns_m','Mach','case'}); envelope=strategies(scans);
writetable(scans,fullfile(out,'xns_morph_scan_cases.csv'),'Encoding','UTF-8');
writetable(envelope,fullfile(out,'xns_strategy_envelope.csv'),'Encoding','UTF-8');
windows=table();
for variant=variants
    for strategy=unique(envelope.strategy)'
        a=envelope(envelope.model_variant==variant & envelope.strategy==strategy & envelope.Mach==.6,:);
        w=[piecewise_xns_windows(a,'static_5Mach_feasible',"HARD_20_DEG"); ...
            piecewise_xns_windows(a,'zero_elevator_extrapolation',"ZERO_ELEVATOR_EXTRAPOLATION_15_DEG")];
        w.model_variant=repmat(variant,height(w),1); w.strategy=repmat(strategy,height(w),1); windows=[windows;w]; %#ok<AGROW>
    end
end
writetable(windows,fullfile(out,'xns_feasible_windows.csv'),'Encoding','UTF-8');
regression=0; fields={'trim_elevator_deg','trim_alpha_deg','SM','Cn_beta_dynamic','LD'};
for j=1:height(oldScan)
    r=scans(scans.model_variant=="single_sided_delta" & scans.case=="M00_ref" & ...
        scans.Mach==oldScan.Mach(j) & abs(scans.x_ns_m-oldScan.x_ns_m(j))<1e-9,:);
    assert(height(r)==1); regression=max(regression,max(abs(r{1,fields}-oldScan{j,fields})));
end
assert(regression<1e-10,'MorphPrescreen:Step1B','M00 static regression failed.');
pm=envelope(envelope.model_variant=="single_sided_delta" & envelope.strategy=="P_M_discrete_10pt" & envelope.Mach==.6,:);
eligible=find(pm.zero_elevator_extrapolation); selection="ZERO_ELEVATOR_EXTRAPOLATION_MAX_KA";
if isempty(eligible), eligible=find(pm.static_5Mach_feasible); selection="HARD_20_DEG_MAX_KA"; end
if isempty(eligible)
    [~,j]=sortrows([pm.total_violation,abs(pm.x_ns_m-7.35)],[1 2]); chosen=j(1); selection="NO_5MACH_FEASIBLE_MINIMUM_VIOLATION";
else
    [~,j]=sortrows([-pm.K_A(eligible),abs(pm.x_ns_m(eligible)-7.35)],[1 2]); chosen=eligible(j(1));
end
opt=pm.x_ns_m(chosen); hardware=unique([7.35 8.839 opt],'stable');
if numel(hardware)<3
    pool=envelope(envelope.model_variant=="single_sided_delta" & envelope.strategy=="P_M_min_de_10pt" & envelope.Mach==4,:);
    pool=pool(~ismembertol(pool.x_ns_m,hardware,1e-9,'DataScale',1),:);
    [~,j]=sortrows([~pool.selected_static_feasible,abs(pool.trim_elevator_deg),abs(pool.x_ns_m-7.35)],[1 2 3]);
    hardware(end+1)=pool.x_ns_m(j(1));
end
plan=table();
for h=1:numel(hardware)
    x=hardware(h);
    for mach=[4 1.4]
        pool=scans(scans.model_variant=="single_sided_delta" & scans.x_ns_m==x & scans.Mach==mach,:);
        valid=pool(pool.static_feasible,:);
        if isempty(valid)
            [~,j]=min(pool.violation); selectedNames=["M00_ref",pool.case(j)];
        else
            [~,j]=max(valid.LD); highestLD=valid.case(j);
            if mach==4, [~,j]=min(abs(valid.trim_elevator_deg));
            else, [~,j]=max(valid.Cn_beta_dynamic); end
            selectedNames=["M00_ref",highestLD,valid.case(j)];
        end
        for name=unique(selectedNames,'stable')
            plan=addPlan(plan,h,x,mach,name,"Ma4_or_Ma1p4_specialist");
        end
    end
end
for x=unique([opt 7.35],'stable')
    a=envelope(envelope.model_variant=="single_sided_delta" & envelope.strategy=="P_M_discrete_10pt" & envelope.x_ns_m==x,:);
    if x==7.35 && ~a.static_5Mach_feasible(1) && x~=opt, continue; end
    h=find(hardware==x,1);
    for j=1:height(a)
        plan=addPlan(plan,h,x,a.Mach(j),a.selected_case(j),"five_Mach_PM");
        plan=addPlan(plan,h,x,a.Mach(j),"M00_ref","same_hardware_M00");
    end
end
% Both historical stations are replayed at every Mach for the exact R1 regression.
for x=[7.35 8.839]
    h=find(hardware==x,1);
    for mach=machs, plan=addPlan(plan,h,x,mach,"M00_ref","Step1B_R1_regression"); end
end
evaluations=table(); selected=table();
for j=1:height(plan)
    item=plan(j,:); k=find(machs==item.Mach,1);
    [base,P,trim]=morph_unpowered_prescreen_case(models,geometry,environment(k,:),item.case,item.Mach,item.x_ns_m,cfg,source.reference(k));
    base.hardware=item.hardware; base.selection_role=item.selection_role;
    assert(trim.status=="CONVERGED",'MorphPrescreen:ControlTrim','Selected control case has no equilibrium.');
    timer=tic; [e,s,trajectory]=unpowered_piecewise_xc_search(P,trim,cfg,base);
    evaluations=[evaluations;e]; selected=[selected;s]; %#ok<AGROW>
    writetable(evaluations,fullfile(out,'btt_r1_search_evaluations.csv'),'Encoding','UTF-8');
    writetable(selected,fullfile(out,'btt_r1_selected_comparison.csv'),'Encoding','UTF-8');
    filename=sprintf('trajectory_%s_%s_Ma%g.csv',item.hardware,item.case,item.Mach);
    writetable(trajectory,fullfile(out,filename),'Encoding','UTF-8');
    fprintf('MORPH_UNPOWERED_BTT %d/%d %s %s Ma=%g xns=%.6f de=%.6f J=%.8g R1=%d elapsed=%.1fs\n', ...
        j,height(plan),item.hardware,item.case,item.Mach,item.x_ns_m,base.trim_elevator_deg,s.J_Ck(2),s.R1_feasible(2),toc(timer));
end
r1Regression=0; r1Fields={'xc_attitude','xc_integral','xc_input','J_Ck','elevator_peak_deg','aileron_peak_deg', ...
    'alpha_min_deg','alpha_max_deg','elevator_min_deg','elevator_max_deg','GM_min_db','PM_min_deg'};
for j=find(oldSelected.case=="M00_ref")'
    r=selected(selected.case=="M00_ref" & selected.Mach==oldSelected.Mach(j) & ...
        abs(selected.x_ns_m-oldSelected.x_ns_m(j))<1e-9 & selected.mode==oldSelected.mode(j),:);
    assert(height(r)==1); difference=abs(r{1,r1Fields}-oldSelected{j,r1Fields}); difference(isnan(difference))=0;
    r1Regression=max(r1Regression,max(difference));
    assert(r.R1_feasible==oldSelected.R1_feasible(j));
end
assert(r1Regression<1e-10,'MorphPrescreen:R1Regression','M00 R1 regression failed.');
calibration=table(); calibrationCases=["M01_center","M01_center","M01_center","M08_p40_2500_m25"]; calibrationMach=[.6 8 12 1.4];
for x=unique([7.35 8.839 opt],'stable')
    for j=1:4
        name=calibrationCases(j); mach=calibrationMach(j); k=find(machs==mach,1);
        a=morph_unpowered_prescreen_case(actual,geometry,environment(k,:),name,mach,x,cfg,source.reference(k),"actual_Fluent");
        for variant=variants
            p=morph_unpowered_prescreen_case(models,geometry,environment(k,:),name,mach,x,cfg,source.reference(k),variant);
            r=struct('case',name,'Mach',mach,'x_ns_m',x,'model_variant',variant, ...
                'actual_static_feasible',a.static_feasible,'predicted_static_feasible',p.static_feasible, ...
                'actual_coverage_status',a.coverage_status,'predicted_coverage_status',p.coverage_status);
            for field=string(fields)
                r.("predicted_"+field)=p.(field); r.("actual_"+field)=a.(field); r.("error_"+field)=p.(field)-a.(field);
            end
            r.risk="LOCAL_SECANT_MODEL_UNCERTAINTY";
            if mach==1.4, r.risk="TRANSONIC_SM_CN_BETA_DYNAMIC_MISMATCH_WARNING"; end
            calibration=[calibration;struct2table(r)]; %#ok<AGROW>
        end
    end
end
writetable(calibration,fullfile(out,'fluent_anchored_calibration.csv'),'Encoding','UTF-8');
summary=struct('status','COMPLETED_WITH_MODEL_COVERAGE_LIMITATIONS','thrust_N',0,'n_z',[1 1 1 .89 .75], ...
    'matlab_version',version,'morph_opt_xns_m',opt,'morph_opt_selection',selection,'representative_x_ns_m',hardware, ...
    'scan_points',numel(unique(scans.x_ns_m)),'scan_rows',height(scans),'model_variants',variants, ...
    'controller_conditions',height(plan),'controller_evaluations',height(evaluations),'weights_per_condition',65, ...
    'max_Steiner_absolute_error',massError,'max_reference_roundtrip_error',roundtrip, ...
    'max_zero_continuity_error',continuity,'M00_Step1B_static_max_abs_error',regression, ...
    'M00_Step1B_R1_max_abs_error',r1Regression,'M00_Step1B_static_rows',height(oldScan), ...
    'max_trim_scaled_residual',max(scans.scaled_trim_residual(scans.unpowered_trim=="CONVERGED")), ...
    'max_trim_rhs_residual',max(scans.rhs_residual(scans.unpowered_trim=="CONVERGED")), ...
    'max_care_relative_residual',max(evaluations.care_relative_residual), ...
    'max_jacobian_relative_difference',max(evaluations.jacobian_relative_difference), ...
    'minimum_controllability_rank',min(evaluations.controllability_rank), ...
    'optimized_R1_pass',sum(selected.R1_feasible & selected.mode=="optimized"), ...
    'optimized_all_pass',sum(selected.all_feasible & selected.mode=="optimized"));
fid=fopen(fullfile(out,'matlab_prescreen_summary.json'),'w','n','UTF-8');
cleanup=onCleanup(@()fclose(fid)); fprintf(fid,'%s\n',jsonencode(summary,'PrettyPrint',true));

    function T=scan(points,stage)
        records=cell(numel(points)*50*2,1); count=0;
        for scanVariant=variants
            for xx=points
                for nn=names'
                    for kk=1:5
                        count=count+1;
                        r=morph_unpowered_prescreen_case(models,geometry,environment(kk,:),nn,machs(kk),xx,cfg,source.reference(kk),scanVariant);
                        r.scan_stage=stage; records{count}=r;
                    end
                end
            end
        end
        T=table(); if count>0, T=struct2table(vertcat(records{1:count})); end
        fprintf('MORPH_STATIC_SCAN stage=%s stations=%d rows=%d\n',stage,numel(points),count);
    end
end

function E=strategies(T)
records=cell(numel(unique(T.x_ns_m))*50,1); count=0;
for variant=["single_sided_delta","central_delta"]
    for x=unique(T.x_ns_m)'
        pool=T(T.model_variant==variant & T.x_ns_m==x,:); fixed=unique(pool.case(pool.case~="M00_ref"));
        scores=zeros(numel(fixed),3);
        for j=1:numel(fixed)
            r=pool(pool.case==fixed(j),:); scores(j,:)=[~all(r.static_feasible),sum(r.violation),-mean(r.LD_ratio)];
        end
        valid=scores(:,1)==0; scores(valid,2)=0; [~,j]=sortrows(scores,[1 2 3]); best=fixed(j(1));
        for strategy=["P_F_M00","P_F_best_in_9pt","P_M_discrete_10pt","P_M_discrete_9pt","P_M_min_de_10pt"]
            rows=pool([],:);
            for mach=[.6 1.4 4 8 12]
                options=pool(pool.Mach==mach,:);
                if strategy=="P_F_M00"
                    options=options(options.case=="M00_ref",:);
                elseif strategy=="P_F_best_in_9pt"
                    options=options(options.case==best,:);
                elseif strategy=="P_M_discrete_9pt"
                    options=options(options.case~="M00_ref",:);
                end
                good=options(options.static_feasible,:);
                if isempty(good)
                    [~,j]=min(options.violation); r=options(j,:);
                elseif strategy=="P_M_min_de_10pt"
                    [~,j]=min(abs(good.trim_elevator_deg)); r=good(j,:);
                else
                    [~,j]=max(good.LD); r=good(j,:);
                end
                rows=[rows;r]; %#ok<AGROW>
            end
            allValid=all(rows.static_feasible); ka=NaN; if allValid, ka=mean(rows.LD_ratio); end
            for j=1:5
                r=rows(j,:); count=count+1;
                records{count}=struct('model_variant',variant,'strategy',strategy,'x_ns_m',x,'Mach',r.Mach, ...
                    'selected_case',r.case,'selected_static_feasible',r.static_feasible,'LD',r.LD,'LD_ratio',r.LD_ratio, ...
                    'trim_elevator_deg',r.trim_elevator_deg,'trim_alpha_deg',r.trim_alpha_deg,'SM',r.SM, ...
                    'Cn_beta_dynamic',r.Cn_beta_dynamic,'coverage_status',r.coverage_status, ...
                    'static_5Mach_feasible',allValid,'zero_elevator_extrapolation',allValid && all(rows.trim_elevator_in_sample_interval), ...
                    'K_A',ka,'total_violation',sum(rows.violation),'constraint_failures',r.constraint_failures);
            end
        end
    end
end
E=struct2table(vertcat(records{1:count})); E=sortrows(E,{'model_variant','strategy','x_ns_m','Mach'});
end

function plan=addPlan(plan,h,x,mach,name,role)
hardware="h"+string(h);
if ~isempty(plan)
    j=find(plan.x_ns_m==x & plan.Mach==mach & plan.case==name,1);
    if ~isempty(j), plan.selection_role(j)=plan.selection_role(j)+";"+role; return; end
end
plan=[plan;table(hardware,x,mach,name,role,'VariableNames',{'hardware','x_ns_m','Mach','case','selection_role'})];
end
