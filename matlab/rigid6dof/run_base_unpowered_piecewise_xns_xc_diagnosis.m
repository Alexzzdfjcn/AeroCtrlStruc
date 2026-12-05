function summary = run_base_unpowered_piecewise_xns_xc_diagnosis(requestFile)
%RUN_BASE_UNPOWERED_PIECEWISE_XNS_XC_DIAGNOSIS Frozen geometry; no external solver calls.
request=jsondecode(fileread(requestFile)); project=request.project_dir; out=request.results_dir;
models=readtable(request.model_csv,'VariableNamingRule','preserve','TextType','string');
geometry=readtable(request.geometry_csv,'VariableNamingRule','preserve','TextType','string');
cfg=jsondecode(fileread(fullfile(project,'project_config_rigid_r1_closed_loop.json')));
source=load(fullfile(project,'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat'),'reference');
atm=load(fullfile(project,'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat'),'cases','records');
machs=[.6 1.4 4 8 12]; environment=zeros(5,3);
for k=1:5
    idx=find(atm.cases.source=="Native_Fluent_exact_structure" & atm.cases.Mach==machs(k),1);
    old=atm.records{idx}.P; environment(k,:)=[old.rho old.soundSpeed old.speed0];
end
assert(abs(geometry.bare_mass_kg(geometry.case=="M00_ref")-31535.26710577486)<1e-10);
coarse=unique([6.839:.25:13.339,7.35,13.339]); [scans,aggregate]=scan(coarse,"coarse");
good=aggregate.x_ns_m(aggregate.static_5Mach_feasible);
if isempty(good)
    [~,j]=min(aggregate.total_violation); good=aggregate.x_ns_m(j);
end
lo=max(6.839,min(good)-.25); hi=min(13.339,max(good)+.25);
fine=unique([lo:.05:hi,hi,6.839+.05*(ceil((lo-6.839)/.05):floor((hi-6.839)/.05))]);
fine=fine(~ismembertol(fine,coarse,1e-10,'DataScale',1));
[extra,extraAggregate]=scan(fine,"fine"); scans=[scans;extra]; aggregate=[aggregate;extraAggregate];
rawScanPoints=height(aggregate);
[~,uniquePoints]=unique(round(aggregate.x_ns_m,9),'stable'); aggregate=aggregate(uniquePoints,:);
[~,uniqueCases]=unique(round([scans.x_ns_m scans.Mach],9),'rows','stable'); scans=scans(uniqueCases,:);
scans=sortrows(scans,{'x_ns_m','Mach'}); aggregate=sortrows(aggregate,'x_ns_m');
feasible=find(aggregate.static_5Mach_feasible); chosen=feasible;
covered=feasible(aggregate.zero_elevator_extrapolation(feasible));
selection="HARD_CONSTRAINT_MAX_KA";
if ~isempty(covered), chosen=covered; selection="ZERO_ELEVATOR_EXTRAPOLATION_MAX_KA"; end
best20=NaN;
if ~isempty(feasible)
    [~,j]=max(aggregate.K_A(feasible)); best20=aggregate.x_ns_m(feasible(j));
    [~,j]=max(aggregate.K_A(chosen)); candidate=aggregate.x_ns_m(chosen(j));
else
    [~,j]=min(aggregate.total_violation); candidate=aggregate.x_ns_m(j); selection="NO_5MACH_FEASIBLE_XNS";
end
writetable(scans,fullfile(out,'xns_scan_cases.csv'),'Encoding','UTF-8');
writetable(aggregate,fullfile(out,'xns_scan_aggregate.csv'),'Encoding','UTF-8');
windows=[piecewise_xns_windows(aggregate,'static_5Mach_feasible',"HARD_20_DEG"); ...
    piecewise_xns_windows(aggregate,'zero_elevator_extrapolation',"ZERO_ELEVATOR_EXTRAPOLATION")];
writetable(windows,fullfile(out,'xns_feasible_windows.csv'),'Encoding','UTF-8');
allEvaluations=table(); selected=table(); hardware=[7.35 candidate];
coefficientRecords=cell(64,1); coefficientCount=0;
for h=1:2
    for name=["M00_ref","M01_center"]
        available=machs; if name=="M01_center", available=[.6 8 12]; end
        for mach=available
            k=find(machs==mach,1);
            [base,P,trim]=unpowered_piecewise_diagnosis_case(models,geometry,environment(k,:),name,mach,hardware(h),cfg,source.reference(k));
            hardwareNames=["baseline","candidate"]; base.hardware=hardwareNames(h);
            [~,~,coefficients]=piecewise_diagnosis_parameters(models,geometry,environment(k,:),name,mach,hardware(h));
            for reference=["bare","combined"]
                for side=["positive","negative"]
                    matrix=coefficients.(reference+"_"+side);
                    entry=struct('hardware',base.hardware,'case',name,'Mach',mach,'x_ns_m',hardware(h), ...
                        'reference',reference,'side',side,'negative_secant_available',P.negativeSecantAvailable);
                    for component=1:6
                        for column=1:5
                            entry.(sprintf('C%d_term%d',component,column))=matrix(component,column);
                        end
                    end
                    coefficientCount=coefficientCount+1; coefficientRecords{coefficientCount}=entry;
                end
            end
            assert(trim.status=="CONVERGED",'Unpowered:ControlTrim','Missing unpowered equilibrium.');
            timer=tic; [eval,choice,trajectory]=unpowered_piecewise_xc_search(P,trim,cfg,base);
            allEvaluations=[allEvaluations;eval]; selected=[selected;choice]; %#ok<AGROW>
            writetable(allEvaluations,fullfile(out,'xc_search_evaluations.csv'),'Encoding','UTF-8');
            writetable(selected,fullfile(out,'xc_selected_comparison.csv'),'Encoding','UTF-8');
            filename=sprintf('trajectory_%s_%s_Ma%g.csv',base.hardware,name,mach);
            writetable(trajectory,fullfile(out,filename),'Encoding','UTF-8');
            fprintf('UNPOWERED_BTT_XC %s %s Ma=%g xns=%.6f J=%.8g feasible=%d elapsed=%.1fs\n', ...
                base.hardware,name,mach,hardware(h),choice.J_Ck(2),choice.R1_feasible(2),toc(timer));
        end
    end
end
writetable(struct2table(vertcat(coefficientRecords{:})),fullfile(out,'piecewise_model_coefficients.csv'),'Encoding','UTF-8');
summary=struct('status','COMPLETED_WITH_MODEL_COVERAGE_LIMITATIONS','model','UNPOWERED_FROZEN_POINT_BTT','thrust_N',0,'n_z',[1 1 1 .89 .75],'candidate_x_ns_m',candidate, ...
    'candidate_selection',selection,'full_20deg_max_KA_x_ns_m',best20, ...
    'scan_points',height(aggregate),'raw_scan_point_evaluations',rawScanPoints, ...
    'scan_case_rows',height(scans),'controller_conditions',height(selected)/2, ...
    'controller_evaluations',height(allEvaluations),'grid_candidates_per_condition',45, ...
    'local_candidates_per_condition',20,'local_trajectory_simulations_per_condition',40, ...
    'selected_trajectory_replay_simulations_per_condition',4,'R1_feasible_selected',sum(selected.R1_feasible), ...
    'all_feasible_selected',sum(selected.all_feasible),'matlab_version',version,'max_trim_rhs_residual',max(scans.rhs_residual), ...
    'max_symmetric_alpha_difference_deg',max(abs(scans.symmetric_alpha_difference_deg)), ...
    'max_symmetric_elevator_difference_deg',max(abs(scans.symmetric_elevator_difference_deg)), ...
    'max_care_relative_residual',max(selected.care_relative_residual), ...
    'max_jacobian_relative_difference',max(selected.jacobian_relative_difference), ...
    'static_feasible_scan_points',sum(aggregate.static_5Mach_feasible), ...
    'zero_elevator_extrapolation_scan_points',sum(aggregate.zero_elevator_extrapolation));
fid=fopen(fullfile(out,'matlab_diagnosis_summary.json'),'w','n','UTF-8');
cleanup=onCleanup(@()fclose(fid)); fprintf(fid,'%s\n',jsonencode(summary,'PrettyPrint',true));

    function [T,A]=scan(points,stage)
        records=cell(numel(points)*5,1); groups=cell(numel(points),1);
        for ii=1:numel(points)
            local=cell(5,1);
            for kk=1:5
                local{kk}=unpowered_piecewise_diagnosis_case(models,geometry,environment(kk,:),"M00_ref",machs(kk),points(ii),cfg,source.reference(kk));
                local{kk}.scan_stage=stage; records{5*(ii-1)+kk}=local{kk};
            end
            rows=vertcat(local{:}); valid=all([rows.static_feasible]);
            groups{ii}=struct('x_ns_m',points(ii),'K_A',mean([rows.LD_ratio]), ...
                'static_5Mach_feasible',valid,'zero_elevator_extrapolation',valid && all([rows.trim_elevator_in_sample_interval]), ...
                'total_violation',sum([rows.violation]),'scan_stage',stage);
        end
        T=struct2table(vertcat(records{:})); A=struct2table(vertcat(groups{:}));
    end
end
