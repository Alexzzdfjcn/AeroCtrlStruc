function summary = run_knee_backsubstitution_eval(requestFile)
%RUN_KNEE_BACKSUBSTITUTION_EVAL Exact Knee replay with frozen fusion/UK models.
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
root=fullfile(project,'output','MA37B_Base_knee_backsubstitution');
out=fullfile(root,'results_analysis');
if ~isfolder(out), mkdir(out); end
if nargin<1, requestFile=fullfile(root,'evaluation_request.json'); end
request=readstruct(requestFile);
originalPath=path; cleanup=onCleanup(@()path(originalPath));
addpath(fullfile(project,'matlab','ma37b_multifidelity'));
s=load(fullfile(project,'output','MA37B_Base_fixed_4d_kriging_optimization', ...
    'results_analysis','kriging_4d_opt_results.mat'));
f=load(fullfile(project,'output','MA37B_Base_5Mach_multifidelity','results_analysis','fusion_models.mat'));
cfg=readstruct(fullfile(project,'project_config_rigid_r1_closed_loop.json'));
opt=s.cfg; coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e", ...
    "Cm0","Cm_alpha","Cm_delta_e","CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
rep=s.representatives{end};
assert(contains(rep.name,'Knee') && numel(rep.x)==4 && all(isfinite(rep.x)));
x=[-521.6359493701269 16.90827800412832 -321.7924703273953 7.8816379661041145];
if isfield(request,'physical_geometry_mm')
    assert(max(abs(request.physical_geometry_mm(:)'-x(1:3)))<1e-10,'Knee:PhysicalGeometry','Native geometry identity changed.');
end
assert(numel(s.models)==87 && numel(f.models)==5);
native=readtable(request.native_workbook,'Sheet','模型系数','VariableNamingRule','preserve','TextType','string','UseExcel',false);
native=sortrows(native,'Ma');
assert(height(native)==5 && isequal(native.Ma,[.6;1.4;4;8;12]));
assert(max(abs(native{:,{'Lhead','Hbody','Wbody'}}-x(1:3)),[],'all')<1e-10);
mass=base_structure_inertia_from_json(request.mass_json);
assert(max(abs(native.('mass (kg)')-mass.mass_kg))<1e-8);
assert(max(vecnorm(native{:,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}-mass.cg_basic_m',2,2))<1e-8);
assert(all(isfinite(native{:,coef}),'all'));
corrected=native; Y=zeros(1,87);
for j=1:87, Y(j)=universal_kriging_predict(s.models{j},x(1:3)); end
newY=zeros(1,87);
for j=1:87, newY(j)=universal_kriging_predict(s.models{j},rep.x(1:3)); end
assert(max(abs(newY-rep.Y))<1e-8,'Knee:NewRepresentative','New representative replay differs.');
geometryShift=table(["Lhead_mm";"Hbody_mm";"Wbody_mm";"x_ns_m"],x',rep.x',rep.x'-x', ...
    'VariableNames',{'quantity','native_geometry_old_design','NSGA2_Knee_new','new_minus_old'});
writetable(geometryShift,fullfile(out,'optimization_geometry_shift.csv'),'Encoding','UTF-8');
positions=[x(4) rep.x(4) rep.x(4)]; predictions=[Y;Y;newY];
names=["Native_geometry_old_xns";"Native_geometry_new_xns";"NSGA2_Knee_new"];
predictedDesigns=cell(3,1);
for j=1:3
    result=base_fixed_4d_evaluate(predictions(j,:),positions(j),s.data,opt,s.reference,4000);
    geom=x(1:3); if j==3, geom=rep.x(1:3); end
    predictedDesigns{j}=struct('case_id',names(j),'Lhead_mm',geom(1),'Hbody_mm',geom(2), ...
        'Wbody_mm',geom(3),'x_ns_m',positions(j),'K_A',result.KA, ...
        'max_abs_load_elevator_deg',result.peak,'constraint_violation',result.V,'valid',result.valid);
end
writetable(struct2table(vertcat(predictedDesigns{:})),fullfile(out,'optimization_prediction_comparison.csv'),'Encoding','UTF-8');
proxy=native;
proxyMass=struct('mass_kg',Y(1),'cg_basic_m',[Y(2);0;Y(3)], ...
    'inertia_body_kg_m2',[Y(7) Y(10) Y(11);Y(10) Y(8) Y(12);Y(11) Y(12) Y(9)]);
compare=cell(75,1); supportRows=cell(5,1);
for k=1:5
    model=f.models{k}; assert(abs(model.config.mach-native.Ma(k))<1e-12);
    for j=1:15
        key=coef(j); if contains(key,'_'), key=key+"_per_rad"; end
        id=find(string(model.target_names)==key); assert(isscalar(id));
        low=native.(coef(j))(k);
        value=ma37b_predict_correction(model.regressors{id},x(1:3)/1000,low);
        if model.mode(id)=="FUSION", value=value+low; end
        corrected.(coef(j))(k)=value;
    end
    z=(x(1:3)/1000-model.support_center)./model.support_scale;
    zt=(model.training_geometry_m-model.support_center)./model.support_scale;
    inside=~isnan(tsearchn(zt,delaunayn(zt),z));
    supportRows{k}=struct('Mach',native.Ma(k),'inside_fusion_training_hull',inside, ...
        'nearest_training_distance',min(vecnorm(zt-z,2,2)));
    predicted=Y(12+(k-1)*15+(1:15));
    predicted([1 4 7])=predicted([1 4 7])+predicted([2 5 8])*(native.('alpha0 (rad)')(k)-s.data.alpha(k));
    proxy{k,coef}=predicted;
    proxy{k,{'mass (kg)','Xref_A (m)','Yref_A (m)','Zref_A (m)','Sref (m2)','Cref (m)','Bref (m)'}}= ...
        [Y(1),Y(2),0,Y(3),Y(4:6)];
    common=commonReference(predicted,proxy(k,:),native(k,:));
    for j=1:15
        a=native.(coef(j))(k); b=corrected.(coef(j))(k); c=common(j);
        compare{(k-1)*15+j}=struct('Mach',native.Ma(k),'coefficient',coef(j), ...
            'alpha_ref_deg',native.('alpha_trim (deg)')(k),'native_CBAERO',a,'multifidelity_corrected',b, ...
            'kriging_common_reference',c,'kriging_own_reference',predicted(j), ...
            'corrected_minus_kriging',b-c,'absolute_error',abs(b-c),'relative_error',relativeError(b,c));
    end
end
comparison=struct2table(vertcat(compare{:}));
writetable(comparison,fullfile(out,'aero_native_corrected_kriging.csv'),'Encoding','UTF-8');
writetable(struct2table(vertcat(supportRows{:})),fullfile(out,'fusion_prediction_support.csv'),'Encoding','UTF-8');
writetable(corrected,fullfile(out,'corrected_model_coefficients.csv'),'Encoding','UTF-8');
I=mass.inertia_body_kg_m2;
exact=[mass.mass_kg,mass.cg_basic_m',native{1,{'Sref (m2)','Cref (m)','Bref (m)'}}, ...
    I(1,1),I(2,2),I(3,3),I(1,2),I(1,3),I(2,3)]';
prediction=[Y(1),Y(2),0,Y(3),Y(4:12)]';
fields=["mass_kg","cg_x_BASIC_m","cg_y_BASIC_m","cg_z_BASIC_m","Sref_m2","Cref_m","Bref_m", ...
    "Ixx_FRD_kg_m2","Iyy_FRD_kg_m2","Izz_FRD_kg_m2","Ixy_FRD_kg_m2","Ixz_FRD_kg_m2","Iyz_FRD_kg_m2"]';
structureComparison=table(fields,exact,prediction,abs(prediction-exact),relativeError(exact,prediction), ...
    'VariableNames',{'quantity','exact','kriging','absolute_error','relative_error'});
writetable(structureComparison,fullfile(out,'structure_exact_kriging.csv'),'Encoding','UTF-8');
tables={corrected,proxy}; masses={mass,proxyMass}; labels=["Corrected_exact_structure","Kriging_surrogate"];
hasFluent=strlength(string(request.fluent_coefficients))>0;
if hasFluent
    fluent=readtable(request.fluent_coefficients,'TextType','string','VariableNamingRule','preserve');
    fluent=sortrows(fluent,'mach'); assert(height(fluent)==5 && isequal(fluent.mach,native.Ma));
    assert(all(ismember(lower(string(fluent.complete_five_states)),["true","1"])) && all(fluent.geometry_id==61));
    assert(max(abs(fluent{:,{'lhead_mm','hbody_mm','wbody_mm'}}-x(1:3)),[],'all')<1e-9);
    assert(max(abs(fluent.alpha_ref_deg-native.('alpha_trim (deg)')))<1e-9 && max(abs(fluent.mass_kg-mass.mass_kg))<1e-5);
    for state=["REF","ALPHA_p5","BETA_p5","DE_p15","DA_p10"]
        assert(all(ismember(fluent.(state+"_status"),["MONITOR_CONVERGED","ITERATION_LIMIT_SAVED"])));
    end
    high=native;
    for j=1:15
        key=coef(j); if contains(key,'_'), key=key+"_per_rad"; end
        high.(coef(j))=fluent.(key);
    end
    assert(all(isfinite(high{:,coef}),'all'));
    comparison.native_Fluent=zeros(75,1);
    for k=1:5, comparison.native_Fluent((k-1)*15+(1:15))=high{k,coef}'; end
    comparison.corrected_minus_Fluent=comparison.multifidelity_corrected-comparison.native_Fluent;
    comparison.kriging_minus_Fluent=comparison.kriging_common_reference-comparison.native_Fluent;
    comparison.corrected_Fluent_relative_error=relativeError(comparison.native_Fluent,comparison.multifidelity_corrected);
    comparison.kriging_Fluent_relative_error=relativeError(comparison.native_Fluent,comparison.kriging_common_reference);
    writetable(comparison,fullfile(out,'aero_Fluent_validation.csv'),'Encoding','UTF-8');
    tables{end+1}=high; masses{end+1}=mass; labels(end+1)="Native_Fluent_exact_structure";
end
baseline=readtable(fullfile(project,cfg.fluent_csv),'TextType','string');
for sid=[0 55]
    rows=s.data.source(s.data.source.('外形序号')==sid,:); rows=sortrows(rows,'Ma');
    for k=1:5
        for j=1:15
            key=coef(j); if contains(key,'_'), key=key+"_per_rad"; end
            ix=baseline.geometry_id==sid & baseline.mach==rows.Ma(k) & baseline.coefficient==key;
            assert(nnz(ix)==1); rows.(coef(j))(k)=baseline.Fluent(ix);
        end
    end
    folder=fullfile(cfg.structure_root,sprintf('MA37B_DOE_Base_New_%d',sid),'structure','results_analysis','mass_properties.json');
    tables{end+1}=rows; masses{end+1}=base_structure_inertia_from_json(folder); labels(end+1)="Native_Fluent_shape"+sid; %#ok<AGROW>
end
xns=[7.350 7.8816379661041145];
if all(abs(rep.x(4)-xns)>1e-4), xns(end+1)=rep.x(4); end
if isfield(request,'x_ns_m')
    assert(numel(request.x_ns_m)==numel(xns) && max(abs(request.x_ns_m(:)'-xns))<1e-10);
end
caseRows=cell(numel(tables)*numel(xns)*5,1); records=cell(size(caseRows)); count=0;
options=cfg; options.alpha_search_bounds_deg=cfg.physical_alpha_bounds_deg;
options.pitch_authority_tolerance=cfg.criterion_tolerance;
for g=1:numel(tables)
    for position=xns
        for k=1:5
            count=count+1; row=tables{g}(k,:); sm=masses{g}; env=s.data.environment((k-1)*61+1,:);
            P=base_fusion_parameters(row,env,struct('inertiaBodyKgM2',sm.inertia_body_kg_m2));
            [row,P,info]=base_cg_shift_parameters(row,P,sm, ...
                struct('mode','conm2','mass_kg',4000,'xyz_basic_m',[position,sm.cg_basic_m(2:3)']));
            loadTrim=base_load_trim(row,options); trim=base_fusion_trim(P,cfg);
            assert(loadTrim.status=="LIFT_AND_PITCH_BALANCED" && trim.status=="MATHEMATICAL_TRIM");
            assert(trim.nonnegativeThrust && trim.thrust>0,'Knee:Thrust','R1 requires a positive-thrust strict 1g reference.');
            metrics=base_fusion_metrics(P,trim,cfg);
            loadState=loadTrim; loadState.alpha=deg2rad(loadTrim.alpha_deg); loadState.elevator=deg2rad(loadTrim.elevator_deg);
            loadState.thrust=P.qReference*P.Sref*loadTrim.CD/cos(loadState.alpha);
            loadState.x=[P.position0;P.speed0*[cos(loadState.alpha);0;sin(loadState.alpha)];0;loadState.alpha;0;zeros(3,1)];
            loadState.u=[loadState.elevator;0;loadState.thrust]; loadState.dx=max37b_rigid_rhs(loadState.x,loadState.u,P);
            loadMetrics=base_fusion_metrics(P,loadState,cfg);
            design=rigid_r1_lqi_design(P,trim,metrics,cfg);
            pitch=rigid_r1_simulate(P,trim,design,cfg,'pitch'); roll=rigid_r1_simulate(P,trim,design,cfg,'roll');
            p=pitch.summary; a=roll.summary;
            caseRows{count}=struct('source',labels(g),'x_ns_m',position,'Mach',row.Ma,'H_km',row.('H (km)'), ...
                'n_z',row.n_z,'mass_kg',P.mass,'cg_x_BASIC_m',P.cgBasic(1), ...
                'load_alpha_deg',loadTrim.alpha_deg,'load_elevator_deg',loadTrim.elevator_deg,'LD',loadTrim.CL/loadTrim.CD, ...
                'LD_ratio',loadTrim.CL/loadTrim.CD/s.reference(k),'load_static_margin',loadMetrics.staticMargin, ...
                'load_LCDP',loadMetrics.lcdp,'load_Cn_beta_dynamic',loadMetrics.CnBetaDynamic, ...
                'strict_1g_alpha_deg',rad2deg(trim.alpha),'strict_1g_elevator_deg',rad2deg(trim.elevator), ...
                'strict_1g_static_margin',metrics.staticMargin,'strict_1g_LCDP',metrics.lcdp,'strict_1g_Cn_beta_dynamic',metrics.CnBetaDynamic, ...
                'acceleration_residual',trim.accelerationResidual,'angular_residual',trim.angularResidual, ...
                'sigma_max_per_s',design.sigmaMax,'GM_e_db',design.GM_dB(1),'GM_a_db',design.GM_dB(2),'GM_T_db',design.GM_dB(3), ...
                'PM_e_deg',design.PM_deg(1),'PM_a_deg',design.PM_deg(2),'PM_T_deg',design.PM_deg(3), ...
                'margin_pass',design.marginPass,'J_Ck',(p.J_active+a.J_active)/2, ...
                'elevator_peak_deg',max(p.elevator_peak_deg,a.elevator_peak_deg),'aileron_peak_deg',max(p.aileron_peak_deg,a.aileron_peak_deg), ...
                'elevator_rate_peak_deg_s',max(p.elevator_rate_peak_deg_s,a.elevator_rate_peak_deg_s), ...
                'aileron_rate_peak_deg_s',max(p.aileron_rate_peak_deg_s,a.aileron_rate_peak_deg_s),'beta_peak_deg',max(p.beta_peak_deg,a.beta_peak_deg), ...
                'no_saturation',p.no_saturation && a.no_saturation,'bounded',p.bounded && a.bounded);
            records{count}=struct('source',labels(g),'x_ns_m',position,'P',P,'massInfo',info,'load',loadTrim,'trim',trim, ...
                'metrics',metrics,'load_metrics',loadMetrics,'design',design,'pitch',pitch,'roll',roll);
            fprintf('Knee %d/%d %s xns=%.9g Ma=%g J=%.6g sigma=%+.5g\n',count,numel(caseRows),labels(g),position,row.Ma,caseRows{count}.J_Ck,design.sigmaMax);
        end
    end
end
cases=struct2table(vertcat(caseRows{:}));
writetable(cases,fullfile(out,'sixdof_R1_by_condition.csv'),'Encoding','UTF-8');
groupRows=cell(numel(tables)*numel(xns),1); n=0;
for g=1:numel(tables)
    for position=xns
        n=n+1; r=cases(cases.source==labels(g) & cases.x_ns_m==position,:);
        pass=all(abs(r.load_elevator_deg)<=opt.control_limit_deg) && all(r.load_static_margin>=opt.static_margin_min(:)) ...
            && all(r.load_Cn_beta_dynamic>opt.criterion_tolerance) && all(r.load_LCDP(1:2)>opt.criterion_tolerance) ...
            && all(r.LD_ratio>=opt.ld_ratio_min) && all(r.margin_pass & r.no_saturation & r.bounded);
        groupRows{n}=struct('source',labels(g),'x_ns_m',position,'K_A',opt.weights(:)'*r.LD_ratio, ...
            'max_abs_load_elevator_deg',max(abs(r.load_elevator_deg)),'J_C',cfg.condition_weights(:)'*r.J_Ck, ...
            'max_sigma_per_s',max(r.sigma_max_per_s),'min_GM_db',min(r{:,{'GM_e_db','GM_a_db','GM_T_db'}},[],'all'), ...
            'min_PM_deg',min(r{:,{'PM_e_deg','PM_a_deg','PM_T_deg'}},[],'all'),'all_existing_criteria_pass',pass);
    end
end
groups=struct2table(vertcat(groupRows{:}));
writetable(groups,fullfile(out,'sixdof_R1_group_comparison.csv'),'Encoding','UTF-8');
summary=struct('status','STAGE2A_LOCAL_REPLAY_COMPLETE','matlab_version',version,'nastran_calls',0, ...
    'model_count',87,'condition_count',5,'nonstructural_mass_kg',4000,'x_ns_m',xns, ...
    'R1_trials',2*height(cases),'R1_controller','same_default_Bryson_LQI_per_case_no_extra_tuning', ...
    'Fluent_status','PENDING_REMOTE_RESULTS','coefficient_engineering_error_threshold','NOT_SPECIFIED_ERRORS_REPORTED', ...
    'physical_geometry_mm',x(1:3),'optimized_x',rep.x,'geometry_delta_mm',rep.x(1:3)-x(1:3), ...
    'freeze_status','NOT_FROZEN');
if hasFluent, summary.status='STAGE2B_HIGH_FIDELITY_REPLAY_COMPLETE'; summary.Fluent_status='IMPORTED_COMPLETE_FIVE_STATE_SETS'; end
if ~isempty(request.freeze_xns_m)
    assert(hasFluent,'Knee:FreezeSource','Native Fluent is required for freezing.');
    ix=groups.source=="Native_Fluent_exact_structure" & abs(groups.x_ns_m-request.freeze_xns_m)<1e-12;
    assert(nnz(ix)==1 && groups.all_existing_criteria_pass(ix),'Knee:FreezeCriteria','Selected final candidate fails an existing criterion.');
    conditions=struct('height_km',num2cell(s.data.env(:,1)'), ...
        'mach',num2cell(s.data.env(:,2)'),'load_factor',num2cell(s.data.env(:,3)'));
    freeze=struct('status','ADOPTED_DISCRETE_BASELINE','candidate','NSGA2_Knee_native_geometry','parameters_mm',x(1:3), ...
        'mass_struct_kg',mass.mass_kg,'mass_ns_kg',4000,'x_ns_m',request.freeze_xns_m,'conditions',conditions, ...
        'structure',request.mass_json,'fluent_coefficients',request.fluent_coefficients, ...
        'coefficient_error_acceptance','NO_ADDITIONAL_ERROR_THRESHOLD_SPECIFIED', ...
        'criteria','Inherited geometry/load constraints and R1 stability/margins/no saturation/bounded responses');
    writestruct(freeze,fullfile(out,'x_b_star.json')); summary.freeze_status='FROZEN_AFTER_NATIVE_FLUENT_AND_EXISTING_CRITERIA';
end
writestruct(summary,fullfile(out,'matlab_evaluation_summary.json'));
save(fullfile(out,'knee_backsubstitution_results.mat'),'request','native','corrected','proxy','comparison','structureComparison','geometryShift','predictedDesigns','cases','groups','records','summary','-v7');
disp(groups);
end

function value=relativeError(reference,prediction)
value=abs(prediction-reference)./abs(reference);
value(abs(reference)<1e-12)=NaN;
end

function c=commonReference(c,source,target)
% Convert UK coefficients to the exact alpha/CG/area/chord/span for comparison.
ratio=source.('Sref (m2)')/target.('Sref (m2)');
lengthSource=[source.('Bref (m)');source.('Cref (m)');source.('Bref (m)')];
lengthTarget=[target.('Bref (m)');target.('Cref (m)');target.('Bref (m)')];
arm=diag([-1 1 -1])*(source{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}-target{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}})';
for indices={[1 4 7],[2 5 8],[3 6 9]}
    ix=indices{1}; force=[c(ix(1));0;c(ix(2))]; moment=[0;c(ix(3));0];
    moment=ratio*(lengthSource.*moment+cross(arm,force))./lengthTarget;
    c(ix)=[ratio*force(1),ratio*force(3),moment(2)];
end
for indices={[10 12 14],[11 13 15]}
    ix=indices{1}; force=[0;c(ix(1));0]; moment=[c(ix(2));0;c(ix(3))];
    moment=ratio*(lengthSource.*moment+cross(arm,force))./lengthTarget;
    c(ix)=[ratio*force(2),moment(1),moment(3)];
end
end
