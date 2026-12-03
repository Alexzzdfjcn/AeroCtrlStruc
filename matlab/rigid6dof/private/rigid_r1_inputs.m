function [records,sourceCheck] = rigid_r1_inputs(cfg,project)
%RIGID_R1_INPUTS Read-only Fluent baselines and independently replayed 87 UK means.
s=load(fullfile(project,cfg.optimization_mat),'data','models','representatives');
best=readtable(fullfile(project,cfg.best_designs_csv),'TextType','string','VariableNamingRule','preserve');
fluent=readtable(fullfile(project,cfg.fluent_csv),'TextType','string');
index=find(cellfun(@(r)contains(r.name,'(Knee)'),s.representatives)); assert(isscalar(index));
rep=s.representatives{index}; x=rep.x; Y=zeros(1,87);
for j=1:87, Y(j)=universal_kriging_predict(s.models{j},x(1:3)); end
predictError=max(abs(Y-rep.Y)); assert(predictError<1e-8,'R1:KneePrediction','Saved UK replay differs.');
ib=find(contains(best.case_id,'(Knee)')); assert(isscalar(ib));
csvError=max(abs(x-best{ib,{'Lhead_mm','Hbody_mm','Wbody_mm','x_ns_m'}}));
assert(csvError<1e-10 && numel(s.models)==87,'R1:KneeCSV','Knee source alignment failed.');
expected=[5 .6 1;13 1.4 1;29 4 1;44 8 .89;52 12 .75];
assert(max(abs(s.data.env(:,1:3)-expected),[],'all')<1e-12);
positions=cfg.knee_xns_m(:)';
assert(cfg.nonstructural_mass_kg==4000 && all(isfinite(positions)) && numel(unique(positions))==numel(positions));
assert(all(any(abs(positions(:)-[6.839 7.100 7.350 7.600 7.88163796610411])<1e-10,1)));
assert(any(abs(positions-x(4))<1e-10),'R1:KneePosition','Configuration must include the new Knee optimum x_ns.');
coef={'CX0','CX_alpha','CX_delta_e','CZ0','CZ_alpha','CZ_delta_e', ...
    'Cm0','Cm_alpha','Cm_delta_e','CY_beta','CY_delta_a','Cl_beta','Cl_delta_a','Cn_beta','Cn_delta_a'};
names={'0号_4t@BH1_Fluent','55号_4t@BH1_Fluent',sprintf('55号_4t@%.6fm_Fluent',x(4)), ...
    sprintf('NSGA2_Knee_4t@%.6fm_Surrogate',x(4))};
extra=positions(abs(positions-x(4))>=1e-10);
for j=1:numel(extra), names{end+1}=sprintf('Knee_4t@%.6fm',extra(j)); end %#ok<AGROW>
xns=[6.839 6.839 x(4) x(4) extra];
I=[Y(7) Y(10) Y(11);Y(10) Y(8) Y(12);Y(11) Y(12) Y(9)];
predMass=struct('mass_kg',Y(1),'cg_basic_m',[Y(2);0;Y(3)],'inertia_body_kg_m2',I);
options=cfg; options.alpha_search_bounds_deg=cfg.physical_alpha_bounds_deg;
options.pitch_authority_tolerance=cfg.criterion_tolerance;
records=cell(5*numel(names),1);
for group=1:numel(names)
    if group<=3
        shape=55; if group==1, shape=0; end
        massPath=fullfile(cfg.structure_root,sprintf('MA37B_DOE_Base_New_%d',shape), ...
            'structure','results_analysis','mass_properties.json');
        mass=base_structure_inertia_from_json(massPath); source='native_Fluent';
    else
        shape=NaN; mass=predMass; source='87_UK_predicted_mass_inertia_aero';
    end
    for k=1:5
        if group<=3
            ri=(k-1)*61+shape+1; row=s.data.source(ri,:);
            assert(abs(row.('mass (kg)')-mass.mass_kg)<1e-4);
            assert(norm(row{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}-mass.cg_basic_m')<1e-5);
            for j=1:15
                key=string(coef{j}); if contains(key,'_'), key=key+"_per_rad"; end
                ix=fluent.geometry_id==shape & abs(fluent.mach-expected(k,2))<1e-10 & fluent.coefficient==key;
                assert(nnz(ix)==1 && isfinite(fluent.Fluent(ix)),'R1:Fluent','Missing native Fluent coefficient.');
                row.(coef{j})=fluent.Fluent(ix);
            end
        else
            ri=(k-1)*61+1; row=s.data.source(ri,:);
            row{1,{'mass (kg)','Xref_A (m)','Yref_A (m)','Zref_A (m)','Sref (m2)','Cref (m)','Bref (m)'}}= ...
                [Y(1) Y(2) 0 Y(3) Y(4:6)];
            row.('alpha0 (rad)')=s.data.alpha(k); row{1,coef}=Y(12+(k-1)*15+(1:15));
        end
        P=base_fusion_parameters(row,s.data.environment(ri,:),struct('inertiaBodyKgM2',mass.inertia_body_kg_m2));
        xyz=[xns(group) mass.cg_basic_m(2:3)'];
        [row,P,massInfo]=base_cg_shift_parameters(row,P,mass, ...
            struct('mode','conm2','mass_kg',4000,'xyz_basic_m',xyz));
        loadTrim=base_load_trim(row,options); trim=base_fusion_trim(P,cfg);
        assert(trim.status=="MATHEMATICAL_TRIM" && trim.nonnegativeThrust,'R1:Trim','No positive-thrust 1g trim.');
        assert(max([trim.accelerationResidual trim.angularResidual])<1e-8,'R1:TrimResidual','1g residual failed.');
        metrics=base_fusion_metrics(P,trim,cfg);
        metrics.bodyPoles=[real(metrics.bodyPoles) imag(metrics.bodyPoles)];
        records{(group-1)*5+k}=struct('case_id',names{group},'group',group,'condition',k, ...
            'Mach',expected(k,2),'H_km',expected(k,1),'source_n_z',expected(k,3), ...
            'x_ns_m',xns(group),'source',source,'P',P,'massInfo',massInfo, ...
            'loadTrim',loadTrim,'trim',trim,'metrics',metrics);
    end
end
sourceCheck=struct('model_count',87,'knee_x',x,'knee_prediction_max_abs_error',predictError, ...
    'knee_best_csv_max_abs_error',csvError,'knee_Y',Y,'conditions',expected,'knee_xns_m',positions);
end
