function summary = morph_ch3_7775_base_calibration(options)
%MORPH_CH3_7775_BASE_CALIBRATION §3.2 87模型4D自洽比较与原生固定外形站位校准。
% options: 可省略的标量结构体，未知字段报错，无菜单/环境变量覆盖。
% project_dir: char/标量string，默认本文件向上三级的项目目录。
% output_dir: char/标量string，默认output/MA37B_Base_7775_baseline_calibration/results_analysis；
%   相对路径基于project_dir，同名产物更新；须先由Python准备质量CSV/JSON。
% baseline_thickness_mm: 正有限double 1x4，默认[7 7 7 5]mm，顺序wi/wo/tail/wr。
%   wr为主翼内部梁/肋腹板（PID 13000009、13000010），其余依次为内翼、外翼、尾翼。
% 无参数执行完整校准。固定5种子×PSO/NSGA2×4000评次，87 UK与原约束不变。
% 4D搜索继承原对称载荷配平定义；原生站位采用[x_ns,0,0]处4000kg、三维Steiner、
% 无动力BTT与原73评次严格飞行品质控制检查。站位网格6.85:0.05:11.50m；
% 另登记7.35、8.506、精确等纵向CG站位及4D Knee站位，额外点不参与网格采用。
% 输出扫描CSV、4D代表点CSV、校准JSON/MAT；MAT含正有限1x5 reference供§3.3使用。
% 无全可行网格点时保存失败状态，不生成采用点；异常使-batch非零退出。
% 只读复用rigid6dof/private源码的临时目录副本，退出恢复path；不调用外部求解器。
if nargin==0, options=struct(); end
project=fileparts(fileparts(fileparts(mfilename('fullpath'))));
o=struct('project_dir',project,'output_dir','','baseline_thickness_mm',[7 7 7 5]);
assert(isstruct(options) && isscalar(options),'MorphCh3:Options','Expected scalar options.');
keys=fieldnames(options); assert(all(ismember(keys,fieldnames(o))),'MorphCh3:UnknownOption','Unknown calibration option.');
for j=1:numel(keys), o.(keys{j})=options.(keys{j}); end
validateattributes(o.baseline_thickness_mm,{'double'},{'size',[1 4],'finite','real','positive'});
for key=["project_dir","output_dir"]
    assert(ischar(o.(key)) || (isstring(o.(key)) && isscalar(o.(key)))); o.(key)=char(o.(key));
end
project=o.project_dir;
if isempty(o.output_dir), o.output_dir=fullfile(project,'output/MA37B_Base_7775_baseline_calibration/results_analysis'); end
if isempty(regexp(o.output_dir,'^([A-Za-z]:[/\\]|[/\\])','once')), o.output_dir=fullfile(project,o.output_dir); end
out=o.output_dir; if ~isfolder(out), mkdir(out); end
oldPath=path; pathCleanup=onCleanup(@()path(oldPath));
addpath(fullfile(project,'matlab/rigid6dof'));
bridge=tempname; mkdir(bridge); bridgeCleanup=onCleanup(@()rmdir(bridge,'s'));
% Private helpers keep their exact implementation; only their visibility changes in tempdir.
helpers=["base_fixed_4d_data","base_fixed_4d_evaluate","base_fixed_4d_predict","base_fixed_4d_search"];
for name=helpers
    copyfile(fullfile(project,'matlab/rigid6dof/private',name+".m"),bridge);
end
addpath(bridge);
cfg=jsondecode(fileread(fullfile(project,'project_config_base_fixed_4d_kriging_optimization.json')));
cfg.lower_bounds=cfg.lower_bounds(:)'; cfg.upper_bounds=cfg.upper_bounds(:)';
assert(isequal(cfg.seeds(:)',[11 23 37 53 71]) && cfg.population_size==80 && cfg.generations==49);
assert(isequal(cfg.lower_bounds,[-1000 0 -500 6.839]) && isequal(cfg.upper_bounds,[1000 500 500 13.339]));
data=base_fixed_4d_data(cfg);
h=sortrows(readtable(fullfile(out,'base_doe_61_mass_7775.csv'),'VariableNamingRule','preserve'),'id');
assert(isequal(h.id,(0:60)'),'MorphCh3:Counts','Expected 61 body masses.');
knee=jsondecode(fileread(fullfile(out,'knee_bare_mass_7775.json')));
assert(isequal(knee.baseline_thickness_mm(:)',o.baseline_thickness_mm),'MorphCh3:Mass','Thickness/cache mismatch.');
roundtrip=0;
coef={'CX0','CX_alpha','CX_delta_e','CZ0','CZ_alpha','CZ_delta_e','Cm0','Cm_alpha','Cm_delta_e', ...
    'CY_beta','CY_delta_a','Cl_beta','Cl_delta_a','Cn_beta','Cn_delta_a'};
ix=sub2ind([6 5],[1 1 1 3 3 3 5 5 5 2 2 4 4 6 6],[1 2 3 1 2 3 1 2 3 4 5 4 5 4 5]);
for j=1:61
    data.Y(j,1:3)=[h.bare_mass_kg(j),h.bare_cg_basic_x_m(j),h.bare_cg_basic_z_m(j)];
    data.Y(j,7:12)=h{j,{'bare_Ixx_frd_kg_m2','bare_Iyy_frd_kg_m2','bare_Izz_frd_kg_m2', ...
        'bare_Ixy_frd_kg_m2','bare_Ixz_frd_kg_m2','bare_Iyz_frd_kg_m2'}};
    for k=1:5
        row=data.source(data.source.('外形序号')==j-1 & data.source.Ma==data.env(k,2),:);
        source=struct('sref',row.('Sref (m2)'),'cref',row.('Cref (m)'),'bref',row.('Bref (m)'), ...
            'cg',row{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}','alpha0',row.('alpha0 (rad)'));
        target=source; target.cg=h{j,{'bare_cg_basic_x_m','bare_cg_basic_y_m','bare_cg_basic_z_m'}}';
        target.alpha0=data.alpha(k); raw=zeros(6,5); raw(ix)=row{1,coef};
        shifted=morph_common_reference(raw,source,target); restored=morph_common_reference(shifted,target,source);
        roundtrip=max(roundtrip,max(abs(restored-raw),[],'all'));
        data.Y(j,12+(k-1)*15+(1:15))=reshape(shifted(ix),1,15);
    end
end
assert(roundtrip<1e-12,'MorphCh3:Reference','Body moment transfer roundtrip failed.');
models=cell(87,1);
for j=1:87, models{j}=universal_kriging_fit(data.X,data.Y(:,j)); end
raw=base_fixed_4d_evaluate(data.Y(1,:),data.Y(1,2),data,cfg,ones(1,5),4000);
reference=raw.LD; assert(isequal(size(reference),[1 5]) && all(isfinite(reference) & reference>0));
runs=base_fixed_4d_search(models,data,cfg,reference);
locked=[-521.6359493701269 16.90827800412832 -321.7924703273953];
representatives=select4D(runs,models,data,cfg,reference,locked);
writetable(representatives,fullfile(out,'base_7775_4d_representatives.csv'),'Encoding','UTF-8');
knee4d=representatives.x_ns_m(representatives.name=="NSGA2_Knee_7775");
legacy=jsondecode(fileread(fullfile(project,'output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json')));
f=readtable(legacy.fluent_coefficients,'VariableNamingRule','preserve');
oldMass=jsondecode(fileread(legacy.structure));
atmosphere=load(fullfile(project,'output/MA37B_Base_knee_backsubstitution/results_analysis/knee_backsubstitution_results.mat'),'cases','records');
mo=morph_ch3_options(struct('project_dir',project)); control= jsondecode(fileread(fullfile(project,'project_config_rigid_r1_closed_loop.json')));
control.elevator_position_limit_deg=40; control.aileron_position_limit_deg=20; control.actuator_rate_limit_deg_s=60;
baseData=morph_ch3_data(mo); geometric=baseData.common;
legacyCombinedX=(legacy.mass_struct_kg*oldMass.cg_m(1)+4000*legacy.x_ns_m)/(legacy.mass_struct_kg+4000);
equalCG=((knee.mass_kg+4000)*legacyCombinedX-knee.mass_kg*knee.cg_basic_m(1))/4000;
grid=(ceil(6.839/.05):floor(11.5/.05))'*.05;
stations=unique([grid;7.35;8.506;equalCG;knee4d]); entries=cell(numel(stations),1); controls=cell(numel(stations),5);
for j=1:numel(stations)
    xns=stations(j); statics=cell(1,5); records=cell(1,5);
    for k=1:5
        row=f(f.mach==data.env(k,2),:); assert(height(row)==1);
        index=find(atmosphere.cases.source=="Native_Fluent_exact_structure" & atmosphere.cases.Mach==data.env(k,2),1);
        env=atmosphere.records{index}.P; env=[env.rho env.soundSpeed env.speed0];
        [P,rows,err]=nativeParameters(row,oldMass,knee,geometric{k},env,xns,data.env(k,3),data.env(k,1),coef,ix);
        roundtrip=max(roundtrip,err); P.x_ns_m=xns;
        [statics{k},P,trim]=morph_ch3_case(P,rows,control,reference(k),"Native_Fluent_exact_structure",data.env(k,2));
        records{k}=struct('P',P,'rows',rows,'trim',trim);
    end
    T=struct2table(vertcat(statics{:})); staticOK=all(T.static_feasible);
    covered=all(abs(T.trim_elevator_deg)<=15);
    r1=false(1,5); selected=cell(1,5);
    if staticOK && covered
        for k=1:5
            r=records{k}; [~,choice]=morph_ch3_xc_search(r.P,r.trim,control,statics{k});
            r1(k)=choice.R1_feasible(2); selected{k}=choice(2,:); controls{j,k}=selected{k};
        end
    end
    entries{j}=struct('x_ns_m',xns,'is_adoption_grid',any(abs(grid-xns)<1e-10), ...
        'K_A',mean(T.LD_ratio),'peak_de_deg',max(abs(T.trim_elevator_deg)), ...
        'static_pass',staticOK,'within_sample_domain',covered,'R1_pass',all(r1), ...
        'all_feasible',staticOK && covered && all(r1),'per_mach',{table2struct(T)}, ...
        'controller_checked',staticOK && covered,'selected_controllers',{selected});
    fprintf('xns %.6f: KA %.7f, de %.4f, static %d, covered %d, R1 %d\n',xns,entries{j}.K_A,entries{j}.peak_de_deg,staticOK,covered,all(r1));
end
scan=struct2table(vertcat(entries{:})); export=removevars(scan,{'per_mach','selected_controllers'});
for k=1:5
    for key=["trim_elevator_deg","SM","LD_ratio","Cn_beta_dynamic","LCDP"]
        export.(key+"_Ma"+string(data.env(k,2)))=cellfun(@(e)e.per_mach(k).(key),entries);
    end
    export.("static_pass_Ma"+string(data.env(k,2)))=cellfun(@(e)e.per_mach(k).static_feasible,entries);
    export.("constraint_failures_Ma"+string(data.env(k,2)))=string(cellfun(@(e)e.per_mach(k).constraint_failures,entries,'UniformOutput',false));
    for key=["R1_feasible","GM_min_db","PM_min_deg","sigma_max_per_s","no_saturation","bounded","finite", ...
            "fq_pass","pitch_rise_time_90_s","pitch_overshoot_pct","pitch_hold_error_pct","roll_hold_reach_pct", ...
            "xc_attitude","xc_integral","xc_input"]
        export.(key+"_Ma"+string(data.env(k,2)))=cellfun(@(e)controllerMetric(e,k,key),entries);
    end
end
writetable(export,fullfile(out,'base_7775_xns_scan.csv'),'Encoding','UTF-8');
valid=find(scan.is_adoption_grid & scan.all_feasible);
rule="采用原生Fluent与精确结构模型，在全部静态、15度采样域及严格飞行品质R1通过的0.05m站位中，取升阻效率与峰值配平舵偏的归一化Pareto膝点；平局取最小站位，不添加经验偏移";
legacySearch=load(fullfile(project,'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat'),'representatives');
legacyKnee=legacySearch.representatives{end}.x(4);
summary=struct('status',"NO_FEASIBLE_STATION",'baseline_thickness_mm',o.baseline_thickness_mm, ...
    'bare_mass_kg',knee.mass_kg,'total_mass_kg',knee.mass_kg+4000,'reference',reference, ...
    'calibration_rule',rule,'representatives_4d',table2struct(representatives), ...
    'equal_CG_station',entries{find(abs(stations-equalCG)<1e-10,1)}, ...
    'equal_CG_nominal_8p506',entries{find(abs(stations-8.506)<1e-10,1)}, ...
    'native_at_4d_knee_xns',entries{find(abs(stations-knee4d)<1e-10,1)}, ...
    'legacy_station',entries{find(abs(stations-7.35)<1e-10,1)}, ...
    'legacy_4d_knee_x_ns_m',legacyKnee,'legacy_adopted_offset_m',legacy.x_ns_m-legacyKnee, ...
    'native_aero_model',"Five-state single linear elevator derivative over +/-15deg; negative-side measurement absent and flagged separately", ...
    'moment_roundtrip_error',roundtrip,'external_solver_calls',0);
if ~isempty(valid)
    front=valid(morph_ch3_pareto(scan.K_A(valid),scan.peak_de_deg(valid)));
    front=sort(front);
    chosen=kneeIndex(scan.K_A(front),scan.peak_de_deg(front)); adopted=front(chosen);
    summary.status="CALIBRATED"; summary.x_ns_m=scan.x_ns_m(adopted); summary.adopted=entries{adopted};
    summary.native_feasible_pareto=table2struct(export(front,:));
end
writeJson(fullfile(out,'base_7775_calibration_summary.json'),summary);
save(fullfile(out,'base_7775_calibration_results.mat'),'reference','data','models','runs','representatives','scan','controls','summary','-v7');
assert(roundtrip<1e-12,'MorphCh3:Reference','Native moment roundtrip failed.');
assert(summary.status=="CALIBRATED",'MorphCh3:Calibration','No station satisfies all constraints.');
end

function representatives=select4D(runs,models,data,cfg,reference,locked)
points=[]; scores=[]; best=-Inf; pso=[];
for j=1:numel(runs)
    r=runs{j}; i=r.best_index;
    if r.method=="PSO" && r.score(i,3)==0 && r.score(i,1)>best
        best=r.score(i,1); pso=r.X(i,:);
    elseif r.method=="NSGA2"
        points=[points;r.X(r.front_indices,:)]; scores=[scores;r.score(r.front_indices,:)]; %#ok<AGROW>
    end
end
assert(~isempty(pso) && ~isempty(points),'MorphCh3:Search','No feasible 4D representative.');
front=morph_ch3_pareto(scores(:,1),scores(:,2)); points=points(front,:); scores=scores(front,:);
[~,high]=max(scores(:,1)); [~,low]=min(scores(:,2)); knee=kneeIndex(scores(:,1),scores(:,2));
designs=[pso;points([high low knee],:)]; names=["PSO_max_KA","NSGA2_max_KA","NSGA2_min_peak_de","NSGA2_Knee_7775"];
rows=cell(4,1);
for j=1:4
    x=designs(j,:); y=base_fixed_4d_predict(models,x(1:3)); fixed=base_fixed_4d_predict(models,locked);
    r=base_fixed_4d_evaluate(y,x(4),data,cfg,reference,4000);
    q=base_fixed_4d_evaluate(fixed,x(4),data,cfg,reference,4000);
    shift=x(1:3)-locked;
    rows{j}=struct('name',names(j),'Lhead_mm',x(1),'Hbody_mm',x(2),'Wbody_mm',x(3),'x_ns_m',x(4), ...
        'K_A',r.KA,'peak_de_deg',r.peak,'locked_K_A_same_xns',q.KA,'locked_peak_de_same_xns',q.peak, ...
        'delta_K_A',r.KA-q.KA,'delta_peak_de_deg',r.peak-q.peak,'geometry_shift_mm',norm(shift), ...
        'delta_Lhead_mm',shift(1),'delta_Hbody_mm',shift(2),'delta_Wbody_mm',shift(3), ...
        'normalized_geometry_distance',norm(shift./(cfg.upper_bounds(1:3)-cfg.lower_bounds(1:3))));
end
representatives=struct2table(vertcat(rows{:}));
end

function index=kneeIndex(benefit,cost)
benefit=(benefit-min(benefit))/max(eps,max(benefit)-min(benefit));
cost=(cost-min(cost))/max(eps,max(cost)-min(cost));
[~,index]=max(benefit-cost);
end

function value=controllerMetric(entry,k,key)
value=NaN; choice=entry.selected_controllers{k};
if ~isempty(choice), value=double(choice.(key)); end
end

function [P,rows,roundtrip]=nativeParameters(f,old,knee,ref,atmosphere,xns,nz,height,coef,ix)
names=["CX0","CX_alpha_per_rad","CX_delta_e_per_rad","CZ0","CZ_alpha_per_rad","CZ_delta_e_per_rad", ...
    "Cm0","Cm_alpha_per_rad","Cm_delta_e_per_rad","CY_beta_per_rad","CY_delta_a_per_rad", ...
    "Cl_beta_per_rad","Cl_delta_a_per_rad","Cn_beta_per_rad","Cn_delta_a_per_rad"];
raw=zeros(6,5); raw(ix)=f{1,names}; source=ref;
source.cg=old.cg_m(:); source.alpha0=deg2rad(f.alpha_ref_deg);
bare=source; bare.cg=knee.cg_basic_m(:);
shifted=morph_common_reference(raw,source,bare); restored=morph_common_reference(shifted,bare,source);
roundtrip=max(abs(restored-raw),[],'all');
row=array2table(reshape(shifted(ix),1,15),'VariableNames',coef);
row.('mass (kg)')=knee.mass_kg; row.('Sref (m2)')=bare.sref; row.('Cref (m)')=bare.cref;
row.('Bref (m)')=bare.bref; row.('alpha0 (rad)')=bare.alpha0;
row.('Xref_A (m)')=bare.cg(1); row.('Yref_A (m)')=bare.cg(2); row.('Zref_A (m)')=bare.cg(3);
row.('q (Pa)')=.5*atmosphere(1)*atmosphere(3)^2; row.('H (km)')=height; row.n_z=nz;
env=array2table(atmosphere,'VariableNames',{'rho (kg/m3)','a (m/s)','V (m/s)'});
mass=struct('mass_kg',knee.mass_kg,'cg_basic_m',bare.cg,'inertia_body_kg_m2',knee.inertia_frd_kg_m2);
P=base_fusion_parameters(row,env,struct('inertiaBodyKgM2',mass.inertia_body_kg_m2));
[~,P]=base_cg_shift_parameters(row,P,mass,struct('mode','conm2','mass_kg',4000,'xyz_basic_m',[xns 0 0]));
combined=bare; combined.cg=P.cgBasic; matrix=morph_common_reference(shifted,bare,combined);
row{1,coef}=reshape(matrix(ix),1,15); row.('mass (kg)')=P.mass;
row.('Xref_A (m)')=P.cgBasic(1); row.('Yref_A (m)')=P.cgBasic(2); row.('Zref_A (m)')=P.cgBasic(3);
rows=[row;row]; P.Cref6=matrix(:,1); P.angleGain=matrix(:,[2 4]); P.controlGain=matrix(:,[3 5]);
P.C0=P.Cref6-P.angleGain(:,1)*P.alphaRef; P.elevatorNegativeGain=matrix(:,3);
% This five-state source measures only the positive elevator secant.
P.negativeSecantAvailable=false; P.nz=nz;
end

function writeJson(file,value)
fid=fopen(file,'w','n','UTF-8'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid));
fprintf(fid,'%s\n',jsonencode(value,'PrettyPrint',true));
end
