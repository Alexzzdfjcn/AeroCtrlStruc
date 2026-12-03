function data = base_fixed_4d_data(cfg)
%BASE_FIXED_4D_DATA Read and align all 305 aerodynamic and 61 structure rows.
read=@(s) readtable(cfg.workbook,'Sheet',s,'VariableNamingRule','preserve', ...
    'TextType','string','UseExcel',false);
source=sortrows(read('模型系数'),{'Ma','外形序号'});
environment=read('参考点系数'); bounds=read('静态导数');
keys={'外形序号','H (km)','Ma'};
[ok,idx]=ismember(source{:,keys},environment{:,keys},'rows'); assert(all(ok));
environment=environment(idx,:); bounds=bounds(bounds.('系数')=="Cm",:);
[ok,idx]=ismember(source{:,keys},bounds{:,keys},'rows'); assert(all(ok));
bounds=bounds(idx,:); assert(height(source)==305);
coef={'CX0','CX_alpha','CX_delta_e','CZ0','CZ_alpha','CZ_delta_e', ...
    'Cm0','Cm_alpha','Cm_delta_e','CY_beta','CY_delta_a','Cl_beta','Cl_delta_a','Cn_beta','Cn_delta_a'};
names=["mass_kg","cg_x_basic_m","cg_z_basic_m","Sref_m2","Cref_m","Bref_m", ...
    "Ixx","Iyy","Izz","Ixy","Ixz","Iyz"];
X=source{1:61,{'Lhead','Hbody','Wbody'}}; Y=zeros(61,87);
assert(isequal(source.('外形序号')(1:61),(0:60)'));
maxMass=0; maxCG=0; structures=cell(61,1);
for i=1:61
    p=fullfile(cfg.structure_root,sprintf('MA37B_DOE_Base_New_%d',i-1), ...
        'structure','results_analysis','mass_properties.json');
    sm=base_structure_inertia_from_json(p); structures{i}=sm;
    rows=source(source.('外形序号')==i-1,:);
    em=max(abs(rows.('mass (kg)')-sm.mass_kg));
    ec=max(vecnorm(rows{:,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}-sm.cg_basic_m',2,2));
    assert(em<1e-4 && ec<1e-5,'UK:MassAlignment','Mass/CG mismatch for shape %d.',i-1);
    maxMass=max(maxMass,em); maxCG=max(maxCG,ec); I=sm.inertia_body_kg_m2;
    Y(i,1:12)=[sm.mass_kg,sm.cg_basic_m([1 3])',rows{1,{'Sref (m2)','Cref (m)','Bref (m)'}}, ...
        I(1,1),I(2,2),I(3,3),I(1,2),I(1,3),I(2,3)];
end
alpha=zeros(1,5); env=zeros(5,6); alphaBounds=zeros(61,5,2);
expected=[5 .6 1;13 1.4 1;29 4 1;44 8 .89;52 12 .75];
for k=1:5
    ix=(k-1)*61+(1:61); r=source(ix,:);
    assert(isequal(r{:,{'Lhead','Hbody','Wbody'}},X));
    assert(max(abs(r{:,{'H (km)','Ma','n_z'}}-expected(k,:)),[],'all')<1e-12);
    alpha(k)=median(r.('alpha0 (rad)')); C=r{:,coef};
    C(:,[1 4 7])=C(:,[1 4 7])+C(:,[2 5 8]).*(alpha(k)-r.('alpha0 (rad)'));
    Y(:,12+(k-1)*15+(1:15))=C;
    localNames=string(coef); localNames([1 4 7])=localNames([1 4 7])+"_rc";
    names=[names,"Ma"+string(expected(k,2))+"_"+localNames]; %#ok<AGROW>
    env(k,:)=[expected(k,:),environment{ix(1),{'rho (kg/m3)','a (m/s)','V (m/s)'}}];
    alphaBounds(:,k,:)=reshape(bounds{ix,{'alpha_low (deg)','alpha_high (deg)'}},61,1,2);
end
data=struct('X',X,'Y',Y,'names',names,'alpha',alpha,'env',env, ...
    'q',source.('q (Pa)')(1:61:end)','alpha_bounds',alphaBounds, ...
    'source',source,'environment',environment,'structures',{structures}, ...
    'alignment',struct('max_mass_error_kg',maxMass,'max_cg_error_m',maxCG));
end
