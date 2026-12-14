function [P,rows,info] = morph_ch3_query(model,x,k,kind)
%MORPH_CH3_QUERY 在合成质心处查询连续双侧气动、质量与惯量。
% model：从 chapter3_coopt_results.mat 读取的model结构体；需将本目录及
% project_dir/matlab/rigid6dof加入MATLAB路径，不需要重新读取CSV或重新训练。
% x：1x3 double实数行向量，[m_wing_SF_deg m_wing_HL_mm tail_deg]，单位deg/mm/deg，
% 有效边界[-40 0 -25]至[40 2500 30]；不接受边界外查询。
% k：1至5的整数索引，依次对应Ma=[0.6 1.4 4 8 12]，不作Ma插值。
% kind：可选字符串，默认'smooth'为61点连续模型；'holdout'为57点连续验证模型；
% 'stage1'/'cbaero'/'fluent_only'/'true'仅允许原61构型精确坐标，真值还须有Fluent记录。
% P和rows可直接传入unpowered_btt_trim；rows第1/2行分别为正/负侧割线。
% info.coverage含最近61样本ID、归一化[-1,1]^3欧氏距离、当前训练凸包内外标志。
% info另含裸结构SPD惯量、修复标志、Steiner合成信息及公共/合成参考下6x5x2系数。
% 硬件从model.data读取；未收敛配平由后续配平函数报告。
if nargin<4, kind="smooth"; end
assert(isscalar(k) && ismember(k,1:5));
[values,coverage]=morph_ch3_predict(model,x,kind); assert(size(x,1)==1);
d=model.data; g=values(91:102); cg=g(1:3)'; v=g(4:9);
I=[v(1) v(4) v(5);v(4) v(2) v(6);v(5) v(6) v(3)];
[~,flag]=chol(I); repaired=flag~=0;
if repaired
    [V,D]=eig((I+I')/2); D=diag(max(diag(D),max(1,max(abs(diag(D)))*1e-10)));
    I=V*D*V'; I=(I+I')/2;
end
assert(all(g(10:12)>0),'MorphCh3:Reference','Nonpositive predicted local reference.');
bare=struct('sref',g(10),'cref',g(11),'bref',g(12),'cg',cg,'alpha0',d.common{k}.alpha0);
commonPair=morph_ch3_coefficients(values((k-1)*18+(1:18)),d.common{k},bare);
matrices=zeros(6,5,2);
for side=1:2, matrices(:,:,side)=morph_common_reference(commonPair(:,:,side),d.common{k},bare); end
coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e","Cm0","Cm_alpha","Cm_delta_e", ...
    "CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
ix=[1 7 13 3 9 15 5 11 17 20 26 22 28 24 30];
rows=array2table([reshape(matrices(ix),1,15);reshape(matrices(ix+30),1,15)],'VariableNames',coef);
nz=[1 1 1 .89 .75]; atmosphere=d.environment(k,:); c=d.cbaero_table;
h=c.height_km(c.id==0 & c.Ma==d.machs(k));
rows.('mass (kg)')=repmat(d.bare_mass_kg,2,1);
rows.('Sref (m2)')=repmat(bare.sref,2,1); rows.('Cref (m)')=repmat(bare.cref,2,1);
rows.('Bref (m)')=repmat(bare.bref,2,1); rows.('alpha0 (rad)')=repmat(bare.alpha0,2,1);
rows.('Xref_A (m)')=repmat(cg(1),2,1); rows.('Yref_A (m)')=repmat(cg(2),2,1); rows.('Zref_A (m)')=repmat(cg(3),2,1);
rows.('q (Pa)')=repmat(.5*atmosphere(1)*atmosphere(3)^2,2,1); rows.('H (km)')=repmat(h,2,1);
rows.n_z=repmat(nz(k),2,1); rows.negative_available=true(2,1);
env=array2table(atmosphere,'VariableNames',{'rho (kg/m3)','a (m/s)','V (m/s)'});
P=base_fusion_parameters(rows(1,:),env,struct('inertiaBodyKgM2',I));
mass=struct('mass_kg',P.mass,'cg_basic_m',cg,'inertia_body_kg_m2',I);
[~,P,composition]=base_cg_shift_parameters(rows(1,:),P,mass, ...
    struct('mode','conm2','mass_kg',d.nonstructural_mass_kg,'xyz_basic_m',[d.x_ns_m 0 0]));
combined=bare; combined.cg=P.cgBasic;
for side=1:2
    matrices(:,:,side)=morph_common_reference(commonPair(:,:,side),d.common{k},combined);
    rows{side,coef}=reshape(matrices(ix+(side-1)*30),1,15);
end
rows.('mass (kg)')(:)=P.mass;
rows.('Xref_A (m)')(:)=P.cgBasic(1); rows.('Yref_A (m)')(:)=P.cgBasic(2); rows.('Zref_A (m)')(:)=P.cgBasic(3);
P.Cref6=matrices(:,1,1); P.angleGain=matrices(:,[2 4],1); P.controlGain=matrices(:,[3 5],1);
P.C0=P.Cref6-P.angleGain(:,1)*P.alphaRef; P.elevatorNegativeGain=matrices(:,3,2);
P.negativeSecantAvailable=true; P.nz=nz(k); P.x_ns_m=d.x_ns_m;
info=struct('coverage',coverage,'bare_cg',cg,'bare_Ibody',I,'inertia_spd_repaired',repaired, ...
    'mass_composition',composition,'common_pair',commonPair,'combined_pair',matrices,'local_reference',combined);
end
