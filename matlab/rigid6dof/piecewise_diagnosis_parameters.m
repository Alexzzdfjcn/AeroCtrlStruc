function [P,rows,check] = piecewise_diagnosis_parameters(models,geometry,atmosphere,name,mach,xns)
%PIECEWISE_DIAGNOSIS_PARAMETERS Stage 3A hardware and full 3D wrench transfer.
hardware=geometry(geometry.case==name,:); assert(height(hardware)==1);
rows=models(models.case==name & models.Ma==mach,:);
rows=rows([find(rows.track=="Fluent_positive_secant");find(rows.track=="Fluent_negative_secant_diagnostic")],:);
assert(height(rows)==2,'Piecewise:MissingSide','Expected both model records.');
cg=hardware{1,{'bare_cg_basic_x_m','bare_cg_basic_y_m','bare_cg_basic_z_m'}}';
terms=["xx","yy","zz","xy","xz","yz"]; v=zeros(1,6);
for j=1:6, v(j)=hardware.("bare_I"+terms(j)+"_tensor_kg_m2"); end
mass=struct('mass_kg',hardware.bare_mass_kg,'cg_basic_m',cg, ...
    'inertia_body_kg_m2',[v(1) v(4) v(5);v(4) v(2) v(6);v(5) v(6) v(3)]);
coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e","Cm0","Cm_alpha","Cm_delta_e", ...
    "CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
ix=sub2ind([6 5],[1 1 1 3 3 3 5 5 5 2 2 4 4 6 6],[1 2 3 1 2 3 1 2 3 4 5 4 5 4 5]);
bare=zeros(6,5,2); roundtrip=0;
for side=1:2
    r=rows(side,:); raw=zeros(6,5); raw(ix)=r{1,coef};
    ref=struct('sref',r.('Sref (m2)'),'cref',r.('Cref (m)'),'bref',r.('Bref (m)'), ...
        'cg',r{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}','alpha0',r.('alpha0 (rad)'));
    target=ref; target.cg=cg;
    bare(:,:,side)=morph_common_reference(raw,ref,target);
    restored=morph_common_reference(bare(:,:,side),target,ref);
    roundtrip=max(roundtrip,max(abs(restored-raw),[],'all'));
    rows{side,coef}=reshape(bare(ix+(side-1)*30),1,[]);
    rows{side,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}=cg';
end
assert(max(abs(bare(:,[1 2 4 5],1)-bare(:,[1 2 4 5],2)),[],'all')<1e-12, ...
    'Piecewise:ZeroMismatch','The two sides must share their zero-elevator model.');
env=array2table(atmosphere,'VariableNames',{'rho (kg/m3)','a (m/s)','V (m/s)'});
P=base_fusion_parameters(rows(1,:),env,struct('inertiaBodyKgM2',mass.inertia_body_kg_m2));
[~,P]=base_cg_shift_parameters(rows(1,:),P,mass, ...
    struct('mode','conm2','mass_kg',4000,'xyz_basic_m',[xns 0 0]));
combined=target; combined.cg=P.cgBasic;
total=zeros(6,5,2);
for side=1:2
    total(:,:,side)=morph_common_reference(bare(:,:,side),target,combined);
    rows{side,coef}=reshape(total(ix+(side-1)*30),1,[]);
    rows{side,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}=P.cgBasic';
    rows.('mass (kg)')(side)=P.mass;
end
P.Cref6=total(:,1,1); P.angleGain=total(:,[2 4],1); P.controlGain=total(:,[3 5],1);
P.C0=P.Cref6-P.angleGain(:,1)*P.alphaRef;
P.elevatorNegativeGain=total(:,3,2);
P.negativeSecantAvailable=any(strcmpi(string(rows.negative_available(1)),["true","1"]));
check=struct('reference_roundtrip_error',roundtrip,'bare_positive',bare(:,:,1), ...
    'bare_negative',bare(:,:,2),'combined_positive',total(:,:,1),'combined_negative',total(:,:,2));
end
