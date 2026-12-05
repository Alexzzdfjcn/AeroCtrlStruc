function [P,rows,check] = morph_unpowered_prescreen_parameters(models,geometry,environment,name,mach,xns,variant)
%MORPH_UNPOWERED_PRESCREEN_PARAMETERS Preserve all 30 common-reference terms.
if nargin<7, variant="single_sided_delta"; end
models=models(models.model_variant==variant,:);
[P,rows,check]=piecewise_diagnosis_parameters(models,geometry,environment,name,mach,xns);
input=models(models.case==name & models.Ma==mach,:);
input=input([find(input.track=="Fluent_positive_secant");find(input.track=="Fluent_negative_secant_diagnostic")],:);
source=struct('sref',input.('Sref (m2)')(1),'cref',input.('Cref (m)')(1), ...
    'bref',input.('Bref (m)')(1),'alpha0',input.('alpha0 (rad)')(1), ...
    'cg',input{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}');
h=geometry(geometry.case==name,:); bareRef=source;
bareRef.cg=h{1,{'bare_cg_basic_x_m','bare_cg_basic_y_m','bare_cg_basic_z_m'}}';
combinedRef=source; combinedRef.cg=P.cgBasic;
coef=["CX0","CX_alpha","CX_delta_e","CZ0","CZ_alpha","CZ_delta_e","Cm0","Cm_alpha","Cm_delta_e", ...
    "CY_beta","CY_delta_a","Cl_beta","Cl_delta_a","Cn_beta","Cn_delta_a"];
ix=sub2ind([6 5],[1 1 1 3 3 3 5 5 5 2 2 4 4 6 6],[1 2 3 1 2 3 1 2 3 4 5 4 5 4 5]);
matrices=zeros(6,5,2); bare=matrices; roundtrip=0;
for side=1:2
    raw=zeros(6,5);
    for component=1:6
        for term=1:5, raw(component,term)=input.(sprintf('C%d_term%d',component,term))(side); end
    end
    bare(:,:,side)=morph_common_reference(raw,source,bareRef);
    matrices(:,:,side)=morph_common_reference(bare(:,:,side),bareRef,combinedRef);
    restored=morph_common_reference(bare(:,:,side),bareRef,source);
    roundtrip=max(roundtrip,max(abs(restored-raw),[],'all'));
    rows{side,coef}=reshape(matrices(ix+(side-1)*30),1,[]);
end
P.Cref6=matrices(:,1,1); P.angleGain=matrices(:,[2 4],1);
P.controlGain=matrices(:,[3 5],1); P.C0=P.Cref6-P.angleGain(:,1)*P.alphaRef;
P.elevatorNegativeGain=matrices(:,3,2);
check.reference_roundtrip_error=roundtrip;
check.bare_positive=bare(:,:,1); check.bare_negative=bare(:,:,2);
check.combined_positive=matrices(:,:,1); check.combined_negative=matrices(:,:,2);
check.zero_continuity_error=max([max(abs(bare(:,[1 2 4 5],1)-bare(:,[1 2 4 5],2)),[],'all'), ...
    max(abs(matrices(:,[1 2 4 5],1)-matrices(:,[1 2 4 5],2)),[],'all')]);
assert(roundtrip<1e-12 && check.zero_continuity_error<1e-12,'MorphPrescreen:Reference','Reference/continuity failed.');
end
