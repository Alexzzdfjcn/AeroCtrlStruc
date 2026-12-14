function T = rtmb_mass_comparison
%RTMB_MASS_COMPARISON Native bare BASIC properties versus adopted surrogate.
p=rtmb_paths; records=cell(6,1);
keys=["P_F_R_star_knee","P_M_R_star_knee"];
for sid=1:6
    key=keys(1); k=1; if sid>1, key=keys(2); k=sid-1; end
    x=p.adopted.strategies.(key).per_mach(k).x_m;
    [Y,~,cy]=rtm_predict(p.model,[x.m_wing_SF_deg x.m_wing_TW_deg x.m_wing_HL]);
    row=p.mass(p.mass.shape_id==sid,:); assert(height(row)==1);
    I=row{1,{'Ixx_kg_m2','Iyy_kg_m2','Izz_kg_m2','Ixy_kg_m2','Ixz_kg_m2','Iyz_kg_m2'}};
    nativeFRD=I.*[1 1 1 1 -1 1];
    nativeCG=row{1,{'cg_x_m','cg_y_m','cg_z_m'}};
    predCG=[Y(2) cy Y(3)];
    records{sid}=struct('geometry_id',sid,'bare_mass_kg',row.bare_mass_kg, ...
        'mass_error_kg',row.bare_mass_kg-Y(1),'cg_x_error_m',nativeCG(1)-predCG(1), ...
        'cg_y_error_m',nativeCG(2)-predCG(2),'cg_z_error_m',nativeCG(3)-predCG(3), ...
        'cg_error_norm_m',norm(nativeCG-predCG),'inertia_relative_frobenius', ...
        norm((nativeFRD-Y(7:12)).*[1 1 1 sqrt(2) sqrt(2) sqrt(2)])/norm(nativeFRD.*[1 1 1 sqrt(2) sqrt(2) sqrt(2)]));
end
T=struct2table(vertcat(records{:}));
writetable(T,fullfile(p.output,'mass_surrogate_comparison.csv'),Encoding='UTF-8');
rtm_json(fullfile(p.output,'mass_surrogate_comparison.json'),table2struct(T));
end
