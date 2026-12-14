function [P,tr,base] = rtmb_native_case(row,mass,d,k)
%RTMB_NATIVE_CASE Exact native reference, inertia products and force transfer.
names=["CX0","CZ0","Cm0","CX_alpha","CZ_alpha","Cm_alpha", ...
    "CY_beta","Cl_beta","Cn_beta","CX_delta_e","CZ_delta_e","Cm_delta_e", ...
    "CY_delta_a","Cl_delta_a","Cn_delta_a","CX_dr","CY_dr","CZ_dr","Cl_dr","Cm_dr","Cn_dr"];
c=zeros(1,21);
for j=1:21
    name=names(j); if j>3, name=name+"_per_rad"; end
    c(j)=row.(name);
end
assert(all(isfinite(c)) && height(row)==1 && height(mass)==1);
raw=mass{1,{'Ixx_kg_m2','Iyy_kg_m2','Izz_kg_m2','Ixy_kg_m2','Ixz_kg_m2','Iyz_kg_m2'}};
raw(5)=-raw(5);
Y=[mass.bare_mass_kg mass.cg_x_m mass.cg_z_m row.sref_m2 row.cref_m row.bref_m raw repmat(c,1,5)];
cy=mass.cg_y_m;
assert(max(abs([row.moment_ref_X_BASIC_m row.moment_ref_Y_BASIC_m row.moment_ref_Z_BASIC_m]- ...
    [mass.cg_x_m cy mass.cg_z_m]))<1e-9,'RTMB:Origin','Native reference origin mismatch.');
native=d;
for name=["q","speed","nz","mach"]
    native.(name)=repmat(d.(name)(k),1,5);
end
assert(abs(row.q_pa/d.q(k)-1)<1e-10 && abs(row.velocity_m_s/d.speed(k)-1)<1e-10);
native.alpha=repmat(deg2rad(row.alpha_ref_deg),1,5);
s=rtm_evaluate(Y,d.x_ns_m,native,repmat(d.referenceLD(k),1,5),cy);
[P,tr]=rtm_case(Y,d.x_ns_m,cy,native,1,s);
smMin=[-.15 .02 .02 .02 0];
base=struct('Mach',d.mach(k),'LD',s.LD(1),'LD_ratio',s.ratio(1),'SM',s.SM(1), ...
    'Cn_beta_dyn',s.dynamic(1),'LCDP',s.LCDP(1),'detLN',s.detLN(1), ...
    'trim_alpha_deg',s.alpha(1),'trim_elevator_deg',s.elevator(1), ...
    'trim_aileron_deg',rad2deg(s.aileron(1)),'trim_rudder_deg',rad2deg(s.rudder(1)), ...
    'mass_kg',s.mass,'cg_x_m',s.cg(1),'cg_y_m',s.cg(2),'cg_z_m',s.cg(3), ...
    'rhs_residual',tr.rhs_residual,'static_feasible',s.valid && abs(s.elevator(1))<=20 && ...
    s.SM(1)>=smMin(k) && s.ratio(1)>=.95 && s.dynamic(1)>1e-10 && s.detLN(1)>1e-10);
if k<=2, base.static_feasible=base.static_feasible && s.LCDP(1)>1e-10; end
end
