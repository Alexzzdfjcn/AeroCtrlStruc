function P = base_fusion_parameters(row,environment,reference)
%BASE_FUSION_PARAMETERS Local FRD model; supplied moments already refer to CG.
% All aerodynamic coefficients come from the model-coefficient sheet only.
P.mass=row.('mass (kg)'); P.Ibody=reference.inertiaBodyKgM2;
P.cgBasic=[row.('Xref_A (m)');row.('Yref_A (m)');row.('Zref_A (m)')];
P.refBasic=P.cgBasic; P.armBody=zeros(3,1); P.armCross=zeros(3);
P.Sref=row.('Sref (m2)'); P.Cref=row.('Cref (m)'); P.Bref=row.('Bref (m)');
P.alphaRef=row.('alpha0 (rad)'); P.qReference=row.('q (Pa)');
P.rho=environment.('rho (kg/m3)'); P.soundSpeed=environment.('a (m/s)');
P.speed0=environment.('V (m/s)'); P.altitude0=1000*row.('H (km)');
P.g=9.80665; P.gravityNED=[0;0;P.mass*P.g];
P.angleGain=[row.CX_alpha,0;0,row.CY_beta;row.CZ_alpha,0; ...
    0,row.Cl_beta;row.Cm_alpha,0;0,row.Cn_beta];
P.controlGain=[row.CX_delta_e,0;0,row.CY_delta_a;row.CZ_delta_e,0; ...
    0,row.Cl_delta_a;row.Cm_delta_e,0;0,row.Cn_delta_a];
P.Cref6=[row.CX0;0;row.CZ0;0;row.Cm0;0];
P.C0=P.Cref6-P.angleGain(:,1)*P.alphaRef;
P.forceScale=P.Sref*[eye(3),zeros(3)];
P.momentScale=P.Sref*diag([P.Bref P.Cref P.Bref])*[zeros(3),eye(3)];
P.position0=[0;0;-P.altitude0];
end
