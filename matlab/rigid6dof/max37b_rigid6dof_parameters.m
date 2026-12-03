function P = max37b_rigid6dof_parameters(inertiaSource)
%MAX37B_RIGID6DOF_PARAMETERS Shape 0 / Ma4, SI units, body FRD.
project = fileparts(fileparts(fileparts(mfilename('fullpath'))));
P.workbook = fullfile(fileparts(project),'ModelDesign','Aerodynamic_calculation', ...
    'MAX37B_AeroCoefficients.xlsx');
P.inertiaSource = fullfile(project,'output','MA37_current_Ma4_15km_sixdof_matlab', ...
    'results_analysis','sixdof_inputs.mat');
if nargin>0, P.inertiaSource=inertiaSource; end
P.outputDir = fullfile(project,'output','MA37_shape0_Ma4_rigid6dof_simulink');
R = readtable(P.workbook,'Sheet','参考点系数','VariableNamingRule','preserve');
D = readtable(P.workbook,'Sheet','静态导数','VariableNamingRule','preserve');
U = readtable(P.workbook,'Sheet','舵效差分','VariableNamingRule','preserve');
R = R(R.('外形序号')==0 & abs(R.Ma-4)<1e-10,:);
D = D(D.('外形序号')==0 & abs(D.Ma-4)<1e-10,:);
U = U(U.('外形序号')==0 & abs(U.Ma-4)<1e-10,:);
assert(height(R)==1 && height(D)==9 && height(U)==9, ...
    'MAX37B:Selection','Expected unique shape 0 / Ma4 reference and derivatives.');
assert(all(R{1,{'m_wing_SF_deg','m_wing_HL','tail_deg'}}==0), ...
    'MAX37B:Shape','Shape 0 must have zero morphing parameters.');
P.mass = 23373.610793;
P.Sref = 81.6003; P.Cref = 8.3382; P.Bref = 15.0000;
P.basicToBody = diag([-1 1 -1]);
P.cgBasic = [16.1572716820;-0.0000844452;0.3766554511];
P.refBasic = [0;0;0];
assert(norm(R{1,{'Xref_A (m)','Yref_A (m)','Zref_A (m)'}}')<1e-10, ...
    'MAX37B:Reference','Workbook moments must refer to the BASIC origin.');
source = load(P.inertiaSource,'massKg','cgBasicM','inertiaBasicKgM2');
if nargin>0
    P.mass=source.massKg; P.cgBasic=source.cgBasicM(:);
    assert(isscalar(P.mass) && isfinite(P.mass) && P.mass>0 && ...
        numel(P.cgBasic)==3 && all(isfinite(P.cgBasic)), ...
        'MAX37B:MassProperties','Invalid supplied mass/CG.');
end
assert(abs(source.massKg-P.mass)<1e-5 && norm(source.cgBasicM(:)-P.cgBasic)<1e-8, ...
    'MAX37B:MassProperties','Source mass/CG must match the requested aircraft.');
P.Ibody = P.basicToBody*source.inertiaBasicKgM2*P.basicToBody';
assert(norm(P.Ibody-P.Ibody','fro')<1e-8 && all(eig(P.Ibody)>0), ...
    'MAX37B:Inertia','CG inertia tensor must be symmetric positive definite.');
P.armBody = P.basicToBody*(P.refBasic-P.cgBasic);
d = P.armBody;
P.armCross = [0 -d(3) d(2);d(3) 0 -d(1);-d(2) d(1) 0];
P.alphaRef = R.('alpha0 (rad)');
P.coefficientNames = ["CX";"CY";"CZ";"Cl";"Cm";"Cn"];
P.Cref6 = zeros(6,1); P.angleGain = zeros(6,2); P.controlGain = zeros(6,2);
P.workbookBaseline = zeros(6,1);
for k=1:6
    id = strcmp(D.('系数'),P.coefficientNames(k));
    iu = strcmp(U.('系数'),P.coefficientNames(k));
    assert(nnz(id)==1 && nnz(iu)==1,'MAX37B:Derivative','Nonunique coefficient.');
    P.workbookBaseline(k) = D.C0(id);
    if ismember(k,[1 3 5])
        P.Cref6(k) = D.C0(id);
        P.angleGain(k,1) = D.('dC_dalpha (1/rad)')(id);
        P.controlGain(k,1) = U.('dC_dde (1/rad)')(iu);
    else
        P.angleGain(k,2) = D.('dC_dbeta_right (1/rad)')(id);
        P.controlGain(k,2) = U.('dC_dda_plus (1/rad)')(iu);
    end
end
% The workbook C0 is at alphaRef. Convert to the absolute-alpha intercept.
P.C0 = P.Cref6-P.angleGain(:,1)*P.alphaRef;
assert(all(isfinite([P.C0;P.angleGain(:);P.controlGain(:)])), ...
    'MAX37B:Finite','All selected aerodynamic coefficients must be finite.');
P.forceScale = P.Sref*[eye(3),zeros(3)];
P.momentScale = P.Sref*diag([P.Bref P.Cref P.Bref])*[zeros(3),eye(3)];
P.altitude0 = 1000*R.('H (km)');
P.rho = R.('rho (kg/m3)'); P.soundSpeed = R.('a (m/s)');
P.mach0 = 4; P.speed0 = P.mach0*P.soundSpeed; P.g = 9.80665;
P.position0 = [0;0;-P.altitude0];
P.velocity0 = P.speed0*[cos(P.alphaRef);0;sin(P.alphaRef)];
P.euler0 = [0;P.alphaRef;0]; P.rates0 = zeros(3,1);
P.gravityNED = [0;0;P.mass*P.g];
P.alphaLocalBounds = deg2rad([D.('alpha_low (deg)')(1),D.('alpha_high (deg)')(1)]);
P.betaSampleBounds = deg2rad([0 D.('beta_step (deg)')(1)]);
P.elevatorBounds = deg2rad([-15 15]); P.aileronSampleBounds = deg2rad([0 10]);
P.defaultStopTime = 0.1;
P.assumptions = ["Frozen Ma4 coefficients and 30 km density/sound speed"; ...
    "Lateral baseline coefficients omitted as requested"; ...
    "No p/q/r aerodynamic derivatives in the requested static model"; ...
    "Zero default controls/thrust; initial reference is not a full trim"; ...
    "Positive aileron means left positive/right negative per workbook"];
end
