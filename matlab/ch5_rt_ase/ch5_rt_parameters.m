function model = ch5_rt_parameters(packet, rigid, options)
%CH5_RT_PARAMETERS Assemble drift-free 3-control MS-ASE with rigid DC cancellation.
% packet: struct or MAT filename; fields documented in ch5_rt_ase_README.
% rigid: A(6,6), B(6,3), mass, I(3,3), speed, mach and trim_deg(3,1).
arguments
    packet
    rigid (1,1) struct
    options.Zeta (1,1) double {mustBeMember(options.Zeta,[0 .01])} = 0
    options.HandoffPath (1,1) string = ""
    options.IMUStation (1,1) string {mustBeMember(options.IMUStation,["imu_fwd","imu_mid","imu_aft"])} = "imu_fwd"
end
if ischar(packet) || isstring(packet)
    packet = load(packet);
end
if isfield(packet,'imu_slopes_frd_all')
    station = find(options.IMUStation == ["imu_fwd","imu_mid","imu_aft"]);
    packet.imu_slopes_frd = squeeze(packet.imu_slopes_frd_all(station,:,:));
    packet.imu_displacement_frd = squeeze(packet.imu_displacement_frd_all(station,:,:));
    packet.imu_arm_frd_m = packet.imu_arm_frd_m_all(:,station);
end
if strlength(options.HandoffPath) > 0
    handoff = jsondecode(fileread(options.HandoffPath));
    massRef = handoff.adopted_shared_hardware.total_mass_kg;
    assert(abs(rigid.mass/massRef-1) < 1e-8, 'Ch5RT:Mass', 'Rigid/handoff mass mismatch.');
end
assert(isequal(size(rigid.A),[6 6]) && isequal(size(rigid.B),[6 3]));
assert(isequal(size(packet.polynomial),[3 18 22]), 'Ch5RT:Basis', 'Require 6 rigid + 12 elastic, 3 controls, 1 gust.');
assert(packet.native_basis_valid && packet.wrbm_native_valid, 'Ch5RT:Native', 'Native modal basis and WRBM must pass first.');
A0 = squeeze(packet.polynomial(1,:,:));
A1 = squeeze(packet.polynomial(2,:,:));
A2 = squeeze(packet.polynomial(3,:,:));
D = packet.D;
E = packet.E;
beta = packet.beta(:);
r = numel(beta);
ng = 0;
if isfield(packet,'Ag')
    ng = size(packet.Ag,1);
    assert(all(real(eig(packet.Ag)) < 0),'Ch5RT:GustStability','Gust poles must be strictly stable.');
    gustDC = packet.Dg-packet.Cg*(packet.Ag\packet.Bg);
    assert(norm(gustDC-packet.Qhg0)/max(norm(packet.Qhg0),realmin) < 1e-10, ...
        'Ch5RT:GustDC','Independent gust block DC differs from native Qhg(0).');
end
assert(isequal(size(D),[18 r]) && isequal(size(E),[r 22]) && all(beta > 0));
assert(norm(A1(:,22)) < 1e-12 && norm(A2(:,19:22),'fro') < 1e-12, ...
    'Ch5RT:ProperGust', 'Bounded gust column needs zero polynomial derivative terms.');
V = rigid.speed;
tau = packet.cref_m/(2*V);
qbar = packet.qbar_Pa;
frequency = packet.frequency_Hz(:);
assert(numel(frequency) == 12 && all(frequency > 0));
dcSlope = A1 + D*diag(1./beta)*E;
alphaDC = V*tau*dcSlope(:,3);
betaDC = V*tau*dcSlope(:,2);
dcError = norm([alphaDC-A0(:,5), betaDC+A0(:,6)],'fro')/max(1,norm(A0(:,[5 6]),'fro'));
assert(dcError < 1e-6, 'Ch5RT:DC', 'Native rigid displacement/velocity slope identity failed.');
% x=[alpha beta p q r phi eta(12) etaDot(12) aeroLag(r) act(6)].
n = 36+r+ng;
idx = struct('rigid',1:6,'eta',7:18,'etaDot',19:30,'lag',31:30+r,'act',31+r:36+r);
idx.gust = 37+r:n;
A = zeros(n);
Bc = zeros(n,3);
A(1:6,1:6) = rigid.A;
A(idx.eta,idx.etaDot) = eye(12);
omega = 2*pi*frequency;
A(idx.etaDot,idx.eta) = -diag(omega.^2);
A(idx.etaDot,idx.etaDot) = -diag(2*options.Zeta*omega);
wn = 2*pi*20;
for j = 1:3
    ix = idx.act(2*j-1:2*j);
    A(ix,ix) = [0 1; -wn^2 -1.4*wn];
    Bc(ix(2),j) = wn^2;
    A(1:6,ix(1)) = rigid.B(:,j);
end
Vmap = zeros(18,n);
Vmap(2,2) = V;
Vmap(3,1) = V;
Vmap(4:6,3:5) = eye(3);
Vmap(7:18,idx.etaDot) = eye(12);
direct = tau*A1(:,1:18)*Vmap;
direct(:,idx.eta) = direct(:,idx.eta) + A0(:,7:18);
direct(:,idx.lag) = D;
if ng > 0
    direct(:,idx.gust) = packet.Cg;
end
direct(1:6,1) = direct(1:6,1)-alphaDC(1:6);
direct(1:6,2) = direct(1:6,2)-betaDC(1:6);
for j = 1:3
    direct(7:18,idx.act(2*j-1)) = A0(7:18,18+j);
    direct(:,idx.act(2*j)) = tau*A1(:,18+j);
end
W = zeros(n,18);
W(1,3) = 1/(rigid.mass*V);
W(2,2) = 1/(rigid.mass*V);
W(3:5,4:6) = rigid.I\eye(3);
W(idx.etaDot,7:18) = eye(12);
A = A + qbar*W*direct;
A(idx.lag,idx.lag) = -diag(beta)/tau;
A(idx.lag,:) = A(idx.lag,:) + E(:,1:18)*Vmap;
for j = 1:3
    A(idx.lag,idx.act(2*j)) = A(idx.lag,idx.act(2*j)) + E(:,18+j);
end
% Shift gust lag by E_g*alpha_g to eliminate alpha_g derivatives exactly.
Bg = qbar*W*(A0(:,22)+D*E(:,22))/V;
Bg(idx.lag) = -beta.*E(:,22)/(tau*V);
if ng > 0
    A(idx.gust,idx.gust) = packet.Ag/tau;
    Bg = qbar*W*packet.Dg/V;
    Bg(idx.gust) = packet.Bg/(tau*V);
end
effective = eye(n)-qbar*tau^2*W*A2(:,1:18)*Vmap;
assert(rcond(effective) > 1e-10, 'Ch5RT:Mass', 'Singular aerodynamic effective mass.');
A = effective\A;
Bc = effective\Bc;
Bg = effective\Bg;
Cmeas = zeros(6,n);
Cmeas(:,1:6) = eye(6);
slopes = packet.imu_slopes_frd;
assert(isequal(size(slopes),[3 12]));
Cmeas(1,idx.eta) = slopes(2,:);
Cmeas(6,idx.eta) = slopes(1,:);
Cmeas(3:5,idx.etaDot) = slopes;
Ctip = zeros(2,n);
Ctip(:,idx.eta) = packet.tip_up_m;
Cwrbm = zeros(2,n);
Cwrbm(:,idx.eta) = packet.wrbm_Nm;
accelerationMap = zeros(3,n);
alpha0 = rigid.trim_x(1);
beta0 = rigid.trim_x(2);
accelerationMap(:,1) = V*[-sin(alpha0)*cos(beta0);0;cos(alpha0)*cos(beta0)];
accelerationMap(:,2) = V*[-cos(alpha0)*sin(beta0);cos(beta0);-sin(alpha0)*sin(beta0)];
arm = packet.imu_arm_frd_m(:);
skewArm = [0 -arm(3) arm(2);arm(3) 0 -arm(1);-arm(2) arm(1) 0];
accelerationMap(:,3:5) = -skewArm;
accelerationMap(:,idx.etaDot) = packet.imu_displacement_frd;
velocity0 = V*[cos(alpha0)*cos(beta0);sin(beta0);sin(alpha0)*cos(beta0)];
skewVelocity = [0 -velocity0(3) velocity0(2);velocity0(3) 0 -velocity0(1);-velocity0(2) velocity0(1) 0];
Cacc = accelerationMap*A;
Cacc(:,3:5) = Cacc(:,3:5)-skewVelocity;
model = struct('A',A,'B',Bc,'Bg',Bg,'Cmeas',Cmeas,'idx',idx,'rigid',rigid, ...
    'Ctip',Ctip,'Cwrbm',Cwrbm,'Cacc',Cacc,'Dacc',accelerationMap*[Bc Bg], ...
    'acceleration_map',accelerationMap, ...
    'frequency_Hz',frequency,'mach',rigid.mach,'speed',V,'qbar_Pa',qbar, ...
    'zeta_s',options.Zeta,'dc_error',dcError,'packet',packet, ...
    'native_basis_valid',true,'wrbm_native_valid',true,'imu_station',options.IMUStation);
end
