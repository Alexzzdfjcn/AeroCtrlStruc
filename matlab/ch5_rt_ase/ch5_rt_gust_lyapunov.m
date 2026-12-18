function result = ch5_rt_gust_lyapunov(cl, sigmaW, options)
%CH5_RT_GUST_LYAPUNOV Unit-Ito Dryden cascade, RMS and trim+3sigma margins.
arguments
    cl (1,1) struct
    sigmaW (1,1) double {mustBeNonnegative,mustBeFinite}
    options.LengthScale (1,1) double {mustBePositive} = 533.4
    options.StressMap = []
    options.TrimStress = []
    options.AllowStress = []
    options.StressTensorMap = []
    options.TrimVM = []
end
assert(max(real(eig(cl.A))) < 0, 'Ch5RT:Unstable', 'Stationary covariance requires a Hurwitz closed loop.');
t = options.LengthScale/cl.model.speed;
shape = ss(tf([sqrt(3)*t 1],[t*t 2*t 1]));
[Ag,Bg,Cg,Dg] = ssdata(shape);
assert(norm(Dg) == 0);
Pg = lyap(Ag,Bg*Bg');
Cg = Cg*sigmaW/sqrt(Cg*Pg*Cg');
n = size(cl.A,1);
A = [cl.A cl.Bg*Cg; zeros(2,n) Ag];
B = [zeros(n,1); Bg];
[T,Ab] = balance(A);
Bb = T\B;
Pb = lyap(Ab,Bb*Bb');
Pb = .5*(Pb+Pb');
residual = norm(Ab*Pb+Pb*Ab'+Bb*Bb','fro')/max(1,norm(Bb*Bb','fro'));
assert(residual < 1e-8, 'Ch5RT:Lyapunov', 'Lyapunov relative residual exceeds 1e-8.');
P = T*Pb*T';
P = .5*(P+P');
C = [cl.Cwrbm zeros(2,2); cl.Ctip zeros(2,2); ...
    cl.Cacc cl.DaccGust*Cg; cl.Cact zeros(3,2); cl.Crate zeros(3,2)];
variance = max(0,diag(C*P*C'));
rmsValue = sqrt(variance);
position = deg2rad([40;20;30]);
rate = deg2rad([60;60;60]);
trim = deg2rad(cl.model.rigid.trim_deg(:));
stressRatio = NaN;
stressRatioMax = NaN;
if ~isempty(options.StressMap)
    assert(size(options.StressMap,2) == n && numel(options.TrimStress) == size(options.StressMap,1));
    Cstress = [options.StressMap zeros(size(options.StressMap,1),2)];
    stressRms = sqrt(max(0,diag(Cstress*P*Cstress')));
    ratios = (abs(options.TrimStress(:))+3*stressRms)./options.AllowStress(:);
    stressRatio = max(ratios);
    stressRatioMax = stressRatio;
end
if ~isempty(options.StressTensorMap)
    S = options.StressTensorMap;
    assert(size(S,2) == 3 && size(S,3) == 12 && numel(options.TrimVM) == size(S,1));
    modalCovariance = P(cl.model.idx.eta,cl.model.idx.eta);
    rows = reshape(permute(S,[2 1 3]),[],12);
    componentVariance = sum((rows*modalCovariance).*rows,2);
    stressRms = sqrt(max(0,sum(reshape(componentVariance,3,[]),1)))';
    ratios = sort((options.TrimVM(:)+3*stressRms)./options.AllowStress);
    pos = 1 + .995*(numel(ratios)-1);
    lo = floor(pos); hi = ceil(pos);
    stressRatio = ratios(lo) + (pos-lo)*(ratios(hi)-ratios(lo));
    stressRatioMax = ratios(end);
end
result = struct('wrbm_rms_Nm',rmsValue(1:2),'tip_rms_m',rmsValue(3:4), ...
    'imu_acc_rms_m_s2',rmsValue(5:7),'position_3sigma_margin_rad',position-abs(trim)-3*rmsValue(8:10), ...
    'rate_3sigma_margin_rad_s',rate-3*rmsValue(11:13),'stress_ratio',stressRatio, ...
    'stress_ratio_p995',stressRatio,'stress_ratio_max',stressRatioMax, ...
    'lyapunov_residual',residual,'A',A,'B',B,'C',C,'P',P, ...
    'white_noise_convention',"UNIT_TWO_SIDED_ITO",'gust_variance',Cg*Pg*Cg');
end
