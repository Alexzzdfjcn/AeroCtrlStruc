function r = ase_gust_metrics(model, gust, options)
%ASE_GUST_METRICS Stationary stochastic response with explicit physical Bw/Dw.
% No substitution of the actuator command B for an aerodynamic gust channel.
if nargin<3, options = struct; end
o = ase_options(options);
r = struct('status',"NOT_RUN_GUST_CHANNEL_MISSING",'outputRMS',[], ...
    'deflectionRMS',[],'rateRMS',[],'controlActivityProxy',NaN, ...
    'saturationStatus',"NOT_CONFIGURED",'deflectionConstraint',[], ...
    'rateConstraint',[],'lyapunovResidual',NaN,'covariance',[],'H2Normalized',NaN);
if ~isfield(model,'Bw') || isempty(model.Bw), return; end
if isempty(gust) || ~isfield(gust,'Q')
    r.status = "NOT_RUN_WHITE_NOISE_INTENSITY_MISSING"; return
end
if ~isfield(gust,'deflectionIndices') && isfield(model,'deflectionIndices'), gust.deflectionIndices = model.deflectionIndices; end
if ~isfield(gust,'rateIndices') && isfield(model,'rateIndices'), gust.rateIndices = model.rateIndices; end
if ~isfield(gust,'deflectionBias') && isfield(model,'trimElevatorRad'), gust.deflectionBias = model.trimElevatorRad; end
if ~isfield(gust,'rateBias') && isfield(model,'trimElevatorRateRadS'), gust.rateBias = model.trimElevatorRateRadS; end
assert(isfield(model,'Dw'),'ASE:GustFeedthrough','Explicit Dw is required.');
A = model.A; Bw = model.Bw; Cz = model.C; Dzw = model.Dw; n = size(A,1);
if isfield(gust,'performanceC')
    Cz = gust.performanceC; Dzw = gust.performanceDw;
end
assert(size(Bw,1)==n && size(Cz,2)==n && isequal(size(Dzw),[size(Cz,1),size(Bw,2)]), ...
    'ASE:GustDimensions','Inconsistent gust or performance output dimensions.');
if isfield(gust,'filter') && ~isempty(gust.filter)
    filter = ss(gust.filter);
    assert(filter.Ts==0,'ASE:ContinuousFilter','Use a continuous-time gust filter.');
    [Af,Bf,Cf,Df] = ssdata(filter);
    assert(size(Cf,1)==size(Bw,2),'ASE:FilterDimensions','Filter outputs must match physical gust inputs.');
    A = [A,Bw*Cf;zeros(size(Af,1),n),Af];
    Bnoise = [Bw*Df;Bf]; Coutput = [Cz,Dzw*Cf]; Dnoise = Dzw*Df;
else
    Bnoise = Bw; Coutput = Cz; Dnoise = Dzw;
end
if any(real(eig(A))>=-o.stabilityTolerance)
    r.status = "UNSTABLE_NO_STATIONARY_COVARIANCE"; return
end
Q = gust.Q;
assert(isequal(size(Q),[size(Bnoise,2),size(Bnoise,2)]) && all(isfinite(Q(:))) && ...
    norm(Q-Q','fro')<=1e-12*max(1,norm(Q,'fro')),'ASE:NoiseIntensity','Q must be finite, symmetric and dimensionally consistent.');
assert(min(eig((Q+Q')/2))>=-1e-12*max(1,norm(Q,2)), ...
    'ASE:NoisePSD','White-noise intensity must be positive semidefinite.');
[noiseVectors,noiseValues] = eig((Q+Q')/2);
noiseRoot = noiseVectors.*sqrt(max(real(diag(noiseValues)),0)).';
whiteFeedthrough = any(Dnoise*noiseRoot~=0,2);
forcing = Bnoise*Q*Bnoise'; P = lyap(A,forcing); P = (P+P')/2;
den = max(norm(A*P,'fro')+norm(P*A','fro')+norm(forcing,'fro'),eps);
r.lyapunovResidual = norm(A*P+P*A'+forcing,'fro')/den;
assert(r.lyapunovResidual<1e-8 && min(eig(P))>=-1e-9*max(1,norm(P,2)), ...
    'ASE:CovarianceCheck','Stationary covariance failed residual/PSD checks.');
r.outputRMS = sqrt(max(0,real(diag(Coutput*P*Coutput')))); r.covariance = P;
r.normalizationStatus = "NATIVE_OUTPUT_UNITS_NOT_AN_ENERGY";
if isfield(gust,'outputScale')
    scale = gust.outputScale(:);
    assert(numel(scale)==numel(r.outputRMS) && all(scale>0 & isfinite(scale)), ...
        'ASE:OutputScale','Invalid output normalization.');
    r.H2Normalized = norm(r.outputRMS./scale); r.normalizationStatus = "EXPLICIT_OUTPUT_NORMALIZATION";
end
if isfield(gust,'deflectionIndices') && isfield(gust,'rateIndices')
    i = gust.deflectionIndices(:); j = gust.rateIndices(:);
    assert(all(isfinite([i;j]) & [i;j]>=1 & [i;j]<=n & [i;j]==fix([i;j])) && numel(i)==numel(j), ...
        'ASE:ActuatorIndices','Use actual plant/closed-loop actuator state indices.');
    r.deflectionRMS = sqrt(max(0,real(diag(P(i,i))))); r.rateRMS = sqrt(max(0,real(diag(P(j,j)))));
    fields = {'deflectionLimit','rateLimit','deflectionBias','rateBias'};
    if all(isfield(gust,fields))
        limD = gust.deflectionLimit(:); limR = gust.rateLimit(:);
        biasD = gust.deflectionBias(:); biasR = gust.rateBias(:);
        assert(all([limD;limR]>0 & isfinite([limD;limR])) && ...
            all([numel(limD),numel(limR),numel(biasD),numel(biasR)]==numel(i)), ...
            'ASE:ActuatorLimits','Supply physical limits and trim biases for every actuator.');
        r.deflectionConstraint = (abs(biasD)+3*r.deflectionRMS)./limD-1;
        r.rateConstraint = (abs(biasR)+3*r.rateRMS)./limR-1;
        r.saturationStatus = "PASS";
        if any([r.deflectionConstraint;r.rateConstraint]>0), r.saturationStatus = "LIMIT_EXCEEDED"; end
    end
    if isfield(gust,'controlWeights') && isfield(gust,'controlScales')
        weights = gust.controlWeights(:); scales = gust.controlScales(:);
        rms = [r.deflectionRMS;r.rateRMS];
        assert(numel(weights)==numel(rms) && numel(scales)==numel(rms) && ...
            all(weights>=0 & isfinite(weights)) && all(scales>0 & isfinite(scales)), ...
            'ASE:ControlWeights','Supply finite nonnegative weights and positive physical scales.');
        r.controlActivityProxy = sum(weights.*(rms./scales).^2);
    end
end
r.status = "PASS";
if any(whiteFeedthrough)
    r.outputRMS(whiteFeedthrough) = Inf; r.H2Normalized = Inf;
    r.status = "INFINITE_WHITE_NOISE_FEEDTHROUGH_VARIANCE";
end
end
