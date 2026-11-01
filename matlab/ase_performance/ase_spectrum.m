function [r, detail] = ase_spectrum(model, options)
%ASE_SPECTRUM Poles, damping, biorthogonal residues and stable-only Gramians.
% referencePoles/referenceKinds identify physical poles, not auxiliary lags.
% Individual modal B/C norms depend on state scaling; residues do not.
if nargin < 2, options = struct; end
o = ase_options(options);
A = model.A; B = model.B; C = model.C; D = model.D;
n = size(A,1); nu = size(B,2); ny = size(C,1);
assert(isequal(size(A),[n n]) && size(B,1)==n && size(C,2)==n && ...
    isequal(size(D),[ny nu]),'ASE:Dimensions','Inconsistent A/B/C/D dimensions.');
assert(isreal(A) && isreal(B) && isreal(C) && isreal(D) && ...
    all(isfinite([A(:);B(:);C(:);D(:)])),'ASE:FiniteReal','Use finite real continuous-time matrices.');
sx = scale(o.stateScale,n); su = scale(o.inputScale,nu); sy = scale(o.outputScale,ny);
As = (A.*sx.')./sx; Bs = (B.*su.')./sx;
Cs = (C.*sx.')./sy; Ds = (D.*su.')./sy;
[V,T,W] = eig(As); lambda = diag(T);
assert(all(isfinite(lambda)),'ASE:FinitePoles','Nonfinite eigenvalues.');
kind = repmat("UNKNOWN",n,1); matchedPhysical = false(n,1); referenceStatus = "NOT_PROVIDED";
if isfield(model,'referencePoles') && ~isempty(model.referencePoles)
    reference = model.referencePoles(:); labels = string(model.referenceKinds(:));
    assert(numel(reference)==numel(labels) && numel(reference)<=n, ...
        'ASE:References','Invalid physical pole reference.');
    cost = abs(reference-lambda.')./(1+abs(reference));
    pairs = matchpairs(cost,max(cost,[],'all')+1);
    accepted = cost(sub2ind(size(cost),pairs(:,1),pairs(:,2))) <= o.referenceTolerance;
    referenceStatus = "UNRESOLVED";
    if all(accepted) && size(pairs,1)==numel(reference)
        kind(pairs(:,2)) = labels(pairs(:,1)); matchedPhysical(pairs(:,2)) = true; referenceStatus = "PASS";
        if isfield(model,'unmatchedAreAuxiliary') && model.unmatchedAreAuxiliary
            unmatched = true(n,1); unmatched(pairs(:,2)) = false;
            kind(unmatched) = "AUXILIARY";
        end
    end
end
sigma = real(lambda); omega = imag(lambda); frequency = abs(omega)/(2*pi);
zeta = -sigma./abs(lambda); zeta(abs(omega)<=o.imaginaryTolerance) = NaN;
condition = zeros(n,1); controlNorm = nan(n,1); observationNorm = nan(n,1);
residueNorm = nan(n,1); residual = zeros(n,1); modalStatus = repmat("PASS",n,1);
control = nan(n,nu); observation = nan(n,ny); residues = nan(n,nu*ny);
for k = 1:n
    V(:,k) = V(:,k)/norm(V(:,k)); overlap = W(:,k)'*V(:,k);
    condition(k) = norm(W(:,k))/abs(overlap);
    residual(k) = norm(As*V(:,k)-lambda(k)*V(:,k))/max(norm(As,'fro')+abs(lambda(k)),eps);
    if abs(overlap)<=100*eps*norm(W(:,k))
        modalStatus(k) = "ILL_CONDITIONED"; continue
    end
    W(:,k) = W(:,k)/conj(overlap);
    b = W(:,k)'*Bs; c = Cs*V(:,k); residue = c*b;
    control(k,:) = abs(b); observation(k,:) = abs(c).';
    residues(k,:) = abs(residue(:)).';
    controlNorm(k) = norm(b); observationNorm(k) = norm(c); residueNorm(k) = norm(residue,'fro');
    distance = abs(lambda-lambda(k)); distance(k) = Inf;
    if min(distance)/(1+abs(lambda(k))) < o.repeatedTolerance
        modalStatus(k) = "NEAR_REPEATED_BASIS_SENSITIVE";
    end
end
poleID = (1:n).';
r.poles = table(poleID,sigma,omega,frequency,zeta,kind,matchedPhysical,controlNorm, ...
    observationNorm,residueNorm,condition,residual,modalStatus, ...
    'VariableNames',{'PoleID','SigmaPerS','OmegaRadS','FrequencyHz','Zeta','Kind','PhysicalReference', ...
    'ControlNorm','ObservationNorm','ResidueFro','EigenCondition','EigenResidual','ModalStatus'});
elastic = kind=="ELASTIC" | kind=="COUPLED";
r.sigmaMax = max(sigma); r.absoluteDampingMargin = -r.sigmaMax;
r.sigmaMaxElastic = finiteMax(sigma(elastic)); r.zetaMinElastic = finiteMin(zeta(elastic));
r.elasticPoleCount = nnz(elastic); r.physicalPoleCount = nnz(matchedPhysical);
r.unclassifiedPhysicalPoleCount = nnz(matchedPhysical & kind=="UNKNOWN");
r.unstablePoleCount = nnz(sigma>o.stabilityTolerance); r.referenceStatus = referenceStatus;
r.stabilityStatus = "NEAR_NEUTRAL";
if all(sigma < -o.stabilityTolerance), r.stabilityStatus = "STABLE";
elseif any(sigma > o.stabilityTolerance), r.stabilityStatus = "UNSTABLE"; end
r.scalingStatus = "EXPLICIT_DIMENSIONLESS_SCALING";
if isempty(o.stateScale) || isempty(o.inputScale) || isempty(o.outputScale)
    r.scalingStatus = "NATIVE_UNITS_MODAL_NORMS_NOT_LAYOUT_INVARIANT";
end
r.controlByInput = control; r.observationByOutput = observation; r.residueByChannel = residues;
r.gramianStatus = "NOT_DEFINED_UNSTABLE_OR_NEUTRAL"; r.gramianSingularValues = table;
if ~o.computeGramians, r.gramianStatus = "NOT_REQUESTED_AT_SCAN_POINT"; end
if r.stabilityStatus=="STABLE" && o.computeGramians
    sys = ss(As,Bs,Cs,Ds); Wc = gram(sys,'c'); Wo = gram(sys,'o');
    [Uc,Ec] = eig((Wc+Wc')/2); [Uo,Eo] = eig((Wo+Wo')/2);
    dc = real(diag(Ec)); do = real(diag(Eo));
    assert(min(dc)>=-1e-9*max(1,norm(Wc,2)) && min(do)>=-1e-9*max(1,norm(Wo,2)), ...
        'ASE:GramianPSD','Gramian lost positive semidefiniteness.');
    % HSV = svd(Lo'*Lc), with Wc=Lc*Lc', Wo=Lo*Lo'. No deprecated hsvd.
    hsv = svd((Uo.*sqrt(max(do,0)).')'*(Uc.*sqrt(max(dc,0)).'));
    r.gramianSingularValues = table(poleID,svd(Wc),svd(Wo),hsv, ...
        'VariableNames',{'Index','ControllabilitySV','ObservabilitySV','HankelSV'});
    r.gramianStatus = "PASS";
end
detail = struct('lambda',lambda,'right',V,'kind',kind,'stateScale',sx);
end

function x = scale(x,n)
if isempty(x), x = ones(n,1); else, x = x(:); end
assert(numel(x)==n && all(isfinite(x) & x>0),'ASE:Scaling','Scales must be positive finite vectors.');
end
function x = finiteMin(v)
v = v(isfinite(v)); if isempty(v), x = NaN; else, x = min(v); end
end
function x = finiteMax(v)
v = v(isfinite(v)); if isempty(v), x = NaN; else, x = max(v); end
end
