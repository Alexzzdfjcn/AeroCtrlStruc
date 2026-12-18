function [Y, massInfo] = ch4_eval_surrogate(surr, Xm, Xs, x_ns)
%CH4_EVAL_SURROGATE Vectorized 7D (x_m, x_s) static-aeroelastic RBF & exact 5-group Steiner mass synthesis.
% Xm: N x 3 [m_wing_SF_deg, m_wing_TW_deg, m_wing_HL]
% Xs: N x 4 [lam_wi, lam_wo, lam_tail, lam_wr]
% x_ns: scalar or N x 1 longitudinal non-structural mass position (m).
% RT domains: Xm [-40,-15,0]..[40,15,2500], Xs [.5,1.5]^4, x_ns [6,11.5].
% Xs scales baseline [7,7,7,5] mm; one row broadcasts over Xm. No clipping.
% 226 outputs: five exact 45-target blocks plus b_half_ref_m; massInfo uses
% fixed 4000 kg nonstructural mass at BASIC [x_ns,0,0] m and FRD inertia.
validateattributes(Xm, {'double'}, {'2d','ncols',3,'real','finite'});
validateattributes(Xs, {'double'}, {'2d','ncols',4,'real','finite','positive'});
N = size(Xm, 1);
if size(Xs, 1) == 1 && N > 1, Xs = repmat(Xs, N, 1); end
if isscalar(x_ns), x_ns = repmat(x_ns, N, 1); end
assert(size(Xs,1)==N && numel(x_ns)==N && all(isfinite(x_ns)));

Um = 2 .* (Xm - surr.morph_lo) ./ (surr.morph_hi - surr.morph_lo) - 1;
if isfield(surr, 'doe_phys_inv_lo') && isfield(surr, 'baseline_thickness_mm')
    t_phys = Xs .* reshape(surr.baseline_thickness_mm, 1, []);
    inv_lo = reshape(surr.doe_phys_inv_lo, 1, []);
    inv_hi = reshape(surr.doe_phys_inv_hi, 1, []);
    Us = 2 .* ((1.0 ./ t_phys) - inv_lo) ./ (inv_hi - inv_lo) - 1;
elseif isfield(surr, 'xs_compliance_mode') && surr.xs_compliance_mode == 1
    Us = 2 .* ((1.0 ./ Xs) - surr.sizing_inv_lo) ./ (surr.sizing_inv_hi - surr.sizing_inv_lo) - 1;
else
    Us = 2 .* (Xs - surr.sizing_lo) ./ (surr.sizing_hi - surr.sizing_lo) - 1;
end
U = [Um, Us];  % N x 7

% Direct distances avoid cancellation at training sites (SciPy cdist convention).
D2 = zeros(N, size(surr.X_tr, 1));
for j = 1:7
    D2 = D2 + (U(:, j) - surr.X_tr(:, j)').^2;
end
R = sqrt(D2);

% Kernel matrices matching scipy.interpolate.RBFInterpolator (epsilon = 1.0)
Phi_tps = zeros(size(R));
nz = R > 0;
Phi_tps(nz) = (R(nz).^2) .* log(R(nz));
Phi_cub = R .* R .* R;
Phi_mq  = -sqrt(1 + D2);

% Polynomial basis P2 (N x 36) evaluated at SciPy's exact shifted/scaled domain (U - X_shift) ./ X_scale
Uh = (U - reshape(surr.X_shift, 1, [])) ./ reshape(surr.X_scale, 1, []);
nPoly = size(surr.P2, 1);
Pmat = ones(N, nPoly);
for p = 1:nPoly
    pw = surr.P2(p, :);
    idx = find(pw > 0);
    for q = idx
        if pw(q) == 1
            Pmat(:, p) = Pmat(:, p) .* Uh(:, q);
        else
            Pmat(:, p) = Pmat(:, p) .* (Uh(:, q) .^ double(pw(q)));
        end
    end
end

% SciPy evaluates a single joined kernel/polynomial vector per target.
% Splitting these products magnifies cancellation in large q_div targets.
Y = zeros(N, size(surr.W_poly,2));
for j = 1:size(Y,2)
    code=surr.kernel_code(j);
    if code==0, Y(:,j)=surr.W_poly(1,j); continue; end
    degree=max(sum(surr.P2(surr.W_poly(:,j)~=0,:),2));
    poly=sum(surr.P2,2)<=degree;
    if code==1, kernel=Phi_tps; elseif code==2, kernel=Phi_cub; else, kernel=Phi_mq; end
    basis=[kernel Pmat(:,poly)]; coefficients=[surr.W_rbf(:,j);surr.W_poly(poly,j)];
    if any(abs(coefficients)>1e4) || (isfield(surr,'use_log') && surr.use_log(j)==1)
        Y(:,j)=scipyReduction(basis,coefficients);
    else
        Y(:,j)=basis*coefficients;
    end
end
if isfield(surr, 'use_log')
    idxLog = (surr.use_log(:) == 1)';
    if any(idxLog), Y(:, idxLog) = exp(min(Y(:, idxLog), 50.0)); end
end

if nargout < 2, return; end

% Exact 5-group analytical mass, CG, and FRD inertia synthesis over 61-config smooth TPS model
Dg2 = zeros(N, size(surr.Um61, 1));
for j = 1:3
    Dg2 = Dg2 + (Um(:, j) - surr.Um61(:, j)').^2;
end
Rg = sqrt(Dg2);
Phi_g = zeros(size(Rg));
nzg = Rg > 0;
Phi_g(nzg) = (Rg(nzg).^2) .* log(Rg(nzg));
Umh = (Um - reshape(surr.G_shift, 1, [])) ./ reshape(surr.G_scale, 1, []);
Pg = ones(N, size(surr.G_powers, 1));
for p = 1:size(surr.G_powers, 1)
    pw = surr.G_powers(p, :);
    for q = find(pw > 0), Pg(:, p) = Pg(:, p) .* (Umh(:, q) .^ double(pw(q))); end
end
Gvals = Phi_g * surr.G_Wrbf + Pg * surr.G_Wpoly;  % N x 45

T_frd = diag([-1 1 -1]);
m_ns = 4000.0;
massInfo = repmat(struct('bare_mass_kg',0,'total_mass_kg',0,'cg_bare_basic',[0;0;0], ...
    'cg_total_basic',[0;0;0],'I_total_frd',zeros(3)), N, 1);

for i = 1:N
    lam = [1.0, Xs(i, :)];
    m_bare = 0; mr = zeros(3, 1); Io = zeros(3, 3);
    for g = 1:5
        mg = lam(g) * surr.G_mass(g);
        row = Gvals(i, (g-1)*9 + (1:9));
        cg_g = row(1:3)';
        io_g = [row(4) row(7) row(8); row(7) row(5) row(9); row(8) row(9) row(6)];
        m_bare = m_bare + mg;
        mr = mr + mg * cg_g;
        Io = Io + lam(g) * io_g;
    end
    cg_bare = mr / m_bare;

    p_ns = [x_ns(i); 0; 0];
    m_tot = m_bare + m_ns;
    mr_tot = mr + m_ns * p_ns;
    Io_tot = Io + m_ns * ((p_ns' * p_ns) * eye(3) - (p_ns * p_ns'));
    cg_tot = mr_tot / m_tot;
    I_tot_basic = Io_tot - m_tot * ((cg_tot' * cg_tot) * eye(3) - (cg_tot * cg_tot'));
    I_tot_frd = T_frd * I_tot_basic * T_frd';
    I_tot_frd = 0.5 * (I_tot_frd + I_tot_frd');
    massInfo(i).bare_mass_kg = m_bare;
    massInfo(i).total_mass_kg = m_tot;
    massInfo(i).cg_bare_basic = cg_bare;
    massInfo(i).cg_total_basic = cg_tot;
    massInfo(i).I_total_frd = I_tot_frd;
end
end

function y=scipyReduction(B,c)
% Match NumPy OpenBLAS 4/2/1-row reductions for cancellation-prone targets.
% Software fused multiply-add keeps the four-row reduction independent of MKL.
% Reference: OpenBLAS v0.3.23 dgemv_t_4 / dgemv_t_microk_haswell-4.
n=size(B,1); m=numel(c);
if n==1
    % NumPy dispatches a one-row query to its sixteen-lane scalar dot kernel.
    width=16*floor(m/16); acc=zeros(1,16);
    for j=1:16:width, acc=fused(B(j:j+15),c(j:j+15)',acc); end
    acc=reshape(acc,4,4)'; pairs=acc(:,1:2)+acc(:,3:4);
    pairs=(pairs(1,:)+pairs(2,:))+(pairs(3,:)+pairs(4,:));
    y=pairs(1)+pairs(2);
    for j=width+1:m, y=y+B(j)*c(j); end
    return;
end
bulk=4*floor(n/4); width=4*floor(m/4); y=zeros(n,1);
acc=zeros(bulk,4);
for j=1:4:width, acc=fused(B(1:bulk,j:j+3),c(j:j+3)',acc); end
y(1:bulk)=(acc(:,1)+acc(:,3))+(acc(:,2)+acc(:,4));
if n-bulk>=2
    rows=bulk+(1:2); acc=zeros(2,2);
    for j=1:2:width, acc=acc+B(rows,j:j+1).*c(j:j+1)'; end
    y(rows)=acc(:,1)+acc(:,2);
end
if mod(n,2)==1
    acc=zeros(1,4);
    for j=1:4:width, acc=acc+B(n,j:j+3).*c(j:j+3)'; end
    y(n)=(acc(1)+acc(3))+(acc(2)+acc(4));
end
for j=width+1:m, y=y+B(:,j)*c(j); end
end

function out=fused(a,b,c)
% Error-free product and sum recover the single-rounding a*b+c result.
p=a.*b; t=134217729*a; ah=t-(t-a); al=a-ah;
t=134217729*b; bh=t-(t-b); bl=b-bh;
pe=((ah.*bh-p)+ah.*bl+al.*bh)+al.*bl;
s=p+c; z=s-p; se=(p-(s-z))+(c-z);
out=s+(pe+se);
end
