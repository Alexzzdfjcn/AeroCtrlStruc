function cl = ch5_rt_closed_loop(model, xc, options)
%CH5_RT_CLOSED_LOOP Three-channel LQI, directional filtering, MIMO and MAC checks.
arguments
    model (1,1) struct
    xc (1,8) double {mustBePositive,mustBeFinite}
    options.Filter = []
    options.K = []
    options.FeedforwardGain (3,2) double = zeros(3,2)
    options.Diagnostics (1,1) logical = true
    options.ModalOnly (1,1) logical = false
end
Cr = zeros(2,6);
Cr(1,1) = 1;
Cr(2,6) = 1;
sx = deg2rad([2 5 10 10 10 5 2 5]);
su = deg2rad([15 10 15]);
Dx = diag(sx);
Du = diag(su);
A8 = [model.rigid.A zeros(6,2); -Cr zeros(2)];
B8 = [model.rigid.B; zeros(2,3)];
Q = diag([xc(1) xc(4) 1 1 1 xc(8) xc(2) xc(5)]);
R = diag(xc([3 6 7]));
if isempty(options.K)
    Kn = lqr(Dx\A8*Dx,Dx\B8*Du,Q,R);
    K = Du*Kn/Dx;
else
    K = options.K;
    assert(isequal(size(K),[3 8]));
end
n = size(model.A,1);
Ctrack = model.Cmeas([1 6],:);
Aa = [model.A zeros(n,2); -Ctrack zeros(2)];
Ba = [model.B; zeros(2,3)];
Bga = [model.Bg; zeros(2,1)];
Br = [zeros(n,2); eye(2)];
Ka = [K(:,1:6)*model.Cmeas K(:,7:8)];
if isempty(options.Filter)
    F = ss([],[],[],eye(3));
else
    F = options.Filter;
end
[Af,Bf,Cf,Df] = ssdata(F);
nf = size(Af,1);
Kff = options.FeedforwardGain;
Acl = [Aa-Ba*Df*Ka Ba*Cf; -Bf*Ka Af];
Bref = [Br+Ba*Df*Kff; Bf*Kff];
Bg = [Bga; zeros(nf,1)];
commandRefMap = Df*Kff;
if options.ModalOnly
    cl = struct('A',Acl,'K',K,'F',F,'model',model,'sigma_max',max(real(eig(Acl))), ...
        'modal_open',track_modes(model.A,model.idx.eta,model.frequency_Hz,model.idx.gust), ...
        'modal_closed',track_modes(Acl,model.idx.eta,model.frequency_Hz,model.idx.gust));
    return
end
L = ss([Aa zeros(n+2,nf); Bf*Ka Af], [Ba; zeros(nf,3)], [Df*Ka Cf], zeros(3));
% Gust shaping states are driven only by the external gust port.
if isfield(model.idx,'gust') && ~isempty(model.idx.gust)
    keep = setdiff(1:size(L.A,1),model.idx.gust);
    L = ss(L.A(keep,keep),L.B(keep,:),L.C(:,keep),L.D);
end
if ~options.Diagnostics
    cl = struct('A',Acl,'K',K,'Kff',Kff,'model',model,'sigma_max',max(real(eig(Acl))));
    return
end
GM = inf(1,3);
PM = inf(1,3);
loopStable = false(1,3);
for ch = 1:3
    others = setdiff(1:3,ch);
    closedOthers = feedback(L,eye(2),others,others);
    margin = allmargin(closedOthers(ch,ch));
    gains = abs(20*log10(margin.GainMargin));
    gains = gains(~isnan(gains));
    phases = margin.PhaseMargin;
    phases = phases(~isnan(phases));
    if ~isempty(gains)
        GM(ch) = min(gains);
    end
    if ~isempty(phases)
        PM(ch) = min(phases);
    end
    loopStable(ch) = logical(margin.Stable == 1);
end
openModes = track_modes(model.A,model.idx.eta,model.frequency_Hz,model.idx.gust);
closedModes = track_modes(Acl,model.idx.eta,model.frequency_Hz,model.idx.gust);
peaks = ch5_rt_elastic_peaks(L,model.frequency_Hz,[openModes.pole;closedModes.pole]);
threshold = max(0,openModes.zeta-.001);
if model.mach <= 1.4
    supported = openModes.zeta >= .005;
    threshold(supported) = max(threshold(supported),.005);
end
dampingPass = all(closedModes.zeta >= threshold) && ...
    min([openModes.mac; closedModes.mac]) >= .8;
allModesFloor = (model.mach > 1.4) || all(closedModes.zeta >= .005);
Cact = zeros(3,size(Acl,1));
Crate = Cact;
for ch = 1:3
    Cact(ch,model.idx.act(2*ch-1)) = 1;
    Crate(ch,model.idx.act(2*ch)) = 1;
end
pad = zeros(2,2+nf);
Ctip = [model.Ctip pad];
Cwrbm = [model.Cwrbm pad];
% Closed-loop actuator command feedthrough contributes to physical IMU acceleration.
commandMap = [-Df*Ka Cf];
Cacc = [model.Cacc zeros(3,2+nf)] + model.Dacc(:,1:3)*commandMap;
DaccGust = model.Dacc(:,4);
cl = struct('A',Acl,'Bref',Bref,'Bg',Bg,'K',K,'F',F,'loop',L, ...
    'GM_dB',GM,'PM_deg',PM,'loopStable',loopStable,'L_peak_el_dB',peaks.L_peak_el_dB, ...
    'L_peak_el_channels_dB',peaks.L_peak_el_channels_dB,'elastic_peaks',peaks, ...
    'sigma_max',max(real(eig(Acl))),'modal_open',openModes,'modal_closed',closedModes, ...
    'damping_pass',dampingPass,'damping_threshold',threshold,'low_mach_all_modes_ge_0p005',allModesFloor, ...
    'Ctip',Ctip,'Cwrbm',Cwrbm,'Cacc',Cacc,'DaccGust',DaccGust, ...
    'DaccRef',model.Dacc(:,1:3)*commandRefMap, ...
    'Cact',Cact,'Crate',Crate,'model',model,'commandMap',commandMap, ...
    'commandRefMap',commandRefMap,'Kff',Kff);
end

function result = track_modes(A, etaIndex, frequency, gustIndex)
keep = setdiff(1:size(A,1),gustIndex);
[reduced,values] = eig(A(keep,keep));
vectors = zeros(size(A,1),size(reduced,2));
vectors(keep,:) = reduced;
poles = diag(values);
positive = find(imag(poles) > 1e-6);
shapes = vectors(etaIndex,positive);
mac = abs(shapes).^2./max(sum(abs(shapes).^2,1),realmin);
cost = 1-mac + .02*abs(log(abs(imag(poles(positive))).'./(2*pi*frequency)));
assert(size(cost,2) >= numel(frequency), 'Ch5RT:Tracking', 'Missing oscillatory modal roots.');
% Hungarian assignment via shortest augmenting paths; no Statistics toolbox.
assignment = assign_minimum(cost);
ix = positive(assignment);
result = struct('pole',poles(ix),'zeta',-real(poles(ix))./abs(poles(ix)), ...
    'mac',mac(sub2ind(size(mac),(1:numel(frequency))',assignment)), ...
    'assigned_root_indices',ix);
end

function assignment = assign_minimum(cost)
[n,m] = size(cost);
u = zeros(n,1);
v = zeros(m+1,1);
p = zeros(m+1,1);
way = zeros(m+1,1);
for i = 1:n
    p(1) = i;
    j0 = 1;
    minv = inf(m+1,1);
    used = false(m+1,1);
    while true
        used(j0) = true;
        i0 = p(j0);
        delta = inf;
        j1 = 0;
        for j = 2:m+1
            if ~used(j)
                cur = cost(i0,j-1)-u(i0)-v(j);
                if cur < minv(j)
                    minv(j) = cur;
                    way(j) = j0;
                end
                if minv(j) < delta
                    delta = minv(j);
                    j1 = j;
                end
            end
        end
        for j = 1:m+1
            if used(j)
                u(p(j)) = u(p(j))+delta;
                v(j) = v(j)-delta;
            else
                minv(j) = minv(j)-delta;
            end
        end
        j0 = j1;
        if p(j0) == 0
            break
        end
    end
    while true
        j1 = way(j0);
        p(j0) = p(j1);
        j0 = j1;
        if j0 == 1
            break
        end
    end
end
assignment = zeros(n,1);
for j = 2:m+1
    if p(j) > 0
        assignment(p(j)) = j-1;
    end
end
end
