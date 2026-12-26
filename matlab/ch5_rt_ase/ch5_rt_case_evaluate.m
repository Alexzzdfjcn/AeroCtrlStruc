function result = ch5_rt_case_evaluate(reference, packet, label, xc, filterParameters, zeta, stress, options)
%CH5_RT_CASE_EVALUATE One inherited hardware/Mach case, with explicit P1 failures.
arguments
    reference (1,1) struct
    packet (1,1) struct
    label (1,1) string
    xc (1,8) double
    filterParameters (1,:) double
    zeta (1,1) double
    stress (1,1) struct
    options.Stage (1,1) double = 3
    options.Full (1,1) logical = false
    options.IMUStation (1,1) string = "imu_fwd"
    options.FastBTT (1,1) logical = false
    options.EvaluateStableMetrics (1,1) logical = false
    options.CommandShape (1,1) string {mustBeMember(options.CommandShape,["step","pulse"])} = "step"
end
% M3's three funnel stages share one candidate; cache only its linear assembly.
fqOpts = struct();
if isfield(reference,'ma12_fq_opts'), fqOpts = reference.ma12_fq_opts; end
assert(any(numel(filterParameters)==[2 4 7]), ...
    'Ch5RT:FilterParams','filterParameters must have length 2, 4, or 7.');
persistent cachedKey cachedModel cachedFilter cachedInfo cachedClosed cachedDiagnostics
key = {reference,packet,label,xc,filterParameters,zeta,options.IMUStation};
reuse = options.FastBTT && isequal(key,cachedKey);
if reuse
    model = cachedModel;filterInfo = cachedInfo;
    if options.Stage>1 && ~cachedDiagnostics
        if label == "C5b"
            if isfield(cachedClosed,'controller')
                cl = ch5_rt_lqg_observer(model,xc,filterParameters,SigmaW=reference.condition.sigma_w_m_s, ...
                    Controller=cachedClosed.controller,Diagnostics=true);
            else
                cl = ch5_rt_lqg_observer(model,xc,filterParameters,SigmaW=reference.condition.sigma_w_m_s,Diagnostics=true);
            end
        elseif label == "C5a"
            cl = ch5_rt_closed_loop(model,xc,Filter=cachedFilter,FeedforwardGain=cachedClosed.Kff);
        else
            cl = ch5_rt_closed_loop(model,xc,K=inherited_gain(reference,label),Filter=cachedFilter);
        end
        cachedClosed = cl;cachedDiagnostics = true;
    else
        cl = cachedClosed;
    end
else
model = ch5_rt_parameters(packet,reference.rigid,Zeta=zeta,IMUStation=options.IMUStation);
if any(label == ["C1","C1_opt"])
    model = static_observer(model,reference.static_P);
end
gain = [];
if any(label == ["C1","C2"])
    gain = reference.K;
end
if label == "C5b"
    filterInfo = struct('kind','kalman_lqg','params',filterParameters);
    F = [];
    cl = ch5_rt_lqg_observer(model,xc,filterParameters,SigmaW=reference.condition.sigma_w_m_s, ...
        Diagnostics=options.Stage>1,ModalOnly=options.Stage==1);
else
    if options.FastBTT && any(label == ["C4","C4p","C5a"])
        cl = fast_unfiltered_loop(model,xc);
    else
        cl = ch5_rt_closed_loop(model,xc,K=gain,Diagnostics=options.Stage>1 || any(label==["C4","C4p","C5a"]));
    end
    if label == "C4"
        [F,filterInfo] = ch5_rt_design_filter(cl.loop,model.frequency_Hz, ...
            LowpassScale=filterParameters(1),NotchTriggerDB=filterParameters(2),ModalPoles=cl.modal_open.pole);
        cl = ch5_rt_closed_loop(model,xc,Filter=F,Diagnostics=options.Stage>1);
    elseif label == "C4p"
        fp = filterParameters(:)';
        if numel(fp) == 2
            fp = [fp(1) fp(1) fp(1) fp(2)];
        end
        [F,filterInfo] = ch5_rt_design_filter(cl.loop,model.frequency_Hz,Decoupled=true, ...
            LowpassScale=fp(1),LowpassScaleLat=fp(2),LowpassScaleRud=fp(3), ...
            NotchTriggerDB=fp(4),ModalPoles=cl.modal_open.pole);
        cl = ch5_rt_closed_loop(model,xc,Filter=F,Diagnostics=options.Stage>1);
    elseif label == "C5a"
        fp = filterParameters(:)';
        assert(numel(fp) == 7,'Ch5RT:FilterParams','C5a requires 7 filter/feedforward parameters.');
        [F,filterInfo] = ch5_rt_design_filter(cl.loop,model.frequency_Hz,Decoupled=true,RowNormMIMO=true, ...
            LowpassScale=fp(1),LowpassScaleLat=fp(2),LowpassScaleRud=fp(3), ...
            NotchTriggerDB=fp(4),NotchDenominatorZeta=fp(5),NotchPasses=2,ModalPoles=cl.modal_open.pole);
        Kff = [fp(6)*cl.K(:,1), fp(7)*cl.K(:,6)];
        filterInfo.feedforward_gamma = fp(6:7);
        cl = ch5_rt_closed_loop(model,xc,Filter=F,FeedforwardGain=Kff,Diagnostics=options.Stage>1);
    else
        filterInfo = struct;
        F = [];
    end
end
if options.FastBTT
    cachedKey = key;cachedModel = model;cachedFilter = F;cachedInfo = filterInfo;
    cachedClosed = cl;cachedDiagnostics = options.Stage>1;
end
end
result = struct('pass',false,'score',Inf,'label',label,'mach',reference.mach,'zeta_s',zeta, ...
    'weights',xc,'filter_parameters',filterParameters,'imu_station',options.IMUStation, ...
    'failed_gates',{{}},'evaluation_status',"evaluated");
if isfield(cl,'valid') && ~cl.valid
    result.failed_gates = {cl.reason};
    result.evaluation_status = "lqg_invalid";
    return
end
if options.Stage == 1
    result.pass = cl.sigma_max < 0;
    result.score = max(0,cl.sigma_max)+double(~result.pass)*100;
    return
end
gates = struct('closed_loop',cl.sigma_max<0,'partial_loop_stability',all(cl.loopStable), ...
    'elastic_return_mimo',cl.L_peak_el_dB<=-6,'modal_tracking',min([cl.modal_open.mac;cl.modal_closed.mac])>=.8, ...
    'trim',abs(reference.rigid.trim_deg(1))<=20);
channels = ["e","a","r"];
for channel = 1:3
    gates.("gm_"+channels(channel)) = cl.GM_dB(channel)>=6;
    gates.("pm_"+channels(channel)) = cl.PM_deg(channel)>=45;
    gates.("elastic_return_"+channels(channel)) = cl.L_peak_el_channels_dB(channel)<=-6;
end
for mode = 1:12
    gates.("damping_mode_"+mode) = cl.modal_closed.zeta(mode)>=cl.damping_threshold(mode);
end
names = fieldnames(gates);
flags = cellfun(@(n) gates.(n),names);
result.failed_gates = names(~flags);
result.sigma_max = cl.sigma_max;
result.GM_dB = cl.GM_dB;
result.PM_deg = cl.PM_deg;
result.L_peak_el_dB = cl.L_peak_el_dB;
result.L_peak_el_channels_dB = cl.L_peak_el_channels_dB;
result.modal_open = cl.modal_open;
result.modal_closed = cl.modal_closed;
result.damping_threshold = cl.damping_threshold;
result.low_mach_all_modes_ge_0p005 = cl.low_mach_all_modes_ge_0p005;
if isfield(packet,'mode_ids')
    result.mode_ids = packet.mode_ids;
end
result.K = cl.K;
result.filter_info = filterInfo;
result.score = 100*sum(~flags)+max(0,cl.L_peak_el_dB+6)+max(0,cl.sigma_max) ...
    +sum(max(0,6-cl.GM_dB))+sum(max(0,45-cl.PM_deg))/5+sum(max(0,cl.L_peak_el_channels_dB+6));
result.pass = all(flags);
eligible = cl.sigma_max<0 && (options.EvaluateStableMetrics || all(cl.PM_deg>=35));
if options.FastBTT
    result.fast_btt_eligible = eligible;
end
if options.Stage == 2 || (~options.Full && ~result.pass && ~(options.FastBTT && eligible))
    return
end
if cl.sigma_max < 0
    thermal = reference.condition.E_GPa/70;
    trimIndex = min(size(stress.TrimVM_by_subcase_Pa,2),find([.6 1.4 4 8 12]==reference.mach));
    try
        gust = ch5_rt_gust_lyapunov(cl,reference.condition.sigma_w_m_s, ...
            StressTensorMap=double(stress.StressTensorMap_E0).*thermal, ...
            TrimVM=stress.TrimVM_by_subcase_Pa(:,trimIndex),AllowStress=reference.condition.sigma_allow_MPa*1e6);
        gust = rmfield(gust,{'A','B','C','P'});
        result.gust = gust;
        gates.gust_position = all(gust.position_3sigma_margin_rad>=0);
        gates.gust_rate = all(gust.rate_3sigma_margin_rad_s>=0);
        gates.stress = gust.stress_ratio<=1;
        gates.lyapunov = gust.lyapunov_residual<1e-8;
        result.score = result.score+max(gust.tip_rms_m)+max(gust.wrbm_rms_Nm)/1e6;
    catch err
        if ~strcmp(err.identifier,'Ch5RT:Lyapunov'), rethrow(err); end
        gates.gust_position = false;
        gates.gust_rate = false;
        gates.stress = false;
        gates.lyapunov = false;
        result.gust = struct('evaluation_status',"lyapunov_residual_exceeded");
    end
else
    gates.gust_position = false;
    gates.gust_rate = false;
    gates.stress = false;
    gates.lyapunov = false;
    result.gust = struct('evaluation_status',"nonstationary_unstable_closed_loop");
end
if options.FastBTT && ~options.Full && eligible
    proxy = linear_btt(cl,options.CommandShape);
    quality = flight_quality(proxy,cl,reference.mach,fqOpts);
    result.J_C = quality.J_Ck;result.flight_quality = quality;
    result.btt_proxy = true;
    result.maneuver = proxy;
    result.verification_level = "RAPID_LINEAR_BTT_PROXY";
    result.discrete_gust = struct('evaluation_status',"DEFERRED_TO_SUB7",'cases',{{}});
    gates.r1_quality = quality.r1_pass;
    gates.proxy_saturation = proxy.no_saturation;
    if isfield(reference.rigid,'P')
        result.pressure = ch5_rt_scan_pressure(@pressure_growth,Refine=false);
        gates.pressure = result.pressure.pass_1p44;
        result.score = result.score+100*double(~gates.pressure);
    end
    if isfinite(quality.J_Ck)
        result.score = result.score+quality.J_Ck+min(50,2*log1p(max(0,quality.quality_violation)))+100*double(~quality.r1_pass);
    else
        result.score = result.score+1e4;
    end
end
if options.Full
    pressure = ch5_rt_scan_pressure(@pressure_growth,Refine=true);
    result.pressure = pressure;
    gates.pressure = pressure.pass_1p44;
    maneuver = ch5_rt_simulate(cl,Mode="btt",CommandShape=options.CommandShape);
    discrete = ch5_rt_simulate(cl,Mode="gust",Uref=reference.condition.U_ref_m_s);
    quality = flight_quality(maneuver,cl,reference.mach,fqOpts);
    result.J_C = quality.J_Ck;
    result.flight_quality = quality;
    result.maneuver = maneuver;
    result.discrete_gust = discrete;
    gates.nonlinear = maneuver.finite && maneuver.no_saturation && discrete.finite && discrete.no_saturation;
    gates.r1_quality = quality.r1_pass;
end
names = fieldnames(gates);
flags = cellfun(@(n) gates.(n),names);
result.gates = gates;
result.failed_gates = names(~flags);
result.pass = all(flags);
result.feasible = result.pass;
if result.pass
    result.feasibility = "feasible";
else
    result.feasibility = "infeasible";
end

    function growth = pressure_growth(ratio)
        rp = reference.rigid.P;
        if any(label == ["C1","C1_opt"])
            rp = reference.static_P;
        end
        rp.qS = rp.qS*ratio;
        tr = struct('x',reference.rigid.trim_x,'u',deg2rad(reference.rigid.trim_deg));
        lin = rtm_linearize(rp,tr);
        rr = reference.rigid;
        rr.A = lin.A;
        rr.B = lin.B;
        pp = packet;
        pp.qbar_Pa = packet.qbar_Pa*ratio;
        mm = ch5_rt_parameters(pp,rr,Zeta=zeta,IMUStation=options.IMUStation);
        if any(label == ["C1","C1_opt"])
            mm = static_observer(mm,rp);
        end
        if label == "C5b"
            cc = ch5_rt_lqg_observer(mm,xc,filterParameters,Controller=cl.controller,ModalOnly=true);
        else
            cc = ch5_rt_closed_loop(mm,xc,K=cl.K,Filter=cl.F,ModalOnly=true);
        end
        growth = [max(real(cc.modal_open.pole)),max(real(cc.modal_closed.pole))];
    end
end

function gain = inherited_gain(reference,label)
gain = [];
if any(label==["C1","C2"])
    gain = reference.K;
end
end

function base = fast_unfiltered_loop(model,xc)
base = ch5_rt_closed_loop(model,xc,ModalOnly=true);
n = size(model.A,1);
A = [model.A zeros(n,2);-model.Cmeas([1 6],:) zeros(2)];
B = [model.B;zeros(2,3)];C = [base.K(:,1:6)*model.Cmeas base.K(:,7:8)];
keep = setdiff(1:n+2,model.idx.gust);
base.loop = ss(A(keep,keep),B(keep,:),C(:,keep),zeros(3));
end

function simulation = linear_btt(cl,commandShape)
isStep = (commandShape == "step");
if isStep
    if cl.model.mach>=8
        p = [1 1.5 10.5 11 15];
    else
        p = [1 1.5 8 8.5 10];
    end
    t = (0:0.01:p(5))';
    shape = double(t >= p(1)-1e-12);
else
    p = [1 1.5 8 8.5 15];
    if cl.model.mach>=8
        p = [1 1.5 10.5 11 20];
    end
    t = unique([0:.025:p(5) p])';shape = zeros(size(t));
    rise = t>=p(1) & t<p(2);hold = t>=p(2) & t<=p(3);fall = t>p(3) & t<p(4);
    shape(rise) = .5*(1-cos(pi*(t(rise)-p(1))/(p(2)-p(1))));shape(hold) = 1;
    shape(fall) = .5*(1+cos(pi*(t(fall)-p(3))/(p(4)-p(3))));
end
keep = setdiff(1:size(cl.A,1),cl.model.idx.gust);
plant = ss(cl.A(keep,keep),cl.Bref(keep,:),eye(numel(keep)),zeros(numel(keep),2));
cases = cell(2,1);
for trial = 1:2
    command = zeros(numel(t),2);amplitude = deg2rad([2 5]);command(:,trial) = shape*amplitude(trial);
    if isStep
        y = lsim(plant,command,t,[],'zoh');
    else
        y = lsim(plant,command,t);
    end
    x = zeros(size(cl.A,1),numel(t));x(keep,:) = y';
    totalRad = deg2rad(cl.model.rigid.trim_deg(:))+x(cl.model.idx.act(1:2:6),:);
    positions = abs(totalRad);
    rates = abs(x(cl.model.idx.act(2:2:6),:));
    if isfield(cl,'commandRefMap') && any(cl.commandRefMap(:) ~= 0)
        requested = abs(deg2rad(cl.model.rigid.trim_deg(:))+cl.commandMap*x+cl.commandRefMap*command');
    else
        requested = abs(deg2rad(cl.model.rigid.trim_deg(:))+cl.commandMap*x);
    end
    noSaturation = all(positions<=deg2rad([40;20;30])+1e-10,'all') && ...
        all(rates<=deg2rad(60)+1e-10,'all') && all(requested<=deg2rad([40;20;30])+1e-10,'all');
    cases{trial} = struct('time_s',t','state',x,'finite',all(isfinite(x),'all'), ...
        'no_saturation',noSaturation,'actuator_peak_deg',rad2deg(max(positions,[],2)), ...
        'actuator_rate_peak_deg_s',rad2deg(max(rates,[],2)), ...
        'actuator_deg',rad2deg(totalRad),'trim_deg',cl.model.rigid.trim_deg(:), ...
        'tip_rms_m',max(sqrt(trapz(t,(cl.Ctip*x).^2,2)/t(end))), ...
        'tip_peak_m',max(abs(cl.Ctip*x),[],'all'));
end
simulation = struct('cases',{cases},'profile_s',p,'command_shape',commandShape,'simulation_type',"LINEAR_BTT_PROXY", ...
    'finite',all(cellfun(@(r) r.finite,cases)),'no_saturation',all(cellfun(@(r) r.no_saturation,cases)), ...
    'tip_rms_m',max(cellfun(@(r) r.tip_rms_m,cases)),'tip_peak_m',max(cellfun(@(r) r.tip_peak_m,cases)));
end

function model = static_observer(model,P)
tr = struct('x',model.rigid.trim_x,'u',deg2rad(model.rigid.trim_deg));
lin = rtm_linearize(P,tr);
before = model.A;
model.rigid.A = lin.A;
model.rigid.B = lin.B;
offset = rtm_rhs(tr.x,tr.u,P);
model.rigid.rhs = @(x,u) rtm_rhs(x,u,P)-offset;
model.A(model.idx.rigid,:) = 0;
model.A(model.idx.rigid,model.idx.rigid) = lin.A;
model.Cmeas(:,model.idx.eta) = 0;
model.Cmeas(:,model.idx.etaDot) = 0;
for j = 1:3
    model.A(model.idx.rigid,model.idx.act(2*j-1)) = lin.B(:,j);
end
model.Cacc = model.Cacc+model.acceleration_map*(model.A-before);
end

function quality = flight_quality(sim,cl,mach,fqOpts)
isStep = isfield(sim,'command_shape') && string(sim.command_shape) == "step";
stats = zeros(2,18);
for trial = 1:2
    h = sim.cases{trial};t = h.time_s;x = h.state;
    amplitude = deg2rad(2+3*(trial==2));
    index = 1+5*(trial==2);
    y = x(index,:)/amplitude;
    p = sim.profile_s;
    if isStep
        command = double(t >= p(1)-1e-12);
        reached = find(y>=.9 & t>=p(1)-1e-12,1);
        endDev = y(end)-1;
    else
        command = zeros(size(t));
        rise = t>=p(1) & t<p(2);hold = t>=p(2) & t<=p(3);fall = t>p(3) & t<p(4);
        command(rise) = .5*(1-cos(pi*(t(rise)-p(1))/(p(2)-p(1))));
        command(hold) = 1;
        command(fall) = .5*(1+cos(pi*(t(fall)-p(3))/(p(4)-p(3))));
        reached = find(y>=.9 & t>=p(1) & t<=p(3),1);
        endDev = y(end);
    end
    t90 = Inf;
    if ~isempty(reached)
        t90 = t(reached)-p(1);
    end
    pos = cl.model.idx.act(1:2:6);
    elevator = rad2deg(deg2rad(cl.model.rigid.trim_deg(1))+x(pos(1),:));
    peak = reshape([h.actuator_peak_deg(:) h.actuator_rate_peak_deg_s(:)]',1,6);
    holdValue = NaN;
    undershoot = NaN;
    if any(t>=p(1))
        undershoot = max(0,-min(y(t>=p(1))))*rad2deg(amplitude);
    end
    if t(end)>=p(3)
        holdValue = interp1(t,y,p(3));
    end
    stats(trial,:) = [sqrt(trapz(t,(command-y).^2)/t(end)),peak,min(elevator),max(elevator), ...
        rad2deg(max(abs(x(2,:)))),double(~h.no_saturation),double(h.finite),t90, ...
        max(0,max(y)-1)*100,holdValue,undershoot, ...
        rad2deg(max(abs(x(6,:)))),endDev];
end
design = struct('sigma',cl.sigma_max,'GM_dB',cl.GM_dB,'PM_deg',cl.PM_deg, ...
                'margin_pass',all(cl.GM_dB>=6) && all(cl.PM_deg>=45) && all(cl.loopStable));
betaLimit = 1.5;
if mach == .6
    betaLimit = .99;
end
quality = rtm_metrics(stats,design,betaLimit,mach,fqOpts);
if isStep
    quality.roll_end_value_deg = (stats(2,18)+1)*5;
    quality.pitch_end_error_pct = abs(stats(1,18))*100;
    quality.command_shape = "step";
else
    quality.command_shape = "pulse";
end
end
