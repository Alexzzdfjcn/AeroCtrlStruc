function result = ch5_rt_simulate(cl, options)
%CH5_RT_SIMULATE Adaptive step-doubling RK4 with nonlinear rigid/actuator limits.
arguments
    cl (1,1) struct
    options.Mode (1,1) string {mustBeMember(options.Mode,["btt","gust"])} = "btt"
    options.GradientM (1,:) double {mustBePositive} = [9 25 45 75 107]
    options.Uref (1,1) double {mustBeNonnegative} = 0
    options.Dt (1,1) double {mustBePositive} = .01
    options.RelativeTolerance (1,1) double {mustBePositive} = 1e-6
    options.CommandShape (1,1) string {mustBeMember(options.CommandShape,["step","pulse"])} = "step"
end
assert(isfield(cl.model.rigid,'rhs'), 'Ch5RT:Nonlinear', 'Supply the actual three-control nonlinear rigid RHS.');
if options.Mode == "btt" && options.CommandShape == "step"
    if cl.model.mach >= 8
        profile = [1 1.5 10.5 11 15];
    else
        profile = [1 1.5 8 8.5 10];
    end
elseif cl.model.mach >= 8
    profile = [1 1.5 10.5 11 20];
else
    profile = [1 1.5 8 8.5 15];
end
gradients = options.GradientM;
if options.Mode == "gust"
    gradients = [gradients cl.model.speed/(2*min(cl.model.frequency_Hz))];
    count = numel(gradients);
else
    gradients = [];
    count = 2;
end
cases = cell(count,1);
for j = 1:count
    if options.Mode == "gust"
        cases{j} = integrate_case(gradients(j),0);
    else
        cases{j} = integrate_case(0,j);
    end
end
result = struct('cases',{cases},'profile_s',profile,'command_shape',options.CommandShape,'gradients_m',gradients, ...
    'finite',all(cellfun(@(c) c.finite,cases)), ...
    'no_saturation',all(cellfun(@(c) c.no_saturation,cases)), ...
    'tip_rms_m',max(cellfun(@(c) c.tip_rms_m,cases)), ...
    'tip_rms_mean_m',mean(cellfun(@(c) c.tip_rms_m,cases)), ...
    'tip_peak_m',max(cellfun(@(c) c.tip_peak_m,cases)), ...
    'wrbm_rms_Nm',max(cellfun(@(c) c.wrbm_rms_Nm,cases)), ...
    'wrbm_peak_Nm',max(cellfun(@(c) c.wrbm_peak_Nm,cases)));

    function one = integrate_case(gradient,trial)
        times = unique([0:options.Dt:profile(5) profile]);
        if gradient > 0
            times = unique([times 1 1+gradient/cl.model.speed 1+2*gradient/cl.model.speed]);
        end
        nFull = size(cl.A,1);
        gustIdx = [];
        if isfield(cl.model.idx,'gust') && ~isempty(cl.model.idx.gust)
            gustIdx = cl.model.idx.gust;
        end
        if gradient == 0 && ~isempty(gustIdx)
            active = setdiff(1:nFull,gustIdx);
        else
            active = 1:nFull;
        end
        Aact = cl.A(active,active);
        BrefAct = cl.Bref(active,:);
        BgAct = cl.Bg(active,:);
        cmdMapAct = cl.commandMap(:,active);
        hasCmdRef = isfield(cl,'commandRefMap') && any(cl.commandRefMap(:) ~= 0);
        if hasCmdRef
            cmdRefMap = cl.commandRefMap;
        else
            cmdRefMap = zeros(3,2);
        end
        CtipAct = cl.Ctip(:,active);
        CwrbmAct = cl.Cwrbm(:,active);
        CaccAct = cl.Cacc(:,active);
        nModel = size(cl.model.A,1);
        mapPos = zeros(1,nFull);
        mapPos(active) = 1:numel(active);
        modelActive = active(active <= nModel);
        modelLocal = mapPos(modelActive);
        intLocal = mapPos(nModel+(1:2));
        BmodelAct = cl.model.B(modelActive,:);
        pos = mapPos(cl.model.idx.act(1:2:6));
        rate = mapPos(cl.model.idx.act(2:2:6));
        trim = deg2rad(cl.model.rigid.trim_deg(:));
        limit = deg2rad([40;20;30]);
        rateLimit = deg2rad(60);
        rigid = cl.model.rigid;
        trimX = rigid.trim_x(:);
        rigidA = rigid.A;
        rigidB = rigid.B;
        rigidRhs = rigid.rhs;
        amplitude = deg2rad([2;5]);
        speed = cl.model.speed;
        hasDaccRef = isfield(cl,'DaccRef') && any(cl.DaccRef(:) ~= 0) && options.Mode == "btt";
        if hasDaccRef
            DaccRef = cl.DaccRef;
        end
        hasDaccGust = isfield(cl,'DaccGust') && gradient > 0;
        if hasDaccGust
            DaccGust = cl.DaccGust;
        end
        limAlpha = deg2rad(85);
        limBeta = deg2rad(45);
        n = numel(active);
        x = zeros(n,1);
        historyActive = zeros(n,numel(times));
        saturationDuration = zeros(3,1);
        saturated = false;
        accepted = 0;
        bounded = true;
        tipPeak = 0;rootPeak = 0;accPeak = zeros(size(cl.Cacc,1),1);
        positionPeak = abs(trim);ratePeak = zeros(3,1);
        maxEig = max(abs(eig(Aact)));
        maxStep = min(options.Dt,2.0/max(maxEig,1));
        stepActive = false;
        for it = 2:numel(times)
            now = times(it-1);
            target = times(it);
            stepActive = (now >= profile(1)-1e-12);
            step = min(maxStep,target-now);
            while now < target-1e-12
                step = min(step,target-now);
                if gradient>0 && now>=1 && now<1+2*gradient/speed
                    step = min(step,gradient/(20*speed));
                end
                full = rk4(now,x,step);
                half = rk4(now,x,step/2);
                half = rk4(now+step/2,half,step/2);
                err = norm(half-full,inf)/max(1,norm(half,inf));
                if err > options.RelativeTolerance
                    step = step/2;
                    assert(step > 1e-9, 'Ch5RT:Integration', 'RK4 step underflow.');
                    continue
                end
                x = half+(half-full)/15;
                [x,hit] = project_local(x);
                saturated = saturated || hit;
                atLimit = abs(trim+x(pos)) >= limit-1e-9 | abs(x(rate)) >= rateLimit-1e-9;
                saturationDuration = saturationDuration+step*atLimit;
                now = now+step;
                accepted = accepted+1;
                tipNow = CtipAct*x;
                tipPeak = max(tipPeak,max(abs(tipNow)));
                rootPeak = max(rootPeak,max(abs(CwrbmAct*x)));
                acceleration = CaccAct*x;
                if hasDaccRef
                    rNow = zeros(2,1);
                    rNow(trial) = amplitude(trial)*cmd_value(now);
                    acceleration = acceleration+DaccRef*rNow;
                end
                if hasDaccGust
                    distance = speed*(now-1);
                    if distance>=0 && distance<=2*gradient
                        acceleration = acceleration+DaccGust*.5*options.Uref*(1-cos(pi*distance/gradient));
                    end
                end
                accPeak = max(accPeak,abs(acceleration));
                positionPeak = max(positionPeak,abs(trim+x(pos)));
                ratePeak = max(ratePeak,abs(x(rate)));
                if any(~isfinite(x)) || abs(x(1))>limAlpha || abs(x(2))>limBeta || ...
                        abs(x(6))>limAlpha || max(abs(tipNow))>10
                    bounded = false;
                    break
                end
                if err < options.RelativeTolerance/32
                    step = min(2*step,maxStep);
                end
            end
            historyActive(:,it) = x;
            if ~bounded
                times = times(1:it);
                historyActive = historyActive(:,1:it);
                break
            end
        end
        history = zeros(nFull,numel(times));
        history(active,:) = historyActive;
        tipHist = CtipAct*historyActive;
        wrbmHist = CwrbmAct*historyActive;
        if bounded && times(end) > 0
            tipRmsLR = sqrt(max(0,trapz(times,tipHist.^2,2)/times(end)));
            wrbmRmsLR = sqrt(max(0,trapz(times,wrbmHist.^2,2)/times(end)));
        else
            tipRmsLR = [Inf;Inf];
            wrbmRmsLR = [Inf;Inf];
        end
        one = struct('time_s',times,'state',history,'gradient_m',gradient,'trial',trial, ...
            'finite',bounded && all(isfinite(history),'all'),'no_saturation',~saturated, ...
            'completed_window',bounded,'actual_end_s',times(end), ...
            'tip_rms_m',max(tipRmsLR),'tip_rms_lr_m',tipRmsLR, ...
            'tip_peak_m',tipPeak,'wrbm_rms_Nm',max(wrbmRmsLR),'wrbm_rms_lr_Nm',wrbmRmsLR, ...
            'wrbm_peak_Nm',rootPeak, ...
            'imu_acc_peak_m_s2',accPeak, ...
            'actuator_peak_deg',rad2deg(positionPeak), ...
            'actuator_rate_peak_deg_s',rad2deg(ratePeak), ...
            'actuator_deg',rad2deg(trim+historyActive(pos,:)), ...
            'trim_deg',rad2deg(trim), ...
            'saturation_duration_s',saturationDuration,'accepted_substeps',accepted);

        function dx = rhs(ti,xi)
            [xi,hit] = project_local(xi);
            saturated = saturated || hit;
            ref = zeros(2,1);
            gust = 0;
            if options.Mode == "btt"
                ref(trial) = amplitude(trial)*cmd_value(ti);
            else
                distance = speed*(ti-1);
                if distance >= 0 && distance <= 2*gradient
                    gust = .5*options.Uref*(1-cos(pi*distance/gradient));
                end
            end
            dx = Aact*xi+BrefAct*ref+BgAct*gust;
            delta = xi(pos);
            command = cmdMapAct*xi + cmdRefMap*ref;
            clipped = max(-limit,min(limit,trim+command))-trim;
            if any(abs(clipped-command) > 1e-10)
                saturated = true;
                dx(modelLocal) = dx(modelLocal)+BmodelAct*(clipped-command);
                dx(intLocal) = 0;
            end
            nonlin = rigidRhs(trimX+xi(1:6),trim+delta);
            dx(1:6) = dx(1:6)+nonlin-rigidA*xi(1:6)-rigidB*delta;
            for channel = 1:3
                ip = pos(channel);
                iv = rate(channel);
                dx(ip) = xi(iv);
                if abs(xi(iv)) >= rateLimit && sign(dx(iv)) == sign(xi(iv))
                    dx(iv) = 0;
                end
                if abs(trim(channel)+xi(ip)) >= limit(channel) && sign(dx(ip)) == sign(trim(channel)+xi(ip))
                    dx(ip) = 0;
                end
            end
        end

        function out = rk4(ti,xi,h)
            k1 = rhs(ti,xi);
            k2 = rhs(ti+h/2,xi+h*k1/2);
            k3 = rhs(ti+h/2,xi+h*k2/2);
            k4 = rhs(ti+h,xi+h*k3);
            out = xi+h*(k1+2*k2+2*k3+k4)/6;
        end

        function [out,hit] = project_local(xi)
            out = xi;
            out(pos) = max(-limit,min(limit,trim+xi(pos)))-trim;
            out(rate) = max(-rateLimit,min(rateLimit,xi(rate)));
            outward = abs(trim+out(pos)) >= limit & sign(out(rate)) == sign(trim+out(pos));
            out(rate(outward)) = 0;
            hit = norm(out-xi,inf) > 1e-10;
        end

        function val = cmd_value(tEval)
            if options.CommandShape == "step"
                val = double(stepActive);
            else
                val = smooth_profile(tEval,profile);
            end
        end
    end
end

function value = smooth_profile(t,p)
if t < p(1) || t >= p(4)
    value = 0;
elseif t < p(2)
    value = .5*(1-cos(pi*(t-p(1))/(p(2)-p(1))));
elseif t <= p(3)
    value = 1;
else
    value = .5*(1+cos(pi*(t-p(3))/(p(4)-p(3))));
end
end
