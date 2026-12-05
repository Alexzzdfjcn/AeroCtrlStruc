function [summaries,history,operators] = unpowered_btt_batch_simulate(P,trim,designs,cfg,initial)
%UNPOWERED_BTT_BATCH_SIMULATE Projected RK4, two BTT trials per controller.
n=numel(designs); count=2*n; K=zeros(2,8,count);
for j=1:n, K(:,:,2*j-1)=designs{j}.K; K(:,:,2*j)=designs{j}.K; end
y=repmat([trim.x;trim.elevator;0;trim.aileron;0;0;0],1,count);
if nargin>=5, y=repmat(initial,1,count); end
limits=deg2rad([cfg.elevator_position_limit_deg;cfg.aileron_position_limit_deg]);
rateLimit=deg2rad(cfg.actuator_rate_limit_deg_s); wn=2*pi*cfg.actuator_frequency_hz;
y=project(y); dt=cfg.dt_s; steps=round(cfg.duration_s/dt);
assert(abs(steps*dt-cfg.duration_s)<1e-10,'Unpowered:TimeGrid','Nonintegral time grid.');
history=zeros(steps+1,12,count);
if nargout>1, history(1,:,:)=reshape(y,1,12,count); end
integral=zeros(1,count); previous=integral; peak=zeros(4,count);
lo=inf(1,count); hi=-lo; alphaLo=lo; alphaHi=hi; betaPeak=zeros(1,count); phiPeak=betaPeak;
saturated=false(1,count); finite=true(1,count); bounded=finite;
for step=0:steps
    t=step*dt; [k1,flags]=rhs(t,y);
    active=y(1,:)-trim.alpha; active(2:2:end)=y(6,2:2:end)-trim.phi;
    amplitude=repmat(deg2rad([cfg.pitch_command_deg cfg.roll_command_deg]),1,n);
    error=(commandFraction(t)-active./amplitude).^2;
    if step>0, integral=integral+dt*(previous+error)/2; end
    previous=error; record(y,flags);
    if step==steps, break; end
    mid=project(y+dt*k1/2); [k2,f2]=rhs(t+dt/2,mid); record(mid,f2);
    mid2=project(y+dt*k2/2); [k3,f3]=rhs(t+dt/2,mid2); record(mid2,f3);
    last=project(y+dt*k3); [k4,f4]=rhs(t+dt,last); record(last,f4);
    next=project(y+dt*(k1+2*k2+2*k3+k4)/6);
    valid=all(isfinite(next),1); finite=finite & valid;
    next(:,~valid)=y(:,~valid); y=next;
    if nargout>1, history(step+2,:,:)=reshape(y,1,12,count); end
end
values=cell(count,1);
for j=1:count
    missing=lo(j)<0 && ~P.negativeSecantAvailable;
    values{j}=struct('J_active',sqrt(integral(j)/max(dt,cfg.duration_s)), ...
        'elevator_peak_deg',rad2deg(peak(1,j)),'elevator_rate_peak_deg_s',rad2deg(peak(2,j)), ...
        'aileron_peak_deg',rad2deg(peak(3,j)),'aileron_rate_peak_deg_s',rad2deg(peak(4,j)), ...
        'elevator_min_deg',rad2deg(lo(j)),'elevator_max_deg',rad2deg(hi(j)), ...
        'alpha_min_deg',rad2deg(alphaLo(j)),'alpha_max_deg',rad2deg(alphaHi(j)), ...
        'beta_peak_deg',rad2deg(betaPeak(j)),'phi_peak_deg',rad2deg(phiPeak(j)), ...
        'finite',finite(j),'bounded',bounded(j) && finite(j),'no_saturation',~saturated(j) && finite(j), ...
        'crossed_zero_elevator',lo(j)<0 && hi(j)>0,'negative_secant_extrapolated',missing, ...
        'elevator_in_sample_interval',lo(j)>=deg2rad(-15) && hi(j)<=deg2rad(15) && ~missing);
end
summaries=vertcat(values{:}); operators=struct('rhs',@rhs,'project',@project);

    function record(state,flags)
        peak=max(peak,abs(state(7:10,:))); lo=min(lo,state(7,:)); hi=max(hi,state(7,:));
        alphaLo=min(alphaLo,state(1,:)); alphaHi=max(alphaHi,state(1,:));
        betaPeak=max(betaPeak,abs(state(2,:))); phiPeak=max(phiPeak,abs(state(6,:)));
        saturated=saturated | any(flags,1); finite=finite & all(isfinite(state),1);
        bounded=bounded & abs(state(1,:))<deg2rad(85) & abs(state(2,:))<deg2rad(45) & abs(state(6,:))<deg2rad(85);
    end

    function state=project(state)
        state([7 9],:)=max(-limits,min(limits,state([7 9],:)));
        state([8 10],:)=max(-rateLimit,min(rateLimit,state([8 10],:)));
        atStop=abs(state([7 9],:))>=limits & state([7 9],:).*state([8 10],:)>0;
        rates=state([8 10],:); rates(atStop)=0; state([8 10],:)=rates;
    end

    function fraction=commandFraction(t)
        a=cfg.command_times_s; fraction=0;
        if t>=a(1) && t<a(2), fraction=(1-cos(pi*(t-a(1))/(a(2)-a(1))))/2;
        elseif t>=a(2) && t<a(3), fraction=1;
        elseif t>=a(3) && t<a(4), fraction=(1+cos(pi*(t-a(3))/(a(4)-a(3))))/2;
        end
    end

    function [dy,flags,clamped]=rhs(t,state,columns)
        if nargin<3, columns=1:count; end
        m=numel(columns); gains=K(:,:,columns);
        position=max(-limits,min(limits,state([7 9],:)));
        rate=max(-rateLimit,min(rateLimit,state([8 10],:)));
        deviations=[state(1:6,:)-trim.x;state(11:12,:)];
        raw=trim.u-reshape(pagemtimes(gains,reshape(deviations,8,1,m)),2,m);
        command=max(-limits,min(limits,raw));
        acceleration=wn^2*(command-position)-2*cfg.actuator_damping*wn*rate;
        positionContact=abs(position)>=limits-1e-12 & position.*rate>0;
        velocity=rate; velocity(positionContact)=0;
        rateContact=abs(rate)>=rateLimit-1e-12 & rate.*acceleration>0;
        acceleration(rateContact | (positionContact & position.*acceleration>0))=0;
        requested=zeros(2,m); fraction=commandFraction(t);
        requested(1,mod(columns,2)==1)=deg2rad(cfg.pitch_command_deg)*fraction;
        requested(2,mod(columns,2)==0)=deg2rad(cfg.roll_command_deg)*fraction;
        integralError=requested-[state(1,:)-trim.alpha;state(6,:)-trim.phi];
        blocked=raw-command;
        rateBlocked=rateContact & (raw-position).*rate>0;
        blocked=blocked+rateBlocked.*(raw-position); clamped=false(2,m);
        for k=1:2
            effect=-reshape(gains(:,6+k,:),2,m).*integralError(k,:);
            clamped(k,:)=any(effect.*blocked>1e-12,1); integralError(k,clamped(k,:))=0;
        end
        dy=[unpowered_btt_rhs(state(1:6,:),position,P);velocity(1,:);acceleration(1,:); ...
            velocity(2,:);acceleration(2,:);integralError];
        flags=[abs(raw)>=limits;rateContact;positionContact];
    end
end
