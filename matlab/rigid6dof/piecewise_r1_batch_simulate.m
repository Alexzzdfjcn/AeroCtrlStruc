function [summaries,history] = piecewise_r1_batch_simulate(P,trim,designs,cfg,initial)
%PIECEWISE_R1_BATCH_SIMULATE Column-wise R1 RK4; two trials per controller.
% Identical hard stops, anti-windup and Newton-Euler equations to scalar R1.
n=numel(designs); count=2*n; K=zeros(3,10,count);
for j=1:n, K(:,:,2*j-1)=designs{j}.K; K(:,:,2*j)=designs{j}.K; end
indices=designs{1}.bodyIndices;
y=repmat([trim.x;trim.elevator;0;trim.aileron;0;0;0],1,count);
if nargin>=5, y=repmat(initial,1,count); end
limits=deg2rad([cfg.elevator_position_limit_deg;cfg.aileron_position_limit_deg]);
rateLimit=deg2rad(cfg.actuator_rate_limit_deg_s); y=project(y);
dt=cfg.dt_s; steps=round(cfg.duration_s/dt);
assert(abs(steps*dt-cfg.duration_s)<1e-10,'Piecewise:TimeGrid','Nonintegral time grid.');
history=zeros(steps+1,18,count);
if nargout>1, history(1,:,:)=reshape(y,1,18,count); end
integral=zeros(1,count); peak=zeros(4,count); lo=inf(1,count); hi=-lo;
alphaLo=lo; alphaHi=hi; betaPeak=zeros(1,count); saturated=false(1,count);
bounded=true(1,count); finite=true(1,count); previous=zeros(1,count);
wn=2*pi*cfg.actuator_frequency_hz; inertiaInverse=P.Ibody\eye(3);
for step=0:steps
    t=step*dt;
    [k1,flags]=rhs(t,y);
    active=y(8,:)-trim.x(8); active(2:2:end)=y(7,2:2:end)-trim.x(7);
    amplitude=repmat(deg2rad([cfg.pitch_command_deg cfg.roll_command_deg]),1,n);
    error=(commandFraction(t)-active./amplitude).^2;
    if step>0, integral=integral+dt*(previous+error)/2; end
    previous=error;
    peak=max(peak,abs(y(13:16,:))); lo=min(lo,y(13,:)); hi=max(hi,y(13,:));
    v=y(4:6,:); speed=sqrt(sum(v.^2,1)); alpha=atan2(v(3,:),v(1,:));
    alphaLo=min(alphaLo,alpha); alphaHi=max(alphaHi,alpha);
    betaPeak=max(betaPeak,abs(asin(v(2,:)./speed)));
    saturated=saturated | any(flags,1);
    bounded=bounded & abs(y(8,:))<deg2rad(85) & speed>1 & speed<2*P.speed0;
    if step==steps, break; end
    mid=project(y+dt*k1/2); k2=rhs(t+dt/2,mid);
    mid2=project(y+dt*k2/2); k3=rhs(t+dt/2,mid2);
    last=project(y+dt*k3); k4=rhs(t+dt,last);
    lo=min([lo;mid(13,:);mid2(13,:);last(13,:)],[],1);
    hi=max([hi;mid(13,:);mid2(13,:);last(13,:)],[],1);
    next=project(y+dt*(k1+2*k2+2*k3+k4)/6);
    valid=all(isfinite(next),1); finite=finite & valid;
    next(:,~valid)=y(:,~valid); y=next;
    if nargout>1, history(step+2,:,:)=reshape(y,1,18,count); end
end
rows=cell(count,1);
for j=1:count
    missing=lo(j)<0 && ~P.negativeSecantAvailable;
    rows{j}=struct('J_active',sqrt(integral(j)/cfg.duration_s),'elevator_peak_deg',rad2deg(peak(1,j)), ...
        'elevator_rate_peak_deg_s',rad2deg(peak(2,j)),'aileron_peak_deg',rad2deg(peak(3,j)), ...
        'aileron_rate_peak_deg_s',rad2deg(peak(4,j)),'elevator_min_deg',rad2deg(lo(j)), ...
        'elevator_max_deg',rad2deg(hi(j)),'alpha_min_deg',rad2deg(alphaLo(j)), ...
        'alpha_max_deg',rad2deg(alphaHi(j)),'beta_peak_deg',rad2deg(betaPeak(j)), ...
        'finite',finite(j),'bounded',bounded(j) && finite(j),'no_saturation',~saturated(j) && finite(j), ...
        'crossed_zero_elevator',lo(j)<0 && hi(j)>0,'negative_secant_extrapolated',missing, ...
        'elevator_in_sample_interval',lo(j)>=deg2rad(-15) && hi(j)<=deg2rad(15) && ~missing);
end
summaries=vertcat(rows{:});

    function state=project(state)
        state([13 15],:)=max(-limits,min(limits,state([13 15],:)));
        state([14 16],:)=max(-rateLimit,min(rateLimit,state([14 16],:)));
        atStop=abs(state([13 15],:))>=limits & state([13 15],:).*state([14 16],:)>0;
        rates=state([14 16],:); rates(atStop)=0; state([14 16],:)=rates;
    end

    function fraction=commandFraction(t)
        a=cfg.command_times_s; fraction=0;
        if t>=a(1) && t<a(2), fraction=(1-cos(pi*(t-a(1))/(a(2)-a(1))))/2;
        elseif t>=a(2) && t<a(3), fraction=1;
        elseif t>=a(3) && t<a(4), fraction=(1+cos(pi*(t-a(3))/(a(4)-a(3))))/2;
        end
    end

    function [dy,flags]=rhs(t,state)
        position=max(-limits,min(limits,state([13 15],:)));
        rate=max(-rateLimit,min(rateLimit,state([14 16],:)));
        deviations=[state(indices,:)-trim.x(indices);state(17:18,:)];
        raw=trim.u-reshape(pagemtimes(K,reshape(deviations,10,1,count)),3,count);
        command=[max(-limits,min(limits,raw(1:2,:)));max(0,min(2*trim.thrust,raw(3,:)))];
        acceleration=wn^2*(command(1:2,:)-position)-2*cfg.actuator_damping*wn*rate;
        positionContact=abs(position)>=limits-1e-12 & position.*rate>0;
        velocity=rate; velocity(positionContact)=0;
        rateContact=abs(rate)>=rateLimit-1e-12 & rate.*acceleration>0;
        acceleration(rateContact | (positionContact & position.*acceleration>0))=0;
        controls=[position;command(3,:)];
        v=state(4:6,:); omega=state(10:12,:);
        phi=state(7,:); theta=state(8,:); psi=state(9,:);
        cp=cos(phi); sp=sin(phi); ct=cos(theta); st=sin(theta); cy=cos(psi); sy=sin(psi);
        speed=sqrt(sum(v.^2,1)); alpha=atan2(v(3,:),v(1,:)); beta=asin(v(2,:)./speed);
        coeff=P.C0+P.angleGain*[alpha;beta]+P.controlGain(:,2)*controls(2,:)+piecewise_elevator_model(P,controls(1,:));
        qbar=.5*P.rho*speed.^2;
        force=qbar.*(P.forceScale*coeff); moment=qbar.*(P.momentScale*coeff)+cross(repmat(P.armBody,1,count),force,1);
        gravity=P.mass*P.g*[-st;sp.*ct;cp.*ct];
        force=force+[controls(3,:);zeros(2,count)]+gravity;
        positionDot=[ct.*cy.*v(1,:)+(sp.*st.*cy-cp.*sy).*v(2,:)+(cp.*st.*cy+sp.*sy).*v(3,:); ...
            ct.*sy.*v(1,:)+(sp.*st.*sy+cp.*cy).*v(2,:)+(cp.*st.*sy-sp.*cy).*v(3,:); ...
            -st.*v(1,:)+sp.*ct.*v(2,:)+cp.*ct.*v(3,:)];
        angleDot=[omega(1,:)+sp.*tan(theta).*omega(2,:)+cp.*tan(theta).*omega(3,:); ...
            cp.*omega(2,:)-sp.*omega(3,:);sp./ct.*omega(2,:)+cp./ct.*omega(3,:)];
        dx=[positionDot;force/P.mass-cross(omega,v,1);angleDot; ...
            inertiaInverse*(moment-cross(omega,P.Ibody*omega,1))];
        requested=zeros(2,count); fraction=commandFraction(t);
        requested(1,1:2:end)=deg2rad(cfg.pitch_command_deg)*fraction;
        requested(2,2:2:end)=deg2rad(cfg.roll_command_deg)*fraction;
        integralError=requested-[state(8,:)-trim.x(8);state(7,:)-trim.x(7)];
        blocked=raw-command;
        rateBlocked=rateContact & (raw(1:2,:)-position).*rate>0;
        blocked(1:2,:)=blocked(1:2,:)+rateBlocked.*(raw(1:2,:)-position);
        for k=1:2
            effect=-reshape(K(:,8+k,:),3,count).*integralError(k,:);
            integralError(k,any(effect.*blocked>1e-12,1))=0;
        end
        dy=[dx;velocity(1,:);acceleration(1,:);velocity(2,:);acceleration(2,:);integralError];
        flags=[abs(raw(1:2,:))>=limits;rateContact;raw(3,:)<=0 | raw(3,:)>=2*trim.thrust];
    end
end
