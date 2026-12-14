function [summaries,history] = morph_ch3_matlab_simulate(P,trim,designs,cfg,initial)
%MORPH_CH3_MATLAB_SIMULATE Pure MATLAB projected-RK4 fallback and regression path.
previousThreads=maxNumCompThreads(1);
threadCleanup=onCleanup(@()maxNumCompThreads(previousThreads));
n=numel(designs); count=2*n; K1=zeros(8,count); K2=K1;
for j=1:n
    K1(:,2*j-1:2*j)=repmat(designs{j}.K(1,:)',1,2);
    K2(:,2*j-1:2*j)=repmat(designs{j}.K(2,:)',1,2);
end
b=struct('P',P,'trim',trim,'K1',K1,'K2',K2,'limits',deg2rad([cfg.elevator_position_limit_deg;cfg.aileron_position_limit_deg]), ...
    'rate',deg2rad(cfg.actuator_rate_limit_deg_s),'wn',2*pi*cfg.actuator_frequency_hz, ...
    'damping',cfg.actuator_damping,'invI',P.Ibody\eye(3),'qbar',.5*P.rho*P.speed0^2, ...
    'times',cfg.command_times_s,'amplitude',deg2rad([cfg.pitch_command_deg cfg.roll_command_deg]));
if nargin<5 || isempty(initial), initial=[trim.x;trim.elevator;0;trim.aileron;0;0;0]; end
y=repmat(initial(:),1,count); y=project(y,b);
dt=cfg.dt_s; steps=round(cfg.duration_s/dt); assert(abs(steps*dt-cfg.duration_s)<1e-10);
stored=0; if nargout>1, stored=count; end
history=zeros(steps+1,12,stored);
if nargout>1, history(1,:,:)=reshape(y,1,12,count); end
integral=zeros(1,count); previous=integral; peak=zeros(4,count);
lo=inf(1,count); hi=-lo; alphaLo=lo; alphaHi=hi; betaPeak=zeros(1,count); phiPeak=betaPeak;
saturated=false(1,count); finite=true(1,count); bounded=finite;
amplitude=repmat(b.amplitude,1,n); fractions=[0 .5 .5 1]; coefficients=[.5 .5 1];
amplitudeDeg=repmat([cfg.pitch_command_deg cfg.roll_command_deg],1,n);
first=max(0,min(steps,round(cfg.command_times_s(1)/dt)));
hold=max(0,min(steps,round(cfg.command_times_s(3)/dt)));
rise=inf(1,count); maximum=-inf(1,count); holdEnd=nan(1,count); gridFinite=true(1,count);
for step=0:steps
    t=step*dt; active=y(1,:)-trim.alpha; active(2:2:end)=y(6,2:2:end)-trim.phi;
    activeDeg=active*(180/pi); gridFinite=gridFinite & isfinite(activeDeg);
    maximum=max(maximum,activeDeg);
    if step>=first && step<=hold
        reached=isinf(rise) & isfinite(activeDeg) & activeDeg>=.90*amplitudeDeg;
        rise(reached)=t-cfg.command_times_s(1);
    end
    if step==hold, holdEnd=activeDeg; end
    error=(commandFraction(t,b.times)-active./amplitude).^2;
    if step>0, integral=integral+dt*(previous+error)/2; end
    previous=error; state=y; update=zeros(size(y)); derivative=update;
    for stage=1:4
        if stage>1, state=project(y+dt*coefficients(stage-1)*derivative,b); end
        [derivative,flags]=rhs(t+dt*fractions(stage),state,b);
        peak=max(peak,abs(state(7:10,:))); lo=min(lo,state(7,:)); hi=max(hi,state(7,:));
        alphaLo=min(alphaLo,state(1,:)); alphaHi=max(alphaHi,state(1,:));
        betaPeak=max(betaPeak,abs(state(2,:))); phiPeak=max(phiPeak,abs(state(6,:)));
        saturated=saturated | any(flags,1); finite=finite & all(isfinite(state),1);
        bounded=bounded & abs(state(1,:))<deg2rad(85) & abs(state(2,:))<deg2rad(45) & abs(state(6,:))<deg2rad(85);
        if step==steps, break; end
        multiplier=2; if stage==1 || stage==4, multiplier=1; end
        update=update+multiplier*derivative;
    end
    if step==steps, break; end
    next=project(y+dt*update/6,b); valid=all(isfinite(next),1); finite=finite & valid;
    next(:,~valid)=y(:,~valid); y=next;
    if nargout>1, history(step+2,:,:)=reshape(y,1,12,count); end
end
values=cell(count,1);
rise(~gridFinite)=Inf; overshoot=max(0,(maximum-amplitudeDeg)./amplitudeDeg)*100;
overshoot(~gridFinite)=NaN;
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
        'elevator_in_sample_interval',lo(j)>=deg2rad(-15) && hi(j)<=deg2rad(15) && ~missing, ...
        'rise_time_90_s',rise(j),'overshoot_pct',overshoot(j),'hold_end_deg',holdEnd(j));
end
summaries=vertcat(values{:});
end

function state=project(state,b)
state([7 9],:)=max(-b.limits,min(b.limits,state([7 9],:)));
state([8 10],:)=max(-b.rate,min(b.rate,state([8 10],:)));
atStop=abs(state([7 9],:))>=b.limits & state([7 9],:).*state([8 10],:)>0;
rates=state([8 10],:); rates(atStop)=0; state([8 10],:)=rates;
end

function [dy,flags]=rhs(t,state,b)
P=b.P; trim=b.trim; position=max(-b.limits,min(b.limits,state([7 9],:)));
rate=max(-b.rate,min(b.rate,state([8 10],:)));
deviations=[state(1:6,:)-trim.x;state(11:12,:)];
raw=trim.u-[sum(b.K1.*deviations,1);sum(b.K2.*deviations,1)];
command=max(-b.limits,min(b.limits,raw));
acceleration=b.wn^2*(command-position)-2*b.damping*b.wn*rate;
positionContact=abs(position)>=b.limits-1e-12 & position.*rate>0;
velocity=rate; velocity(positionContact)=0;
rateContact=abs(rate)>=b.rate-1e-12 & rate.*acceleration>0;
acceleration(rateContact | (positionContact & position.*acceleration>0))=0;
requested=zeros(2,size(state,2)); fraction=commandFraction(t,b.times);
requested(1,1:2:end)=b.amplitude(1)*fraction; requested(2,2:2:end)=b.amplitude(2)*fraction;
integralError=requested-[state(1,:)-trim.alpha;state(6,:)-trim.phi];
blocked=raw-command; rateBlocked=rateContact & (raw-position).*rate>0;
blocked=blocked+rateBlocked.*(raw-position);
for k=1:2
    effect=-[b.K1(6+k,:);b.K2(6+k,:)].*integralError(k,:);
    clamped=any(effect.*blocked>1e-12,1); integralError(k,clamped)=0;
end
a=state(1,:); beta=state(2,:); omega=state(3:5,:); phi=state(6,:);
ca=cos(a); sa=sin(a); cb=cos(beta); sb=sin(beta);
c=P.C0+P.angleGain*[a;beta]+P.controlGain(:,2)*position(2,:)+ ...
    P.controlGain(:,1)*max(position(1,:),0)+P.elevatorNegativeGain*min(position(1,:),0);
force=b.qbar*(P.forceScale*c);
moment=b.qbar*(P.momentScale*c)+cross(repmat(P.armBody,1,size(state,2)),force,1);
angularMomentum=P.Ibody*omega;
crossTerm=[omega(2,:).*angularMomentum(3,:)-omega(3,:).*angularMomentum(2,:); ...
    omega(3,:).*angularMomentum(1,:)-omega(1,:).*angularMomentum(3,:); ...
    omega(1,:).*angularMomentum(2,:)-omega(2,:).*angularMomentum(1,:)];
angular=b.invI*(moment-crossTerm); weight=P.mass*P.nz*P.g;
alphaDot=omega(2,:)-(omega(1,:).*ca+omega(3,:).*sa).*tan(beta)+ ...
    (force(3,:).*ca-force(1,:).*sa+weight*(sa.^2+cos(phi).*ca.^2))./(P.mass*P.speed0*cb);
betaDot=omega(1,:).*sa-omega(3,:).*ca+ ...
    (force(2,:).*cb-(force(1,:).*ca+force(3,:).*sa).*sb+weight*cb.*sin(phi).*ca)/(P.mass*P.speed0);
phiDot=omega(1,:)+(omega(2,:).*sin(phi)+omega(3,:).*cos(phi)).*tan(a);
dy=[alphaDot;betaDot;angular;phiDot;velocity(1,:);acceleration(1,:);velocity(2,:);acceleration(2,:);integralError];
flags=[abs(raw)>=b.limits;rateContact;positionContact];
end

function fraction=commandFraction(t,times)
fraction=0;
if t>=times(1) && t<times(2), fraction=(1-cos(pi*(t-times(1))/(times(2)-times(1))))/2;
elseif t>=times(2) && t<times(3), fraction=1;
elseif t>=times(3) && t<times(4), fraction=(1+cos(pi*(t-times(3))/(times(4)-times(3))))/2;
end
end
