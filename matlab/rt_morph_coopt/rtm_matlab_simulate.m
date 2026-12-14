function [stats,history] = rtm_matlab_simulate(P,trim,K,cfg)
%RT_MATLAB_SIMULATE Pure MATLAB reference, first six states then actuators/integrals.
n=size(K,3); count=2*n; steps=round(cfg.duration/cfg.dt); assert(abs(steps*cfg.dt-cfg.duration)<1e-10);
K=reshape(repelem(reshape(K,24,n),1,2),3,8,count);
y=repmat([trim.x;trim.u(1);0;trim.u(2);0;trim.u(3);0;0;0],1,count);
history=zeros(steps+1,14,0); if nargout>1, history=zeros(steps+1,14,count); history(1,:,:)=reshape(y,1,14,count); end
peak=zeros(6,count); beta=zeros(1,count); phiPeak=beta; integral=beta; previous=beta; saturation=beta;
rise=inf(1,count); maximum=-rise; minimum=rise; hold=nan(1,count); finite=true(1,count);
elo=rise; ehi=maximum; amplitude=repmat(deg2rad([2 5]),1,n); lim=deg2rad([40;20;30]); rate=deg2rad(60);
for step=0:steps
    t=step*cfg.dt; active=y(1,:)-trim.x(1); active(2:2:end)=y(6,2:2:end)-trim.x(6);
    v=active./amplitude; maximum=max(maximum,v);
    if t>=cfg.profile(2) && t<=cfg.profile(4)
        reached=isinf(rise) & v>=.9; rise(reached)=t-cfg.profile(2);
    end
    if t>=cfg.profile(2), minimum=min(minimum,v); end
    if abs(t-cfg.profile(4))<1e-10, hold=v; end
    err=(rtm_command(t,cfg.profile)-v).^2;
    if step>0, integral=integral+cfg.dt*(previous+err)/2; end
    previous=err; update=zeros(size(y)); state=y;
    fractions=[0 .5 .5 1]; coefficients=[.5 .5 1];
    for stage=1:4
        if stage>1, state=project(y+cfg.dt*coefficients(stage-1)*derivative); end
        [derivative,flags]=rhs(t+cfg.dt*fractions(stage),state);
        peak=max(peak,abs(state(7:12,:))); beta=max(beta,abs(state(2,:)));
        phiPeak=max(phiPeak,abs(state(6,:)));
        elo=min(elo,state(7,:)); ehi=max(ehi,state(7,:)); saturation=max(saturation,flags);
        finite=finite & all(isfinite(state),1) & abs(state(1,:))<deg2rad(85) & abs(state(2,:))<deg2rad(45) & abs(state(6,:))<deg2rad(85);
        if step==steps, break; end
        multiplier=2; if stage==1 || stage==4, multiplier=1; end
        update=update+multiplier*derivative;
    end
    if step==steps, break; end
    y=project(y+cfg.dt*update/6);
    if nargout>1, history(step+2,:,:)=reshape(y,1,14,count); end
end
endValue=(y(1,:)-trim.x(1))./amplitude;
endValue(2:2:end)=(y(6,2:2:end)-trim.x(6))./amplitude(2:2:end);
stats=[sqrt(integral/cfg.duration);rad2deg(peak);rad2deg(elo);rad2deg(ehi); ...
    rad2deg(beta);saturation;finite;rise;max(0,maximum-1)*100;hold;max(0,-minimum).*rad2deg(amplitude);rad2deg(phiPeak);endValue]';

    function z=project(z)
        z([7 9 11],:)=max(-lim,min(lim,z([7 9 11],:)));
        z([8 10 12],:)=max(-rate,min(rate,z([8 10 12],:)));
        p=z([7 9 11],:); v=z([8 10 12],:); v(abs(p)>=lim & p.*v>0)=0; z([8 10 12],:)=v;
    end
    function [dy,flags]=rhs(t,z)
        dev=[z(1:6,:)-trim.x;z(13:14,:)]; raw=repmat(trim.u,1,count);
        for j=1:8, raw=raw-reshape(K(:,j,:),3,count).*dev(j,:); end
        command=max(-lim,min(lim,raw)); p=z([7 9 11],:); v=z([8 10 12],:);
        acc=(2*pi*20)^2*(command-p)-1.4*2*pi*20*v;
        pc=abs(p)>=lim-1e-12 & p.*v>0; rc=abs(v)>=rate-1e-12 & v.*acc>0;
        velocity=v; velocity(pc)=0; acc(rc | (pc & p.*acc>0))=0;
        requested=zeros(2,count); requested(1,1:2:end)=deg2rad(2)*rtm_command(t,cfg.profile); requested(2,2:2:end)=deg2rad(5)*rtm_command(t,cfg.profile);
        ie=requested-[z(1,:)-trim.x(1);z(6,:)-trim.x(6)];
        blocked=raw-command+(rc & (raw-p).*v>0).*(raw-p);
        for j=1:2
            effect=-reshape(K(:,6+j,:),3,count).*ie(j,:); ie(j,any(effect.*blocked>1e-12,1))=0;
        end
        dy=[rtm_rhs(z(1:6,:),p,P);velocity(1,:);acc(1,:);velocity(2,:);acc(2,:);velocity(3,:);acc(3,:);ie];
        flags=any(abs(raw)>=lim | pc | rc,1);
    end
end
