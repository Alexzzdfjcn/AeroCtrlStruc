function [dy,aux] = rigid_r1_rhs(t,y,P,trim,design,cfg,trial)
%RIGID_R1_RHS 12 rigid + [de,deRate,da,daRate] + [zTheta,zPhi].
limits=deg2rad([cfg.elevator_position_limit_deg;cfg.aileron_position_limit_deg]);
rateLimit=deg2rad(cfg.actuator_rate_limit_deg_s);
position=max(-limits,min(limits,y([13 15]))); rate=max(-rateLimit,min(rateLimit,y([14 16])));
error=rigid_r1_command(t,trial,cfg)-design.Ctrack*(y(design.bodyIndices)-trim.x(design.bodyIndices));
raw=trim.u-design.K*[y(design.bodyIndices)-trim.x(design.bodyIndices);y(17:18)];
command=[max(-limits,min(limits,raw(1:2)));max(0,min(2*trim.thrust,raw(3)))];
wn=2*pi*cfg.actuator_frequency_hz;
acceleration=wn^2*(command(1:2)-position)-2*cfg.actuator_damping*wn*rate;
positionContact=abs(position)>=limits-1e-12 & position.*rate>0;
velocity=rate; velocity(positionContact)=0;
rateContact=abs(rate)>=rateLimit-1e-12 & rate.*acceleration>0;
acceleration(rateContact | (positionContact & position.*acceleration>0))=0;
control=[position;command(3)]; dx=max37b_rigid_rhs(y(1:12),control,P);
blocked=raw-command;
rateBlocked=rateContact & (raw(1:2)-position).*rate>0;
blocked(1:2)=blocked(1:2)+rateBlocked.*(raw(1:2)-position);
integral=error;
for j=1:2
    if any((-design.KI(:,j)*error(j)).*blocked>1e-12), integral(j)=0; end
end
dy=[dx;velocity(1);acceleration(1);velocity(2);acceleration(2);integral];
if nargout>1
    aux=struct('raw',raw,'control',control,'positionSaturated',abs(raw(1:2))>=limits, ...
        'rateSaturated',rateContact,'thrustSaturated',raw(3)<=0 || raw(3)>=2*trim.thrust, ...
        'integralClamped',integral~=error);
end
end
