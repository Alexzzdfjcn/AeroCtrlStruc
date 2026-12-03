function cmd = rigid_r1_command(t,trial,cfg)
%RIGID_R1_COMMAND Smooth cosine rise, hold and return; order theta, phi.
a=cfg.command_times_s; fraction=0;
if t>=a(1) && t<a(2), fraction=(1-cos(pi*(t-a(1))/(a(2)-a(1))))/2;
elseif t>=a(2) && t<a(3), fraction=1;
elseif t>=a(3) && t<a(4), fraction=(1+cos(pi*(t-a(3))/(a(4)-a(3))))/2;
end
cmd=zeros(2,1);
if strcmp(trial,'pitch'), cmd(1)=deg2rad(cfg.pitch_command_deg)*fraction;
elseif strcmp(trial,'roll'), cmd(2)=deg2rad(cfg.roll_command_deg)*fraction;
elseif ~strcmp(trial,'zero'), error('R1:Trial','Trial must be pitch, roll or zero.');
end
end
