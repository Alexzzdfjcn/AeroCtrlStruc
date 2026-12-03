function [result,rhs] = rigid_r1_simulate(P,trim,design,cfg,trial,initial)
%RIGID_R1_SIMULATE Projected fixed-step RK4, absolute actuator hard stops.
% Optional initial is the full 18-state vector; default is the exact trim.
if nargin<5, trial='pitch'; end
if nargin<6, initial=[trim.x;trim.elevator;0;trim.aileron;0;0;0]; end
rhs=@(t,y) rigid_r1_rhs(t,y,P,trim,design,cfg,trial);
dt=cfg.dt_s; steps=round(cfg.duration_s/dt);
assert(abs(steps*dt-cfg.duration_s)<1e-10,'R1:TimeGrid','duration/dt must be integral.');
time=(0:steps)'*dt; states=zeros(steps+1,18); states(1,:)=project(initial,cfg)';
for j=1:steps
    t=time(j); y=states(j,:)';
    k1=rigid_r1_rhs(t,y,P,trim,design,cfg,trial);
    k2=rigid_r1_rhs(t+dt/2,project(y+dt*k1/2,cfg),P,trim,design,cfg,trial);
    k3=rigid_r1_rhs(t+dt/2,project(y+dt*k2/2,cfg),P,trim,design,cfg,trial);
    k4=rigid_r1_rhs(t+dt,project(y+dt*k3,cfg),P,trim,design,cfg,trial);
    states(j+1,:)=project(y+dt*(k1+2*k2+2*k3+k4)/6,cfg)';
    assert(all(isfinite(states(j+1,:))),'R1:Nonfinite','Nonfinite trajectory at t=%g.',time(j+1));
end
result=rigid_r1_summarize(time,states,P,trim,design,cfg,trial);
end

function y = project(y,cfg)
limits=deg2rad([cfg.elevator_position_limit_deg;cfg.aileron_position_limit_deg]);
y([13 15])=max(-limits,min(limits,y([13 15])));
rate=deg2rad(cfg.actuator_rate_limit_deg_s); y([14 16])=max(-rate,min(rate,y([14 16])));
atStop=abs(y([13 15]))>=limits & y([13 15]).*y([14 16])>0;
indices=[14 16]; y(indices(atStop))=0;
end
