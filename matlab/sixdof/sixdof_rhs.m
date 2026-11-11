function [dx,o] = sixdof_rhs(~,x,m,command)
%SIXDOF_RHS 13 rigid states + 44 modal pairs + 500 force-lags + 2 actuator states.
% Body velocities/rates are FRD; modal and GAF coordinates remain Nastran MASS.
% command is the absolute elevator command in rad, including the new reference.
R=sixdof_frame(x(7:10)); v=x(4:6); omega=x(11:13);
speed=norm(v); alpha=atan2(v(3),v(1)); beta=asin(v(2)/speed);
altitude=-x(3); H=6356766*altitude/(6356766+altitude);
T=216.65; gas=287.05287; p11=101325*(216.65/288.15)^(m.g/(gas*0.0065));
rho=p11*exp(-m.g*(H-11000)/(gas*T))/(gas*T);
sound=sqrt(1.4*gas*T); mach=speed/sound; pressure=0.5*rho*speed^2;
tau=m.cref/(2*speed); eta=x(14:57); nu=x(58:101);
lags=reshape(x(102:601),50,10); delta=x(602); deltaRate=x(603);
deltaAccel=m.omegaAct^2*(command-delta)-2*m.cfg.actuator_damping_ratio*m.omegaAct*deltaRate;
relative=m.R0'*R;
velocity=[m.S*(relative*v-m.v0);m.S*omega;nu];
base=sixdof_rigid_wrench(m,mach,alpha,beta,pressure);
distributed=pressure*reshape(m.modalAero(mach,alpha,beta),44,1);
elastic=pressure*m.Q(1:6,7:50,1)*eta;
control=pressure*m.Qdelta(1:6,1)*delta;
dynamic=pressure*(tau*m.Q(:,:,2)*velocity+sum(lags,2)+ ...
    tau*m.Qdelta(:,2)*deltaRate+tau^2*m.Qdelta(:,3)*deltaAccel);
% The table already supplies quasi-steady rigid alpha/beta loads. Subtract
% that part of the original rigid GAF; retain its rate, lag and added mass.
dynamic=dynamic-pressure*tau*m.steadyTranslation*velocity(1:3);
rigidWrench=m.S6*(base+control+elastic+dynamic(1:6));
gravity=R'*[0;0;m.g];
elasticRhs=-m.Kee*eta-m.Cee*nu+distributed+pressure*m.Q(7:50,7:50,1)*eta+ ...
    pressure*m.Qdelta(7:50,1)*delta+dynamic(7:50);
right=[rigidWrench(1:3)+m.massKg*gravity; ...
    rigidWrench(4:6)-cross(omega,m.inertia*omega);elasticRhs];
accelMap=blkdiag(m.S*relative,m.S,eye(44)); loadMap=blkdiag(m.S6,eye(44));
effective=m.mechanicalMass-pressure*tau^2*loadMap*m.Q(:,:,3)*accelMap;
accel=effective\right;
dx=zeros(603,1); dx(1:3)=R*v; dx(4:6)=accel(1:3)-cross(omega,v);
a=x(7); qv=x(8:10); dx(7:10)=0.5*[-dot(qv,omega);a*omega+cross(qv,omega)];
dx(11:13)=accel(4:6); dx(14:57)=nu; dx(58:101)=accel(7:50);
lagDerivative=zeros(50,10);
for k=1:10
    lagDerivative(:,k)=m.Q(:,:,3+k)*velocity+m.Qdelta(:,3+k)*deltaRate-m.beta(k)/tau*lags(:,k);
end
dx(102:601)=lagDerivative(:); dx(602:603)=[deltaRate;deltaAccel];
if nargout>1
    added=pressure*tau^2*m.Q(:,:,3)*accelMap*accel;
    o=struct('speed',speed,'mach',mach,'altitude',altitude,'alpha',alpha,'beta',beta, ...
        'pressure',pressure,'rho',rho,'quaternionNormError',abs(norm(x(7:10))-1), ...
        'rigidWrenchBasic',base+control,'elasticWrenchBasic',elastic, ...
        'dynamicWrenchBasic',dynamic(1:6)+added(1:6), ...
        'totalWrenchBody',rigidWrench+m.S6*added(1:6),'accelBody',accel(1:3), ...
        'equationResidual',norm(effective*accel-right)/max(norm(right),1), ...
        'effectiveRcond',rcond(effective));
end
end
