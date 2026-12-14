function [dx,c] = rtm_rhs(x,u,P)
%RT_RHS Three-input unpowered BTT, including all six rudder components.
a=x(1,:); b=x(2,:); omega=x(3:5,:); phi=x(6,:);
c=P.C0+P.angleGain*[a;b]+P.controlGain*u+P.rudderEvenGain*(u(3,:).^2/deg2rad(15));
F=P.qS*c(1:3,:); M=P.qS*(P.scale.*c(4:6,:));
ca=cos(a); sa=sin(a); cb=cos(b); sb=sin(b); weight=P.mass*P.nz*P.g;
adot=omega(2,:)-(omega(1,:).*ca+omega(3,:).*sa).*tan(b)+ ...
    (F(3,:).*ca-F(1,:).*sa+weight*(sa.^2+cos(phi).*ca.^2))./(P.mass*P.speed*cb);
bdot=omega(1,:).*sa-omega(3,:).*ca+ ...
    (F(2,:).*cb-(F(1,:).*ca+F(3,:).*sa).*sb+weight*cb.*sin(phi).*ca)/(P.mass*P.speed);
angular=P.invI*(M-cross(omega,P.I*omega,1));
phidot=omega(1,:)+(omega(2,:).*sin(phi)+omega(3,:).*cos(phi)).*tan(a);
dx=[adot;bdot;angular;phidot];
end
