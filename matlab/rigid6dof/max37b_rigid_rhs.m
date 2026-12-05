function [dx,air,wrench] = max37b_rigid_rhs(x,u,P)
%MAX37B_RIGID_RHS Independent FRD/NED Newton-Euler equations, SI units.
v=x(4:6); omega=x(10:12); phi=x(7); theta=x(8); psi=x(9);
cp=cos(phi); sp=sin(phi); ct=cos(theta); st=sin(theta); cy=cos(psi); sy=sin(psi);
R=[ct*cy,sp*st*cy-cp*sy,cp*st*cy+sp*sy; ...
   ct*sy,sp*st*sy+cp*cy,cp*st*sy-sp*cy;-st,sp*ct,cp*ct];
V=norm(v); alpha=atan2(v(3),v(1)); beta=asin(v(2)/V); qbar=0.5*P.rho*V^2;
c=P.C0+P.angleGain*[alpha;beta]+P.controlGain*u(1:2);
if isfield(P,'elevatorNegativeGain')
    c=P.C0+P.angleGain*[alpha;beta]+P.controlGain(:,2)*u(2)+piecewise_elevator_model(P,u(1));
end
f=qbar*P.forceScale*c; m=qbar*P.momentScale*c+cross(P.armBody,f);
wrench=[f;m]; air=[alpha;beta;V;V/P.soundSpeed;qbar];
f=f+[u(3);0;0]+R'*P.gravityNED;
J=[1 sp*tan(theta) cp*tan(theta);0 cp -sp;0 sp/ct cp/ct];
dx=[R*v;f/P.mass-cross(omega,v);J*omega;P.Ibody\(m-cross(omega,P.Ibody*omega))];
end
