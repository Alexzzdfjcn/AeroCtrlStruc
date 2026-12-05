function dx = unpowered_btt_rhs(x,u,P)
%UNPOWERED_BTT_RHS Frozen-speed unpowered attitude dynamics, column batches.
alpha=x(1,:); beta=x(2,:); omega=x(3:5,:); phi=x(6,:);
ca=cos(alpha); sa=sin(alpha); cb=cos(beta); sb=sin(beta);
c=P.C0+P.angleGain*[alpha;beta]+P.controlGain(:,2)*u(2,:)+piecewise_elevator_model(P,u(1,:));
qbar=.5*P.rho*P.speed0^2;
Fa=qbar*(P.forceScale*c);
Ma=qbar*(P.momentScale*c)+cross(repmat(P.armBody,1,size(x,2)),Fa,1);
weight=P.mass*P.nz*P.g;
alphaDot=omega(2,:)-(omega(1,:).*ca+omega(3,:).*sa).*tan(beta)+ ...
    (Fa(3,:).*ca-Fa(1,:).*sa+weight*(sa.^2+cos(phi).*ca.^2))./(P.mass*P.speed0*cb);
betaDot=omega(1,:).*sa-omega(3,:).*ca+ ...
    (Fa(2,:).*cb-(Fa(1,:).*ca+Fa(3,:).*sa).*sb+weight*cb.*sin(phi).*ca)/(P.mass*P.speed0);
omegaDot=P.Ibody\(Ma-cross(omega,P.Ibody*omega,1));
phiDot=omega(1,:)+(omega(2,:).*sin(phi)+omega(3,:).*cos(phi)).*tan(alpha);
dx=[alphaDot;betaDot;omegaDot;phiDot];
end
