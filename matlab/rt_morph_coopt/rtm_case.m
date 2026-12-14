function [P,trim] = rtm_case(Y,xns,cy,data,k,static)
%RT_CASE Exact transferred FRD model and unpowered frozen-point equilibrium.
[mass,cg,I]=rtm_mass(Y,xns,cy); [A,even]=rtm_aero(Y(:,12+(k-1)*21+(1:21)),Y,cg-[Y(2) cy Y(3)]);
A=reshape(A,6,6); tensor=[I(1) I(4) I(5);I(4) I(2) I(6);I(5) I(6) I(3)];
P=struct('mass',mass,'g',9.80665,'nz',data.nz(k),'speed',data.speed(k),'qS',data.q(k)*Y(4), ...
    'scale',[Y(6);Y(5);Y(6)],'I',tensor,'invI',tensor\eye(3), ...
    'C0',A(:,1)-A(:,2)*data.alpha(k),'angleGain',A(:,2:3),'controlGain',A(:,4:6), ...
    'rudderEvenGain',even(:),'mach',data.mach(k));
u=[deg2rad(static.elevator(k));static.aileron(k);static.rudder(k)]; a=deg2rad(static.alpha(k));
[~,c]=rtm_rhs([a;zeros(5,1)],u,P);
phi=asin(max(-1,min(1,-P.qS*c(2)/(mass*P.nz*P.g*cos(a)))));
trim=struct('x',[a;0;0;0;0;phi],'u',u);
trim.rhs_residual=max(abs(rtm_rhs(trim.x,u,P)));
assert(trim.rhs_residual<1e-8,'RT:TrimResidual','Frozen-point trim residual %.3g',trim.rhs_residual);
end
