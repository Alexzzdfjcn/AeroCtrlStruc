function trim = base_fusion_trim(P,options)
%BASE_FUSION_TRIM Straight, level constant-speed trim with ideal CG thrust.
% Return the required, unclipped controls even when the +/-30 deg gate fails.
trim=struct('status',"NO_PHYSICAL_ALPHA_ROOT",'alpha',NaN,'elevator',NaN, ...
    'aileron',0,'thrust',NaN,'x',nan(12,1),'u',nan(3,1),'rootCount',0, ...
    'scaledResidual',NaN,'accelerationResidual',NaN,'angularResidual',NaN, ...
    'kinematicResidual',NaN,'controlsWithinLimit',false,'nonnegativeThrust',false);
cm=P.controlGain(5,1);
if abs(cm)<=options.criterion_tolerance
    trim.status="NO_ELEVATOR_PITCH_AUTHORITY"; return
end
elevator=@(alpha)-(P.C0(5)+P.angleGain(5,1)*alpha)/cm;
a=P.angleGain(3,1)-P.controlGain(3,1)*P.angleGain(5,1)/cm;
b=P.C0(3)-P.controlGain(3,1)*P.C0(5)/cm;
weight=P.mass*P.g; qS=P.qReference*P.Sref;
residual=@(alpha)qS*(a*alpha+b)/weight+cos(alpha);
interval=deg2rad(options.physical_alpha_bounds_deg); cuts=interval;
% Splitting at the only possible stationary point makes each interval
% monotone. This also finds a double root without relying on a sign change.
ratio=qS*a/weight;
if abs(ratio)<=1
    turning=asin(ratio);
    if turning>interval(1) && turning<interval(2), cuts=sort([cuts,turning]); end
end
roots=zeros(0,1);
for j=1:numel(cuts)
    if abs(residual(cuts(j)))<1e-12, roots(end+1,1)=cuts(j); end %#ok<AGROW>
end
for j=1:numel(cuts)-1
    if residual(cuts(j))*residual(cuts(j+1))<0
        roots(end+1,1)=fzero(residual,cuts(j:j+1),optimset('TolX',1e-13)); %#ok<AGROW>
    end
end
if isempty(roots), return; end
roots=uniquetol(roots,1e-11); trim.rootCount=numel(roots);
[~,nearest]=min(abs(roots-P.alphaRef)); alpha=roots(nearest); de=elevator(alpha);
coeff=P.C0+P.angleGain*[alpha;0]+P.controlGain*[de;0];
thrust=weight*sin(alpha)-qS*coeff(1);
x=[P.position0;P.speed0*[cos(alpha);0;sin(alpha)];0;alpha;0;zeros(3,1)];
u=[de;0;thrust]; dx=max37b_rigid_rhs(x,u,P);
scaled=[dx(4:6)/P.g;(P.Ibody*dx(10:12))./(weight*[P.Bref;P.Cref;P.Bref])];
trim.status="MATHEMATICAL_TRIM"; trim.alpha=alpha; trim.elevator=de;
trim.thrust=thrust; trim.x=x; trim.u=u;
trim.scaledResidual=norm(scaled,inf);
trim.accelerationResidual=norm(dx(4:6),inf);
trim.angularResidual=norm(dx(10:12),inf);
trim.kinematicResidual=norm(dx(1:3)-[P.speed0;0;0],inf);
trim.controlsWithinLimit=max(abs(rad2deg(u(1:2))))<=options.control_limit_deg;
trim.nonnegativeThrust=thrust>=0;
assert(trim.scaledResidual<options.trim_residual_tolerance, ...
    'Base6DOF:TrimResidual','Full 6DOF trim residual exceeds the configured tolerance.');
end
