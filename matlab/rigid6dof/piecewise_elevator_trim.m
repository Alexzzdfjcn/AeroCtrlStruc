function [loadTrim,trim,localP] = piecewise_elevator_trim(P,rows,cfg)
%PIECEWISE_ELEVATOR_TRIM Solve each side, accepting only its physical sign.
options=cfg; options.alpha_search_bounds_deg=cfg.physical_alpha_bounds_deg;
options.pitch_authority_tolerance=cfg.criterion_tolerance;
loads=cell(2,1); levels=cell(2,1); validLoad=false(2,1); validLevel=false(2,1);
for side=1:2
    loads{side}=base_load_trim(rows(side,:),options);
    validLoad(side)=loads{side}.status=="LIFT_AND_PITCH_BALANCED" && ...
        signOK(deg2rad(loads{side}.elevator_deg),side);
    linear=P; linear=rmfield(linear,{'elevatorNegativeGain','negativeSecantAvailable'});
    if side==2, linear.controlGain(:,1)=P.elevatorNegativeGain; end
    levels{side}=fullTrim(linear,cfg);
    validLevel(side)=levels{side}.status=="MATHEMATICAL_TRIM" && signOK(levels{side}.elevator,side);
end
loadTrim=loads{1}; trim=levels{1};
if any(validLoad)
    idx=find(validLoad); [~,j]=min(cellfun(@(r)abs(deg2rad(r.alpha_deg)-P.alphaRef),loads(idx)));
    loadTrim=loads{idx(j)};
else
    loadTrim.status="NO_SIGN_CONSISTENT_PIECEWISE_ROOT";
end
if any(validLevel)
    idx=find(validLevel); [~,j]=min(cellfun(@(r)abs(r.alpha-P.alphaRef),levels(idx)));
    trim=levels{idx(j)};
    dx=max37b_rigid_rhs(trim.x,trim.u,P);
    assert(norm(dx(4:12),inf)<cfg.trim_residual_tolerance,'Piecewise:Equilibrium','Piecewise equilibrium residual failed.');
else
    trim.status="NO_SIGN_CONSISTENT_PIECEWISE_ROOT";
end
localP=P; localP=rmfield(localP,{'elevatorNegativeGain','negativeSecantAvailable'});
if trim.elevator<0, localP.controlGain(:,1)=P.elevatorNegativeGain; end
end

function yes=signOK(delta,side)
yes=(side==1 && delta>=0) || (side==2 && delta<0);
end

function trim=fullTrim(P,cfg)
try
    trim=base_fusion_trim(P,cfg); return
catch exception
    if ~strcmp(exception.identifier,'Base6DOF:TrimResidual'), rethrow(exception); end
end
seed=P; seed.C0([2 4 6])=0; seed.angleGain([2 4 6],1)=0; seed.controlGain([2 4 6],1)=0;
trim=base_fusion_trim(seed,cfg);
if trim.status~="MATHEMATICAL_TRIM", return; end
z=[trim.alpha;0;0;trim.alpha;trim.elevator;0;trim.thrust/(P.mass*P.g)]; flag=0;
for iteration=1:30
    residual=balance(z,P);
    if norm(residual,inf)<1e-12, flag=1; break; end
    J=zeros(7);
    for j=1:7
        h=1e-6*max(1,abs(z(j))); e=zeros(7,1); e(j)=h;
        J(:,j)=(balance(z+e,P)-balance(z-e,P))/(2*h);
    end
    if rcond(J)<1e-12, break; end
    step=J\residual;
    for reduction=0:12
        candidate=z-step/2^reduction;
        if norm(balance(candidate,P),inf)<norm(residual,inf), break; end
    end
    if norm(balance(candidate,P),inf)>=norm(residual,inf), break; end
    z=candidate;
end
[residual,x,u,dx]=balance(z,P);
trim.alpha=z(1); trim.elevator=z(5); trim.aileron=z(6); trim.thrust=u(3); trim.x=x; trim.u=u;
trim.scaledResidual=norm(residual,inf); trim.accelerationResidual=norm(dx(4:6),inf);
trim.angularResidual=norm(dx(10:12),inf); trim.kinematicResidual=abs(dx(3));
trim.controlsWithinLimit=max(abs(rad2deg(u(1:2))))<=cfg.control_limit_deg;
trim.nonnegativeThrust=trim.thrust>=0;
if flag<=0 || trim.scaledResidual>=cfg.trim_residual_tolerance || ...
        abs(rad2deg(z(1)))>max(abs(cfg.physical_alpha_bounds_deg))
    trim.status="FULL_6DOF_EQUILIBRIUM_NOT_CONVERGED";
end
end

function [residual,x,u,dx]=balance(z,P)
v=P.speed0*[cos(z(1))*cos(z(2));sin(z(2));sin(z(1))*cos(z(2))];
x=[P.position0;v;z(3);z(4);0;zeros(3,1)]; u=[z(5);z(6);z(7)*P.mass*P.g];
dx=max37b_rigid_rhs(x,u,P);
residual=[dx(4:6)/P.g;(P.Ibody*dx(10:12))./(P.mass*P.g*[P.Bref;P.Cref;P.Bref]);dx(3)/P.speed0];
end
