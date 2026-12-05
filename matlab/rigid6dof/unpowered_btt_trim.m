function [trim,localP] = unpowered_btt_trim(P,rows,cfg)
%UNPOWERED_BTT_TRIM Sign-consistent five-equation aerodynamic equilibrium.
options=cfg; options.alpha_search_bounds_deg=cfg.physical_alpha_bounds_deg;
options.pitch_authority_tolerance=cfg.criterion_tolerance;
solutions=cell(2,1); valid=false(2,1);
for side=1:2
    symmetric=base_load_trim(rows(side,:),options);
    fixed=P;
    if side==2, fixed.controlGain(:,1)=P.elevatorNegativeGain; end
    fixed.elevatorNegativeGain=fixed.controlGain(:,1);
    z=[deg2rad(symmetric.alpha_deg);0;0;deg2rad(symmetric.elevator_deg);0];
    iterations=0;
    if symmetric.status=="LIFT_AND_PITCH_BALANCED"
        for iteration=1:40
            iterations=iteration; residual=balance(z,fixed);
            if norm(residual,inf)<1e-12, break; end
            J=zeros(5);
            for j=1:5
                e=zeros(5,1); e(j)=1e-6*max(1,abs(z(j)));
                J(:,j)=(balance(z+e,fixed)-balance(z-e,fixed))/(2*e(j));
            end
            if rcond(J)<1e-12, break; end
            step=J\residual;
            for reduction=0:16
                candidate=z-step/2^reduction;
                if norm(balance(candidate,fixed),inf)<norm(residual,inf), break; end
            end
            if norm(balance(candidate,fixed),inf)>=norm(residual,inf), break; end
            z=candidate;
        end
    end
    [residual,x,u,dx]=balance(z,fixed);
    signOK=(side==1 && z(4)>=0) || (side==2 && z(4)<0);
    valid(side)=signOK && all(isfinite(z)) && norm(residual,inf)<1e-12 && ...
        norm(dx,inf)<1e-8 && abs(z(1))<deg2rad(85) && abs(z(2))<deg2rad(45) && abs(z(3))<deg2rad(85);
    status="NO_SIGN_CONSISTENT_PIECEWISE_ROOT";
    if valid(side), status="CONVERGED"; end
    solutions{side}=struct('status',status,'alpha',z(1),'beta',z(2),'phi',z(3), ...
        'elevator',z(4),'aileron',z(5),'x',x,'u',u,'nz',P.nz, ...
        'scaledResidual',norm(residual,inf),'rhsResidual',norm(dx,inf), ...
        'iterations',iterations,'side',side,'symmetric',symmetric, ...
        'symmetric_alpha_difference_deg',rad2deg(z(1))-symmetric.alpha_deg, ...
        'symmetric_elevator_difference_deg',rad2deg(z(4))-symmetric.elevator_deg);
end
trim=solutions{1};
if any(valid)
    idx=find(valid); [~,j]=min(cellfun(@(s)abs(s.alpha-P.alphaRef),solutions(idx)));
    trim=solutions{idx(j)};
    assert(norm(unpowered_btt_rhs(trim.x,trim.u,P),inf)<1e-8,'Unpowered:TrimResidual','Piecewise equilibrium failed.');
end
localP=P;
if trim.elevator<0, localP.controlGain(:,1)=P.elevatorNegativeGain; end
localP.elevatorNegativeGain=localP.controlGain(:,1);
end

function [residual,x,u,dx]=balance(z,P)
x=[z(1:2);zeros(3,1);z(3)]; u=z(4:5); dx=unpowered_btt_rhs(x,u,P);
qbar=.5*P.rho*P.speed0^2;
residual=[dx(1:2)*P.speed0/(P.nz*P.g); ...
    (P.Ibody*dx(3:5))./(qbar*P.Sref*[P.Bref;P.Cref;P.Bref])];
end
