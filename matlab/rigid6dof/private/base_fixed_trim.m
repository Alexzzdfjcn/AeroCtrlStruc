function result = base_fixed_trim(z,model)
%BASE_FIXED_TRIM Interpolate loads within the DOE hull and solve level trim.
[tet,weight] = pointLocation(model.tri,z);
inside = isfinite(tet);
blank = nan(size(z,1),size(model.flight,1));
result = struct('inside',inside,'CL',blank,'CD',blank,'LD',blank,'alpha',blank, ...
    'elevator',blank,'thrust',blank,'residual',blank,'alphaLower',blank,'alphaUpper',blank, ...
    'actuatorPass',false(size(blank)),'alphaPass',false(size(blank)), ...
    'elevatorSamplePass',false(size(blank)));
for i = find(inside).'
    vertex = model.tri.ConnectivityList(tet(i),:);
    lambda = max(weight(i,:),0);
    lambda = lambda/sum(lambda);
    active = vertex(lambda > 1e-10);
    for k = 1:size(blank,2)
        a = lambda*model.data(vertex,:,k);
        P = model.P(k);
        P.Sref = a(1);
        P.Cref = a(2);
        P.Bref = a(3);
        P.alphaRef = a(4);
        P.forceScale = P.Sref*[eye(3),zeros(3)];
        P.momentScale = P.Sref*diag([P.Bref P.Cref P.Bref])*[zeros(3),eye(3)];
        coeff = reshape(a(5:end),3,3)./(P.qReference*P.Sref*[1;1;P.Cref]);
        P.C0([1 3 5]) = coeff(:,1);
        P.angleGain([1 3 5],1) = coeff(:,2);
        P.controlGain([1 3 5],1) = coeff(:,3);
        trim = base_fusion_trim(P,model.trimOptions);
        result.alphaLower(i,k) = max(model.alphaBounds(active,1,k));
        result.alphaUpper(i,k) = min(model.alphaBounds(active,2,k));
        if trim.status ~= "MATHEMATICAL_TRIM"
            continue
        end
        alpha = trim.alpha;
        c = coeff*[1;alpha;trim.elevator];
        cl = c(1)*sin(alpha)-c(2)*cos(alpha);
        cd = -c(1)*cos(alpha)-c(2)*sin(alpha);
        result.CL(i,k) = cl;
        result.CD(i,k) = cd;
        if cl > 0 && cd > 0
            result.LD(i,k) = cl/cd;
        end
        result.alpha(i,k) = rad2deg(alpha);
        result.elevator(i,k) = rad2deg(trim.elevator);
        result.thrust(i,k) = trim.thrust;
        result.residual(i,k) = trim.scaledResidual;
        result.actuatorPass(i,k) = trim.controlsWithinLimit;
        result.alphaPass(i,k) = result.alpha(i,k) >= result.alphaLower(i,k)-1e-9 && ...
            result.alpha(i,k) <= result.alphaUpper(i,k)+1e-9;
        result.elevatorSamplePass(i,k) = abs(result.elevator(i,k)) <= ...
            model.trimOptions.elevator_sample_limit_deg;
    end
end
result.coveredTrim = result.actuatorPass & result.alphaPass & result.elevatorSamplePass & ...
    result.thrust >= 0 & isfinite(result.LD);
end
