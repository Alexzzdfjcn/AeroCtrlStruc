function y = ma37b_predict_correction(regressor, geometryM, lowValue)
% Evaluate a saved regression component using training-only normalization.
% geometryM: N-by-3 [Lhead,Hbody,Wbody] in metres; lowValue: N-by-1.
features = [geometryM, lowValue];
if regressor.type == "identity"
    y = zeros(size(geometryM,1),1);
    return
end
if regressor.type == "mean" || regressor.type == "median"
    y = repmat(regressor.offset,size(geometryM,1),1);
    return
end
z = (features(:,regressor.feature_index)-regressor.center)./regressor.scale;
if regressor.type == "affine"
    y = [ones(size(z,1),1),z]*regressor.beta;
else
    d2 = max(0,sum(z.^2,2)+sum(regressor.z_train.^2,2)'-2*z*regressor.z_train');
    kernel = exp(-d2/(2*regressor.length_scale^2));
    y = regressor.offset+kernel*regressor.weights;
end
end
