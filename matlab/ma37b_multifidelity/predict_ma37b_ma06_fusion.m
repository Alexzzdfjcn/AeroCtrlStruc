function [prediction, support] = predict_ma37b_ma06_fusion(model, geometryIds)
% Predict the supplied local model coefficients at known CBAERO geometry IDs.
% Load fusion_model.mat first. No training or source files are needed here.
% Geometry coordinates are stored in metres; Mach and altitude follow model.config.
% All 15 coefficients, including the updated beta terms, use CBAERO fusion.
geometryIds = geometryIds(:);
[found, rows] = ismember(geometryIds, model.low_database.geometry_id);
assert(all(found),'ma37b:UnknownGeometry','Geometry ID is absent from the saved CBAERO database.');
query = model.low_database(rows,:);
x = query{:,model.geometry_names};
prediction = query(:,["geometry_id","mach","height_km",model.geometry_names,"alpha_ref_deg"]);
for j = 1:numel(model.target_names)
    low = query.(model.target_names(j));
    value = ma37b_predict_correction(model.regressors{j},x,low);
    if model.mode(j) == "FUSION"
        value = low+value;
    end
    prediction.(model.target_names(j)) = value;
end
z = (x-model.support_center)./model.support_scale;
zt = (model.training_geometry_m-model.support_center)./model.support_scale;
tri = delaunayn(zt);
inside = ~isnan(tsearchn(zt,tri,z)) | ismember(geometryIds(:),model.training_ids);
% Direct differences keep the distance to an identical training point exactly zero.
d2 = sum((reshape(z,size(z,1),1,3)-reshape(zt,1,size(zt,1),3)).^2,3);
support = table(geometryIds,inside,sqrt(min(d2,[],2)), ...
    VariableNames=["geometry_id","inside_training_hull","nearest_training_distance_scaled"]);
end
