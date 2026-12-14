function y = rt_cg_y(data,X)
%RT_CG_Y Retain measured tiny transverse offsets by simplex interpolation.
[simplex,bary]=pointLocation(data.DT,X); assert(all(~isnan(simplex)));
indices=data.DT.ConnectivityList(simplex,:);
y=sum(reshape(data.mass.cg_y_m(indices),size(indices)).*bary,2);
end
