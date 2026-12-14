function [mass,cg,inertia,bareSPD] = rtm_mass(Y,xns,cy)
%RT_MASS Exact three-dimensional Steiner synthesis in the FRD frame.
mass=Y(:,1)+4000; bareCG=[Y(:,2),cy,Y(:,3)];
station=[xns,zeros(size(xns)),zeros(size(xns))];
cg=(Y(:,1).*bareCG+4000*station)./mass;
d=(station-bareCG).*[-1 1 -1]; reduced=4000*Y(:,1)./mass;
inertia=Y(:,7:12); bareSPD=spd(inertia);
inertia(:,1:3)=inertia(:,1:3)+reduced.*[d(:,2).^2+d(:,3).^2,d(:,1).^2+d(:,3).^2,d(:,1).^2+d(:,2).^2];
inertia(:,4:6)=inertia(:,4:6)-reduced.*[d(:,1).*d(:,2),d(:,1).*d(:,3),d(:,2).*d(:,3)];
bareSPD=bareSPD & spd(inertia);
end

function ok=spd(I)
ok=I(:,1)>0 & I(:,1).*I(:,2)-I(:,4).^2>0 & ...
    I(:,1).*I(:,2).*I(:,3)+2*I(:,4).*I(:,5).*I(:,6) ...
    -I(:,1).*I(:,6).^2-I(:,2).*I(:,5).^2-I(:,3).*I(:,4).^2>0;
end
