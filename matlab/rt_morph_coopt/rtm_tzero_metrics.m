function row = rtm_tzero_metrics(P,trim)
%RTM_TZERO_METRICS Open-loop transmission zeros for 2-input vs 3-input plants.
lin=rtm_linearize(P,trim); A=lin.A; B=lin.B;
C2=[1 0 0 0 0 0;0 0 0 0 0 1];
C3=[1 0 0 0 0 0;0 1 0 0 0 0;0 0 0 0 0 1];
[c2,m2]=rhpSummary(tzero(ss(A,B(:,1:2),C2,zeros(2,2))));
[c3s,m3s]=rhpSummary(tzero(ss(A,B,C3,zeros(3,3))));
[c3r,m3r]=rhpSummary(tzero(ss(A,B,C2,zeros(2,3))));
row=struct('tzero_2in_de_da_rhp_count',c2,'tzero_2in_de_da_max_real',m2, ...
    'tzero_3in_sq_rhp_count',c3s,'tzero_3in_sq_max_real',m3s, ...
    'tzero_3in_rect_rhp_count',c3r,'tzero_3in_rect_max_real',m3r);
end

function [count,maxReal]=rhpSummary(z)
z=z(isfinite(z));
rhp=real(z(real(z)>1e-6));
count=numel(rhp);
if count>0
    maxReal=max(rhp);
else
    maxReal=0;
end
end
