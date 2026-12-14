function design = rtm_lqi(model,weights,fullMargins)
%RT_LQI Decoupled longitudinal/lateral weights and three actuator loops.
if nargin<3, fullMargins=true; end
% [q_att_lon,q_int_lon,r_de,q_beta,q_int_lat,r_da,r_dr,q_phi].
Q=diag([weights(1),weights(4),1,1,1,weights(8),weights(2),weights(5)]);
R=diag(weights([3 6 7])); [Kn,S]=lqr(model.An,model.Bn,Q,R);
K=model.E*Kn/model.D; K14=[K zeros(3,6)]; Ac=model.Ao-model.Bc*K14;
sigma=max(real(eig(Ac))); gm=inf(1,3); pm=gm; stable=true;
if fullMargins && sigma<0
    margins=allmargin(ss(model.Ao,model.Bc,K14,zeros(3)));
    for j=1:3
        values=abs(20*log10(margins(j).GainMargin)); values=values(~isnan(values));
        if ~isempty(values), gm(j)=min(values); end
        values=margins(j).PhaseMargin; values=values(~isnan(values));
        if ~isempty(values), pm(j)=min(values); end
        stable=stable && margins(j).Stable==1;
    end
end
residual=model.An'*S+S*model.An-S*model.Bn*(R\model.Bn')*S+Q;
care=norm(residual,'fro')/max(1,norm(model.An'*S,'fro')+norm(S*model.An,'fro')+norm(Q,'fro'));
design=struct('K',K,'weights',weights,'sigma',sigma,'GM_dB',gm,'PM_deg',pm, ...
    'margin_pass',sigma<0 && stable && all(gm>=6) && all(pm>=45), ...
    'care_residual',care,'margins_evaluated',fullMargins);
assert(care<1e-7);
end
