function [summaries,history] = rtm_simulate(P,trim,K,cfg,backend)
%RT_SIMULATE C99 OpenMP cache or identical projected MATLAB RK4.
if nargin<5, backend="auto"; end
assert(isfield(cfg,'profile'),'RTM:Profile','An explicit command profile is required.');
cfg.duration=cfg.profile(1);
rtm_command(0,cfg.profile);
kernel=[]; if backend~="matlab", kernel=rtm_mex; end
if ~isempty(kernel)
    p=[P.mass,P.g,P.nz,P.speed,P.qS,(2*pi*20)^2,1.4*2*pi*20,cfg.dt,cfg.duration, ...
        deg2rad([40 20 30 60 2 5]),cfg.profile(2:5),cfg.profile(6)];
    initial=[trim.x;trim.u(1);0;trim.u(2);0;trim.u(3);0;0;0];
    args={p,P.C0,P.angleGain,[P.controlGain P.rudderEvenGain],P.I,P.invI,P.scale,[trim.x;trim.u],K,initial,8};
    if nargout>1, [summaries,history]=kernel(args{:}); else, summaries=kernel(args{:}); end
else
    if nargout>1, [summaries,history]=rtm_matlab_simulate(P,trim,K,cfg); else, summaries=rtm_matlab_simulate(P,trim,K,cfg); end
end
assert(size(summaries,2)==18,'RT:Summary','Expected 18 RK4 summary columns.');
end
