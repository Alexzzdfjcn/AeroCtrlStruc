function cfg = rtm_profile(cfg,mach)
%RTM_PROFILE Explicit duration, rise, hold, fall and final observation times.
if mach>=8
    cfg.profile=[20 1 1.5 10.5 11 20];
else
    cfg.profile=[15 1 1.5 8 8.5 15];
end
cfg.duration=cfg.profile(1);
end
