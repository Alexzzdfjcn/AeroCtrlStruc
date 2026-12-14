function record = rtm_coopt_case(model,x,k)
%RTM_COOPT_CASE Identical cold/warm controller search for every strategy.
d=model.data; cfg=d.options; [P,tr,base]=rtm_query_case(model,x,k); cfg=rtm_profile(cfg,P.mach);
controller=d.baseline.control.controllers(k); names=string(d.baseline.control.weight_order);
warm=zeros(1,8); for j=1:8, warm(j)=controller.weights.(names(j)); end
design0=rtm_lqi(rtm_linearize(P,tr),warm,true); summaries=rtm_simulate(P,tr,design0.K,cfg);
beta=1.5; if k==1, beta=.99; end
r0=rtm_metrics(summaries,design0,beta,P.mach); r0.controller_evaluations=1;
[r,design,audit]=rtm_control_search(P,tr,cfg,warm);
record=struct('id',0,'k',k,'x',x,'P',P,'trim',tr,'base',base,'design',design, ...
    'default_design',design0,'default',struct2table(rtm_controller_row(base,r0,design0)), ...
    'selected',struct2table(rtm_controller_row(base,r,design)),'xc_evaluations',audit, ...
    'controller_evaluations',height(audit)+1);
end
