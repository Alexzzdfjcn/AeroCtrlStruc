function s = rtm_screen(model,x)
%RTM_SCREEN Per-Mach static feasibility using the unchanged RT trim equations.
d=model.data; [Y,coverage,cy]=rtm_predict(model,x);
s=rtm_evaluate(Y,d.x_ns_m,d,d.referenceLD,cy);
tol=1e-10; smMin=[-.15 .02 .02 .02 0];
v=max(0,abs(s.elevator)/20-1)+max(0,(smMin-s.SM)/.1)+max(0,.95-s.ratio) ...
    +max(0,(tol-s.dynamic)/.1)+max(0,(tol-s.detLN)/.001);
v(:,1:2)=v(:,1:2)+max(0,(tol-s.LCDP(:,1:2))/.1);
outside=~coverage.inside_training_hull;
if d.options.enforce_training_hull
    v(outside,:)=v(outside,:)+1;
end
valid=s.valid & isfinite(v) & s.dynamic>tol & s.detLN>tol;
valid(:,1:2)=valid(:,1:2) & s.LCDP(:,1:2)>tol;
if d.options.enforce_training_hull
    valid(outside,:)=false;
end
s.inside_training_hull=coverage.inside_training_hull;
s.violation=v; s.valid=valid & v==0;
end
