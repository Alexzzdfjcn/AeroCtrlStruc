function design = rigid_r1_lqi_design(P,trim,metrics,cfg,xc)
%RIGID_R1_LQI_DESIGN Bryson LQI; xc=[attitude,integral,input] Q/R multipliers.
% xc may instead be a struct with attitude, integral and input fields.
if nargin<3 || isempty(metrics), metrics=base_fusion_metrics(P,trim,cfg); end
if nargin<5 || isempty(xc), xc=struct('attitude',1,'integral',1,'input',1); end
if isnumeric(xc), xc=struct('attitude',xc(1),'integral',xc(2),'input',xc(3)); end
validateattributes([xc.attitude xc.integral xc.input],{'double'},{'positive','finite','numel',3});
assert(max([trim.accelerationResidual trim.angularResidual])<1e-8,'R1:Trim','Strict 1g trim required.');
body=[4 5 6 7 8 10 11 12]; A8=metrics.A(body,body); B8=metrics.B(body,:);
C=zeros(2,8); C(1,5)=1; C(2,4)=1;
A10=[A8 zeros(8,2);-C zeros(2)]; B10=[B8;zeros(2,3)];
angles=deg2rad(cfg.attitude_scales_deg(:));
sx=[repmat(cfg.velocity_scale_fraction*P.speed0,3,1);angles; ...
    deg2rad(cfg.angular_rate_scales_deg_s(:));flipud(angles)*cfg.integral_time_scale_s];
su=[deg2rad(cfg.control_scales_deg(:));cfg.thrust_scale_fraction*trim.thrust];
assert(all(sx>0)&&all(su>0),'R1:Scales','Positive speed and trim thrust required.');
D=diag(sx); E=diag(su); An=D\A10*D; Bn=D\B10*E;
Qn=diag([ones(1,3) repmat(xc.attitude,1,2) ones(1,3) repmat(xc.integral,1,2)]);
Rn=eye(3)*xc.input;
% Rank is evaluated after physical normalization to avoid mixed SI units.
controllabilityRank=rank(ctrb(An,Bn));
assert(controllabilityRank==10,'R1:Controllability','Ten-state pair is not controllable.');
[Kn,Sn]=lqr(An,Bn,Qn,Rn);
% Two Newton CARE refinements keep SI thrust-gain roundoff below the audit tolerance.
for iteration=1:2
    residual=An'*Sn+Sn*An-Sn*Bn*(Rn\Bn')*Sn+Qn;
    Sn=Sn+lyap((An-Bn*Kn)',residual); Sn=(Sn+Sn')/2;
    Kn=Rn\(Bn'*Sn);
end
K=E*Kn/D;
res=An'*Sn+Sn*An-Sn*Bn*(Rn\Bn')*Sn+Qn;
careResidual=norm(res,'fro')/max(1,norm(An'*Sn,'fro')+norm(Sn*An,'fro')+norm(Qn,'fro'));
assert(careResidual<1e-7,'R1:CARE','CARE relative residual failed.');
wn=2*pi*cfg.actuator_frequency_hz; damping=cfg.actuator_damping;
Aopen=zeros(14); Bcommand=zeros(14,3);
Aopen(1:10,1:10)=A10; Aopen(1:8,11)=B8(:,1); Aopen(1:8,13)=B8(:,2);
Bcommand(1:8,3)=B8(:,3);
Aopen(11:12,11:12)=[0 1;-wn^2 -2*damping*wn];
Aopen(13:14,13:14)=Aopen(11:12,11:12);
Bcommand(12,1)=wn^2; Bcommand(14,2)=wn^2;
K14=[K zeros(3,4)]; Acl=Aopen-Bcommand*K14;
loop14=ss(Aopen,Bcommand,K14,zeros(3)); margins=allmargin(loop14);
gm=inf(1,3); pm=gm;
for j=1:3
    values=abs(20*log10(margins(j).GainMargin)); values=values(~isnan(values));
    if ~isempty(values), gm(j)=min(values); end
    values=abs(margins(j).PhaseMargin); values=values(~isnan(values));
    if ~isempty(values), pm(j)=min(values); end
end
poles=eig(Acl); sigma=max(real(poles));
design=struct('bodyIndices',body,'Ctrack',C,'A8',A8,'B8',B8,'A10',A10,'B10',B10, ...
    'Q10',D\Qn/D,'R3',E\Rn/E,'stateScale',sx,'inputScale',su,'Qn',Qn,'Rn',Rn, ...
    'Sn',Sn,'K',K,'Kx',K(:,1:8),'KI',K(:,9:10),'xc',xc, ...
    'controllabilityRank',controllabilityRank,'careRelativeResidual',careResidual, ...
    'Aopen14',Aopen,'Bcommand14',Bcommand,'K14',K14,'A_cl_14',Acl, ...
    'loop_14',loop14,'allMargins',margins,'GM_dB',gm,'PM_deg',pm, ...
    'polePairs',[real(poles) imag(poles)],'sigmaMax',sigma, ...
    'marginPass',sigma<0 && all(gm>=cfg.gain_margin_target_db) && all(pm>=cfg.phase_margin_target_deg));
end
