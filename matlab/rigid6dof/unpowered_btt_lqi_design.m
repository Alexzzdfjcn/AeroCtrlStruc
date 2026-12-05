function design = unpowered_btt_lqi_design(P,trim,cfg,xc)
%UNPOWERED_BTT_LQI_DESIGN Eight-state LQI and two second-order actuators.
if nargin<4, xc=[1 1 1]; end
if isnumeric(xc), xc=struct('attitude',xc(1),'integral',xc(2),'input',xc(3)); end
validateattributes([xc.attitude xc.integral xc.input],{'double'},{'positive','finite','numel',3});
assert(trim.status=="CONVERGED" && trim.rhsResidual<1e-8,'Unpowered:Trim','Unpowered equilibrium required.');
localP=P;
if trim.elevator<0, localP.controlGain(:,1)=P.elevatorNegativeGain; end
localP.elevatorNegativeGain=localP.controlGain(:,1);
[A6,B6]=jacobian(1e-5); [Ah,Bh]=jacobian(.5e-5);
jacobianError=norm([A6-Ah B6-Bh],'fro')/max(1,norm([Ah Bh],'fro'));
assert(jacobianError<1e-6,'Unpowered:Jacobian','Step-halving comparison failed.');
C=zeros(2,6); C(1,1)=1; C(2,6)=1;
A8=[A6 zeros(6,2);-C zeros(2)]; B8=[B6;zeros(2)];
sx=[deg2rad(2);cfg.velocity_scale_fraction;deg2rad(cfg.angular_rate_scales_deg_s(:)); ...
    deg2rad(5);deg2rad([2;5])*cfg.integral_time_scale_s];
su=deg2rad(cfg.control_scales_deg(:)); D=diag(sx); E=diag(su);
An=D\A8*D; Bn=D\B8*E;
Qn=diag([xc.attitude 1 1 1 1 xc.attitude xc.integral xc.integral]); Rn=eye(2)*xc.input;
controllabilityRank=rank(ctrb(An,Bn));
assert(controllabilityRank==8,'Unpowered:Controllability','Eight-state pair is not controllable.');
[Kn,Sn]=lqr(An,Bn,Qn,Rn);
for iteration=1:2
    residual=An'*Sn+Sn*An-Sn*Bn*(Rn\Bn')*Sn+Qn;
    Sn=Sn+lyap((An-Bn*Kn)',residual); Sn=(Sn+Sn')/2; Kn=Rn\(Bn'*Sn);
end
residual=An'*Sn+Sn*An-Sn*Bn*(Rn\Bn')*Sn+Qn;
careResidual=norm(residual,'fro')/max(1,norm(An'*Sn,'fro')+norm(Sn*An,'fro')+norm(Qn,'fro'));
assert(careResidual<1e-7,'Unpowered:CARE','CARE relative residual failed.');
K=E*Kn/D; wn=2*pi*cfg.actuator_frequency_hz;
Aopen12=zeros(12); Bcmd12=zeros(12,2); Aopen12(1:8,1:8)=A8;
Aopen12(1:6,9)=B6(:,1); Aopen12(1:6,11)=B6(:,2);
Aopen12(9:10,9:10)=[0 1;-wn^2 -2*cfg.actuator_damping*wn];
Aopen12(11:12,11:12)=Aopen12(9:10,9:10); Bcmd12(10,1)=wn^2; Bcmd12(12,2)=wn^2;
K12=[K zeros(2,4)]; Acl12=Aopen12-Bcmd12*K12;
margins=allmargin(ss(Aopen12,Bcmd12,K12,zeros(2))); gm=inf(1,2); pm=gm;
for j=1:2
    values=abs(20*log10(margins(j).GainMargin)); values=values(~isnan(values));
    if ~isempty(values), gm(j)=min(values); end
    values=abs(margins(j).PhaseMargin); values=values(~isnan(values));
    if ~isempty(values), pm(j)=min(values); end
end
sigma=max(real(eig(Acl12)));
design=struct('A6',A6,'B6',B6,'Ctrack',C,'A8',A8,'B8',B8,'An',An,'Bn',Bn, ...
    'stateScale',sx,'inputScale',su,'Qn',Qn,'Rn',Rn,'Sn',Sn,'K',K,'xc',xc, ...
    'controllabilityRank',controllabilityRank,'careRelativeResidual',careResidual, ...
    'jacobianRelativeDifference',jacobianError,'Aopen12',Aopen12,'Bcmd12',Bcmd12,'K12',K12, ...
    'Acl12',Acl12,'allMargins',margins,'GM_dB',gm,'PM_deg',pm,'sigmaMax',sigma, ...
    'marginPass',sigma<0 && all(gm>=6) && all(pm>=45));

    function [A,B]=jacobian(h)
        A=zeros(6); B=zeros(6,2);
        for k=1:6
            e=zeros(6,1); e(k)=h*max(1,abs(trim.x(k)));
            A(:,k)=(unpowered_btt_rhs(trim.x+e,trim.u,localP)-unpowered_btt_rhs(trim.x-e,trim.u,localP))/(2*e(k));
        end
        for k=1:2
            e=zeros(2,1); e(k)=h*max(1,abs(trim.u(k)));
            B(:,k)=(unpowered_btt_rhs(trim.x,trim.u+e,localP)-unpowered_btt_rhs(trim.x,trim.u-e,localP))/(2*e(k));
        end
    end
end
