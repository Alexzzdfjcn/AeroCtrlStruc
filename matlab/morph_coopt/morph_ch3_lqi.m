function design = morph_ch3_lqi(P,trim,cfg,xc,backend)
%MORPH_CH3_LQI Reuse the original engine; base MATLAB fallback if unavailable.
% backend='base' is exposed for verification only, not an optimization option.
if nargin<5, backend="auto"; end
if backend=="auto" && exist('lqr','file')==2 && license('test','Control_Toolbox')
    design=cachedOriginal(P,trim,cfg,xc); return
end
assert(trim.status=="CONVERGED" && trim.rhsResidual<1e-8);
local=P; if trim.elevator<0, local.controlGain(:,1)=P.elevatorNegativeGain; end
local.elevatorNegativeGain=local.controlGain(:,1);
[A6,B6]=jacobian(1e-5); [Ah,Bh]=jacobian(.5e-5);
jerr=norm([A6-Ah B6-Bh],'fro')/max(1,norm([Ah Bh],'fro'));
assert(jerr<1e-6,'Unpowered:Jacobian','Step-halving comparison failed.');
C=zeros(2,6); C(1,1)=1; C(2,6)=1; A8=[A6 zeros(6,2);-C zeros(2)]; B8=[B6;zeros(2)];
sx=[deg2rad(2);cfg.velocity_scale_fraction;deg2rad(cfg.angular_rate_scales_deg_s(:)); ...
    deg2rad(5);deg2rad([2;5])*cfg.integral_time_scale_s];
su=deg2rad(cfg.control_scales_deg(:)); D=diag(sx); E=diag(su);
A=D\A8*D; B=D\B8*E; Q=diag([xc(1) 1 1 1 1 xc(1) xc(2) xc(2)]); R=eye(2)*xc(3);
controllability=B; next=B;
for j=1:7, next=A*next; controllability=[controllability next]; end %#ok<AGROW>
crank=rank(controllability); assert(crank==8,'Unpowered:Controllability','Uncontrollable LQI pair.');
H=[A -B*(R\B');-Q -A']; [V,L]=eig(H); stable=real(diag(L))<0;
assert(sum(stable)==8,'Unpowered:CARE','Hamiltonian stable subspace missing.');
V=V(:,stable); S=real(V(9:16,:)/V(1:8,:)); S=(S+S')/2; Kn=R\(B'*S);
for j=1:3
    residual=A'*S+S*A-S*B*(R\B')*S+Q; closed=A-B*Kn;
    delta=reshape(-(kron(eye(8),closed')+kron(closed',eye(8)))\residual(:),8,8);
    S=S+delta; S=(S+S')/2; Kn=R\(B'*S);
end
residual=A'*S+S*A-S*B*(R\B')*S+Q;
care=norm(residual,'fro')/max(1,norm(A'*S,'fro')+norm(S*A,'fro')+norm(Q,'fro'));
assert(care<1e-7,'Unpowered:CARE','CARE residual failed.');
K=E*Kn/D; wn=2*pi*cfg.actuator_frequency_hz;
Ao=zeros(12); Bc=zeros(12,2); Ao(1:8,1:8)=A8; Ao(1:6,9)=B6(:,1); Ao(1:6,11)=B6(:,2);
Ao(9:10,9:10)=[0 1;-wn^2 -2*cfg.actuator_damping*wn]; Ao(11:12,11:12)=Ao(9:10,9:10);
Bc(10,1)=wn^2; Bc(12,2)=wn^2; K12=[K zeros(2,4)]; Ac=Ao-Bc*K12;
gm=inf(1,2); pm=gm; crossingResidual=0;
for j=1:2
    other=3-j; effective=Ao-Bc(:,other)*K12(other,:);
    scaling=diag([sx;su(1);su(1)*wn;su(2);su(2)*wn]);
    [balanced,conditioned]=balance(scaling\effective*scaling);
    input=balanced\(scaling\Bc(:,j)); output=K12(j,:)*scaling*balanced;
    transfer=@(w)frequencyResponse(w,conditioned,input,output);
    frequencies=logspace(-6,6,2401); values=arrayfun(transfer,frequencies);
    gain=abs(values)-1; phase=imag(values);
    crossings=find(gain(1:end-1).*gain(2:end)<0);
    for index=crossings
        w=fzero(@(v)abs(transfer(v))-1,frequencies(index:index+1),optimset('TolX',eps));
        value=transfer(w); crossingResidual=max(crossingResidual,abs(abs(value)-1));
        p=angle(value)*180/pi; pm(j)=min(pm(j),abs(180-abs(p)));
    end
    crossings=find(phase(1:end-1).*phase(2:end)<0);
    for index=crossings
        w=fzero(@(v)imag(transfer(v)),frequencies(index:index+1),optimset('TolX',eps)); value=transfer(w);
        if real(value)<0
            gm(j)=min(gm(j),abs(20*log10(abs(value))));
            crossingResidual=max(crossingResidual,abs(imag(value))/max(1,abs(value)));
        end
    end
end

sigma=max(real(eig(Ac)));
design=struct('A6',A6,'B6',B6,'Ctrack',C,'A8',A8,'B8',B8,'An',A,'Bn',B,'stateScale',sx, ...
    'inputScale',su,'Qn',Q,'Rn',R,'Sn',S,'K',K,'xc',struct('attitude',xc(1),'integral',xc(2),'input',xc(3)), ...
    'controllabilityRank',crank,'careRelativeResidual',care,'jacobianRelativeDifference',jerr, ...
    'Aopen12',Ao,'Bcmd12',Bc,'K12',K12,'Acl12',Ac,'allMargins',[],'GM_dB',gm,'PM_deg',pm, ...
    'sigmaMax',sigma,'marginPass',sigma<0 && all(gm>=6) && all(pm>=45), ...
    'frequencyCrossingResidual',crossingResidual);

    function [Aout,Bout]=jacobian(h)
        Aout=zeros(6); Bout=zeros(6,2);
        for k=1:6
            e=zeros(6,1); e(k)=h*max(1,abs(trim.x(k)));
            Aout(:,k)=(unpowered_btt_rhs(trim.x+e,trim.u,local)-unpowered_btt_rhs(trim.x-e,trim.u,local))/(2*e(k));
        end
        for k=1:2
            e=zeros(2,1); e(k)=h*max(1,abs(trim.u(k)));
            Bout(:,k)=(unpowered_btt_rhs(trim.x,trim.u+e,local)-unpowered_btt_rhs(trim.x,trim.u-e,local))/(2*e(k));
        end
    end
end

function value=frequencyResponse(w,A,B,C)
% QR back substitution avoids spurious rcond warnings at the integrator poles.
[Q,R]=qr(1i*w*eye(size(A))-A); v=Q'*B; x=complex(zeros(size(B)));
for j=numel(x):-1:1, x(j)=(v(j)-R(j,j+1:end)*x(j+1:end))/R(j,j); end
value=C*x;
end

function design=cachedOriginal(P,trim,cfg,xc)
% Linearization/scales are independent of xc; the original engine builds them.
persistent previousP previousTrim previousCfg template inputScale stateScale openSystem normalizedSystem
if isempty(template) || ~isequaln(P,previousP) || ~isequaln(trim,previousTrim) || ~isequaln(cfg,previousCfg)
    template=unpowered_btt_lqi_design(P,trim,cfg,[1 1 1]);
    inputScale=diag(template.inputScale); stateScale=diag(template.stateScale);
    openSystem=ss(template.Aopen12,template.Bcmd12,template.K12,zeros(2));
    normalizedSystem=ss(template.An,template.Bn,[],[]);
    previousP=P; previousTrim=trim; previousCfg=cfg;
end
design=template;
if isequal(xc,[1 1 1]), return; end
A=template.An; B=template.Bn; Q=diag([xc(1) 1 1 1 1 xc(1) xc(2) xc(2)]); R=eye(2)*xc(3);
[Kn,S]=lqr(normalizedSystem,Q,R);
for j=1:2
    residual=A'*S+S*A-S*B*(R\B')*S+Q;
    S=S+lyap((A-B*Kn)',residual); S=(S+S')/2; Kn=R\(B'*S);
end
residual=A'*S+S*A-S*B*(R\B')*S+Q;
care=norm(residual,'fro')/max(1,norm(A'*S,'fro')+norm(S*A,'fro')+norm(Q,'fro'));
assert(care<1e-7,'Unpowered:CARE','CARE relative residual failed.');
K=inputScale*Kn/stateScale; K12=[K zeros(2,4)];
Acl=template.Aopen12-template.Bcmd12*K12;
loop=openSystem; loop.C=K12;
margins=allmargin(loop); gm=inf(1,2); pm=gm;
for j=1:2
    values=abs(20*log10(margins(j).GainMargin)); values=values(~isnan(values));
    if ~isempty(values), gm(j)=min(values); end
    values=abs(margins(j).PhaseMargin); values=values(~isnan(values));
    if ~isempty(values), pm(j)=min(values); end
end
sigma=max(real(eig(Acl)));
design.Qn=Q; design.Rn=R; design.Sn=S; design.K=K; design.K12=K12; design.Acl12=Acl;
design.xc=struct('attitude',xc(1),'integral',xc(2),'input',xc(3));
design.careRelativeResidual=care; design.allMargins=margins; design.GM_dB=gm; design.PM_deg=pm;
design.sigmaMax=sigma; design.marginPass=sigma<0 && all(gm>=6) && all(pm>=45);
end
