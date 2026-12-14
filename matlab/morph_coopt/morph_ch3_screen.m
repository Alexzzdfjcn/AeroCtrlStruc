function screen = morph_ch3_screen(model,x)
%MORPH_CH3_SCREEN Vectorized five-equation static screen, exact engine replay later.
% Pitch equilibrium eliminates de, roll/yaw eliminate beta/da, lateral
% force eliminates phi; the remaining scalar normal-force root is Newton.
d=model.data; values=morph_ch3_predict(model,x); g=values(:,91:102); n=size(x,1);
mass=d.total_mass_kg; cg=(d.bare_mass_kg*g(:,1:3)+d.nonstructural_mass_kg*[d.x_ns_m 0 0])/mass;
mu=d.bare_mass_kg*d.nonstructural_mass_kg/mass; arm=g(:,1:3)-[d.x_ns_m 0 0];
ixx=g(:,4)+mu*(arm(:,2).^2+arm(:,3).^2); izz=g(:,6)+mu*(arm(:,1).^2+arm(:,2).^2);
ratios=zeros(n,5); valid=false(n,5); elevator=zeros(n,5); alpha=elevator;
violations=inf(n,5); residuals=violations; smOut=elevator; dynOut=elevator; lcdpOut=elevator; cdOut=elevator;
nz=[1 1 1 .89 .75]; smMin=[-.15 .02 .02 .02 0];
for k=1:5
    y=values(:,(k-1)*18+(1:18)); common=d.common{k};
    ratio=common.sref./g(:,10); ax=cg(:,1)-common.cg(1); az=cg(:,3)-common.cg(3);
    dy=g(:,2)-cg(:,2); bref=g(:,12); cref=g(:,11);
    cx0=ratio.*y(:,1); cz0=ratio.*y(:,2);
    cxa=ratio.*y(:,4); cza=ratio.*y(:,5);
    cm0=ratio.*(common.cref*y(:,3)+az.*y(:,1)-ax.*y(:,2))./cref;
    cma=ratio.*(common.cref*y(:,6)+az.*y(:,4)-ax.*y(:,5))./cref;
    cyb=ratio.*y(:,7); cya=ratio.*y(:,13);
    clb=ratio.*(common.bref*y(:,8)-az.*y(:,7))./bref;
    cnb=ratio.*(common.bref*y(:,9)+ax.*y(:,7))./bref;
    cla=ratio.*(common.bref*y(:,14)-az.*y(:,13))./bref;
    cna=ratio.*(common.bref*y(:,15)+ax.*y(:,13))./bref;
    det=clb.*cna-cla.*cnb;
    qS=.5*d.environment(k,1)*d.environment(k,3)^2*g(:,10); weight=mass*nz(k)*9.80665;
    sides=cell(2,1);
    for side=1:2
        columns=10:12; if side==2, columns=16:18; end
        cxe=ratio.*y(:,columns(1)); cze=ratio.*y(:,columns(2));
        cme=ratio.*(common.cref*y(:,columns(3))+az.*y(:,columns(1))-ax.*y(:,columns(2)))./cref;
        a=repmat(common.alpha0,n,1);
        for iteration=1:25
            residual=balance(a); derivative=(balance(a+1e-6)-balance(a-1e-6))/(2e-6);
            step=max(-.15,min(.15,residual./derivative));
            step(~isfinite(step))=0; a=max(deg2rad(-89),min(deg2rad(89),a-step));
            if all(abs(residual)<5e-14 | ~isfinite(residual)), break; end
        end
        [residual,de,beta,phi,cx,cz]=balance(a);
        CL=cx.*sin(a)-cz.*cos(a); CD=-cx.*cos(a)-cz.*sin(a);
        CLalpha=cxa.*sin(a)+cx.*cos(a)-cza.*cos(a)+cz.*sin(a);
        SM=-cma./CLalpha; SM(CLalpha<=1e-10)=NaN;
        dynamic=cnb.*cos(a)-izz./ixx.*clb.*sin(a); lcdp=cnb-clb.*cna./cla;
        ld=CL./CD/d.referenceLD(k);
        converged=abs(residual)<1e-12 & abs(beta)<deg2rad(45) & abs(phi)<deg2rad(85) & ...
            abs(a)<deg2rad(85) & all(isfinite([a beta phi de]),2) & abs(det)>1e-14 & abs(cme)>1e-10;
        signOK=de>=0; if side==2, signOK=de<0; end
        converged=converged & signOK;
        checks=[converged abs(rad2deg(de))<=20 SM>=smMin(k) ld>=.95 dynamic>1e-10 ...
            (d.machs(k)>1.4 | lcdp>1e-10) CD>0];
        violation=sum(max(0,[abs(rad2deg(de))/20-1 (smMin(k)-SM)/.1 .95-ld ...
            (1e-10-dynamic)/.1 (d.machs(k)<=1.4)*(1e-10-lcdp)/.1]),2)+~checks(:,1)+~checks(:,7);
        violation(~all(isfinite([de SM ld dynamic lcdp CD]),2))=1e6;
        sides{side}=struct('a',a,'de',de,'ratio',ld,'valid',all(checks,2),'violation',violation, ...
            'residual',abs(residual),'SM',SM,'dynamic',dynamic,'lcdp',lcdp,'CD',CD,'converged',converged);
    end
    chosen=sides{1}; useSecond=sides{2}.converged & (~chosen.converged | abs(sides{2}.a-common.alpha0)<abs(chosen.a-common.alpha0));
    fields=fieldnames(chosen);
    for j=1:numel(fields), key=fields{j}; chosen.(key)(useSecond)=sides{2}.(key)(useSecond); end
    ratios(:,k)=chosen.ratio; valid(:,k)=chosen.valid; elevator(:,k)=rad2deg(chosen.de); alpha(:,k)=rad2deg(chosen.a);
    violations(:,k)=chosen.violation; residuals(:,k)=chosen.residual;
    smOut(:,k)=chosen.SM; dynOut(:,k)=chosen.dynamic; lcdpOut(:,k)=chosen.lcdp; cdOut(:,k)=chosen.CD;
end
screen=struct('ratio',ratios,'valid',valid,'elevator',elevator,'alpha',alpha,'violation',violations, ...
    'residual',residuals,'SM',smOut,'dynamic',dynOut,'LCDP',lcdpOut,'CD',cdOut);

    function [f,de,beta,phi,cx,cz]=balance(a)
        de=-(cm0+cma.*(a-common.alpha0))./cme;
        cx=cx0+cxa.*(a-common.alpha0)+cxe.*de;
        cz=cz0+cza.*(a-common.alpha0)+cze.*de;
        cl0=-dy.*cz./bref; cn0=dy.*cx./bref;
        beta=(-cl0.*cna+cla.*cn0)./det;
        da=(-clb.*cn0+cnb.*cl0)./det; cy=cyb.*beta+cya.*da;
        sinPhi=(-qS.*cy+qS.*(cx.*cos(a)+cz.*sin(a)).*tan(beta))./(weight*cos(a));
        phi=asin(max(-1,min(1,sinPhi)));
        f=(qS.*(cz.*cos(a)-cx.*sin(a))+weight*(sin(a).^2+cos(phi).*cos(a).^2))/weight;
        f(abs(sinPhi)>1)=NaN;
    end
end
