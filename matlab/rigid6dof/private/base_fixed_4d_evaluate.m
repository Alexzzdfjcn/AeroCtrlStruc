function out = base_fixed_4d_evaluate(Y,xns,data,cfg,reference,mns)
%BASE_FIXED_4D_EVALUATE Batch exact Steiner transfer and load equilibrium.
% All samples use y_ns=cg_y=0 and z_ns=cg_z, hence dy=dz=0 exactly.
n=size(Y,1); mass=Y(:,1)+mns; dx=mns*(xns-Y(:,2))./mass;
inertia=Y(:,7:12); add=Y(:,1)*mns./mass.*(xns-Y(:,2)).^2;
structSPD=inertia(:,1)>0 & inertia(:,1).*inertia(:,2)-inertia(:,4).^2>0 ...
    & inertia(:,1).*inertia(:,2).*inertia(:,3)+2*inertia(:,4).*inertia(:,5).*inertia(:,6) ...
    -inertia(:,1).*inertia(:,6).^2-inertia(:,2).*inertia(:,5).^2-inertia(:,3).*inertia(:,4).^2>0;
inertia(:,2:3)=inertia(:,2:3)+add;
spd=inertia(:,1)>0 & inertia(:,1).*inertia(:,2)-inertia(:,4).^2>0;
detI=inertia(:,1).*inertia(:,2).*inertia(:,3)+2*inertia(:,4).*inertia(:,5).*inertia(:,6) ...
    -inertia(:,1).*inertia(:,6).^2-inertia(:,2).*inertia(:,5).^2-inertia(:,3).*inertia(:,4).^2;
spd=spd & detI>0 & structSPD;
ld=nan(n,5); elev=ld; sm=ld; lcdp=ld; dyn=ld; tensor=ld; alpha=ld; cl=ld; cd=ld; thrust=ld;
for k=1:5
    c=Y(:,12+(k-1)*15+(1:15));
    c(:,7:9)=c(:,7:9)-dx./Y(:,5).*c(:,4:6);
    c(:,14:15)=c(:,14:15)+dx./Y(:,6).*c(:,10:11);
    a0=data.alpha(k); target=data.env(k,3)*mass*9.80665./(data.q(k)*Y(:,4));
    % Eliminate elevator analytically, then locate the same nearest root as base_load_trim.
    de0=-(c(:,7)-c(:,8)*a0)./c(:,9); dea=-c(:,8)./c(:,9);
    bx=c(:,1)-c(:,2)*a0+c(:,3).*de0; ax=c(:,2)+c(:,3).*dea;
    bz=c(:,4)-c(:,5)*a0+c(:,6).*de0; az=c(:,5)+c(:,6).*dea;
    grid=deg2rad(linspace(cfg.physical_alpha_bounds_deg(1),cfg.physical_alpha_bounds_deg(2),721));
    f=(bx+ax.*grid).*sin(grid)-(bz+az.*grid).*cos(grid)-target;
    cross=f(:,1:end-1).*f(:,2:end)<0;
    root=nan(n,1); distance=inf(n,1);
    [ri,ci]=find(cross); ri=ri(:); ci=ci(:);
    lo=reshape(grid(ci),[],1); hi=reshape(grid(ci+1),[],1);
    if ~isempty(ri)
        flo=reshape(f(sub2ind(size(f),ri,ci)),[],1);
        for iteration=1:48
            mid=(lo+hi)/2;
            fm=(bx(ri)+ax(ri).*mid).*sin(mid)-(bz(ri)+az(ri).*mid).*cos(mid)-target(ri);
            same=flo.*fm>0; lo(same)=mid(same); flo(same)=fm(same); hi(~same)=mid(~same);
        end
        candidate=(lo+hi)/2;
        for j=1:numel(ri)
            if abs(candidate(j)-a0)<distance(ri(j))
                root(ri(j))=candidate(j); distance(ri(j))=abs(candidate(j)-a0);
            end
        end
    end
    [ri,ci]=find(abs(f./target)<1e-12);
    for j=1:numel(ri)
        if abs(grid(ci(j))-a0)<distance(ri(j))
            root(ri(j))=grid(ci(j)); distance(ri(j))=abs(grid(ci(j))-a0);
        end
    end
    a=root; de=de0+dea.*a; cx=bx+ax.*a; cz=bz+az.*a;
    cl(:,k)=cx.*sin(a)-cz.*cos(a); cd(:,k)=-cx.*cos(a)-cz.*sin(a);
    ld(:,k)=cl(:,k)./cd(:,k); elev(:,k)=rad2deg(de); alpha(:,k)=rad2deg(a);
    cla=c(:,2).*sin(a)+cx.*cos(a)-c(:,5).*cos(a)+cz.*sin(a);
    sm(:,k)=-c(:,8)./cla; sm(cla<=cfg.criterion_tolerance,k)=NaN;
    lcdp(:,k)=c(:,14)-c(:,12).*c(:,15)./c(:,13);
    lcdp(abs(c(:,13))<=cfg.criterion_tolerance,k)=NaN;
    ratio=inertia(:,3)./inertia(:,1); ixz=inertia(:,5)./inertia(:,1);
    dyn(:,k)=c(:,14).*cos(a)-ratio.*c(:,12).*sin(a);
    tensor(:,k)=c(:,14).*(cos(a)+ixz.*sin(a))-c(:,12).*(ratio.*sin(a)+ixz.*cos(a));
    thrust(:,k)=data.q(k)*Y(:,4).*cd(:,k)./cos(a);
end
ratio=ld./reference;
violation=sum(max(0,abs(elev)/cfg.control_limit_deg-1),2) ...
    +sum(max(0,(cfg.static_margin_min(:)'-sm)/.1),2) ...
    +sum(max(0,(cfg.criterion_tolerance-dyn)/.1),2) ...
    +sum(max(0,(cfg.criterion_tolerance-lcdp(:,1:2))/.1),2) ...
    +sum(max(0,cfg.ld_ratio_min-ratio),2);
valid=spd & all(isfinite([ld,elev,sm,dyn,lcdp(:,1:2)]),2) ...
    & all(cl>0 & cd>0 & thrust>=0,2) & all(Y(:,[1 4 5 6])>0,2);
violation(~valid)=1e6;
ka=ratio*cfg.weights(:); peak=max(abs(elev),[],2); ka(~valid)=-1e6; peak(~valid)=1e6;
out=struct('KA',ka,'peak',peak,'V',violation,'LD',ld,'elevator',elev,'alpha',alpha, ...
    'SM',sm,'LCDP',lcdp,'dynamic',dyn,'dynamic_tensor',tensor,'CL',cl,'CD',cd, ...
    'thrust',thrust,'mass',mass,'cg_x',Y(:,2)+dx,'inertia',inertia,'valid',valid);
end
