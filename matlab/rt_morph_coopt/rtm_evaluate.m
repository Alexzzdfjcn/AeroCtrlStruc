function out = rtm_evaluate(Y,xns,data,reference,cy)
%RT_EVALUATE Batch unpowered trim and all fixed-geometry hard constraints.
n=size(Y,1); xns=xns+zeros(n,1); cy=cy+zeros(n,1);
[mass,cg,inertia,spd]=rtm_mass(Y,xns,cy); delta=cg-[Y(:,2),cy,Y(:,3)];
ld=nan(n,5); elev=ld; alpha=ld; sm=ld; dyn=ld; lcdp=ld; determinant=ld; cl=ld; cd=ld;
aileron=ld; rudder=ld; liftResidual=ld;
for k=1:5
    c=Y(:,12+(k-1)*21+(1:21)); [A,even]=rtm_aero(c,Y,delta);
    % Eliminate lateral controls using exact Cl=Cn=0, retaining dr forces.
    det=A(:,4,5).*A(:,6,6)-A(:,4,6).*A(:,6,5); determinant(:,k)=det;
    da=zeros(n,3); dr=da;
    for j=1:3
        col=[1 2 4]; col=col(j);
        da(:,j)=(-A(:,4,col).*A(:,6,6)+A(:,4,6).*A(:,6,col))./det;
        dr(:,j)=(-A(:,4,5).*A(:,6,col)+A(:,4,col).*A(:,6,5))./det;
    end
    E=zeros(n,3,3);
    for j=1:3
        col=[1 2 4]; col=col(j);
        E(:,:,j)=reshape(A(:,[1 3 5],col),n,3)+reshape(A(:,[1 3 5],5),n,3).*da(:,j) ...
            +reshape(A(:,[1 3 5],6),n,3).*dr(:,j);
    end
    a0=data.alpha(k); de0=-(E(:,3,1)-E(:,3,2)*a0)./E(:,3,3); dea=-E(:,3,2)./E(:,3,3);
    bx=E(:,1,1)-E(:,1,2)*a0+E(:,1,3).*de0; ax=E(:,1,2)+E(:,1,3).*dea;
    bz=E(:,2,1)-E(:,2,2)*a0+E(:,2,3).*de0; az=E(:,2,2)+E(:,2,3).*dea;
    target=data.nz(k)*mass*9.80665./(data.q(k)*Y(:,4));
    grid=deg2rad(-30:.25:70); f=(bx+ax.*grid).*sin(grid)-(bz+az.*grid).*cos(grid)-target;
    [ri,ci]=find(f(:,1:end-1).*f(:,2:end)<=0); ri=ri(:); ci=ci(:);
    lo=reshape(grid(ci),[],1); hi=reshape(grid(ci+1),[],1); flo=f(sub2ind(size(f),ri,ci));
    for iteration=1:48
        mid=(lo+hi)/2; fm=(bx(ri)+ax(ri).*mid).*sin(mid)-(bz(ri)+az(ri).*mid).*cos(mid)-target(ri);
        same=flo.*fm>0; lo(same)=mid(same); flo(same)=fm(same); hi(~same)=mid(~same);
    end
    root=nan(n,1); distance=inf(n,1); candidates=(lo+hi)/2;
    for j=1:numel(ri)
        if abs(candidates(j)-a0)<distance(ri(j)), root(ri(j))=candidates(j); distance(ri(j))=abs(candidates(j)-a0); end
    end
    a=root; de=de0+dea.*a;
    daTrim=da(:,1)+da(:,2).*(a-a0)+da(:,3).*de;
    drTrim=dr(:,1)+dr(:,2).*(a-a0)+dr(:,3).*de;
    [a,de,daTrim,drTrim,C]=refineTrim(A,even,a,de,daTrim,drTrim,a0,target);
    cx=C(:,1); cz=C(:,3);
    cl(:,k)=cx.*sin(a)-cz.*cos(a); cd(:,k)=-cx.*cos(a)-cz.*sin(a);
    ld(:,k)=cl(:,k)./cd(:,k); elev(:,k)=rad2deg(de); alpha(:,k)=rad2deg(a);
    aileron(:,k)=daTrim; rudder(:,k)=drTrim;
    drGain=reshape(A(:,:,6),n,6)+even.*(2*drTrim/deg2rad(15));
    determinant(:,k)=A(:,4,5).*drGain(:,6)-drGain(:,4).*A(:,6,5);
    cla=A(:,1,2).*sin(a)+cx.*cos(a)-A(:,3,2).*cos(a)+cz.*sin(a);
    sm(:,k)=-A(:,5,2)./cla;
    dyn(:,k)=A(:,6,3).*cos(a)-inertia(:,3)./inertia(:,1).*A(:,4,3).*sin(a);
    lcdp(:,k)=A(:,6,3)-A(:,4,3).*A(:,6,5)./A(:,4,5);
    liftResidual(:,k)=cl(:,k)./target-1;
end

ratio=ld./reference; smMin=[-.15 .02 .02 .02 0]; tol=1e-10;
V=sum(max(0,abs(elev)/20-1),2)+sum(max(0,(smMin-sm)/.1),2) ...
    +sum(max(0,.95-ratio),2)+sum(max(0,(tol-dyn)/.1),2) ...
    +sum(max(0,(tol-lcdp(:,1:2))/.1),2)+sum(max(0,(tol-determinant)/.001),2);
valid=spd & all(isfinite([ld elev sm dyn lcdp determinant]),2) & all(cl>0 & cd>0,2) ...
    & all(Y(:,[1 4 5 6])>0,2);
V(~valid)=1e6; KA=mean(ratio,2); peak=max(abs(elev),[],2);
KA(~valid)=-1e6; peak(~valid)=1e6;
out=struct('KA',KA,'peak',peak,'V',V,'LD',ld,'ratio',ratio,'elevator',elev,'alpha',alpha, ...
    'SM',sm,'dynamic',dyn,'LCDP',lcdp,'detLN',determinant,'CL',cl,'CD',cd, ...
    'mass',mass,'cg',cg,'inertia',inertia,'valid',valid,'aileron',aileron,'rudder',rudder,'lift_residual',liftResidual);
end

function [a,de,da,dr,C] = refineTrim(A,even,a,de,da,dr,a0,target)
indices=find(all(isfinite([a de da dr]),2));
for iteration=1:4
    C=reshape(A(:,:,1),[],6)+reshape(A(:,:,2),[],6).*(a-a0) ...
        +reshape(A(:,:,4),[],6).*de+reshape(A(:,:,5),[],6).*da ...
        +reshape(A(:,:,6),[],6).*dr+even.*(dr.^2/deg2rad(15));
    residual=[C(:,1).*sin(a)-C(:,3).*cos(a)-target,C(:,4:6)];
    jac=zeros(numel(a),4,4); columns=[2 4 5 6];
    for j=1:4
        gain=reshape(A(:,:,columns(j)),[],6);
        if j==4, gain=gain+even.*(2*dr/deg2rad(15)); end
        jac(:,1,j)=gain(:,1).*sin(a)-gain(:,3).*cos(a);
        if j==1, jac(:,1,j)=jac(:,1,j)+C(:,1).*cos(a)+C(:,3).*sin(a); end
        jac(:,2:4,j)=reshape(gain(:,4:6),[],3,1);
    end
    step=pagemldivide(permute(jac(indices,:,:),[2 3 1]),permute(residual(indices,:),[2 3 1]));
    step=reshape(permute(step,[3 1 2]),numel(indices),4);
    a(indices)=a(indices)-step(:,1); de(indices)=de(indices)-step(:,2);
    da(indices)=da(indices)-step(:,3); dr(indices)=dr(indices)-step(:,4);
end
C=reshape(A(:,:,1),[],6)+reshape(A(:,:,2),[],6).*(a-a0) ...
    +reshape(A(:,:,4),[],6).*de+reshape(A(:,:,5),[],6).*da ...
    +reshape(A(:,:,6),[],6).*dr+even.*(dr.^2/deg2rad(15));
end
