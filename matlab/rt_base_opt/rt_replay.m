function result = rt_replay(Y,xns,cy,data,reference)
%RT_REPLAY Independent scalar tensor/cross-product trim and fzero replay.
T=diag([-1 1 -1]); bare=[Y(2);cy;Y(3)]; mass=Y(1)+4000;
cg=(Y(1)*bare+4000*[xns;0;0])/mass;
arm=T*(bare-cg); ld=zeros(1,5); elev=ld;
for k=1:5
    c=Y(12+(k-1)*21+(1:21));
    A=[c(1) c(4) 0 c(10) 0 c(16);0 0 c(7) 0 c(13) c(17); ...
        c(2) c(5) 0 c(11) 0 c(18);0 0 c(8) 0 c(14) c(19); ...
        c(3) c(6) 0 c(12) 0 c(20);0 0 c(9) 0 c(15) c(21)];
    even=A(:,6); even([2 4 6])=0; A([1 3 5],6)=0;
    for j=1:6
        A(4:6,j)=A(4:6,j)+cross(arm,A(1:3,j))./[Y(6);Y(5);Y(6)];
    end
    even(4:6)=even(4:6)+cross(arm,even(1:3))./[Y(6);Y(5);Y(6)];
    target=data.nz(k)*mass*9.80665/(data.q(k)*Y(4));
    grid=deg2rad(-30:.25:70); values=arrayfun(@balance,grid); ix=find(values(1:end-1).*values(2:end)<=0);
    assert(~isempty(ix)); roots=zeros(size(ix));
    for j=1:numel(ix), roots(j)=fzero(@balance,grid(ix(j):ix(j)+1),optimset('TolX',eps)); end
    [~,j]=min(abs(roots-data.alpha(k))); alpha=roots(j);
    [~,controls,coeff]=balance(alpha); elev(k)=rad2deg(controls(1));
    CL=coeff(1)*sin(alpha)-coeff(3)*cos(alpha); CD=-coeff(1)*cos(alpha)-coeff(3)*sin(alpha);
    ld(k)=CL/CD;
end
result=struct('KA',mean(ld./reference),'peak',max(abs(elev)),'LD',ld);

    function [value,u,c]=balance(a)
        base=A(:,1)+A(:,2)*(a-data.alpha(k)); u=-A(4:6,4:6)\base(4:6);
        for iteration=1:4
            c=base+A(:,4:6)*u+even*(u(3)^2/deg2rad(15));
            jac=A(4:6,4:6); jac(:,3)=jac(:,3)+even(4:6)*(2*u(3)/deg2rad(15));
            u=u-jac\c(4:6);
        end
        c=base+A(:,4:6)*u+even*(u(3)^2/deg2rad(15)); value=c(1)*sin(a)-c(3)*cos(a)-target;
    end
end
