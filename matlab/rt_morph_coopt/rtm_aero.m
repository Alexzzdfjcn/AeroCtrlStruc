function [A,even] = rtm_aero(c,Y,delta)
%RT_AERO Full FRD reference/alpha/beta/de/da/dr coefficient transfer.
n=size(c,1); A=zeros(n,6,6);
A(:,1,[1 2 4 6])=reshape(c(:,[1 4 10 16]),n,1,4);
A(:,2,[3 5 6])=reshape(c(:,[7 13 17]),n,1,3);
A(:,3,[1 2 4 6])=reshape(c(:,[2 5 11 18]),n,1,4);
A(:,4,[3 5 6])=reshape(c(:,[8 14 19]),n,1,3);
A(:,5,[1 2 4 6])=reshape(c(:,[3 6 12 20]),n,1,4);
A(:,6,[3 5 6])=reshape(c(:,[9 15 21]),n,1,3);
even=zeros(n,6); even(:,[1 3 5])=c(:,[16 18 20]);
A(:,[1 3 5],6)=0;
% T*(old-new)=[dx,-dy,dz]; every force component contributes to r cross F.
arm=delta.*[1 -1 1];
for j=1:6
    A(:,4,j)=A(:,4,j)+(arm(:,2).*A(:,3,j)-arm(:,3).*A(:,2,j))./Y(:,6);
    A(:,5,j)=A(:,5,j)+(arm(:,3).*A(:,1,j)-arm(:,1).*A(:,3,j))./Y(:,5);
    A(:,6,j)=A(:,6,j)+(arm(:,1).*A(:,2,j)-arm(:,2).*A(:,1,j))./Y(:,6);
end
even(:,4)=even(:,4)+(arm(:,2).*even(:,3)-arm(:,3).*even(:,2))./Y(:,6);
even(:,5)=even(:,5)+(arm(:,3).*even(:,1)-arm(:,1).*even(:,3))./Y(:,5);
even(:,6)=even(:,6)+(arm(:,1).*even(:,2)-arm(:,2).*even(:,1))./Y(:,6);
end
