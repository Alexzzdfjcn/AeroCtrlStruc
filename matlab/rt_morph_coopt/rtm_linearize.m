function model = rtm_linearize(P,trim)
%RT_LINEARIZE Step-halving checked eight-state augmented model.
[A,B]=jacobian(1e-5); [Ah,Bh]=jacobian(.5e-5);
err=norm([A-Ah B-Bh],'fro')/max(1,norm([Ah Bh],'fro')); assert(err<1e-6);
C=zeros(2,6); C(1,1)=1; C(2,6)=1;
A8=[A zeros(6,2);-C zeros(2)]; B8=[B;zeros(2,3)];
sx=deg2rad([2;5;10;10;10;5;2;5]); su=deg2rad([15;10;15]); D=diag(sx); E=diag(su);
wn=2*pi*20; Ao=zeros(14); Bc=zeros(14,3); Ao(1:8,1:8)=A8;
for j=1:3
    ix=8+2*j-1; Ao(1:6,ix)=B(:,j); Ao(ix:ix+1,ix:ix+1)=[0 1;-wn^2 -1.4*wn]; Bc(ix+1,j)=wn^2;
end
model=struct('A',A,'B',B,'An',D\A8*D,'Bn',D\B8*E,'D',D,'E',E,'Ao',Ao,'Bc',Bc,'jacobian_error',err);
assert(rank(ctrb(model.An,model.Bn))==8,'RT:Controllability','Uncontrollable three-input pair.');

    function [Ao,Bo]=jacobian(h)
        Ao=zeros(6); Bo=zeros(6,3);
        for i=1:6
            e=zeros(6,1); e(i)=h;
            Ao(:,i)=(rtm_rhs(trim.x+e,trim.u,P)-rtm_rhs(trim.x-e,trim.u,P))/(2*h);
        end
        for i=1:3
            e=zeros(3,1); e(i)=h;
            Bo(:,i)=(rtm_rhs(trim.x,trim.u+e,P)-rtm_rhs(trim.x,trim.u-e,P))/(2*h);
        end
    end
end
