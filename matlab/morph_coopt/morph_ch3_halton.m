function u = morph_ch3_halton(n,offset)
%MORPH_CH3_HALTON Deterministic three-dimensional space filling, no toolbox.
if nargin<2, offset=0; end
validateattributes(n,{'double'},{'scalar','integer','nonnegative'});
u=zeros(n,3); primes=[2 3 5];
for j=1:3
    index=(offset+(1:n))'; fraction=1/primes(j);
    while any(index>0)
        u(:,j)=u(:,j)+fraction*mod(index,primes(j)); index=floor(index/primes(j)); fraction=fraction/primes(j);
    end
end
u=2*u-1;
end
