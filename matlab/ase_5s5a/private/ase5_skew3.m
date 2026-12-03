function A = ase5_skew3(v)
%ASE5_SKEW3 Cross-product matrix for a three-component column vector.
A=[0 -v(3) v(2);v(3) 0 -v(1);-v(2) v(1) 0];
end
