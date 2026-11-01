function gust = ase_dryden_vertical(velocity, lengthScale, intensity)
%ASE_DRYDEN_VERTICAL Vertical Dryden spectral shape with unit Ito white noise.
% Q=1 and the filter is normalized to stationary RMS=intensity (m/s).
% L must use the same selected Dryden convention as the supplied physical data.
assert(all(isfinite([velocity,lengthScale,intensity])) && velocity>0 && ...
    lengthScale>0 && intensity>=0,'ASE:DrydenParameters','Use V>0, L>0, sigma>=0 in SI.');
t = lengthScale/velocity;
shape = ss(tf([sqrt(3)*t 1],[t*t 2*t 1]));
[A,B,C,D] = ssdata(shape); P = lyap(A,B*B');
C = C*intensity/sqrt(C*P*C');
gust = struct('filter',ss(A,B,C,D),'Q',1,'velocity',velocity, ...
    'lengthScale',lengthScale,'intensity',intensity,'whiteNoiseConvention',"UNIT_TWO_SIDED_ITO_INTENSITY");
end
