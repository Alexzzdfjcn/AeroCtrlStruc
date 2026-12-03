function F = ase5_control_filter()
%ASE5_CONTROL_FILTER Nominal-point spillover filter; parameters are assumptions.
% Two prescribed notch bands came from the failed full ASE loop, and the
% aileron-only notch suppresses the remaining 10.92 Hz crossing. No notch is
% automatically placed at every structural frequency.
wc=2*pi*10;
lowpass=tf(wc^4,conv([1 2*sin(pi/8)*wc wc^2],[1 2*cos(pi/8)*wc wc^2]));
common=lowpass*notch(13.6,.01,.5)*notch(24.04,.002,.2);
pitch=common*lead(.8,1.5);
aileron=.38*common*notch(10.92,.002,.15)*notch(35.87,.002,.05)*lead(2.2,4);
F=append(ss(pitch),ss(aileron),ss(1));
end

function N=notch(f,zetaZero,zetaPole)
w=2*pi*f;N=tf([1 2*zetaZero*w w^2],[1 2*zetaPole*w w^2]);
end

function H=lead(f,ratio)
w=2*pi*f;H=tf([sqrt(ratio)/w 1],[1/(sqrt(ratio)*w) 1]);
end
