function fraction = rt_command(t)
%RT_COMMAND Fixed raised-cosine command and return at 1/1.5/8/8.5 seconds.
fraction=zeros(size(t)); rise=t>=1 & t<1.5; hold=t>=1.5 & t<8; fall=t>=8 & t<8.5;
fraction(rise)=(1-cos(pi*(t(rise)-1)/.5))/2; fraction(hold)=1;
fraction(fall)=(1+cos(pi*(t(fall)-8)/.5))/2;
end
