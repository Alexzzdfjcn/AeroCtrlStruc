function value = rtm_command(t,profile)
%RTM_COMMAND Raised-cosine profile supplied by the caller.
assert(numel(profile)==6 && profile(2)<profile(3) && profile(3)<profile(4) ...
    && profile(4)<profile(5) && profile(5)<profile(6) && profile(1)==profile(6));
value=zeros(size(t)); rise=t>=profile(2) & t<profile(3);
hold=t>=profile(3) & t<profile(4); fall=t>=profile(4) & t<profile(5);
value(rise)=(1-cos(pi*(t(rise)-profile(2))/(profile(3)-profile(2))))/2;
value(hold)=1;
value(fall)=(1+cos(pi*(t(fall)-profile(4))/(profile(5)-profile(4))))/2;
end
