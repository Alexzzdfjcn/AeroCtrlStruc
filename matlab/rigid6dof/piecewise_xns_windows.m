function T=piecewise_xns_windows(A,field,label)
%PIECEWISE_XNS_WINDOWS Sampled feasible runs and their outside brackets.
mask=A.(field); change=diff([false;mask;false]); starts=find(change==1); stops=find(change==-1)-1;
T=table('Size',[numel(starts) 6],'VariableTypes',{'string','double','double','double','double','double'}, ...
    'VariableNames',{'window_type','sampled_start_x_ns_m','sampled_end_x_ns_m', ...
    'lower_outside_x_ns_m','upper_outside_x_ns_m','sampled_points'});
for j=1:numel(starts)
    first=starts(j); last=stops(j); lower=NaN; upper=NaN;
    if first>1, lower=A.x_ns_m(first-1); end
    if last<height(A), upper=A.x_ns_m(last+1); end
    T(j,:)={label,A.x_ns_m(first),A.x_ns_m(last),lower,upper,last-first+1};
end
end
