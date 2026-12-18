function scan = ch5_rt_scan_pressure(builder, options)
%CH5_RT_SCAN_PRESSURE Fixed-Mach q scan; callback returns open/closed growth rates.
arguments
    builder (1,1) function_handle
    options.Refine (1,1) logical = false
    options.MaxRatio (1,1) double {mustBeGreaterThanOrEqual(options.MaxRatio,1.44)} = 4
    options.Tolerance (1,1) double {mustBePositive} = .001
end
ratios = [1 1.44];
values = zeros(2,2);
for j = 1:2
    values(j,:) = builder(ratios(j));
end
assert(all(isfinite(values),'all'));
lower = [NaN NaN];
upper = [NaN NaN];
for channel = 1:2
    if values(1,channel) >= 0
        lower(channel) = 0;
        upper(channel) = 1;
        continue
    end
    lower(channel) = 1;
    if values(2,channel) < 0
        lower(channel) = 1.44;
    else
        upper(channel) = 1.44;
    end
    if options.Refine
        if isnan(upper(channel))
            last = builder(options.MaxRatio);
            if last(channel) < 0
                lower(channel) = options.MaxRatio;
                continue
            end
            upper(channel) = options.MaxRatio;
        end
        while upper(channel)-lower(channel) > options.Tolerance
            middle = (upper(channel)+lower(channel))/2;
            test = builder(middle);
            if test(channel) < 0
                lower(channel) = middle;
            else
                upper(channel) = middle;
            end
        end
    end
end
scan = struct('ratios',ratios,'growth_per_s',values,'qF_lower_ratio',lower, ...
    'qF_upper_ratio',upper,'pass_1p44',all(values < 0,'all'), ...
    'root_identity_requirement',"Builder must retain elastic MAC branches; rigid real roots are separate.");
end
