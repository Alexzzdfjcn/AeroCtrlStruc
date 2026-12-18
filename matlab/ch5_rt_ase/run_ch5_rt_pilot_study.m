function result = run_ch5_rt_pilot_study(adapters, inherited, options)
%RUN_CH5_RT_PILOT_STUDY C1 rigid, C2 ASE inheritance, C3 weights, C4 weights/filter.
% adapters.evaluate(label,xc,filter,stage) uses the same hardware/inputs/budget.
arguments
    adapters
    inherited (1,8) double {mustBePositive} = ones(1,8)
    options.Budget (1,1) double {mustBeInteger,mustBePositive} = 48
end
if ischar(adapters) || isstring(adapters)
    result = run_ch5_rt_inheritance(string(adapters),Budget=options.Budget);
    return
end
assert(adapters.native_basis_valid && adapters.native_wrbm_valid, ...
    'Ch5RT:Readiness', 'Native modal and WRBM gates must pass before a physical pilot.');
C1 = adapters.evaluate("C1",inherited,[Inf Inf],3);
C2 = adapters.evaluate("C2",inherited,[Inf Inf],3);
C3 = ch5_rt_retune_xc(@(x,f,s) adapters.evaluate("C3",x,f,s),inherited, ...
    Budget=options.Budget,Filter=false);
C4 = ch5_rt_retune_xc(@(x,f,s) adapters.evaluate("C4",x,f,s),inherited, ...
    Budget=options.Budget,Filter=true);
result = struct('C1',C1,'C2',C2,'C3',C3,'C4',C4,'shared_hardware',adapters.shared_hardware, ...
    'fairness',"Identical hardware, Mach weights, gust inputs, control bounds and C3/C4 search budget");
end
