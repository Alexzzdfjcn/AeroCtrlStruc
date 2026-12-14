function [summaries,history,backend] = morph_ch3_batch_simulate(P,trim,designs,cfg,initial,implementation)
%MORPH_CH3_BATCH_SIMULATE 自动选择临时目录MEX，失败时采用纯MATLAB投影RK4。
% 前四项与原引擎相同；initial可省略/为空，或为12x1 double初态（顺序与history相同）。
% implementation为核验接口：'auto'默认、'matlab'强制后备、'mex'优先MEX、
% 'mex_serial'优先同一MEX的单线程路径。无编译器/编译失败均自动回退。
% 第三输出backend报告实际路径；显式'mex'测试须检查该输出，不能将回退记为MEX通过。
% 前17项摘要与原引擎相同；另含rise_time_90_s、overshoot_pct、hold_end_deg。
% 新指标按整数时间步在线计算；仅请求摘要时不分配完整时程。构建机制见morph_ch3_options。
if nargin<5 || isempty(initial), initial=[trim.x;trim.elevator;0;trim.aileron;0;0;0]; end
if nargin<6, implementation="auto"; end
implementation=string(implementation);
assert(isscalar(implementation) && ismember(implementation,["auto","matlab","mex","mex_serial"]));
validateattributes(initial,{'double'},{'real','numel',12});
steps=round(cfg.duration_s/cfg.dt_s);
assert(abs(steps*cfg.dt_s-cfg.duration_s)<1e-10,'Unpowered:TimeGrid','Nonintegral time grid.');
kernel=[];
if implementation~="matlab", kernel=morph_ch3_rk4_mex; end
backend="PURE_MATLAB_FALLBACK";
if isempty(kernel)
    if nargout>1
        [summaries,history]=morph_ch3_matlab_simulate(P,trim,designs,cfg,initial);
    else
        summaries=morph_ch3_matlab_simulate(P,trim,designs,cfg,initial); history=[];
    end
    return
end
n=numel(designs); gains=zeros(2,8,n);
for j=1:n, gains(:,:,j)=designs{j}.K; end
wn=2*pi*cfg.actuator_frequency_hz;
limits=deg2rad([cfg.elevator_position_limit_deg cfg.aileron_position_limit_deg cfg.actuator_rate_limit_deg_s]);
constants=[P.mass P.g P.nz P.speed0 .5*P.rho*P.speed0^2 wn^2 2*cfg.actuator_damping*wn ...
    limits cfg.dt_s cfg.duration_s deg2rad([cfg.pitch_command_deg cfg.roll_command_deg]) ...
    cfg.command_times_s(:)' deg2rad([85 45 85]) double(P.negativeSecantAvailable) rad2deg(1) deg2rad(15)];
threads=0; if implementation=="mex_serial", threads=1; end
inputs={constants,P.C0,P.angleGain,P.controlGain,P.elevatorNegativeGain,P.Ibody,P.Ibody\eye(3), ...
    P.forceScale,P.momentScale,P.armBody,[trim.x;trim.u],gains,initial(:),threads};
if nargout>1, [values,history]=kernel(inputs{:});
else, values=kernel(inputs{:}); history=[]; end
names={'J_active','elevator_peak_deg','elevator_rate_peak_deg_s','aileron_peak_deg','aileron_rate_peak_deg_s', ...
    'elevator_min_deg','elevator_max_deg','alpha_min_deg','alpha_max_deg','beta_peak_deg','phi_peak_deg', ...
    'finite','bounded','no_saturation','crossed_zero_elevator','negative_secant_extrapolated','elevator_in_sample_interval', ...
    'rise_time_90_s','overshoot_pct','hold_end_deg'};
cells=num2cell(values); cells(:,12:17)=num2cell(logical(values(:,12:17)));
summaries=cell2struct(cells,names,2); backend="MEX_C_TEMPDIR";
end
