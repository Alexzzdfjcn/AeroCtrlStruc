function summary = run_morph_ch3_coopt(options)
%RUN_MORPH_CH3_COOPT 第3章R4-R7两级多保真与刚性变构—控制协同优化入口。
% 全部15项参数、类型/单位、默认值、范围及固定设置：help morph_ch3_options。
% 无参数直接进行正式计算，不显示菜单；仅自测用verify_morph_ch3_coopt。
% 临时目录冒烟计算示例：
% run_morph_ch3_coopt(struct('smoke_mode',true,'output_dir',tempname)).
if nargin==0, options=struct(); end
o=morph_ch3_options(options); started=tic;
if o.verbose, fprintf('MORPH_CH3 Loading read-only sources.\n'); end
data=morph_ch3_data(o); model=morph_ch3_fit(data);
if o.verbose, fprintf('MORPH_CH3 Surrogates fitted in %.2fs.\n',toc(started)); end
optimization=morph_ch3_optimize(model);
if o.verbose, fprintf('MORPH_CH3 Starting independent holdout evaluation.\n'); end
holdout=morph_ch3_holdout(model);
summary=morph_ch3_export(model,optimization,holdout,toc(started));
if o.verbose, fprintf('MORPH_CH3 %s -> %s\n',summary.status,o.output_dir); end
end
