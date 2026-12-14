function o = morph_ch3_options(options)
%MORPH_CH3_OPTIONS run_morph_ch3_coopt 的完整参数、默认值与使用说明。
% options 为标量结构体；全部字段可省略，未知字段报错。无别名、重复参数或菜单。
% 路径：字符向量/标量字符串，默认绝对路径；相对路径基于 project_dir：
% project_dir: E:/Project/PanxDissertation/AeroCtrlStruc
% cbaero_csv: ModelDesign/Aerodynamic_calculation/MA37B_Morph_DOE_61/
%   results_analysis/morph_doe_61_cbaero_coefficients.csv
% mass_csv: same directory/morph_doe_61_mass_inertia.csv
% fluent_csv: ModelDesign/Aerodynamic_calculation/MA37B_Morph_DOE_Fluent_5Mach_6states/
%   results_analysis/MA37B_Morph_DOE_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv
% output_dir: 默认 project_dir/output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis。
% x_ns_m: 有限实double标量，BASIC米，默认7.35，范围[5.5,11.5]。
% expected_bare_mass_kg: 实double标量，默认NaN；有限时核对裸质量，误差<1e-5kg。
% baseline_thickness_mm: 1x4正有限实double行向量，默认[6 5 14 4]，顺序wi/wo/tail/wr。
%   wr为主翼内部梁/肋腹板（PID 13000009、13000010），其余依次为内翼、外翼、尾翼。
% reference_ld_mat: 含1x5正有限reference向量的MAT路径，默认
%   output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat。
% x_b_star_file: 可选采用点JSON路径，默认''，表示自动/历史来源，仅作登记。
% smoke_mode: logical 标量，默认false；true仅改变下列尚未显式设置的默认值。
% pf_max_candidates: 正整数double，默认120（冒烟12），固定联合代表候选配额。
% pm_max_candidates_per_mach: 正整数double，默认120（冒烟15），每Ma变构候选配额。
%   强制离散池、顺序法和固定策略候选可能使实际总数超过配额；同点缓存复用。
% refine_rounds: 非负整数double，默认2（冒烟1），联合前沿连续局部精搜轮数。
% static_pool_size: 正整数double，默认10000（冒烟256），确定性Halton空间填充点数。
% static_local_starts: 正整数double，默认4（冒烟2），纯气动局部搜索起点数。
% static_local_steps: 正整数double，默认18（冒烟6），每起点有界模式搜索轮数。
% joint_refine_seeds: 正整数double，默认3（冒烟1），每轮前沿局部精搜起点数。
% verbose: logical 标量，默认true，输出各阶段进展与耗时。
% 不使用环境变量、随机状态、外部求解器、Optimization/Statistics/Parallel工具箱。
% 有Control System Toolbox时复用原LQI线性化、CARE和allmargin；否则使用基础矩阵
% 后备实现（直接求频域交叉根并检查残差；与allmargin近似值的核对尺度1e-2）。
% 主路径仍保留与原引擎1e-12的回归尺度；后备核对不放宽该回归要求。
% 固定值：Ma=[.6 1.4 4 8 12]、每Ma18目标、12拟合/4验证ID、4000kg非结构质量。
% 裸质量读取mass_csv，61行质量差<1e-6kg；x_m边界[-40 0 -25;40 2500 30]，
% 单位依次deg/mm/deg。约束阈值与73评次预算不通过options开放。
% referenceLD来自reference_ld_mat/reference；rho/a/V只读来自
% knee_backsubstitution_results.mat中Native_Fluent_exact_structure记录。
% 项目配置为 project_config_rigid_r1_closed_loop.json，随后仅覆盖动态限幅40/20deg、
% 60deg/s；时长15s、其余配置继承原文件，静态配平升降舵硬约束仍为20deg。
% 冒烟与正式运行的每工况控制预算均为49粗搜+24对数局部评次，保持15s仿真。
% xc=[attitude integral input]边界[.001 .0625 .004]至[16 4096 256]；
% 初始网格[.004 .25 4]×[.25 4 64 1024]×[.015625 .0625 .25 4]另加[1 1 1]。
% 两起点、log(2)初始步宽，各轴按1/2/3/1/2/3次序搜索，共6轮24评次。
% R1同时要求原裕度、稳定、有限、有界、无饱和及飞行品质：俯仰90%上升时间≤3s，
% 俯仰超调≤15%，8s保持终点俯仰误差≤5%、滚转到达率≥85%。指标仅按整数时间步计算。
% 纯MATLAB后备的小矩阵积分用单计算线程降低开销，返回/异常时恢复调用前设置。
% 投影RK4默认优先使用C99 MEX：源码嵌在morph_ch3_rk4_source.m，首次调用按
% SHA-256源码哈希缓存于tempdir/morph_ch3_rk4_mex/<hash>，以mex -silent -O编译。
% 编译期间工作目录也切换至该缓存目录并恢复，仓库内不生成.c/.obj/.mexw64等产物。
% MSVC支持时采用/openmp，独立轨迹列最多8线程；不依赖Parallel Computing Toolbox。
% 无C编译器、编译或加载失败时无提示回退至纯MATLAB；数值模型、15s时长及预算一致。
% summary.rk4_backend报告MEX_C_TEMPDIR或PURE_MATLAB_FALLBACK，并记录OpenMP状态。
% morph_ch3_batch_simulate第5项可给12状态初值，第6项为核验专用实现选择：
% 'auto'默认，'matlab'强制后备，'mex'优先MEX，'mex_serial'优先单线程MEX；
% 所有MEX选择均在不可用时回退，第三输出报告实际后端。本入口options不新增后端参数。
% 所有5Ma均参与计算，不支持单Ma筛选、只提取、线程设置、失败自动重试或外部求解。
% output_dir同名文件更新，不清理其他文件、不归档、不从旧结果续算；需复算时重调用。
% CSV/JSON为UTF-8，CSV浮点数用17位有效数字往返；MAT保存模型、候选ID和控制评次。
% 文件说明.txt解释具体产物，
% 任务说明.txt在父级任务目录（自定义临时输出则在该目录）解释来源、顺序和状态。
% 不可行性逐项导出；无可行联合策略时JSON状态明确记录，不冒充物理验证成功。
% 输入/写出等错误抛出异常，MATLAB -batch退出码非零；正常返回summary。
% 临时目录冒烟示例：
% o=struct('smoke_mode',true,'output_dir',tempname); run_morph_ch3_coopt(o);
% 正式计算（验收后另行执行）：run_morph_ch3_coopt(struct());
% 仅自测：verify_morph_ch3_coopt；只读源数据，所有测试结果进入tempdir。
% 15个标准产物：multifidelity_stage1_metrics.csv、multifidelity_stage2_metrics.csv、
% multifidelity_61_corrected_aero.csv、holdout_4pt_aero_comparison.csv、
% holdout_4pt_closedloop_comparison.csv、pareto_PF_joint.csv、pareto_PM_per_mach.csv、
% pareto_PM_joint.csv、strategy_comparison_summary.csv、strategy_per_mach_details.csv、
% contribution_decomposition.csv、selected_trajectories.csv、backsubstitution_candidates.csv、
% chapter3_coopt_results.mat、chapter3_coopt_summary.json。
% 回代清单新增is_representative_strategy、used_by_strategies、used_at_machs：
% 代表策略实际采用的构型排前；未被代表解采用的点标作Pareto_front_only。
% 代表行的Ma仅列代表策略实际使用处，前沿储备行的Ma列其前沿使用处，均用分号分隔。
if nargin==0, options=struct(); end
assert(isstruct(options) && isscalar(options),'MorphCh3:Options','Expected a scalar options struct.');
root='E:/Project/PanxDissertation/AeroCtrlStruc';
data='E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation';
o=struct('project_dir',root,'cbaero_csv',[data '/MA37B_Morph_DOE_61/results_analysis/morph_doe_61_cbaero_coefficients.csv'], ...
    'mass_csv',[data '/MA37B_Morph_DOE_61/results_analysis/morph_doe_61_mass_inertia.csv'], ...
    'fluent_csv',[data '/MA37B_Morph_DOE_Fluent_5Mach_6states/results_analysis/MA37B_Morph_DOE_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv'], ...
    'output_dir','','x_ns_m',7.35,'expected_bare_mass_kg',NaN,'baseline_thickness_mm',[6 5 14 4], ...
    'reference_ld_mat','output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat', ...
    'x_b_star_file','','smoke_mode',false,'pf_max_candidates',120, ...
    'pm_max_candidates_per_mach',120,'refine_rounds',2,'static_pool_size',10000, ...
    'static_local_starts',4,'static_local_steps',18,'joint_refine_seeds',3,'verbose',true);
names=fieldnames(options);
assert(all(ismember(names,fieldnames(o))),'MorphCh3:UnknownOption','Unknown option field. See help morph_ch3_options.');
for j=1:numel(names), o.(names{j})=options.(names{j}); end
validateattributes(o.smoke_mode,{'logical'},{'scalar'});
validateattributes(o.verbose,{'logical'},{'scalar'});
if o.smoke_mode
    keys={'pf_max_candidates','pm_max_candidates_per_mach','refine_rounds','static_pool_size', ...
        'static_local_starts','static_local_steps','joint_refine_seeds'};
    values=[12 15 1 256 2 6 1];
    for j=1:numel(keys)
        if ~isfield(options,keys{j}), o.(keys{j})=values(j); end
    end
end
keys={'pf_max_candidates','pm_max_candidates_per_mach','static_pool_size', ...
    'static_local_starts','static_local_steps','joint_refine_seeds'};
for j=1:numel(keys), validateattributes(o.(keys{j}),{'double'},{'scalar','integer','positive','finite'}); end
validateattributes(o.refine_rounds,{'double'},{'scalar','integer','nonnegative','finite'});
assert(isa(o.x_ns_m,'double') && isreal(o.x_ns_m) && isscalar(o.x_ns_m) && ...
    isfinite(o.x_ns_m) && o.x_ns_m>=5.5 && o.x_ns_m<=11.5, ...
    'MorphCh3:InvalidXns','x_ns_m must be a finite double scalar in [5.5,11.5] m.');
validateattributes(o.expected_bare_mass_kg,{'double'},{'scalar','real'});
assert(isnan(o.expected_bare_mass_kg) || (isfinite(o.expected_bare_mass_kg) && o.expected_bare_mass_kg>0), ...
    'MorphCh3:Mass','Expected mass must be positive finite or NaN.');
validateattributes(o.baseline_thickness_mm,{'double'},{'size',[1 4],'real','positive','finite'});
keys={'project_dir','cbaero_csv','mass_csv','fluent_csv','output_dir','reference_ld_mat','x_b_star_file'};
for j=1:numel(keys)
    value=o.(keys{j}); assert(ischar(value) || (isstring(value) && isscalar(value)));
    o.(keys{j})=char(value);
end
if isempty(o.output_dir), o.output_dir=fullfile(o.project_dir,'output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis'); end
assert(endsWith(lower(o.reference_ld_mat),'.mat'),'MorphCh3:Reference','reference_ld_mat must name a MAT file.');
for j=2:numel(keys)
    key=keys{j}; value=o.(key);
    if isempty(value), continue; end
    if isempty(regexp(value,'^([A-Za-z]:[/\\]|[/\\])','once')), o.(key)=fullfile(o.project_dir,value); end
end
end
