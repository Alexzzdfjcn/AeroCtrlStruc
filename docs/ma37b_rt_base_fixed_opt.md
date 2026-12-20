# 新版12区固定构型优化与三通道闭环优选

本工具以新版12区模型的305行低保真系数、61行精确结构质量及80行 Fluent 六状态系数为输入，完成第3章固定构型四维设计与三输入闭环优选。MATLAB负责融合、代理、优化和闭环评价；Python核对原始口径、生成五张300 DPI图、报告与交接 JSON。

## 运行环境与入口

正式计算已按本机 MATLAB R2026b、Control System Toolbox 和 Microsoft Visual C++ 2022 C 编译器设计。117个 Universal Kriging 模型复用仓库函数，PSO与NSGA-II在新包内实现；编译器用于系统临时目录中的C99/OpenMP积分内核，编译不可用时保留纯 MATLAB 积分路径。Python使用 `D:/anaconda3/envs/pyNastran/python.exe`，依赖已有 NumPy、pandas、SciPy、Matplotlib、Pillow、Shapely、pyNastran及仓库网格读取模块。

所有相对命令示例以仓库根目录为工作目录。程序不读取新增环境变量或外部配置文件；Python用标准PATH解析MATLAB命令。输入路径由脚本位置推导到相邻的 `ModelDesign/Aerodynamic_calculation`，不随当前工作目录改变。输出默认固定于 `output/MA37B_RT_Base_fixed_4d_optimization`。

```powershell
# 离线自测：临时目录，含完整15 s MATLAB/MEX一致性检查
& 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe' -batch "addpath('matlab/rt_base_opt'); verify_rt_base_fixed_opt;"

# 正式计算并生成五张图、报告、交接材料
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_base_fixed_opt.py --run-matlab --matlab 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe'

# 已有正式结果：只读校验计算结果并重新生成后处理材料
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_base_fixed_opt.py

# 只更新核验、报告与JSON，保留已有图版
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_base_fixed_opt.py --no-figures

# 指定待核验父级目录
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_base_fixed_opt.py --results-dir output/MA37B_RT_Base_fixed_4d_optimization

# 离线Python测试，不启动MATLAB或外部求解器
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 tests/run_tests.py --integration -k ma37b_rt_base_fixed_opt -v
```

## 完整可调参数

命令行不提供交互菜单。省略全部参数时，Python读取现有正式结果，重新核验并更新五张图、报告和JSON；不自动启动MATLAB。各参数均为可选单值或开关，没有短别名；重复单值参数时采用最后一次，重复开关仍为开启。

| 参数 | 类型与默认值 | 作用、取值与组合 |
|---|---|---|
| `-h`、`--help` | 帮助开关；默认关闭 | 显示解析器帮助，退出0，不读取数据。 |
| `--results-dir PATH` | 路径；默认任务专属父级输出目录 | 指定包含三个阶段目录与 `results_analysis` 的父级目录。相对路径以调用进程当前目录为基准。与 `--run-matlab` 合用时作为MATLAB输出目录，随后在相同位置后处理。 |
| `--run-matlab` | 布尔开关；默认关闭 | 先独立核对来源数据，再启动本机MATLAB批处理，正式计算后执行后处理。 |
| `--matlab EXE` | 字符串；默认 `matlab` | 供 `--run-matlab` 使用的可执行文件全路径或PATH命令；带空格路径需加引号。省略 `--run-matlab` 时不使用。 |
| `--smoke-mode` | 布尔开关；默认关闭 | 必须与 `--run-matlab` 合用，运行隔离临时目录中的离线自测；不覆盖正式结果、不生成采用交接材料，此模式不使用 `--results-dir` 或 `--no-figures`。 |
| `--no-figures` | 布尔开关；默认关闭 | 跳过图版绘制，其余正式数据核验、报告和JSON照常执行；已有图版保留。报告中的图引用保持固定文件名，首次绘图应省略此开关。 |

MATLAB正式入口为 `run_rt_base_fixed_opt(options)`；不传参数等同于空结构体。仅公开以下两个结构体字段，未知字段报错：

| 字段 | 类型、默认值 | 实际行为 |
|---|---|---|
| `output_dir` | 字符向量或字符串；默认任务专属输出目录 | 固定父级目录；相对路径以MATLAB当前目录为基准。重复正式运行更新同名阶段文件，不创建时间戳目录。 |
| `smoke_mode` | 逻辑标量；默认 `false` | 直接调用MATLAB入口时将搜索缩为种子11、种群8、1代，并缩小控制搜索及站位扫描；这类结果带冒烟标记，Python拒绝作为正式采用结果。常规离线检查使用 `verify_rt_base_fixed_opt`。 |

```matlab
addpath('matlab/rt_base_opt');
run_rt_base_fixed_opt;
run_rt_base_fixed_opt(struct('output_dir',fullfile(pwd,'output','MA37B_RT_Base_fixed_4d_optimization')));
verify_rt_base_fixed_opt;
```

仅修改控制搜索或飞行品质约束时，直接复用两个前置阶段，运行以下 MATLAB 代码；它与全流程入口调用同一个 `rt_selection`，不改写 Stage 1、Stage 2：

```matlab
addpath('matlab/rt_base_opt','matlab/rigid6dof','matlab/ma37b_multifidelity');
cfg=rt_options(struct);
saved=load(fullfile(cfg.output_dir,'stage2_4d_kriging','optimization.mat'));
previous=maxNumCompThreads(1);
result=rt_selection(saved.representatives,saved.front,saved.models,saved.data,saved.reference,cfg);
result.reference_ld=saved.reference;
result.smoke_mode=false;
result.solver_calls=0;
result.matlab_version=version;
writestruct(result,fullfile(cfg.output_dir,'results_analysis','matlab_summary.json'));
maxNumCompThreads(previous);
assert(result.status=="COMPLETED");
```

随后运行不带 `--run-matlab` 的 Python 命令，更新全部五张图与交接材料。上述分阶段代码固定使用正式15 s设置，输出目录仍由 `rt_options` 的默认值确定；若需要其他目录，可按已列出的 `output_dir` 字段传入。

```powershell
# 隔离自测，必须同时启用本地MATLAB运行
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_base_fixed_opt.py --run-matlab --smoke-mode --matlab 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe'
```

本研究的工况、种子、搜索预算、控制权重搜索规则、舵机与积分参数固定在源码中，未开放为CLI设置。五个工况始终整体评价，没有单工况筛选、提取子集、核数、界面或外部求解器重试参数。正式MATLAB入口在存在 `stage2_4d_kriging/optimization.mat` 时复用其中已拟合的117个UK模型、数据与精度记录，核对几何样本后重算配平基准、40000评次优化与三通道优选；Stage 1融合结果保持原样。缺少该MAT文件或直接启用MATLAB冒烟选项时，从融合与UK拟合开始计算。失败修复后重复同一命令，更新受影响阶段的同名产物；仅后处理失败时可省略 `--run-matlab`。

## 固定物理与数值设置

几何三变量为 $[L_{\mathrm{head}},H_{\mathrm{body}},W_{\mathrm{body}}]$，范围分别为 $[-1000,1000]$、$[0,500]$、$[-500,500]\ \mathrm{mm}$，且必须落在61构型训练凸包内。质量布置变量为 $x_{\mathrm{ns}}\in[6.839,13.339]\ \mathrm{m}$。共同非结构质量4000 kg放置于 BASIC $[x_{\mathrm{ns}},0,0]$，结构厚度为 $[7,7,7,5]\ \mathrm{mm}$。

五个配对工况为 $\mathrm{Ma}=[0.6,1.4,4,8,12]$、高度 $[5,13,29,44,52]\ \mathrm{km}$、载荷因子 $[1,1,1,0.89,0.75]$。气动导数均为每rad，动压与仓库US1976函数及manifest核对。12个训练构型与4个独立留出构型严格使用 `sample_use`，留出目标不参与校正模型选取；完整21项系数包括六分量方向舵增量。升降舵采用 Fluent正侧割线校准的单线性导数，负侧状态以监测字段记录。

117个代理分别描述12项几何质量属性和105项气动系数，输入为三维几何，质量站位解析进入四维评价。模型使用线性趋势、Matérn 5/2 ARD和REML拟合；留一误差固定已拟合超参数，并将留一预测继续送入配平评价。微小横向质心通过原始61构型的单纯形线性插值保留，原始最大值写入摘要，不增设第118个UK模型。结构CSV的惯性积先按pyNastran约定还原BASIC张量，再变换到FRD坐标系，进行完整三维Steiner合成。

无动力配平满足 $T\equiv0$、$C_L=n_zmg/(\bar qS_{\mathrm{ref}})$ 和三轴力矩平衡；保留方向舵纵向力、俯仰力矩及质量横向微偏引起的横航向配平。升阻比归一化分母为零号构型在 BASIC $[x_{\mathrm{cg,bare},0},0,0]$ 放置4000 kg时的五工况配平值；以长度为5的 `reference_ld` 输出。

方向舵21项融合系数与117个UK模型的数值保持不变，动力学在原力矩参考点将方向舵的侧力、滚转和偏航分量作为奇线性项，将纵向力、升力及俯仰力矩分量作为偶二次项：

$$
\Delta\boldsymbol C_r=\boldsymbol c_{r,\mathrm{odd}}\delta_r+\boldsymbol c_{r,\mathrm{even}}\frac{\delta_r^2}{\delta_{r,\mathrm{ref}}},\qquad\delta_{r,\mathrm{ref}}=15^\circ
$$

角度在计算中统一为rad。奇分量对应源参考点的第2、4、6行，偶分量对应第1、3、5行；两者分别经过完整三维FRD力矩转移，保留微小横向质心偏移产生的真实力矩。偶分量在正负 $15^\circ$ 时复现正侧采样增量，在零位的一阶导数为零。批量配平以线性解为初值，联合修正攻角及三路舵偏，使升力和三轴力矩平衡；独立标量回放、雅可比、纯MATLAB及MEX积分采用同一奇偶模型。

双目标为最大化 $K_A$ 和最小化五工况峰值配平升降舵偏角。静态约束为 $\lvert\delta_{e,\mathrm{trim}}\rvert\le20^\circ$、各工况升阻比归一值不小于0.95、静裕度下限 $[-0.15,0.02,0.02,0.02,0]$、正定惯量和正升阻系数；五工况 $C_{n\beta,\mathrm{dyn}}>10^{-10}$，前两个工况 $\mathrm{LCDP}>10^{-10}$，五工况副翼与方向舵力矩操纵行列式均大于 $10^{-10}$。

PSO与NSGA-II均使用种子 $[11,23,37,53,71]$、种群80、49代，加初始种群构成每组4000评次，总40000评次。静态代表点为 `Shape0_ref`、`PSO_max_KA`、`NSGA2_max_KA`、`NSGA2_Knee`、`NSGA2_min_peak_de`。

三通道LQI增广状态为 $[\alpha,\beta,p,q,r,\phi,z_\alpha,z_\phi]$，输入为 $[\delta_e,\delta_a,\delta_r]$。权重按 `q_att_lon, q_int_lon, r_de, q_beta, q_int_lat, r_da, r_dr, q_phi` 独立搜索；冷启动粗搜索用128个确定性低差异格点和2个基准点。对 $\mathrm{Ma}\ge8$，再将优选纵向权重与12组横航向阻尼种子重组，覆盖 $q_\phi\in\{0.5,2,10,25\}$、$q_\beta\in\{10,20,50,200\}$、$q_{\mathrm{int,lat}}\in\{2,10,50\}$、$r_{\delta_a}\in\{0.5,1,2,15\}$、$r_{\delta_r}\in\{0.02,0.06,0.15\}$ 的代表组合；热启动同样检查这些种子。低马赫坐标细化3轮，高马赫5轮，对数步长为 $0.5/2^{j-1}$。连续站位评价复用相邻站位优选权重作为起点。每个控制器始终使用15 s窗口、0.002 s步长的投影RK4；三路舵机频率20 Hz、阻尼比0.70，命令为1/1.5/8/8.5 s升余弦阶跃与回零。

热启动、粗搜索和局部精搜候选均在评价前对对数权重做相同边界钳位；上述8项权重的以10为底对数下界为 $[-2,-2,-2,0,-2,-2,-3,-2]$，上界为 $[3,4,2,4,4,2,3,3]$，因此 $q_\beta\ge1$。BTT品质新增滚转侧滑峰值硬约束：$\mathrm{Ma}=0.6$ 时不超过 $0.99^\circ$，其余工况不超过 $1.5^\circ$。纯俯仰试验中的方向舵、副翼、侧滑与滚转角总响应峰值均须小于 $0.1^\circ$。排序目标为

$$
J_{\mathrm{rank}}=J_{Ck}+0.5\frac{\lvert\Delta\phi_{\mathrm{under}}\rvert}{5^\circ}+0.02\lvert\beta\rvert_{\max,\mathrm{roll}}+0.25e_{\phi,8}+0.25e_{\phi,15}
$$

侧滑角度数值采用deg，$e_{\phi,8}=\lvert\Delta\phi(8)/5^\circ-1\rvert$、$e_{\phi,15}=\lvert\Delta\phi(15)/5^\circ\rvert$；纯RMS指标单独保存。每次候选评价前再次钳位，站位递推不能越界。自测包括极端热启动权重、方向舵奇偶对称、零位导数、五马赫纯俯仰响应、双向稳态收敛约束和18列MEX/MATLAB一致性。

俯仰命令为 $2^\circ$，滚转命令为 $5^\circ$。逐回路裕度要求最小GM不低于6 dB、最小PM不低于 $45^\circ$、闭环最大实部小于0；其余两回路闭合，使用[MathWorks的逐回路裕度定义](https://www.mathworks.com/help/control/ref/dynamicsystem.allmargin.html)。俯仰到达时间不大于3 s、超调不大于15%、8 s保持误差不大于5%；滚转8 s保持误差及15 s回零误差均不大于3%，超调不大于10%。其中 $\mathrm{Ma}=12$ 在搜索时进一步要求 $t_{90,\phi}\le4\ \mathrm{s}$、超调不超过2%、8 s误差不超过1.5%、15 s误差不超过1.6%（即 $0.08^\circ$）、侧滑峰值不超过 $1.2^\circ$、反向初调小于 $0.0005^\circ$（三位小数为零）。到达时间相对1 s命令开始时刻计。升降舵、副翼、方向舵位置限幅分别为 $40^\circ$、$20^\circ$、$30^\circ$，各路舵速限幅为 $60^\circ/\mathrm{s}$，采用点必须零饱和；采样覆盖分别按 $15^\circ$、$10^\circ$、$15^\circ$ 单独记录。

Knee几何站位扫描为 $[6.85,11.50]\ \mathrm{m}$、步长0.05 m，并加入精确四维膝点站位。仅在静态、配平舵采样域、三通道R1和严格飞行品质全部通过的离散站位中，计算归一化双目标至理想点的欧氏距离，取最小者；平局取最小站位。无全可行站位时按几何归一距离依次检查相邻Pareto候选。采用结果是代理下的冻结点刚体基准，原生气动回代状态独立登记。

## 文件与状态

| 目录 | 关键文件与内容 |
|---|---|
| `stage1_multifidelity` | `fusion_models.mat` 包含训练校正模型与数据；`holdout_comparison.csv` 为105项留出误差；`condition_summary.csv` 为分工况汇总；`corrected_all_geometries.csv` 为305行21项系数；`predictions_and_residuals.csv` 为训练和留出逐项残差。 |
| `stage2_4d_kriging` | `optimization.mat` 保存117模型、数据、归一化基准与搜索历史；`kriging_accuracy.csv`、`loo_predictions.csv`、`loo_end_to_end.csv`记录留一误差；`all_search_evaluations.csv`记录40000评次；`pareto_front.csv`与`static_representatives.csv`记录静态候选；`batch_replay.json`记录独立标量回放。 |
| `stage3_r1_3ch_selection` | `representative_closed_loop.csv`、`all_closed_loop.csv`、`selected_closed_loop.csv`记录指标与权重；`xns_scan.csv`记录每个站位；MAT文件保存控制器与模型；`selected_trajectories.csv`记录完整15 s轨迹；`transmission_zeros.json`记录三输入与双输入开环零点。 |
| `results_analysis` | 五张固定文件名PNG、研究报告、`x_b_star_rt_candidate.json`、`analysis_summary.json`、MATLAB阶段与自测状态。 |

轨迹CSV包括 `time_s, alpha_rad, beta_rad, p_rad_s, q_rad_s, r_rad_s, phi_rad, elevator_rad, aileron_rad, rudder_rad, strategy, Mach, trial`，每个方案、工况、试验均为7501点。俯仰与滚转变化量绘图时减去各自配平初值，舵偏图显示总舵偏。滚转图仅绘制三通道控制方案。指标CSV的 `K_json` 保存各工况3行8列反馈增益；交接JSON同时保存有名称的8个权重和该增益矩阵。最终推荐与零号构型对比均从扫描站位保留的相同权重起点、相同局部搜索预算整定。

指标 `pitch_dr_peak_deg, pitch_da_peak_deg, pitch_beta_peak_deg, pitch_phi_peak_deg` 为纯俯仰试验的总响应峰值，`roll_beta_peak_deg` 为滚转试验侧滑峰值，`beta_limit_deg`为对应工况硬约束。积分摘要第18列 `end_val` 为终止时刻相对跟踪量除以命令幅值；正式终止时刻固定为15 s。新增 `roll_hold_error_pct`、`roll_end_error_pct` 分别为8 s保持和15 s回零的绝对归一误差百分比，`roll_end_value_deg` 保留有符号的15 s滚转残差，`roll_hold_reach_pct` 继续保留。后处理从轨迹独立重算峰值、RMS、到达时间及两时刻稳态指标，并校验交接权重边界。

五图统一采用左对齐的加粗括号子图编号。融合图以规范系数符号、非对称双斜率色阶、百分比与负改善边框展示误差；优化图区分前沿、代表点、采样边界及离散可行站位跨度；外形图使用非均匀布局、坐标方向、鼻尖最大位移和带符号几何变化量。响应图先绘推荐方案粗实线，再叠零号构型细虚线，显示零基线、采样参考线和舵限说明；方向舵图显式绘制正负饱和边界并保留纵轴余量。布局检查同时核验编号、文字越界、文字重叠与图例压数据区。

交接JSON分别保存几何、质量位置、厚度、三通道权重、五工况 `reference_ld`，以及后续外翼上反 $[-40^\circ,40^\circ]$、翼尖扭转 $[-15^\circ,15^\circ]$、外翼后掠 $[0,2500]\ \mathrm{mm}$。控制体重建复用实际表面网格及 `SculptorBodyMap`；原生CBAERO表面MSH坐标为m，Sculptor控制体文件坐标为mm，读取后统一为m。PNG的pHYs元数据为最接近300 DPI的整数像素/米编码，实际约299.9994 DPI；图版生成器固定使用300 DPI。

Python退出0表示所选操作完成，退出1表示来源/结果核验、MATLAB运行、文件读取或图版QA失败，参数语法错误退出2。MATLAB断言或未处理异常返回非零。`NO_FULLY_FEASIBLE_STATION` 保存站位与失败指标，Python拒绝生成采用交接；冒烟标记同样不能用于正式采用。MATLAB自测在系统临时目录创建夹具并清理；C源、目标文件和MEX缓存均位于系统临时目录。OpenMP内核加载时使用 `mexLock` 保持驻留，避免线程空闲期间卸载其指令地址；内核随MATLAB进程退出释放，纯MATLAB回退保持可用。

后处理更新当前任务产物，不递归清理其他目录，不改写任何输入或历史结果。每个阶段与最终分析目录都有 `文件说明.txt`；父级 `任务说明.txt`记录来源、依赖、数值设置和本次状态。
