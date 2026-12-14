# 第三章十二分区变构与控制协同优化

本流程在共同冻结硬件下比较固定翼尾、跨工况固定变构与逐工况变构，联合考察归一化配平升阻比和三通道闭环跟踪误差。MATLAB完成多保真代理、配平、LQI及优化，Python完成结果核验、七张科研图和VNote报告；全部输入来自已有气动、质量和原生网格。

## 完整运行及分步调用

在项目根目录执行：

```powershell
# 自检、正式优化、七张图及报告
& 'D:\anaconda3\envs\pyNastran\python.exe' -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_ch3_coopt.py --verify --run-matlab
# 仅MATLAB自检
& 'D:\anaconda3\envs\pyNastran\python.exe' -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_ch3_coopt.py --verify
# 已有正式结果，仅核验、重绘及更新报告
& 'D:\anaconda3\envs\pyNastran\python.exe' -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_ch3_coopt.py
# 仅重绘两张几何图
& 'D:\anaconda3\envs\pyNastran\python.exe' -B -X utf8 DOE_Calcu_process/plot_ma37b_rt_morph_ch3_geometry_comparison.py --dpi 300
# 离线单测及正式产物一致性
& 'D:\anaconda3\envs\pyNastran\python.exe' -B -X utf8 -m unittest discover -s tests -p 'test_ma37b_rt_morph_ch3_coopt.py' -v
```

独立MATLAB入口为：

```matlab
addpath('matlab/rt_morph_coopt');
verify_rt_morph_ch3_coopt;
run_rt_morph_ch3_coopt(struct);
```

无参数Python只后处理已有正式结果，无参数MATLAB直接正式运行；均无交互菜单。MATLAB需要Control System Toolbox和支持OpenMP的C编译器。Python使用现有NumPy、SciPy、pandas、matplotlib、Pillow、Shapely和项目原生网格读取函数。建议使用给定R2026b和pyNastran环境，`-B`防止在只读引用目录写入字节码。

## Python命令行全部参数

| 参数 | 类型及默认值 | 作用和组合 |
| :--- | :--- | :--- |
| `--run-matlab` | 开关，默认关闭 | 先正式优化，成功后生成全部图表及报告。 |
| `--verify` | 开关，默认关闭 | 执行MATLAB自检；单独使用时自检后返回，与 `--run-matlab` 同用则先自检后计算。 |
| `--matlab-exe` | 路径，默认 `D:/Program Files/MATLAB/R2026b/bin/matlab.exe` | 仅两种MATLAB模式使用，相对路径基于项目根目录。 |
| `--dpi` | 整数，默认300，至少300 | 七张PNG的输出分辨率；纯自检模式不绘图。 |
| `-h`、`--help` | 标准帮助开关 | 打印参数并返回0。 |

`plot_ma37b_rt_morph_ch3_geometry_comparison.py` 仅支持 `--dpi`（整数、默认300、至少300）及 `-h`、`--help`，读取已生成策略JSON生成两张几何图。两入口均无必填项、多值写法、选项别名或工况筛选；单值选项重复时argparse使用最后一个值，开关可重复且保持开启。无环境变量或配置文件覆盖输入/输出设置，系统 `TEMP`/`TMP` 仅用于MATLAB临时编译位置。正常退出码0，输入缺失、断言失败、MATLAB非零退出或后处理核验失败时非零退出。

## MATLAB可设置参数

`run_rt_morph_ch3_coopt(options)` 的 `options` 为标量结构体，全部字段可省略，未知字段报错，无别名及必填字段。所有数值字段为有限 `double` 标量。

| 字段 | 默认值 | 类型及范围 | 用途 |
| :--- | ---: | :--- | :--- |
| `smoke_mode` | `false` | `logical` 标量 | 缩小静态和候选预算，控制粗搜仅前4种子，不作控制局部精搜。 |
| `pf_max_candidates` | 72 | 正整数 | 固定变构联合代表配额；强制离散样本和顺序法点可能使实际数更多。 |
| `pm_max_candidates_per_mach` | 72 | 正整数 | 每马赫联合代表配额；同时纳入固定策略和离散样本。 |
| `refine_rounds` | 2 | 非负整数 | 固定与逐工况前沿的连续邻域精搜轮数。 |
| `static_pool_size` | 6000 | 正整数 | 除61原生点外的确定性Halton静态筛查点数。 |
| `static_local_starts` | 4 | 正整数 | 气动优先局部搜索起点数。 |
| `static_local_steps` | 16 | 正整数 | 每起点静态模式搜索轮数。 |
| `joint_refine_seeds` | 3 | 正整数 | 每轮前沿局部精搜种子数，最多取Knee及两端点。 |
| `verbose` | `true` | `logical` 标量 | 输出优化进展；输入与代理缓存消息始终保留。 |

冒烟模式中，仅对未显式指定的字段依次采用 `pf_max_candidates=3`、`pm_max_candidates_per_mach=3`、`refine_rounds=0`、`static_pool_size=32`、`static_local_starts=1`、`static_local_steps=2`、`joint_refine_seeds=1`。自检在内存中执行冒烟优化，输出验证JSON而不覆盖正式策略表；直接调用冒烟生产入口会更新固定目录并标记 `smoke_mode`，Python拒绝将其作为正式结果。

控制权重顺序为 `[q_att_lon,q_int_lon,r_de,q_beta,q_int_lat,r_da,r_dr,q_phi]`，十进制对数边界从 $[-2,-2,-2,0,-2,-2,-3,-2]$ 到 $[3,4,2,4,4,2,3,3]$。每构型/工况采用冻结权重热启动、常规种子、48点八维Halton冷启动及12组侧向阻尼种子，再作八维坐标精搜；低中马赫5轮，高马赫7轮。实际次数受去重影响并登记在结果中，同一构型/工况缓存复用。

前沿与代表策略完成两轮额外冷、热启动精搜，热启动同时包含冻结权重和当前最优权重，以原始闭环目标直接排名并保留满足硬约束的较优解，再在已评价构型集合上重建严格非支配前沿。初筛搜索的侧滑和负向峰值软排序只用于导向控制种子，最终目标与采用值始终为上述归一化RMS。

固定设置为五马赫、共同硬件、三个20 Hz且阻尼比0.70的舵机、0.002 s RK4步长和最多8个OpenMP轨迹线程；MEX源码、对象和二进制严格位于系统 `tempdir`，编译后恢复工作目录，`mexLock()`保持OpenMP指令映射。设计范围为 $x_m=(\mathrm{SF},\mathrm{TW},\mathrm{HL})\in[-40,40]^\circ\times[-15,15]^\circ\times[0,2500]\ \mathrm{mm}$，不通过CLI调整。

## 只读输入与物理接口

冻结JSON为 `output/MA37B_RT_Base_knee_backsubstitution/results_analysis/x_b_star_rt.json`，提供固定外形、[7,7,7,5] mm结构厚度、参考升阻比及五工况八维控制权重。裸质量31665.30723232659 kg，4000 kg非结构质量固定于BASIC [8.55,0,0] m，总质量35665.30723232659 kg。

数据根目录由项目位置推导为同级 `ModelDesign/Aerodynamic_calculation`，实际输入如下：

- `MA37B_RT_Morph_DOE_61/results_analysis/rt_morph_61_cbaero_model_coefficients.csv`：305行，61构型、五马赫、21项建模系数。
- `MA37B_RT_Morph_DOE_61/results_analysis/structure_mass_properties.csv`：61行裸质量、质心、惯量和变构参数。
- `MA37B_RT_Morph_DOE_Fluent_5Mach_6states/results_analysis/MA37B_RT_Morph_DOE_Fluent_5Mach_6states_Ma0p6_1p4_4_8_12_model_coefficients.csv`：UTF-8 BOM，80行，12拟合和4独立验证构型。
- 同Fluent根目录 `cases_manifest.json`：450个新增算例的流速、动压、参考量及力矩原点；零号30个算例由合并系数表只读复用。
- `MA37B_RT_Morph_DOE_61/MA37B_RT_Morph_DOE_61_i/MA37B_RT_Morph_DOE_61_i.msh` 与 `MA37B_RT_Base_Knee_Validation/Zero/MA37B_RT_Base_Knee.msh`：61份原生几何网格。

各构型参考攻角先统一到同马赫零号展开点，参考面积、参考长度和裸机质心随构型平滑查询；保留当前质心处三维力矩转移。原生惯量正积项转换为FRD张量后，用Cholesky对角对数和下三角参数建模以保持正定，再用Steiner定理合成安装质量。

12个拟合构型为 `0,7,13,19,20,27,40,41,43,49,55,58`。逐系数/马赫拟合低保真UK并选取校正模型；校正候选每折重新缩放与拟合，UK解析留一固定全训练超参数。独立验证为 `3,31,36,60`，其高保真不参与训练或选择；严格第二阶段还从低保真及几何训练剔除这4行，以57低保真/12高保真模型验证。

源表保留474个 `MONITOR_CONVERGED` 和6个 `ITERATION_LIMIT_SAVED`。两条已采用的 `40/Ma4/BETA_p5`、`60/Ma4/BETA_p5` 允许源表 `complete_six_states=False`，原始完整性及FMG初始化标记完整导出。主模型使用全部采用数据；敏感性分别去除 `Ma1.4` 拟合组7、19、49及 `Ma4` 拟合组40重新选模，比较相同四构型留出误差。

## 指令、约束与公平比较

积分接口显式传入 `cfg.profile=[duration,rise_start,rise_end,t_hold,fall_end,t_end]`，两种积分器使用同一数组。低中马赫为 `[15,1,1.5,8,8.5,15]`，高马赫为 `[20,1,1.5,10.5,11,20]`。指令为 $\Delta\alpha=2^\circ$ 或 $\Delta\phi=5^\circ$；上升时间相对1 s起点计算，RMS覆盖完整窗口，保持/终点按明确时刻取样，负向峰值从指令起点检查至窗口末端。

静态约束为 $\lvert\delta_{e,\mathrm{trim}}\rvert\le20^\circ$，静裕度五工况下限 $[-0.15,0.02,0.02,0.02,0]$，升阻比至少参考95%，$C_{n\beta,\mathrm{dyn}}>10^{-10}$，$\mathrm{Ma}\le1.4$ 时 $\mathrm{LCDP}>10^{-10}$，全部马赫 $\det(L,N)>10^{-10}$。15度升降舵采样覆盖另行标识。

闭环最大实部根小于零，三回路增益裕度至少6 dB、相位裕度至少45度，舵面位置硬限40/20/30度、速率60度每秒、全程零饱和。俯仰上升时间不超过3 s、超调不超过15%、保持误差不超过5%，纯俯仰侧向舵面、侧滑及滚转峰值均小于0.1度。滚转超调不超过10%、保持和终点误差不超过3%；侧滑在0.6马赫不超过0.99度，其余1.5度。

12马赫采用4.5 s上升时间、2%超调、1.5%保持和终点误差、1.2度侧滑以及0.0005度负向峰值门限；8马赫同样检查0.0005度负向峰值。共同配平为 $L=n_zmg$、$C_l=C_m=C_n=0$、$T\equiv0$，方向舵纵向偶对称项按 $c_{\mathrm{lon},\delta_r}\delta_r^2/\operatorname{deg2rad}(15)$ 在完整力矩转移前计入。

目标为最大化 $K_A=\frac{1}{5}\sum_k (L/D)_k/(L/D)_{\mathrm{ref},k}$、最小化 $J_C=\frac{1}{5}\sum_k(J_{\alpha,k}+J_{\phi,k})/2$。十策略包括原外形原权重/重整定、固定气动优先/联合Knee、逐工况气动优先/联合Knee/最大气动/最小控制、固定/逐工况61离散基准。固定策略五工况共用一个变构状态，逐工况策略各选状态，两者均允许逐工况整定。有限候选取严格非支配前沿，逐工况Minkowski求和逐层精确剔除支配解；Knee采用共同归一化后的理想点距离。四步分解差值统一为后项减前项。

## 输出、覆盖与复用

固定父目录为 `output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt`，根部写 `任务说明.txt`，全部图、CSV、JSON、MAT和报告位于 `results_analysis`。同名文件更新，不自动归档、清理或创建时间戳目录。代理缓存仅在气动/几何值、冻结JSON、状态和代理实现一致时复用；优化每次重新执行，无中断续算、自动重试或求解器启动选项。

| 文件或文件组 | 内容 |
| :--- | :--- |
| `multifidelity_stage1_metrics.csv` | 105目标选模、低保真UK留一和两阶段留出RMSE。 |
| `holdout_4pt_aero_comparison.csv` | 420条独立气动预测、原生值和差值。 |
| `holdout_4pt_closedloop_comparison.csv` | 20构型/工况的同权重跟踪、目标、稳定根和三通道裕度。 |
| `mass_geometry_loocv.csv` | 质量、质心、惯量及参考几何留一误差。 |
| `iteration_limit_sensitivity.csv` | 42项包含/去除指定拟合组的留出误差。 |
| `source_status_flags.csv` | 480状态及源完整性、同FMG初始化标记。 |
| `M00_native_surrogate_parity.csv` | 零号原生Fluent与多保真模型比较。 |
| `pareto_PF_joint.csv`、`pareto_PM_joint.csv`、`pareto_PM_per_mach.csv` | 前沿目标及对应MAT候选ID。 |
| `strategy_comparison_summary.csv`、`strategy_per_mach_details.csv` | 十策略目标、五工况约束、八维权重和增益。 |
| `contribution_decomposition.csv` | 四步成对贡献差值。 |
| `selected_trajectories.csv` | 14状态三通道轨迹，时间s、角度rad、角速率rad/s、积分rad s。 |
| `chapter3_rt_adopted_morph_strategies.json` | 冻结硬件和十策略逐工况采用值。 |
| `backsubstitution_candidates.csv` | 代表策略用点、原生气动可用性及待回代标记。 |
| `analysis_summary.json` | 本次模型、预算、计数、敏感性和后处理摘要。 |
| `matlab_verification.json` | 实际静态分析、双窗口一致性及断言结果。 |
| `morph_geometry_comparison_summary.json` | 61网格留一精度、七构型尺寸、运动学基底。 |
| `rtm_surrogates.mat`、`chapter3_rt_coopt_results.mat` | 可复用代理及完整优化候选/控制记录。 |
| `MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt_report.md` | VNote研究报告。 |

七张 `fig_ch3_rt_*.png` 分别展示多保真验证、Pareto和贡献、调度和裕度、俯仰、三通道滚转、三维图集、三视图叠加。几何采用17项三角运动学交叉基底及1项参考常数，包含零号的全部61点逐折留出参考项，61点逐顶点留一最大误差门限 $10^{-3}\ \mathrm{mm}$。

研究结果对应冻结轨迹点的离散刚体构型与有限优化候选；独立留出量化代理支持程度，连续选点按回代清单登记。约束验收以当前CSV/JSON逐项实测结果为准。
