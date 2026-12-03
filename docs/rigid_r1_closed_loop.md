# 第3章 R1 五工况刚性 LQI 闭环预检

本模块只运行 MATLAB 和 Python 数值计算，不含 Nastran、CBAERO 或 Fluent 调用。固定交付目录为 `output/MA37B_Base_rigid_r1_closed_loop/results_analysis`。已有源文件、结构和历史输出只读；不通过 `main.py` 分派，不重做优化或训练代理。R1–R7 可直接复用控制器设计与仿真函数。

## 环境与执行

实际验证版本见输出 `analysis_summary.json` 和 `r1_python_validation.json`。需要 MATLAB Control System Toolbox 的 `lqr`、`ss`、`allmargin`；不需要 Simulink。Python 使用已安装的 NumPy、SciPy、pandas、Matplotlib，中文字体为 Windows 的 `C:/Windows/Fonts/msyh.ttc`。

在项目根目录执行 MATLAB：

```matlab
addpath('matlab/rigid6dof');
summary = run_rigid_r1_closed_loop_assessment;
% 显式指定配置文件（相对路径从 MATLAB 当前目录解析）
summary = run_rigid_r1_closed_loop_assessment('project_config_rigid_r1_closed_loop.json');
```

Windows PowerShell 完整批处理命令：

```powershell
& 'D:\Program Files\MATLAB\R2026b\bin\matlab.exe' -batch "addpath('matlab/rigid6dof'); run_rigid_r1_closed_loop_assessment;" -noFigureWindows
& 'D:\anaconda3\envs\pyNastran\python.exe' -B DOE_Calcu_process/verify_plot_rigid_r1_closed_loop.py --run-tests
```

脚本入口没有交互菜单。MATLAB省略参数读取项目根部配置，按实际质量位置生成全部算例；2026-12-02配置为45算例、90个默认姿态试验、必要整定对照，以及4核心组在Ma1.4/Ma12的16项半步抽检。输出文件同名更新，无时间戳子目录、结果自动复用、旧输出清理或恢复机制。中途失败保留产物但不能据其存在判完成；修复后重跑入口。报告与目视检查单独验收。

## MATLAB API

### `rigid_r1_lqi_design(P,trim,metrics,cfg,xc)`

| 参数 | 类型、单位、默认与条件 |
|---|---|
| `P` | 必填，原 `base_fusion_parameters`/`base_cg_shift_parameters` 的刚体参数结构，SI单位；保留完整SPD惯量张量 |
| `trim` | 必填，原 `base_fusion_trim` 严格1g直线定高匀速解；加速度及角加速度残差各小于1e-8，推力须为正 |
| `metrics` | 可传 `[]`，此时内部调用 `base_fusion_metrics(P,trim,cfg)`；否则必须提供对应平衡点的12×12 `A` 和12×3 `B` |
| `cfg` | 必填，下面完整配置；函数不自行读取文件 |
| `xc` | 可省略或 `[]`，默认三个乘子均1；结构字段 `attitude`、`integral`、`input` 分别乘姿态Q、积分Q和全部输入R。也接受按此顺序的3元素double向量；每项有限且严格正。不改变物理质量、惯量或气动 |

返回 `A8/B8`、`A10/B10`、`Q10/R3`、`Kx/KI/K`、归一化CARE解 `Sn`、秩与CARE残差、`Aopen14/Bcommand14/K14/A_cl_14`、`loop_14`、`allMargins` 全部交越结果及最近 `GM_dB/PM_deg`。`loop_14` 是3×3输入端返回比；`allmargin` 对每通道保持其余通道闭合。最近幅值裕度定义为所有交越增益的 `min(abs(20*log10(GainMargin)))`，下调增益边界同样计入；最近相角裕度为 `min(abs(PhaseMargin))`。无交越为Inf，JSON编码成null，结合MAT/原始交越数组解释，不能把缺失数值一概视为Inf。

本体顺序是 `[du,dv,dw,dphi,dtheta,dp,dq,dr]`，原12态索引 `[4,5,6,7,8,10,11,12]`；10态追加 `[zTheta,zPhi]`。14态为 `[body8,zTheta,zPhi,dde,deRate,dda,daRate]`。控制输入为绝对配平量加增量 `[deCmd,daCmd,TCmd]`，无方向舵。角度、角速度和积分分别用rad、rad/s、rad·s。

Bryson归一化尺度为 `s=[fv*V0×3,phiScale,thetaScale,pqrScale,thetaScale*tI,phiScale*tI]`，输入尺度为 `a=[deScale,daScale,fT*Ttrim]`。`Q=D^-1 Qn D^-1`、`R=E^-1 Rn E^-1`，`D=diag(s),E=diag(a)`。先在归一化系统上调用 `lqr`，对CARE解执行两次Lyapunov/Newton精化，再返回SI增益；独立SciPy也先调用 `solve_continuous_are` 后精化两次，以满足含大数值推力增益的绝对1e-8交叉核验。CARE残差与可控秩也在归一化系统检查，避免混合量纲导致误判。默认角度/角速率/舵偏尺度对所有方案相同，速度和推力按当前平衡点归一化。

### `[result,rhs] = rigid_r1_simulate(P,trim,design,cfg,trial,initial)`

前四项必填。`design` 为上述同工况结果；`trial` 为单个字符向量/字符串，选 `pitch`（省略默认）、`roll` 或 `zero`。`initial` 可省略，默认严格平衡点，必须是18×1列向量：`[12绝对刚体状态,绝对de,deRate,绝对da,daRate,zTheta,zPhi]`。积分初值默认零。`rhs` 为可选第二输出，函数句柄 `[dy,aux]=rhs(t,y)`，供独立Jacobian或边界检查。

12态按原函数 `[N,E,D,u,v,w,phi,theta,psi,p,q,r]`，位置为m。RHS直接调用受保护的 `max37b_rigid_rhs`。投影RK4对各子步与最终作动器状态执行位置/速率硬限制，位置挡块阻止继续向外运动，速率挡块阻止继续向外加速。原始指令先限幅再进入二阶执行器。若积分增量会推动指令进一步进入舵偏、舵速或推力饱和，则逐积分通道冻结该增量，允许有助于退出饱和的积分。

`result` 包含 `time,states,commands,thrust,summary`。`commands` 顺序为俯仰、滚转相对姿态指令。`J_theta/J_phi` 为全15s、用梯形时间积分定义的RMS除以2°/5°；`J_active` 取该试验的主动通道。工况目标只用俯仰试验 `J_active` 与滚转试验 `J_active` 平均，交叉通道误差另保留，不重复计入目标。超调相对正保持平台幅值计算，平台区间 `[1.5,8)`；调节时间要求平台剩余区间一直处于±2%幅值内，自1.5s起计。回零调节时间自8.5s起计，容差仍为原幅值的2%；窗口内未调节记NaN，不能记为零。`bounded` 仅表示本次15s内有限、`|theta|<85°` 且 `1<V<2V0`，不是非线性全局稳定证明。

## 全部配置项

新JSON没有环境变量覆盖。`optimization_mat/best_designs_csv/fluent_csv` 的相对路径以项目根目录为基准；`structure_root` 相对路径也从项目根目录解析。`output_dir` 必须严格等于下表固定值。数值数组用JSON数组表示，不能重复同名字段；没有命令行多值参数或菜单。

| 配置字段 | 作用、类型/单位 | 默认值 | 范围/前置条件 |
|---|---|---|---|
| `output_dir` | 字符串，固定父输出目录 | `output/MA37B_Base_rigid_r1_closed_loop` | 不开放其他目录 |
| `optimization_mat` | 87模型、源表与Knee记录 | `output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat` | 已有完整MAT，只读 |
| `best_designs_csv` | Knee几何与xns交叉核对 | 同上目录 `best_designs.csv` | 必须唯一匹配 `(Knee)` |
| `fluent_csv` | 0/55原生系数，只取Fluent列 | `output/MA37B_Base_5Mach_multifidelity/results_analysis/predictions_and_residuals.csv` | 2构型×5Ma×15项完整有限 |
| `structure_root` | 结构根目录，字符串 | `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_DOE_Base_New` | 读取0/55的 `structure/results_analysis/mass_properties.json` |
| `nonstructural_mass_kg` | 非结构集中质量，kg | 4000 | 本预检固定4000，断言保护 |
| `knee_xns_m` | 有限且不重复的敏感性位置数组，m | `[6.839,7.1,7.35,7.6,7.88163796610411,7.992612453666932]` | 必须含原五档及当前Knee MAT最优x_ns。最优位置作核心第4组，其余位置各五工况；总组数=3+位置数，本轮9组。配置缺新最优位置时直接拒绝，不静默漏算 |
| `condition_weights` | 5工况目标权重 | `[.2,.2,.2,.2,.2]` | 5值且和为1；本预检保持相同权重 |
| `actuator_frequency_hz` | 二阶执行器自然频率，Hz | 20 | 正；wn=2πf |
| `actuator_damping` | 二阶阻尼比 | .70 | 正 |
| `elevator_position_limit_deg` | 升降舵绝对工程限位，° | 20 | 正；不是相对配平增量限位 |
| `elevator_physical_limit_deg` | 升降舵物理限位余量参考，° | 30 | 仅报告余量，不参与仿真截断 |
| `aileron_position_limit_deg` | 副翼绝对工程限位，° | 10 | 正 |
| `actuator_rate_limit_deg_s` | 两舵绝对速率限位，°/s | 60 | 正 |
| `dt_s` | 固定RK4时间步长，s | .002 | 正，duration/dt为整数；抽检自动减半 |
| `duration_s` | 时间窗，s | 15 | 正；修改时要覆盖指令和回零段 |
| `pitch_command_deg` | 俯仰试验幅值，° | 2 | 正，也是俯仰误差归一化分母 |
| `roll_command_deg` | 滚转试验幅值，° | 5 | 正，也是滚转误差归一化分母 |
| `command_times_s` | 上升始/终、下降始/终，s | `[1,1.5,8,8.5]` | 4值严格递增且在时间窗内 |
| `velocity_scale_fraction` | du/dv/dw的Bryson容许量/V0 | .05 | 正 |
| `attitude_scales_deg` | phi/theta的Bryson尺度，° | `[5,2]` | 2个正值，注意与积分顺序相反 |
| `angular_rate_scales_deg_s` | p/q/r的Bryson尺度，°/s | `[10,10,10]` | 3个正值 |
| `integral_time_scale_s` | 积分误差尺度的乘时，s | 2 | 正 |
| `control_scales_deg` | 升降舵/副翼的Bryson尺度，° | `[5,5]` | 2个正值，不是硬限位 |
| `thrust_scale_fraction` | 推力Bryson尺度/Ttrim | .2 | 正 |
| `gain_margin_target_db` | 最近幅值裕度参考目标，dB | 6 | 本预检固定参考 |
| `phase_margin_target_deg` | 最近相角裕度参考目标，° | 45 | 本预检固定参考 |
| `tuning_grid` | `[姿态Q乘子,积分Q乘子,输入R乘子]`的共同候选行 | `[[1,1,1],[1,.25,4],[1,.25,16],[1,.0625,64],[.25,.0625,16],[4,.25,16]]` | 全部正值，3列；最多6次线性设计、6对非线性试验/工况，默认已通过则不触发 |
| `criterion_tolerance` | 继承气动筛查/舵效判据 | 1e-10 | 正 |
| `physical_alpha_bounds_deg` | 严格配平物理解搜索区间，° | `[-89,89]` | 仅求根边界，不是气动数据有效区间 |
| `control_limit_deg` | 继承配平解±限位标志，° | 30 | 不截断配平；闭环另用20/10° |
| `trim_residual_tolerance` | 继承配平归一化残差容限 | 1e-8 | 闭环还独立断言加速度/角加速度各<1e-8 |
| `jacobian_comparison_tolerance` | 继承有限差分半步相对差 | 1e-6 | 正 |
| `pole_tolerance_per_s` | 继承开环状态分类，1/s | 1e-7 | 闭环稳定性仍要求严格最大实部<0 |

固定未开放设置：五组配对环境、四组核心方案、原生Fluent列选择、15项局部定常系数、所有速率气动导数为零、理想过质心X向推力 `[0,2Ttrim]`、无方向舵、固定大气/平地球、两项余弦姿态指令、外部求解器调用数零。额外Knee位置由上述数组决定；0/55原生Fluent的Ma12来自本轮更新列。Knee质量/惯量/气动均来自新版87代理，与已实算旧Knee物理几何分开。预测结构质心y=0是原87模型接口；0/55用实际JSON的y/z。作动器与历史ASE的25Hz/0.707不同，不复用其弹性或控制结果。

## 整定规则与重复使用

默认始终先算并写 `r1_case_summary.csv`。当默认不达裕度目标或任何一次试验发生位置/速率/推力饱和，才评价同一候选网格：先对全部行计算线性稳定性与裕度，只对线性达标行运行两项非线性试验；若无行达标，则对归一化裕度较优的一行仿真。用 `J_Ck+1000*(未通过稳定裕度/不饱和/有界联合门槛)` 排序选一行，结果另写 `r1_tuned_summary.csv`。所有方案搜索域与上限相同，提前筛选减少实际仿真次数；JSON保留逐候选线性值、是否仿真、是否触发、选中行。默认结果永远保留。本轮如全部默认已通过，则整定表只是默认复制，报告应写“未触发”，不能声称整定改善。

后续R5–R7将 `xc` 作为控制器协同变量传入设计函数即可，不能在比较中只放宽某个方案的权重范围或计算预算。若修改试验幅值、时间窗、权重或硬限制，必须重新计算全部对照，保持公平口径。

## 检查、只绘图与无求解提取

检查全部新MATLAB源码，不运行外部求解器：

```matlab
files=[dir('matlab/rigid6dof/rigid_r1*.m'); ...
       dir('matlab/rigid6dof/run_rigid_r1_closed_loop_assessment.m'); ...
       dir('matlab/rigid6dof/private/rigid_r1*.m'); ...
       dir('tests/matlab/test_rigid_r1_closed_loop.m')];
for f=files'
    assert(isempty(checkcode(fullfile(f.folder,f.name),'-id')), f.name);
end
tests=runtests({'tests/matlab/test_rigid_r1_closed_loop.m', ...
    'tests/matlab/test_base_fusion_6dof.m', ...
    'tests/matlab/test_base_load_trim.m', ...
    'tests/matlab/test_base_fixed_4d_kriging.m'});
assert(all([tests.Passed]));
```

Python所有命令行参数如下，没有别名、可重复参数、多值参数、环境变量或配置文件覆盖：

| 参数 | 类型/默认 | 实际行为与条件 |
|---|---|---|
| `-h`、`--help` | 标志，默认关闭 | 打印argparse帮助并退出0 |
| `--run-tests` | 布尔标志，默认关闭 | 先跑3项独立unittest，再复算全部实际算例（本轮45套）的增益/闭环极点/GM/PM及20核心算例40次非线性试验，写误差表、四图及含六张完整表的报告 |
| `--plot-only` | 布尔标志，默认关闭 | 只读已有JSON和Python核心轨迹NPZ，重绘四图；与 `--run-tests` 互斥。不得据此更新验证状态 |
| 无参数 | 无菜单 | 完整SciPy复核与绘图，跳过单测并记录 `NOT_RUN` |

```powershell
# 仅重绘，不重算线性与时域
& 'D:\anaconda3\envs\pyNastran\python.exe' -B DOE_Calcu_process/verify_plot_rigid_r1_closed_loop.py --plot-only
# 仅查看参数帮助
& 'D:\anaconda3\envs\pyNastran\python.exe' -B DOE_Calcu_process/verify_plot_rigid_r1_closed_loop.py --help
```

Python固定读 `results_analysis/r1_validation_data.json`，不调用MATLAB、优化或任何外部求解器。进程退出0表示该命令成功，断言或依赖/文件错误退出非零，argparse参数错误退出2。缺失结果直接失败，不自动补算。MATLAB断言异常使 `-batch` 非零退出；无 `--run`、核数、交互界面、重试或工况筛选参数。全部实际工况均被提取（本轮45），无法用该入口只重算单个工况。单工况调试应加载已有MAT的 `results{i}.record`，直接调用设计/仿真函数，在授权输出范围保存。

独立复核执行SI增益与逐一匹配极点的最大绝对差<1e-8。GM/PM采用独立频率网格加Brent精确求根；本机R2026b的 `toolbox/shared/controllib/engine/+ltipack/@ltidata/allmargin.m` 明确采用 `rtol=1e-3`，故将最近GM/PM的一致性检查设为0.02dB/0.01°，逐项保留精确误差，而不要求与数值交越算法误差不相称的1e-8。独立网格覆盖1e-7至1e6rad/s、6000点；这是本次数值交叉检查范围，不是已验证的真实气动频带。非线性主动J/舵偏/β绝对差检查限为2e-7，舵速为2e-5°/s；实际误差见验证JSON。

MATLAB完成后摘要为 `MATLAB_COMPLETE_PENDING_INDEPENDENT_VALIDATION`。Python完成后自己的验证文件为PASS，图件仍须逐张目视，报告仍须科学范围核查；这些步骤全部完成后，才可将总摘要设置 `COMPLETED_AND_VALIDATED` 与 `WRITTEN_AND_SCIENTIFIC_SCOPE_CHECKED`。本状态表示数值实现及本次预检交付完成，不等于全部方案通过气动精度、飞行品质或工程适用性验收。

## 输出与指标字段

| 文件 | 用途与关键字段/单位 |
|---|---|
| `r1_case_summary.csv` | 本轮45行默认汇总；工况/质量/CG，严格1g与源n_z两种配平角、舵偏、推力，残差、静裕度/LCDP、最大闭环极点实部1/s、三通道GM dB/PM°、J值、两试验峰值和不饱和/有界标志 |
| `r1_trial_metrics.csv` | 本轮90行，俯仰/滚转分别的RMS、超调%、调节时间s、绝对舵偏°/舵速°/s、β峰值°、α范围°、推力范围N、各通道饱和/积分钳位累计s |
| `r1_tuned_summary.csv` | 独立整定后对照，同默认汇总字段；未触发时复制默认 |
| `r1_group_objectives.csv` | 本轮9组五工况加权 `J_C` 和整定对照 |
| `r1_step_halving.csv` | 16项0.002/0.001s抽检，J与各峰值绝对差 |
| `r1_closed_loop_results.mat` | 完整参数、设计对象、全部默认/整定轨迹和抽检表；MATLAB `load` 后按1基索引 `results{1:numel(results)}` 访问 |
| `r1_validation_data.json` | 实值参数、矩阵、增益、全部交越、两试验指标、整定日志；复数极点用实/虚两列，不存全部轨迹 |
| `r1_python_linear_comparison.csv` | 全部实际算例（本轮45）的K、极点、Acl和裕度的绝对差及独立CARE残差 |
| `r1_python_nonlinear_comparison.csv` | 20核心例×2试验的独立时域指标与精确绝对差 |
| `r1_python_core_trajectories.npz` | 独立Python40次试验完整轨迹，用于重复绘图；形状(时间点,40,18)，顺序为每个核心工况pitch、roll |
| `r1_python_validation.json` | 验证计数、最大误差、全部独立裕度交越与unittest状态 |
| `r1_matlab_tests.json` | 8个新.m文件checkcode结果及新测试+既有21项测试统计 |
| `fig1..fig4` | 4张300DPI PNG；稳定/裕度、跟踪/执行器、关键Ma时域、Knee xns扫描 |
| `r1_closed_loop_report.md` | 中文方法、逐工况结果、耦合分析与阶段2建议 |
| `analysis_summary.json` | 本轮最终状态、执行器、验证、目视与报告核查、零外部求解器调用和保护范围核验 |
| `任务说明.txt`、`文件说明.txt` | 父任务来源/依赖/状态与具体产物用途 |

Matplotlib首次运行可能在本输出目录的 `.matplotlib` 生成字体缓存；它不属于研究结果，可在本目录内安全清理。源数据不生成缓存。本任务不设置/改写历史输出的完成状态。
