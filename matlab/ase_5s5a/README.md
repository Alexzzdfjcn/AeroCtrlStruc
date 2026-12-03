# 最新0号锁定构型 ASE 使用说明

当前交付为Ma=4的首个数值验证基线，完成于2026-11-14。采用33,949.757737 kg共同材料质量、当前CG／惯量、5S＋5A、双舵面GAF、Roger模型、非线性六自由度、受限作动器和LQR频率补偿。完整报告位于：

`E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37_locked_reference_0_Ma4_5S5A_ASE/results_analysis/ase_baseline_report.md`

## 打开与运行

在MATLAB中执行：

```matlab
cd('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/ase_5s5a')
[P,L,E,S] = open_ase5_baseline();
```

该入口读取本地已检查的原生矩阵和RFA，更新模型工作区并打开模型，不提交Nastran。`MAX37B_Locked0_ASE_Ma4.slx`为最终314状态模型；`MAX37B_ASE_Actuator.slx`是其引用的双通道二阶作动器。零外部输入对应配平保持，顶层唯一输入为 `[Δu_de; Δu_da; ΔT]`，单位分别为rad、rad、N，注入位置在控制器补偿器之后、实际作动器之前。

现有MATLAB控制工具箱可支持当前实现，不依赖Signal Processing Toolbox。未安装Robust Control Toolbox，因此没有disk margin结果。所有静气动及当前矩阵只覆盖本任务采用的口径。

## 数值复核入口

```matlab
verify_ase5_interfaces();       % 限幅、反向恢复、二阶响应和IMU运动学
verify_ase5_closed_loop();      % 实际Simulink配平保持、线性化、小信号和刚性退化
evaluate_ase5_performance();    % 0～30 s相同0.05°舵命令双脉冲及静态效率、裕度
evaluate_ase5_frequency();      % 弹性频带返回比采样与局部峰值细化
scan_ase5_pressure();          % 25～35 kPa，21点Ma4标准大气重配平及局部谱
```

仿真使用SimulationInput传递参数和输入，测试缓存自动恢复并清理。脚本输出统一更新固定任务的`results_analysis`。频率与动压扫描分别定义在脚本及`pressure_scan_points.json`中；不把输入双脉冲称作BTT或物理阵风。

## 弹性广义坐标响应曲线

```matlab
cd('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/ase_5s5a')
summary = plot_ase5_elastic_coordinates();
```

该入口直接读取已验证的`closed_loop_verification.mat`，分别运行升降舵／副翼两个独立工况：0～10 s，1 s时施加+0.05°舵命令阶跃。输入位于反馈补偿器之后、实际作动器之前；其余命令增量为0。通过SimulationInput临时关闭顶层输入插值，避免阶跃被线性插值成斜坡；保留当前配平、LQR补偿、模态及作动器，不保存或修改SLX。

所有结果写入既有`output/MA37_locked_reference_0_Ma4_5S5A_ASE/results_analysis`：

- `elastic_coordinates_elevator_step`、`elastic_coordinates_aileron_step`：PNG／可编辑FIG各一份，左列S1～S5、右列A1～A5；同名MAT／CSV保存相应原始响应。
- `elastic_coordinates_elevator_first3.png/.fig`：升降舵阶跃下前三阶对称坐标，采用三幅上下排列曲线。
- `elastic_coordinates_summary.json`：工况、原生模态号、频率、配平坐标、峰值、有效域和限幅检查；同一摘要写入`analysis_summary.json`的`elastic_coordinate_response`。

图中绘制`Δη=η−η_trim`，为MASS归一化模态的广义坐标增量，不能直接当作米制节点位移。MAT中的`deltaEta`、`eta`、`etaDot`、`etaDDot`分别为增量／绝对位移及速度／加速度；列顺序均为`[S1 S2 S3 S4 S5 A1 A2 A3 A4 A5]`。原生编号为`[7 9 11 14 16 8 10 12 13 15]`。CSV另含时间s、输入命令rad／N、实际舵偏rad、舵速rad/s、舵加速度rad/s²及气动状态；MAT的`metadata`给出映射与单位约定。输出采用自适应求解器的实际时间点，并去除重复时间，未对曲线平滑。

这组图对应当前Ma4、q=28.123 kPa的补偿闭环响应，可用于类似文献Figure 4的广义坐标展示；机体、工况、模态与归一化不同，不能据此逐值复现该文献。横侧向有效域沿用当前模型的对称假设，以`|β|`及`|δ_a|`核对正侧样本范围。

## 组会汇报时域对比图集

```matlab
cd('E:/Project/PanxDissertation/AeroCtrlStruc/matlab')
setup_aeroctrlstruc();
summary = plot_ase5_ppt_time_responses();
```

该无参数脚本只读加载 `closed_loop_verification.mat`、`rigid_baseline.mat` 与 `ase_performance.mat`，通过 `SimulationInput` 临时运行无补偿裸 LQR 短时失稳对照（0～0.9 s，0.01° 副翼脉冲，滤波器矩阵临时替换为稳定不可观测 22 阶单位直通）及初始组合扰动恢复对照（0～12 s，`Δα=+0.15°、Δβ=+0.08°、Δφ=+0.20°、Δθ=+0.08°`，严格留在当前气动样本有效域内），并复用已有 0.05° 双脉冲数据。脚本不修改 `.slx`、基准 `.mat` 或调用 Nastran，输出 4 张 300 DPI 全英文 PNG、可编辑 `.fig` 及 `ppt_figures_summary.json` 至 `output/MA37_locked_reference_0_Ma4_5S5A_ASE/results_analysis/ppt_figures/`。

MATLAB完成后，可用项目Python更新物理根身份、CSV和最终摘要：

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m Nastran.locked_reference_ase_metrics
```

该命令只后处理，不启动求解器。`ase5_rigid_baseline`生成共同质量下的理想刚性LQR；`ase5_hybrid_parameters`进行同动压刚弹配平及完整局部矩阵组装。`ase5_control_filter`保存经验证的补偿器参数，`ase5_imu`计算小变形冻结模态下的传感器运动学。

## 变量及接口

| 变量 | 含义 |
|---|---|
| P | 当前质量、CG、FRD惯量、环境和CBAERO静气动参数 |
| L | 12状态参考轨迹、3控制配平及共同质量刚性LQR增益 |
| E | 刚弹＋气动增量实现、静态弹性载荷、实际舵机及频率补偿器 |
| S | 来源10阶振型、模态号、频率及暂定IMU节点映射 |

E内部弹性／气动状态为 `[Δη(10); η_dot(10); z(256)]`。其输入为 `[flight_error(12); δ(2); δ_dot(2); δ_ddot(2); T(1)]`，进入实现前减去相应配平量；输出包括动态CG载荷6维、弹性位移／速度／加速度各10维及弹性陀螺3维。实际舵偏同时送入CBAERO和非定常控制列。

最终314状态为12刚体＋20弹性＋256气动＋4作动器＋22补偿器。原生刚体模态没有另外增加积分器。刚性退化通过关闭新增载荷和弹性陀螺、保留相同作动器与补偿器进行验证。`MAX37B_Locked0_Rigid_Ma4.slx`及`MAX37B_Locked0_LQR_Ma4.slx`保留统一质量下的早期刚性验证。

## 原生与RFA程序

| 入口 | 用途 |
|---|---|
| `Nastran.locked_reference_ase` | 准备真实结构／气动输入；`--run`才允许必要SOL145，`--postprocess-only`只核验已有原生结果 |
| `Nastran.locked_reference_ase_analysis` | 16结构／2控制矩阵对齐、初始Roger候选与误差检查 |
| `Nastran.locked_reference_ase_refine` | 19补点及6最终盲检；`--collect`回读，`--refit`拟合；最后阶段加`--final-blind` |
| `Nastran.locked_reference_ase_replay` | 已检查MHH/KHH/GAF的原生PK回灌参考；载体网格不是实际飞机 |
| `Nastran.locked_reference_ase_realization` | RFA显式实现、频域回收和12条可比原生振荡根对照 |
| `Nastran.locked_reference_ase_metrics` | MATLAB结果的物理弹性根跟踪、CSV、图及最终状态 |

本次原生与矩阵数据已经完成。结构、几何或频点发生变化时需从相应上游重新计算，不能只沿用旧的RFA／闭环摘要。单个准备／重建入口会将其下游状态置为待验；最终状态应在完整依赖重新验收后由metrics入口产生。需要重新求解时显式使用`--run`；同入口下输入及原生结果一致时复用并重新核验。没有`--run`不会自动补算缺失结果。

## 当前有效范围

名义点为Ma4、几何高度25,098.799833 m、动压28,122.996166 Pa。CBAERO系数仍冻结于原30 km样本；ZONA51只补充升力面的弹性／非定常项。静态来源为近零外推极限，结构阻尼暂取0，IMU为机身框节点11031172的暂定安装，闭环使用理想导航状态加配平校准的弹性陀螺。

气动网格、保留模态数、求解容差、独立SOL144及原生动压扫描均未新增复核。25～35 kPa内21点未检出弹性过零，`q_F/V_F`留空。BTT、物理阵风和机械能耗尚未计算；没有将控制活动量RMS称为机械能耗。旧模型和其他构型不受本入口替换，也未恢复已取消的宽Mach任务。
