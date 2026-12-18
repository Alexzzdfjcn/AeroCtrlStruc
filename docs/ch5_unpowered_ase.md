# 第五章无动力再入滑翔 BTT-ASE 建模、验证与分析使用说明

本文档对应独立工作树 `E:/Project/PanxDissertation/AeroCtrlStruc_ch5_ase`（分支 `feat/ch5-ase`）中的第五章全链路脚本，按实际源码、参数解析与配置逐项列出可调参数、默认值、约束、离 C 盘临时目录策略与固定输出边界。

---

## 一、总体架构、固定输出与离 C 盘临时目录约定

- **共享配置文件**：`project_config_ch5_unpowered_ase.json`（内部相对路径均以该 JSON 所在目录为基准）。
- **固定输出目录**：`output/MA37B_Base_Knee_Ch5_Unpowered_ASE/`（禁止生成 `run_<timestamp>`、`jobs`、`models` 等包装目录）。
- **离 C 盘临时与 Scratch 目录**：
  - `scratch_root` 默认固定为 `D:/SCRATCH/MA37B_Ch5_ASE`（Stage 2 `load_config` 与 Stage 3 `ch5_ase_temp_cache` 均显式禁止位于 `C:` 盘）。
  - MSC Nastran 的 `sdir` 隔离到 `<scratch_root>/<case>`；Stage 2 自动将 `TEMP`/`TMP`/`TMPDIR` 与 Python `tempfile.tempdir` 重定向至 `<scratch_root>/tmp`；Stage 3 MATLAB/Simulink 通过 `ch5_ase_temp_cache` 将 `TEMP`/`TMP`/`TMPDIR` 与 `Simulink.fileGenControl` 的 `CacheFolder`/`CodeGenFolder` 重定向至 `<scratch_root>/tmp/simulink_cache`。
- **统一物理口径（2026-12-05）**：
  - 几何：`MA37B_Base_Knee`（第三章采用构型 `x_b*`），零舵偏结构自重 `31,535.2671 kg`；
  - 共享非结构挂重：`4,000 kg` 经 `CONM2 + RBE3` 安装于 `x_ns = 8.839 m`（BASIC `[8.839, 0, 0]`），总质量 `35,535.2671 kg`；
  - 刚度档位：`E05`（`E = 0.5 × 70 GPa = 35 GPa`，显式热/等效刚度折减假设，主研究模型）与 `E10`（`E = 70 GPa`，刚度对照组）；
  - 控制与配平：`T ≡ 0`，`L = n_z m g`（`Ma=1.4 / 13 km` 与 `Ma=4.0 / 29 km` 均取 `n_z = 1.0`），冻结轨迹点速压，8 态 BTT LQI `[α, β, p, q, r, φ, z_α, z_φ]` + 双 20 Hz / ζ=0.70 舵机（`δe ∈ [−20°, +20°]`、`δa ∈ [−10°, +10°]`、速率 `±60°/s`），IMU 默认前机身腹鳍龙骨框 `imu_fwd`（`x = 6.617 m`）并全量计入弹性转角 `ϕ′_θ η` 与角速率 `ϕ′_θ η̇` 反馈。

---

## 二、Stage 1：挂重结构与双刚度自由—自由 SOL103

- **入口**：`D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_unpowered_ase_structure`
- **交互菜单**：无交互菜单。

### 命令行参数

| 参数名 | 别名 | 类型 / 单位 | 默认值 | 可选值 / 范围 | 重复/多值 | 互斥与说明 |
|---|---|---|---|---|---|---|
| `--config` | 无 | `Path` | `<worktree>/project_config_ch5_unpowered_ase.json` | 有效 JSON 文件路径 | 不可重复 | 内部相对路径以配置所在目录为基准 |
| `--run` | 无 | 开关（`bool`） | `False` | 标志开关，不带值 | 不可重复 | 与 `--postprocess-only` 互斥；提交缺失/过期/未通过的 `sol103_E05`/`sol103_E10` 并完成模态与对称性验收 |
| `--postprocess-only` | 无 | 开关（`bool`） | `False` | 标志开关，不带值 | 不可重复 | 与 `--run` 互斥；纯只读复验已有原生输出，0 次求解器调用，不改写 BDF |

- **省略所有开关的行为**：仅准备 `sol103_E05`/`sol103_E10` BDF 并写卡回读校验，状态返回 `PREPARED_NOT_RUN`（退出码 `0`），不启动 Nastran。
- **固定不可调项**：`mass_mount` 固定 `4000 kg @ [8.839, 0, 0]`；刚度倍率固定 `E05=0.5, E10=1.0`；前 50 阶模态（6 刚体 + 44 弹性），自由—自由无气动无预应力；不提供单刚度筛选或强制重算开关。
- **退出码**：`PASS` / `PREPARED_NOT_RUN` 返回 `0`；校验或原生失败返回 `1`；参数互斥/解析错误返回 `2`。

---

## 三、Stage 2：双工况 ZONA51 GAF 导出、隔离盲检 Roger RFA 与四组合原生 PK

- **入口**：`D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_unpowered_ase_gaf_rfa`
- **交互菜单**：无交互菜单。

### 命令行参数

| 参数名 | 别名 | 类型 / 单位 | 默认值 | 可选值 / 范围 | 重复/多值 | 互斥与说明 |
|---|---|---|---|---|---|---|
| `--config` | 无 | `Path` | `<worktree>/project_config_ch5_unpowered_ase.json` | 有效 JSON 文件路径 | 不可重复 | 必须包含根字段与 `stage2_gaf_rfa` 段 |
| `--run` | 无 | 开关（`bool`） | `False` | 标志开关，不带值 | 不可重复 | 与 `--postprocess-only` 互斥；串行提交缺失或未通过验收的 SOL145（双工况 `control_export`/`base_check` 与 4 组合 `pk_replay_*`），完成 RFA 选阶、一次性盲检与 `.mat` 导出 |
| `--postprocess-only` | 无 | 开关（`bool`） | `False` | 标志开关，不带值 | 不可重复 | 与 `--run` 互斥；纯只读复验所有原生文件与 OP4/RFA/PK 结果，0 次求解器调用 |

### JSON 配置参数（`stage2_gaf_rfa`，非 CLI 选项）

| 字段名 | 类型 / 单位 | 默认 / 当前值 | 约束与说明 |
|---|---|---|---|
| `surface_mesh`, `geometry_config`, `rigid_reference_csv`, `atmosphere_reference_mat` | `Path` | 见配置文件 | 必填；相对路径按 JSON 目录解析 |
| `control_meshes` | `dict[str, Path]` | `De_p15`, `De_m15`, `Da_p10` | 必填；用于舵偏旋转轴与正向独立几何核验 |
| `aero_subdivision` | `int` | `4` | 固定为 `4`（23 宏面、9 升力面、6,688 气动 box） |
| `expected_caero_patches` | `int` | `23` | 实际宏面数门槛，不一致时拒绝启动求解 |
| `memory` | `str` | `"8gb"` | 可选 `"8gb"` / `"16gb"`；优先于根字段 `16gb`（高于实测 3.73 GB 工作集与 1.05 GB 稀疏分解建议内存，避免 C 盘页面文件扩容） |
| `timeout_seconds` | `int` (s) | `28800` | 正整数（8 小时/任务）；优先于根字段 `14400` |
| `native_modes` / `selected_native_mode_ids` | `int` / `list[int]` | `22` / `[7,9,12,15,22,8,10,14,16,18]` | 锁定为 Stage 1 验收基底，不可更改 |
| `structural_damping_ratio` | `float` | `0.0` | 固定零结构阻尼 |
| `roger_lag_counts` | `list[int]` | `[12, 16, 20, 24]` | 拟合前预先声明的升序候选集合；工况内同名字段优先；严禁根据 `final_blind` 改参 |
| `beta_min`, `beta_max_floor`, `beta_kmax_factor` | `float` | `0.005`, `5.0`, `2.5` | 几何级数分布的稳定实滞后极点范围 `[beta_min, max(beta_max_floor, beta_kmax_factor*k_max)]` |
| `frequency_rms_tolerance`, `frequency_point_tolerance` | `float` | `0.01`, `0.05` | 各矩阵块实/虚部相对 RMS `<= 1%`、逐点 `<= 5%` |
| `realization_frequency_tolerance` | `float` | `1e-6` | 显式 Roger 状态空间频域回收最大相对误差上限 |
| `pk_*` 门槛 | 数值 | 频率 `1%`、虚轴弹性阻尼比 `1e-4` / 刚体振荡 `5e-4`、离虚轴 Roger-p 阻尼比 `max(1e-4, 5%|ζ|)`、增长率 `max(1e-3, 5%|σ|)`、MAC `0.99` | 原生 PK 可比振荡根（`imag > 0.05 rad/s`）双口径核验（同时记录 `p_vs_pk_continuation_shift`） |
| `conditions` | `list[object]` | `Ma1p4` (`1.4, 13000 m, k_max=3.5`) 与 `Ma4p0` (`4.0, 29000 m, k_max=2.0`) | 每工况预划分不交叉的 `train`(46) / `holdout`(8) / `final_blind`(6) 与 `base_check_k`(10) |

- **环境变量**：自动覆写 `TEMP`/`TMP`/`TMPDIR` 与 `tempfile.tempdir` 至 `scratch_root/tmp`；仅未设置时补 `USERNAME=PC` 与 `COMSPEC=C:/Windows/System32/cmd.exe`。
- **常用组合**：
  - 仅准备检查：`D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_unpowered_ase_gaf_rfa`
  - 正式运行或失败续算：`D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_unpowered_ase_gaf_rfa --config project_config_ch5_unpowered_ase.json --run`
  - 纯后处理复验：`D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_unpowered_ase_gaf_rfa --config project_config_ch5_unpowered_ase.json --postprocess-only`

---

## 四、Stage 3：无动力 BTT-ASE MATLAB 批量求解、Simulink 校验与全套指标分析

### 1. 主入口：`matlab/ch5_ase/run_ch5_unpowered_ase_study.m`

| 参数名（Name-Value） | 类型 | 默认值 | 可选值 / 说明 |
|---|---|---|---|
| `'ConfigPath'` | `char`/`string` | `''`（自动取 worktree 根 `project_config_ch5_unpowered_ase.json`） | 配置文件路径 |
| `'RunSimulink'` | `logical` | `true` | 是否构建 `MA37B_Knee_Unpowered_BTT_ASE.slx` 并执行双端交叉验证 |
| `'MakeFigures'` | `logical` | `true` | 是否在 `results_analysis/figures/` 导出 5 张 300-DPI 图件 |
| `'Conditions'` | `string` 数组 | `["Ma1p4", "Ma4p0"]` | `"Ma1p4"`、`"Ma4p0"` 的子集 |
| `'Variants'` | `string` 数组 | `["E05", "E10"]` | `"E05"`、`"E10"` 的子集 |

- **固定模型参数（源自第三章 `project_config_rigid_r1_closed_loop.json` 与 2026-12-05 口径）**：
  - 舵机 `20 Hz / ζ=0.70`、`δe ∈ [−20°, +20°]`、`δa ∈ [−10°, +10°]`、速率 `±60°/s`；
  - 机动时域 `0–15 s`、输出采样 `dt = 0.002 s`、俯仰 `+2°` 与滚转 `+5°` 余弦平滑阶跃（`[1, 1.5, 8, 8.5] s`）；RK4/Simulink 内部积分步长按 `nSub = max(1, ceil(dt * maxPole / 1.8))` 自适应子步以保证高马赫滞后极点（`Ma=4.0` 为 `1473.7 rad/s`）严格位于 RK4 稳定域内（`Ma=1.4` 保持 `0.002 s`，`Ma=4.0` 自动取 `0.001 s`）；
  - 裕度目标 `GM ≥ 6 dB`、`PM ≥ 45°`、弹性带回差峰值 `≤ −6 dB`、静操纵效率 `η_δe / η_δa ≥ 0.60`、动压裕度 `1.44 q_nom`（开环扫描追踪 10 阶弹性颤振根，闭环追踪全状态极点；纯刚性 `C1` 极点仅评估 12 态刚性闭环子系统）；
  - 物理阵风 `Q_hg` 当前保留 `GustOperator` 接口钩子，默认输出 `NOT_RUN_NO_PHYSICAL_GUST_OPERATOR`（不以舵面双脉冲冒充物理阵风）。

### 2. 核心子函数入口（可独立调用）

- `ch5_ase_parameters(conditionName, variant, 'ImuStation', 'imu_fwd'|'imu_mid'|'imu_aft', 'EnableASE', true|false, 'PointOverride', [], 'GustOperator', [])`
- `ch5_ase_closed_loop(model, xc, 'Filter', [], 'DesignBase', 'rigid'|'flex', 'ComputeReturnPeaks', true|false, 'KOverride', [])`
- `ch5_ase_design_filter(model, xc, 'LowpassOrder', 2|4, 'LowpassHz', [], 'NotchTriggerDB', -8.0, 'MaxNotchesPerChannel', 3, 'NotchZetaZero', 0.015, 'NotchZetaPole', 0.28, 'LeadCenterHz', 0, 'LeadRatio', 1, 'ChannelScale', [1 1])`
- `ch5_ase_simulate(model, cl, 'Trials', ["alpha","roll"], 'DurationS', 15, 'DtS', 0.002, 'ExternalCmdFcn', [], 'RecordHistory', true, 'HistoryStride', 1)`
- `ch5_ase_retune_xc(model, 'Filter', [], 'FilterBuilder', [], 'SeedXc', [1 1 1], 'TopSimulateCount', 8, 'LocalRounds', 4)`
- `ch5_ase_scan_pressure(model, controllers, 'QRatioGrid', [0.5 0.75 1.0 1.2 1.44 1.6 1.8 2.0 2.25 2.5 3.0], 'BisectionTolPa', 5.0)`
- `ch5_ase_evaluate_verdict(model, cl, sim, pressureBoundary, 'ControlEffTarget', 0.60, 'ElasticReturnTargetDB', -6.0, 'QMarginTarget', 1.44)`
- `verify_ch5_simulink(model, cl, 'ModelName', 'MA37B_Knee_Unpowered_BTT_ASE', 'SaveDir', ..., 'ScratchRoot', 'D:/SCRATCH/MA37B_Ch5_ASE', 'SaveModel', true)`
- `ch5_ase_generate_figures(caseStore, imuSweepTbl, figDir)`（从 `ch5_ase_results.mat` 独立重绘全部 5 张 300-DPI 图件）

### 3. 常用 PowerShell 运行命令（强制离 C 盘临时目录）

```powershell
$env:TEMP = "D:\SCRATCH\MA37B_Ch5_ASE\tmp"
$env:TMP = "D:\SCRATCH\MA37B_Ch5_ASE\tmp"
$env:TMPDIR = "D:\SCRATCH\MA37B_Ch5_ASE\tmp"
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null

# 1. 运行 Python 全部单元测试（0 次 Nastran 调用）
Set-Location "E:\Project\PanxDissertation\AeroCtrlStruc_ch5_ase"
& "D:\anaconda3\envs\pyNastran\python.exe" -B -m unittest tests/test_ch5_unpowered_ase_structure.py tests/test_ch5_unpowered_ase_gaf_rfa.py -v

# 2. 运行 MATLAB 单元测试（0 次 Nastran 调用，无真实求解）
& "D:\Program Files\MATLAB\R2026b\bin\matlab.exe" -batch "addpath('matlab/ch5_ase','matlab/rigid6dof','matlab','tests/matlab'); res=runtests('tests/matlab/test_ch5_unpowered_ase.m'); assert(~any([res.Failed]));"

# 3. 执行 Stage 3 完整分析与 Simulink 双端验证（需先通过 Stage 2）
& "D:\Program Files\MATLAB\R2026b\bin\matlab.exe" -batch "addpath('matlab/ch5_ase','matlab/rigid6dof','matlab'); run_ch5_unpowered_ase_study();"
```
