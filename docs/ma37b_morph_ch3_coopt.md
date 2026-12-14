# 第 3 章刚性变构—控制协同优化（R4–R7）使用说明

本套工具面向第 3 章 §3.3–§3.4（工作流程 R4–R7）的刚性两级多保真代理建模、同硬件气动—控制协同优化、四构型独立 Fluent 端到端验证及论文图表与报告导出，包含三个衔接入口：

1. **MATLAB 计算引擎**：`matlab/morph_coopt/run_morph_ch3_coopt.m`（及全量核验入口 `matlab/morph_coopt/verify_morph_ch3_coopt.m`）。
2. **Python 后处理、论文插图与报告入口**：`DOE_Calcu_process/run_ma37b_morph_ch3_coopt.py`。
3. **§3.2 新基准质量与校准入口**：`DOE_Calcu_process/run_ma37b_ch3_7775_baseline_calibration.py`，调用 `matlab/morph_coopt/morph_ch3_7775_base_calibration.m`。

§3.3 的默认调用继续在旧版锁定共享硬件（$x_g^*$、$x_{s0}$ 裸结构质量 31535.2671 kg、非结构质量 4000 kg 位于 $x_w^{R*} = x_{\mathrm{ns}} = 7.350\ \mathrm{m}$，全机总质量 35535.2671 kg）与无动力再入滑翔冻结轨迹点 BTT 双通道控制口径（$T \equiv 0$）下执行，只读引用既有 61 构型 CBAERO、质量惯量与 16 构型 Fluent 汇总表，不调用外部 CFD、网格或有限元求解器。

新基准采用翼面厚度 `[7 7 7 5]` mm，先运行下文 §3.2 校准入口，再将其质量 CSV、采用站位、参考 MAT 和采用点 JSON 显式传给 §3.3。每次 §3.3 内部保持输入硬件固定。

## 1. MATLAB 计算引擎参数与运行规则

### 1.1 入口与无参数行为

- 正式计算入口：`run_morph_ch3_coopt(options)`，无交互菜单；无参数或传入空结构体 `struct()` 时直接以默认参数执行正式五马赫协同优化并写入默认输出目录。
- 独立自测与回归入口：`verify_morph_ch3_coopt`（无参数），执行全部 29 个 `.m` 文件 `checkcode` 静态检查、15 项单元与完整临时冒烟测试及既有 `verify_unpowered_piecewise_xns_xc_diagnosis` 回归；全部自测产物写入系统临时目录 `tempdir`。

### 1.2 `options` 结构体全部参数（`morph_ch3_options.m`）

`options` 为标量结构体，全部 19 个字段均可选，传入未定义字段会报错；无别名、无环境变量覆盖。路径参数为字符向量或标量字符串，相对路径统一以 `project_dir` 为基准解析。

| 字段名 | 类型 / 单位 | 默认值（正式） | `smoke_mode=true` 默认覆盖值 | 有效范围与说明 |
| :--- | :--- | :--- | :---: | :--- |
| `project_dir` | `char` / `string` | `E:/Project/PanxDissertation/AeroCtrlStruc` | 同左 | 仓库根目录；作为其余相对路径的基准 |
| `cbaero_csv` | `char` / `string` | `.../MA37B_Morph_DOE_61/results_analysis/morph_doe_61_cbaero_coefficients.csv` | 同左 | 61 构型 × 5 Ma CBAERO 系数表（只读） |
| `mass_csv` | `char` / `string` | `.../MA37B_Morph_DOE_61/results_analysis/morph_doe_61_mass_inertia.csv` | 同左 | 61 构型裸结构质心、惯量与参考量表（只读） |
| `fluent_csv` | `char` / `string` | `.../MA37B_Morph_DOE_Fluent_5Mach_6states/results_analysis/..._model_coefficients.csv` | 同左 | 16 构型 × 5 Ma Fluent 6 状态系数表（只读） |
| `output_dir` | `char` / `string` | `<project_dir>/output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis` | 同左 | 固定产物目录；为空字符串时使用默认路径 |
| `x_ns_m` | `double` (m) | `7.35` | 同左 | 非结构质量纵向站位；有限实 double 标量，$x_{\mathrm{ns}} \in [5.5,11.5]\ \mathrm{m}$ |
| `expected_bare_mass_kg` | `double` (kg) | `NaN` | 同左 | 正有限值时核对裸质量，绝对误差严格小于 $10^{-5}\ \mathrm{kg}$；`NaN` 跳过期望值核对，61 行质量一致性始终检查 |
| `baseline_thickness_mm` | `double` 1×4 (mm) | `[6 5 14 4]` | 同左 | 正有限实数行向量，顺序为内翼、外翼、尾翼、主翼内部梁/肋腹板；用于基准登记，质量以输入 CSV 为准 |
| `reference_ld_mat` | `char` / `string` | `output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat` | 同左 | 必须含正有限 1×5 `reference`，作为 $K_A$ 分母 |
| `x_b_star_file` | `char` / `string` | 空字符串 | 同左 | 采用点来源登记；空表示自动/旧来源，相对路径基于 `project_dir` |
| `smoke_mode` | `logical` | `false` | `true` | 仅在对应字段未显式传入时切换为小候选冒烟配额 |
| `pf_max_candidates` | 正整数 `double` | `120` | `12` | 固定共享构型 $P_F^R$ 联合优化候选配额 |
| `pm_max_candidates_per_mach` | 正整数 `double` | `120` | `15` | 逐马赫变构 $P_M^R$ 单工况候选配额 |
| `refine_rounds` | 非负整数 `double` | `2` | `1` | 联合 Pareto 前沿连续局部精搜轮数 |
| `static_pool_size` | 正整数 `double` | `10000` | `256` | 确定性 Halton 空间填充预筛样本数 |
| `static_local_starts` | 正整数 `double` | `4` | `2` | 纯气动局部模式搜索起点数 |
| `static_local_steps` | 正整数 `double` | `18` | `6` | 每起点有界模式搜索最大步数 |
| `joint_refine_seeds` | 正整数 `double` | `3` | `1` | 每轮前沿局部精搜种子数 |
| `verbose` | `logical` | `true` | 同左 | 是否输出各阶段进度与耗时日志 |

### 1.3 源码固定口径与 RK4 编译加速机制

下列物理与仿真口径固定于源码中，不通过 `options` 开放修改：

- **工况与设计域**：$\mathrm{Ma} = [0.6, 1.4, 4, 8, 12]$，高度 $[5, 13, 29, 44, 52]\ \mathrm{km}$，离心减载因子 $n_z = [1.0, 1.0, 1.0, 0.89, 0.75]$；连续三维变构域 $x_m = (\Lambda_o, \Gamma_o, \Gamma_t) \in [-40^\circ, 40^\circ] \times [0, 2500]\ \mathrm{mm} \times [-25^\circ, 30^\circ]$。
- **训练/验证划分**：16 个 Fluent 构型固定划分为 12 个拟合构型（`0, 8, 10, 17, 23, 32, 40, 43, 45, 47, 52, 54`）与 4 个独立留出验证构型（`38, 55, 56, 58`），全流程固定无随机状态。
- **静态、动态与严格飞行品质硬约束**：配平升降舵 $\lvert\delta_{e,\mathrm{trim}}\rvert \le 20^\circ$、静裕度 $\mathrm{SM} \ge [-0.15, 0.02, 0.02, 0.02, 0.0]$、升阻比 $L/D \ge 0.95\,(L/D)_{\mathrm{ref}}$、$C_{n\beta,\mathrm{dyn}} > 10^{-10}$、$\mathrm{Ma} \le 1.4$ 时 $\mathrm{LCDP} > 10^{-10}$；闭环 15 s 非线性 RK4（步长 0.002 s）硬限幅 $\lvert\delta_e(t)\rvert \le 40^\circ$、$\lvert\delta_a(t)\rvert \le 20^\circ$、舵速 $\le 60^\circ/\mathrm{s}$ 无饱和，频域裕度 $\mathrm{GM} \ge 6\ \mathrm{dB}$、$\mathrm{PM} \ge 45^\circ$，并叠加严格飞行品质硬约束（俯仰 90% 上升时间 $t_{90,\alpha} \le 3.0\ \mathrm{s}$、俯仰超调 $\le 15\%$、$8\ \mathrm{s}$ 俯仰保持误差 $\le 5\%$、$8\ \mathrm{s}$ 滚转到达率 $\ge 85\%$，由共享函数 `morph_ch3_flying_qualities.m` 统一判定）。
- **控制器搜索空间与预算**：沿用 1-DOF LQI 与 3 维权重 $x_c = [x_{c,\mathrm{att}}, x_{c,\mathrm{int}}, x_{c,\mathrm{in}}] \in [0.001, 16] \times [0.0625, 4096] \times [0.004, 256]$；正式与冒烟模式每工况控制搜索均为 49 点全覆盖对数初筛网格（含默认 `[1, 1, 1]`）+ 6 轮双周期（三轴各访问 2 次）共 24 点局部精搜（合计 73 评次/工况），不缩短 15 s 仿真时长。
- **临时目录 MEX 加速**：投影 RK4 默认优先将嵌入在 `morph_ch3_rk4_source.m` 中的 C99 源码按 SHA-256 哈希编译缓存至 `tempdir/morph_ch3_rk4_mex/<hash>`（MSVC 环境下自动启用 `/openmp` 最多 8 线程），仓库目录内不生成 `.c/.obj/.mexw64`；若本机无可用 C 编译器或编译失败，则自动回退至纯 MATLAB 等价内核，`chapter3_coopt_summary.json` 中以 `rk4_backend` 记录实际后端。
- **输出覆盖规则**：同一 `output_dir` 重复运行时直接更新 15 项标准产物及 `文件说明.txt`/`任务说明.txt`，不清理无关文件，不从旧结果自动续算；异常时抛出错误并返回非零退出码。

## 2. Python 后处理、插图与报告入口参数

入口脚本为 `DOE_Calcu_process/run_ma37b_morph_ch3_coopt.py`，推荐使用项目环境 `D:/anaconda3/envs/pyNastran/python.exe`（仅使用标准库及已安装的 `numpy`、`matplotlib`、`Pillow`）。

### 2.1 全部命令行参数与默认行为

无交互菜单，无必填参数；不传参数时默认只读校验 `output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis` 下的 MATLAB 结果，导出第 4 章继承 JSON、5 张 300 DPI 论文插图（含俯仰与滚转双通道非线性响应）、研究报告与说明文件。

| 参数 / 别名 | 类型 / 默认值 | 组合与前置约束 | 作用说明 |
| :--- | :--- | :--- | :--- |
| `-h` / `--help` | 无值开关 | 独立使用 | 显示帮助信息并退出 0 |
| `--results-dir` | 路径，默认 `output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis` | 相对路径以仓库根目录为基准 | 指定 MATLAB 产物读取目录及报告/图表写出目录 |
| `--run-matlab` | 无值开关，默认 `False` | 可与 `--matlab`、`--smoke-mode` 组合 | 先调用本地 MATLAB 执行 `run_morph_ch3_coopt`，成功后再执行 Python 汇总与绘图 |
| `--matlab` | 路径，默认 `D:/Program Files/MATLAB/R2026b/bin/matlab.exe` | 仅 `--run-matlab` 时生效 | 指定本地 MATLAB 可执行文件路径 |
| `--smoke-mode` | 无值开关，默认 `False` | **必须与 `--run-matlab` 合用**，单独传入报错退出 2 | 以 `smoke_mode=true` 调用 MATLAB 冒烟配置 |
| `--no-figures` | 无值开关，默认 `False` | 可与上述任意合法组合并存 | 跳过 5 张 300 DPI PNG 绘图，仅执行校验、继承 JSON 与报告导出 |

### 2.2 退出码与异常行为

- 退出码 `0`：全部校验通过、Pareto 严格非支配性与锚点支配关系核验通过、全部生成图表通过 `layout_qa`（零画布越界、零文字重叠、零图例压数据区、DPI 为 300）。
- 退出码 `2`：命令行参数非法（如单独使用 `--smoke-mode`）。
- 非零异常退出：缺少必需 MATLAB CSV/JSON、MATLAB 退出码非零、Pareto 违反非支配性或图件布局 QA 未通过。

## 3. 常用命令示例

### 3.1 MATLAB 独立自测与正式计算

```powershell
# 1. 运行 MATLAB 全量静态检查、15 项单测与既有无动力回归（产物仅入 tempdir）
& 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe' -batch "cd('E:/Project/PanxDissertation/AeroCtrlStruc'); addpath('matlab/morph_coopt'); verify_morph_ch3_coopt;"

# 2. 运行正式第 3 章全量五马赫协同优化（约 25–35 分钟，启用 MEX OpenMP）
& 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe' -batch "cd('E:/Project/PanxDissertation/AeroCtrlStruc'); addpath('matlab/morph_coopt'); s=run_morph_ch3_coopt(struct()); disp(s);"

# 3. 临时目录冒烟试算
& 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe' -batch "cd('E:/Project/PanxDissertation/AeroCtrlStruc'); addpath('matlab/morph_coopt'); s=run_morph_ch3_coopt(struct('smoke_mode',true,'output_dir',tempname)); disp(s);"
```

### 3.2 Python 后处理、绘图与单元测试

```powershell
# 1. 默认只读汇总已有 MATLAB 正式输出，生成 5 张 300 DPI 插图、第 4 章继承 JSON 与报告
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_ch3_coopt.py

# 2. 仅执行校验、继承 JSON 与报告导出（不绘图）
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_ch3_coopt.py --no-figures

# 3. 一键调用 MATLAB 正式求解并紧接生成图表与报告
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_ch3_coopt.py --run-matlab

# 4. 运行 Python 离线单元测试（自包含临时夹具，含 VNote LaTeX 语法与布局 QA 检查）
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 -m unittest tests/test_ma37b_morph_ch3_coopt.py -v
```

## 4. 标准输出产物清单

全部产物固定写入 `output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/`（父级 `output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/任务说明.txt` 同步更新）：

- **MATLAB 代理与验证产物**：`multifidelity_stage1_metrics.csv`、`multifidelity_stage2_metrics.csv`、`multifidelity_61_corrected_aero.csv`、`holdout_4pt_aero_comparison.csv`、`holdout_4pt_closedloop_comparison.csv`。
- **MATLAB 协同优化与回代产物**：`pareto_PF_joint.csv`、`pareto_PM_per_mach.csv`、`pareto_PM_joint.csv`、`strategy_comparison_summary.csv`、`strategy_per_mach_details.csv`、`contribution_decomposition.csv`、`selected_trajectories.csv`、`backsubstitution_candidates.csv`、`chapter3_coopt_results.mat`、`chapter3_coopt_summary.json`。
- **Python 汇总、继承与论文插图产物**：
  - `chapter3_adopted_morph_strategies.json`：供第 4 章静气弹路线 A 原样继承的结构化共享硬件与代表策略登记。
  - `ma37b_morph_ch3_coopt_report.md`：第 3 章 §3.3–§3.4 气动—控制协同优化研究报告（VNote LaTeX 格式）。
  - `analysis_summary.json`：Python 独立核验、四构型误差汇总与 300 DPI 插图布局 QA 指标。
  - `fig_ch3_multifidelity_holdout_validation.png`、`fig_ch3_pareto_and_decomposition.png`、`fig_ch3_morph_schedule_and_margins.png`、`fig_ch3_closedloop_time_responses.png`、`fig_ch3_roll_time_responses.png`：5 张 300 DPI 论文插图（其中后两张分别为俯仰攻角跟踪与滚转角跟踪/侧滑抑制/副翼响应）。
  - `文件说明.txt`：目录产物逐项清单。

## 5. §3.3 Python 新增硬件参数

以下参数均无别名、可省略；单值参数重复时采用最后一次值，四值参数每次须完整给出四个值。路径相对项目根目录解析。默认不传入 MATLAB，保留 `morph_ch3_options` 的旧默认；只做后处理时以已有 `chapter3_coopt_summary.json` 为硬件依据，显式参数与摘要不一致会报错。

| CLI 参数 | 类型、单位、默认值 | 行为与前置条件 |
| :--- | :--- | :--- |
| `--mass-csv` | 路径，默认省略 | 转交 MATLAB `mass_csv`；61 行，裸质量一致，BASIC 质心与 FRD 裸惯量列与旧表同名 |
| `--x-ns-m` | 浮点数、m，默认省略 | 转交 `x_ns_m`，有限值范围为 $[5.5,11.5]$；单次计算内锁定 |
| `--expected-bare-mass-kg` | 正有限浮点数、kg，默认省略 | 转交 `expected_bare_mass_kg`，用于防止误用旧质量表 |
| `--baseline-thickness-mm` | 四个正有限浮点数、mm，默认省略 | 转交 `baseline_thickness_mm`；顺序为内翼、外翼、尾翼、主翼内部梁/肋腹板，不自动修改质量表 |
| `--reference-ld-mat` | 路径，默认省略 | 转交 `reference_ld_mat`，要求正有限 1×5 `reference`，五马赫顺序不变 |
| `--x-b-star` | 路径，默认省略 | 转交 `x_b_star_file` 并供 Python 读取外形参数和结构基准名称；默认从 MATLAB 摘要登记的路径读取，空则使用旧采用点 JSON |
| `--calibration-summary` | 路径，默认省略 | Python 只读校准摘要，在报告增加新旧基准衔接信息；不作为未知字段传给 MATLAB |
| `--legacy-comparison-csv` | 路径，默认省略 | 只读旧策略快照，至少含 `strategy`、`K_A`、`J_C`；报告按相同策略名列出新旧指标 |

MATLAB 摘要额外保存 `baseline_thickness_mm`、`bare_mass_kg`、`nonstructural_mass_kg`、`total_mass_kg`、`x_ns_m`、`reference_ld`、`legacy_reference_ld`、`reference_ld_mat`、`x_b_star_file`、`mass_csv`。Python 交接 JSON 的 `shared_hardware` 同步登记厚度、采用文件和两套归一化向量。历史分母仅用于说明口径差异；不同分母下的 $K_A$ 不直接解释为纯气动收益。

## 6. §3.2 新基准校准入口

该入口先读取 61 个机身与固定 Knee 的 BDF，在内存修改指定 PSHELL 厚度；随后用五分组原点质量属性合成 61 个变构样本。四组 PID 为 `wi={6,10}`、`wo={4,8}`、`tail={5,9}`、`wr={13000009,13000010}`，其中 `wr` 为主翼内部梁/肋腹板，其余属性保持来源值。质量计算调用与 `check_model` 相同的 pyNastran `mass_properties`，不写回 BDF。

无参数执行质量准备，默认不启动 MATLAB。依赖指定 Python 环境中的 NumPy、pyNastran；MATLAB 正式校准需要现有融合工作簿、原 4D 配置与 Knee 原生 Fluent CSV。所有路径相对项目根目录解析；无环境变量、交互菜单、自动失败重试或外部求解选项。参数无别名，单值重复采用最后一次值，多值厚度每次须给四项。

| Python CLI 参数 | 类型、单位 | 默认值 | 范围、作用及组合 |
| :--- | :--- | :--- | :--- |
| `--output-dir` | 路径 | `output/MA37B_Base_7775_baseline_calibration` | 父级任务目录，产物写入其 `results_analysis`；可指向系统临时目录用于核验 |
| `--thickness-mm` | 四个浮点数、mm | `7 7 7 5` | 正有限数，内翼/外翼/尾翼/主翼内部梁/肋腹板；文件名仍保留 `7775`，真实厚度以 JSON 字段为准 |
| `--mass61-json` | 路径 | `E:/Project/PanxDissertation/AeroCtrlStruc_ch4_static/output/MA37B_Ch4_Static_Aeroelastic/step5_doe_7d/ch4_morph61_5group_mass.json` | 61 样本 `fixed/wi/wo/tail/wr` 原点惯量及 BASIC 质心来源，只读 |
| `--workers` | 整数 | `6` | 正整数；仅 BDF 质量核算的进程数，不控制 MATLAB、MEX 线程 |
| `--matlab` | 路径 | `D:/Program Files/MATLAB/R2026b/bin/matlab.exe` | 仅与 `--run-matlab` 合用时执行本地 `-batch` |
| `--run-matlab` | 布尔开关 | 关闭 | 质量准备后进行完整 4D 搜索与原生站位校准，成功后更新合成质量列及新采用点 |
| `--force-mass` | 布尔开关 | 关闭 | 重新读取全部 62 个 BDF；省略时复用厚度、行数和 BDF 大小/修改时间一致且质量属性有效的已验证缓存 |
| `--no-report` | 布尔开关 | 关闭 | 跳过 Markdown、`任务说明.txt` 和 `文件说明.txt`；质量与校准数值产物仍生成 |

MATLAB 可直接调用 `morph_ch3_7775_base_calibration(options)`。无参数执行完整校准，其全部可选字段如下；未知字段报错，所有路径为字符向量或标量字符串，相对 `project_dir` 解析：

| 字段 | 类型、单位、默认值 | 作用 |
| :--- | :--- | :--- |
| `project_dir` | 路径，默认由本文件位置向上三级确定 | 只读配置、工作簿与历史数据的项目根目录 |
| `output_dir` | 路径，默认 `output/MA37B_Base_7775_baseline_calibration/results_analysis` | 已准备质量文件所在目录及校准输出目录；空字符串采用默认 |
| `baseline_thickness_mm` | 正有限实 `double` 1×4、mm，默认 `[7 7 7 5]` | 必须与 Knee 质量缓存厚度完全相等 |

固定设置：87 个线性趋势 Matern 5/2 ARD Universal Kriging 模型；PSO 与 NSGA-II 各使用种子 `[11 23 37 53 71]`、种群 80、49 代，每次 4000 评次，设计范围与原 §3.2 一致。4D 搜索沿用原对称载荷配平算法中非结构质量位于裸质心高度的定义；原生站位校准及 §3.3 使用 BASIC $[x_{\mathrm{ns}},0,0]$ 的完整三维质量合成。所需 `rigid6dof/private` 函数只读复制到系统临时目录，保持原实现并在退出时恢复 MATLAB 路径。

原生站位网格为 $x_{\mathrm{ns}}\in[6.839,11.50]\ \mathrm{m}$ 内所有 0.05 m 整倍数，即从 6.85 m 开始；另外登记旧站位 7.35 m、名义等质心站位 8.506 m、根据实际质量计算的精确等纵向质心站位及新 4D Knee 站位。每站先检查五马赫静态约束和 $\lvert\delta_e\rvert\le15^\circ$ 采样覆盖，通过后再以既有 73 评次搜索检查无动力 BTT R1 与严格飞行品质。采用全可行网格上 $K_A$ 最大化与峰值配平舵偏最小化的严格非支配前沿，归一化后最大化收益减代价，平局采用最小站位，不沿用旧 Knee 到 7.35 m 的经验偏移。

原生 Knee 的五状态 Fluent 表沿用 §3.2 单线性升降舵导数；站位筛选的采样角度约束按绝对舵偏判断，负侧未实测标志保留在逐工况记录中。§3.3 仍使用原双侧割线与原控制物理模型。

原厚度 BDF 核验尺度为质量 $10^{-6}\ \mathrm{kg}$、质心 $10^{-7}\ \mathrm{m}$、惯量相对误差 $10^{-6}$。五分组原厚度结果对旧变构 CSV 严格核对质量差小于 $10^{-7}\ \mathrm{kg}$、质心差小于 $10^{-8}\ \mathrm{m}$，惯量 Frobenius 相对差须小于 $10^{-3}$，并记录实际差异；原厚度 `M00_ref` 另与原生 Knee `mass_properties.json` 严格核对，三个尺度依次为 $10^{-6}\ \mathrm{kg}$、$10^{-7}\ \mathrm{m}$、$10^{-6}$。新厚度 `M00_ref` 与新 Knee 的比较尺度依次为 $10^{-5}\ \mathrm{kg}$、$10^{-7}\ \mathrm{m}$、$10^{-6}$，61 构型裸质量极差小于 $10^{-7}\ \mathrm{kg}$，全部 FRD 裸惯量须正定。

新基准统一采用与第3.2节及第4章一致的 pyNastran 质心集总惯量；历史变构 CSV 的单元内分布式二阶矩积分保留为差异对照，实际 Frobenius 相对差约为 0.018% 至 0.036%。`prepare_morph_mass` 返回的审计字典写入 `analysis_summary.json` 的 `mass_audit`：`legacy_csv_inertia_relative_diff` 保存 `min`、`max`、`M00_ref`，`m00_Ixx_diff_kg_m2` 定义为历史 CSV 减集总值；同时保留原厚度及新厚度 `M00_ref` 的严格原生核对误差、质量/质心最大差和质量极差。缓存复用也校验 Knee JSON 的有限性与正定性。

产物包括 `base_doe_61_mass_7775.csv`、`knee_bare_mass_7775.json`、与旧列模式完全一致的 `morph_doe_61_mass_inertia_7775.csv` 和 `analysis_summary.json`；校准后新增 `base_7775_4d_representatives.csv`、`base_7775_xns_scan.csv`、`base_7775_calibration_summary.json`、`base_7775_calibration_results.mat` 和 `x_b_star_7775.json`。MAT 保存正有限 1×5 `reference`；CSV 的 `combined_*` 在校准前用旧站位作准备，校准成功后全部用最终采用站位更新。报告 `base_7775_calibration_report.md` 在校准完成时列出四类4D代表点与同站位锁定外形的对照，以及旧站位、精确等质心站位、4D Knee同站位与最终采用站位的原生指标和通过标志；说明文件分别位于父级根目录和 `results_analysis`，仅列本次产物并登记实际五分组JSON路径。

输入核对失败或无全可行采用站位时异常退出；命令行错误退出码 2，正常完成退出码 0。重复运行更新所管理的同名文件，不创建时间戳目录，不恢复未完成的 MATLAB 搜索。校准失败状态保存在摘要中，不生成新的采用 JSON。

审阅后执行新基准正式流程的示例：

```powershell
# 仅准备质量；不执行正式搜索
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_ch3_7775_baseline_calibration.py

# 完整 §3.2 校准；使用统一质心集总惯量
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_ch3_7775_baseline_calibration.py --run-matlab --workers 6

# §3.3 正式采用参数从校准 JSON 读取；使用单独新目录
$calDir = 'E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_Base_7775_baseline_calibration/results_analysis'
$adopted = Get-Content -LiteralPath "$calDir/x_b_star_7775.json" -Raw -Encoding UTF8 | ConvertFrom-Json
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_ch3_coopt.py --run-matlab --results-dir output/MA37B_Morph_Ch3_7775_AeroCtrl_CoOpt/results_analysis --mass-csv "$calDir/morph_doe_61_mass_inertia_7775.csv" --x-ns-m $adopted.x_ns_m --expected-bare-mass-kg $adopted.mass_struct_kg --baseline-thickness-mm 7 7 7 5 --reference-ld-mat "$calDir/base_7775_calibration_results.mat" --x-b-star "$calDir/x_b_star_7775.json" --calibration-summary "$calDir/base_7775_calibration_summary.json"

# 三套离线 unittest；不触发任何真实求解器或正式优化
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 -m unittest tests.test_ma37b_morph_ch3_coopt tests.test_ma37b_ch3_7775_baseline_calibration tests.test_ma37b_morph_ch3_geometry_comparison -v
```

## 7. 优化前后变构外形对比图入口

入口脚本为 `DOE_Calcu_process/plot_ma37b_morph_ch3_geometry_comparison.py`，只读读取 61 构型原生同拓扑 `.msh`（7283 节点 / 14562 三角面片）与策略交接 JSON，拟合 7 项精确运动学基底并通过 61 点解析 LOOCV（要求最大顶点误差 $< 10^{-3}\ \mathrm{mm}$，实测 $8.80\times 10^{-6}\ \mathrm{mm}$）后重建基准 `M00_ref`、联合固定 $P_F^{R*}$ 与 $P_M^{R*}$ 五马赫优选外形，不调用 Sculptor 或外部求解器。无交互菜单、无环境变量、无别名；所有路径相对项目根目录解析，输出目录不得位于只读 `ModelDesign` 目录内。

| 参数名 | 类型 / 单位 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `-h` / `--help` | 无值开关 | 关闭 | 显示参数说明并退出 0 |
| `--handoff-json` | 路径 | `output/MA37B_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_adopted_morph_strategies.json` | 第 3 章策略交接 JSON（含 `P_F_R_star_knee` 与 `P_M_R_star_knee`） |
| `--morph-root` | 路径 | `<ModelDesign>/Aerodynamic_calculation/MA37B_Morph_DOE_61` | 61 构型原生 `.msh` 与 `morph_doe_61.json` 根目录（只读） |
| `--baseline-msh` | 路径 | `<ModelDesign>/Aerodynamic_calculation/MA37B_Base_Knee_Validation/Zero/MA37B_Base_Knee.msh` | 基准 `M00_ref` 原生 `.msh`（只读） |
| `--output-dir` | 路径 | 省略时同 `--handoff-json` 所在目录 | 固定输出目录；原地更新两张 PNG、汇总 JSON 并幂等追加 `文件说明.txt` |
| `--dpi` | 正整数 | `300` | 输出 PNG 分辨率；非正数报错退出 2 |

产物包括 `fig_ch3_morph_geometry_3d_gallery.png`（6 构型三维 Lambertian 光照网格与相对 `M00_ref` 节点位移幅值云图）、`fig_ch3_morph_geometry_three_view_overlay.png`（XY/XZ/YZ 等比例精确轮廓叠合及右外翼后掠、右 V 尾折转与右外翼上反三组局部放大）及 `morph_geometry_comparison_summary.json`。

```powershell
# 默认直接为当前第 3 章采用策略生成两张 300 DPI 外形对比图与几何汇总 JSON
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/plot_ma37b_morph_ch3_geometry_comparison.py
```
