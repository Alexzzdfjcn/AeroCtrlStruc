# MA37B 61 构型变构 DOE 无动力配平、静稳与舵效分析使用说明

本文档对应脚本 [analyze_ma37b_morph_doe_61_unpowered.py](file:///e:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/analyze_ma37b_morph_doe_61_unpowered.py)，基于已完成的 61 构型全速域 CBAERO 与锁定质量惯量数据开展纯后处理无动力特征分析。脚本全程不启动任何外部求解器（CBAERO / Fluent / Sculptor / Pointwise / Nastran / MATLAB / SSH 调用数均为 0），不改动任何历史目录或上游数据源。

## 运行环境与相对路径基准

- 推荐解释器：`D:\anaconda3\envs\pyNastran\python.exe`（需 `numpy`、`scipy`、`matplotlib`、`Pillow`）。
- 工作目录基准：仓库根目录 `e:\Project\PanxDissertation\AeroCtrlStruc`；默认输出目录按仓库根目录解析。
- 环境变量：无必需环境变量。

## 只读输入依赖（脚本内固定路径）

1. `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Morph_DOE_61/results_analysis/morph_doe_61_cbaero_coefficients.csv`（305 行）
2. `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Morph_DOE_61/results_analysis/morph_doe_61_mass_inertia.csv`（61 行）
3. `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Morph_DOE_61/morph_doe_61.json`
4. `output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv`（仅读取 `M00_ref` 10 条 5 Ma 双侧 Fluent 锚点）
5. `output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat`（读取 5 Ma `referenceLD`）
6. `output/MA37B_Morph_unpowered_unlock_prescreen/results_analysis/xns_morph_scan_cases.csv` 与 `xns_strategy_envelope.csv`（用于 `M00_ref` 440 行 MATLAB 回归核验及图 1 十点参照线）
7. `project_config_rigid_r1_closed_loop.json`

## 命令行参数一览

脚本不提供无参数交互菜单；无参数直接执行即采用全部默认值运行完整分析与绘图。

| 参数名 | 类型 / 单位 | 默认值 | 可选值 / 范围 | 是否可重复 / 必填 | 作用说明 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `--output-dir` | `str`（路径） | `output/MA37B_Morph_DOE_61_unpowered_analysis` | 任意可写目录路径 | 否 / 可选 | 指定固定输出根目录，重复运行时覆盖更新同名结果表、图表与报告，不生成时间戳目录。 |
| `--skip-figures` | 布尔开关（`store_true`） | `False` | 传入即 `True` | 否 / 可选 | 仅输出 CSV 数据表、JSON 摘要与 Markdown 报告，跳过 3 张 300 DPI PNG 绘图与布局 QA。 |

## 源码内固定口径（当前命令行不可调）

- 无动力五工况与载荷因子：`Ma = [0.6, 1.4, 4.0, 8.0, 12.0]`，`H = [5, 13, 29, 44, 52] km`，`n_z = [1.0, 1.0, 1.0, 0.89, 0.75]`，`T ≡ 0`，`g = 9.80665 m/s²`。
- 质量口径：非结构质点质量 `4000.0 kg`，位于 BASIC `[x_ns, 0, 0] m`；扫描范围 `x_ns ∈ [6.839, 13.339] m`，基础步长 `0.25 m`，关键站位 `7.350 / 7.739 / 8.839 m`，窗口边界自动加密至 `0.05 m`。
- 硬约束阈值：`|δe| ≤ 20°`（`HARD_20_DEG`），`|δe| ≤ 15°` 且无负舵缺口（`ZERO_ELEVATOR_EXTRAPOLATION_15_DEG`），`SM ≥ [-0.15, 0.02, 0.02, 0.02, 0.0]`，`L/D / referenceLD ≥ 0.95`，`Cn_beta_dynamic > 1e-10`，`Ma ≤ 1.4` 时 `LCDP > 1e-10`，`CD > 0`。
- 配平残差门槛：内部缩放残差 `< 1e-12`，完整六状态分段 RHS 残差 `< 1e-8`；Steiner 与公共参考量往返检查门槛 `< 1e-8 / 1e-12`；`M00_ref` 对既有 MATLAB 10 点预筛 440 行回归门槛 `< 1e-10`。

## 常用运行命令

- **完整分析与 300 DPI 绘图（推荐）**：
  ```powershell
  D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/analyze_ma37b_morph_doe_61_unpowered.py
  ```
- **仅重算数据表与报告（跳过绘图）**：
  ```powershell
  D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/analyze_ma37b_morph_doe_61_unpowered.py --skip-figures
  ```
- **运行单元测试自检**：
  ```powershell
  D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 -m unittest tests/test_ma37b_morph_doe_61_unpowered.py -v
  ```

## 输出产物与退出码

- 正常完成返回退出码 `0`，并在标准输出打印 `analysis_summary.json` 摘要；任一守恒、回归或图表布局 QA 未通过时抛出异常并返回非零退出码。
- 输出位于 `<output-dir>/任务说明.txt` 及 `<output-dir>/results_analysis/`（含 6 张 CSV 表、`analysis_summary.json`、3 张 300 DPI PNG 图、`morph_doe_61_unpowered_analysis_report.md` 及 `文件说明.txt`）。
