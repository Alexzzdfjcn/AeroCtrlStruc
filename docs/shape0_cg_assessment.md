# 基准 0 号构型质心调整收益评估使用说明

本流程基于 `MA37B_Base_AeroCoefficients_fusion.xlsx`（Shape 0）与 0 号结构质量属性 `mass_properties.json`，通过可复用 MATLAB 模块计算非结构集中质量配置与纯质心平移下的载荷配平、严格 `1g` 六自由度配平、本体开环极点及操稳指标，并由 Python 脚本完成独立数值复核与绘图。五工况均使用2026-11-29更新的Fluent/CBAERO融合数据（`MA37B_BASE_NEW_RIGID_STATIC_CONTROL_AERO_FUSION_5MACH_V1`）。

## 1. 入口与调用方式

### MATLAB 主入口与复用函数

```matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof');
summary = run_shape0_cg_assessment();
% 或显式指定配置文件：
summary = run_shape0_cg_assessment('E:/Project/PanxDissertation/AeroCtrlStruc/project_config_shape0_cg_assessment.json');
```

- `run_shape0_cg_assessment(configFile)` 仅有 1 个可选位置参数 `configFile`（char 或 string 标量，无别名），省略时读取项目根目录 `project_config_shape0_cg_assessment.json`。无参数时直接按配置执行全套 187 组配置（935 行工况）评估，不打开交互菜单。
- `base_structure_inertia_from_json(jsonPath)` 读取 pyNastran 导出的 `mass_properties.json`，将正积分惯性积 `[Ixx, Iyy, Izz, Ixy, Ixz, Iyz]` 转为负非对角项的 BASIC 张量并旋转为 FRD 机体系 `inertia_body_kg_m2`。
- `[rowOut, POut, info] = base_cg_shift_parameters(row, P, structMass, spec)` 为通用质心/惯量/力矩迁移函数，支持两种模式：
  - `spec.mode = "conm2"`：传入 `spec.mass_kg`（`N×1` 非负质量，kg）、`spec.xyz_basic_m`（`N×3` BASIC 坐标，m）及可选 `spec.inertia_basic_kg_m2`（`3×3` 或 `3×3×N`，默认 0），按合成质心与 Steiner 平行轴定理更新质量、质心、FRD 惯量及力矩系数。
  - `spec.mode = "pure_cg_shift"`：传入 `spec.delta_xyz_basic_m`（`3×1` BASIC 位移，m），保持质量与惯量不变，仅转移气动力矩参考点。

### Python 独立复核与绘图入口

```powershell
D:\anaconda3\envs\pyNastran\python.exe DOE_Calcu_process/verify_plot_shape0_cg_assessment.py --run-tests
```

- `--config <path>`：可选，配置文件路径，默认 `project_config_shape0_cg_assessment.json`。
- `--run-tests`：可选开关，设置后在独立复核与绘图前先执行 `unittest` 单元测试（检查 Steiner 惯量符号与 FRD 力矩转移方向）。
- 无其它 CLI 选项、无并行核数/仅提取/仅检查/断点恢复开关。

## 2. 配置文件全部字段说明

以下键位于 `project_config_shape0_cg_assessment.json`，**全部必填**（程序无第二套隐含默认值，相对路径以项目根目录 `AeroCtrlStruc` 为基准；无环境变量覆盖，不读取 `project_config.json`）：

| 字段名 | 作用、类型与单位 | 当前配置值 | 约束与说明 |
|---|---|---|---|
| `workbook` | 融合气动 Excel 路径，字符串 | `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_AeroCoefficients_fusion.xlsx` | 必须包含“模型系数”“参考点系数”“静态导数”页，只读不改 |
| `structure_mass_json` | 0 号结构质量属性 JSON 路径，字符串 | `.../MA37B_DOE_Base_New_0/structure/results_analysis/mass_properties.json` | 需含 `mass_kg`、`cg_m`、`inertia_cg_components_kg_m2`，须与工作簿 0 号质量/质心对齐 |
| `output_dir` | 父级输出目录，字符串 | `output/MA37B_Base_shape0_cg_assessment` | 固定输出目录，产物全部写入其 `results_analysis` |
| `shape_id` | 目标构型编号，整数 | `0` | 仅提取对应编号的 5 个配对工况 |
| `nonstructural_mass_levels_kg` | 扫描的非结构质量档位数组，kg | `[2000, 4000, 6000]` | 非负实数数组 |
| `x_ns_bounds_m` | 非结构质量纵向扫描上下限，m | `[6.839, 17.777816619455887]` | BASIC X 坐标，须递增 |
| `x_ns_step_m` | `x_ns` 扫描网格步长，m | `0.25` | 网格自动合并隔框位置与结构质心 |
| `bulkheads` | 真实机身隔框定义数组，结构体 | 见 JSON（`BH1_0.14`, `BH2_0.28`, `BH3_0.49`） | 每项须含 `name`、`x_m`（m）、`z_mean_m`（m） |
| `pure_dx_bounds_m` | 纯质心平移扫描上下限，m | `[-1.80, 0.0]` | BASIC $\Delta x$，负值表示前移 |
| `pure_dx_step_m` | 纯质心平移步长，m | `0.05` | 自动包含右端点 `0.0` |
| `control_limit_deg` | 主舵偏上限，deg | `30` | 用于统计 `controls_within_30deg` 等标志；超限值保留不截断 |
| `tight_control_limit_deg` | 留余量舵偏上限，deg | `25` | 用于统计 `controls_within_25deg` |
| `elevator_sample_limit_deg` | 升降舵气动采样半宽，deg | `15` | 仅影响 `within_sample_domain` 覆盖标记 |
| `aileron_sample_limit_deg` | 副翼采样半宽，deg | `10` | 仅参与覆盖标记（当前对称配平副翼固定 0°） |
| `physical_alpha_bounds_deg` | 攻角求根区间，deg | `[-89, 89]` | 严格位于 `(-90, 90)` 内 |
| `criterion_tolerance` | 判据与零舵效判定容差 | `1e-10` | 正数 |
| `pole_tolerance_per_s` | 开环极点近中性尺度，s⁻¹ | `1e-7` | 正数 |
| `trim_residual_tolerance` | 归一化配平残差容差 | `1e-8` | 正数 |
| `jacobian_comparison_tolerance` | 步长减半 Jacobian 差异容差 | `1e-6` | 正数 |

**源码固定设置**（非配置文件可调）：重力加速度 `g = 9.80665 m/s²`；FRD/NED 坐标系；五工况权重等权 `0.2`；中心线对称布置 `y_ns = cg_struct(2)`（保持横侧向零基准对称）；`z_ns` 主扫描取 `cg_struct(3)`、隔框敏感性组取 `bulkheads.z_mean_m`；不调用 Nastran、CBAERO 或 Fluent。

## 3. 常用验证命令与输出文件

### 静态检查与完整运行

```powershell
# 1. MATLAB Code Analyzer 检查 + 扫描计算
& "D:\Program Files\MATLAB\R2026b\bin\matlab.exe" -batch "addpath('matlab/rigid6dof'); m1=checkcode('matlab/rigid6dof/base_cg_shift_parameters.m'); m2=checkcode('matlab/rigid6dof/base_structure_inertia_from_json.m'); m3=checkcode('matlab/rigid6dof/run_shape0_cg_assessment.m'); assert(isempty(m1)&&isempty(m2)&&isempty(m3)); run_shape0_cg_assessment();"

# 2. Python 单元测试 + 935 行独立数值复核 + 4 张 300-DPI 曲线图
D:\anaconda3\envs\pyNastran\python.exe DOE_Calcu_process/verify_plot_shape0_cg_assessment.py --run-tests
```

### 覆盖与复用行为

- 重复运行 `run_shape0_cg_assessment` 会直接覆盖 `output/MA37B_Base_shape0_cg_assessment/results_analysis/` 下的 CSV、MAT、JSON、TXT（不创建带时间戳的快照目录）。
- 重复运行 `verify_plot_shape0_cg_assessment.py` 会基于当前 CSV 复核并更新 `analysis_summary.json` 中的 `independent_validation` 字段及 4 张 PNG 图。
- 若数学/数值断言失败，脚本返回非零退出码；此前已写入的本任务产物不保证回滚。原始 Excel/BDF 不修改。应检查当前状态并完整重跑，不能因目录中有旧结果就视为本轮通过。

图1绿色区间由6 t档`pass_30deg_count == 5`的实际采样点`x_ns_m`最小/最大值确定；为空时不绘制。该区间只表示已采样点的包络，不证明点间连续可行。舵偏坐标自动包含负舵偏及全部曲线，保留±15°和±30°参考线。

五工况融合的验证边界见`output/MA37B_Base_5Mach_multifidelity/results_analysis/fusion_validation_report.md`：只有4个独立验证构型，各工况18/61个预测位于训练凸包外，其中包含2/4个验证构型。Ma12仅11/15项验证RMSE优于CBAERO，9项R²为负；Cm0、CX_delta_e、CZ_delta_e的RMSE分别由0.0163062、0.0376774、0.0336093增至0.0175373、0.0569072、0.0482692；CZ_alpha零校正后仍为0.575049。配对Mach/高度与局部静气动覆盖不支持连续速域或真实动态稳定性结论。

## 2026-11-30刷新结果的判读

187配置/935行已完成MATLAB及Python独立复核，四张300-DPI图已刷新。4 t@BH1与6 t@BH2满足五工况±15°升降舵幅值、四工况SM>0及五工况L/D提升，但完整局部攻角/舵偏覆盖最多4/5；分别保留Ma4低于攻角下界、Ma8超过上界的外推标记。BH标注采用相对纵坐标，不随新数值挤到边框。精确窗口与数值以当前CSV/JSON及cg_assessment_report.md为准。
