# 当前MA37B工作簿的逐构型载荷配平

本入口按用户确认的口径，读取当前未融合 `MA37B_Base_AeroCoefficients.xlsx` 的“模型系数”，逐项联立 `q*Sref*CL=n_z*mass*g` 与 `Cm=0`，求攻角和升降舵。副翼按工作簿的对称局部模型取零，左右定义为 `+delta_a/-delta_a`。力矩已关于每个构型的实际参考质心，不二次迁移。

当前覆盖61个构型、305项：Ma0.6/5km、Ma1.4/13km、Ma4/29km采用n_z=1；Ma8/44km采用0.89；Ma12/52km采用0.75。质量、质心及各构型参考量均来自本次工作簿，不沿用旧融合算例的统一质量或高度。

## 入口和参数

```matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof');
summary = run_base_trim();
```

`run_base_trim(configFile)`只有一个可选位置实参，无别名：`configFile`为JSON文件路径，char或string标量。省略时固定读取项目根目录的`project_config_base_trim.json`；相对实参按MATLAB当前工作目录解析。没有无参数菜单、工况选择界面或命令行开关，不支持重复或多值实参。无参数运行即计算全部305项，不是仅准备或仅检查。

配置文件本身为必需文件，以下各键均必填；“默认值”指随项目交付的默认JSON内容，代码不对缺失键补默认值。

| 配置键 | 类型/单位 | 默认值 | 作用与范围 |
|---|---|---|---|
| `workbook` | char/string路径 | `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_AeroCoefficients.xlsx` | 只读输入；须有“模型系数”和“静态导数”页及当前61×5唯一键。相对路径按MATLAB当前目录解析 |
| `output_dir` | char/string路径 | `output/MA37B_Base_load_trim` | 项目根目录下的结果父目录；本次默认目录独立于旧融合评价结果 |
| `control_limit_deg` | 正有限标量，deg | `30` | 已定义操纵面的绝对舵限，`abs(delta_e)<=limit`，不把超限解截断 |
| `elevator_sample_limit_deg` | 正有限标量，deg | `15` | 判读原升降舵差分的采样范围，与舵限分开；修改它不生成新的气动覆盖证据 |
| `alpha_search_bounds_deg` | 递增双元素数组，deg | `[-89,89]` | 两元素严格在(-90,90)内；JSON用数组表示。搜索区间不等于局部气动有效区间 |
| `pitch_authority_tolerance` | 正有限标量，1/rad | `1e-10` | `abs(Cm_delta_e)`不超过此值时记为无俯仰舵效，舵偏留NaN |
| `trim_residual_tolerance` | 正有限标量 | `1e-8` | 要求`max(abs((L-L目标)/L目标),abs(Cm))`严格小于此值；数值判据不是气动误差界 |

配置中没有互斥键或可重复键。工况、n_z、质量、CG、Sref/Cref/Bref、气动系数和攻角展开点必须来自每一行，不能用环境变量覆盖。唯一优先关系为显式`configFile`选择的JSON优先于默认JSON；没有额外环境变量。源码固定使用`g=9.80665 m/s²`、721点搜索网格、中心区间内的`fzero/TolX=1e-13`，多根时选择距原`alpha0`最近的已检出根；不支持从配置调整求解网格、核数、图形界面或迭代停止规则。

`base_load_trim(row,options)`为数值函数，两个实参均必填、无别名。`row`是单行table，需含`mass (kg)、Sref (m2)、Cref (m)、q (Pa)、alpha0 (rad)、n_z`及九项纵向系数；`options`需含`alpha_search_bounds_deg、pitch_authority_tolerance、trim_residual_tolerance`。角导数每rad，力N，长度m，面积m²。其返回结构包含数学配平、原攻角对照、根数及残差；该函数本身不读写文件，不计算舵限，舵限与覆盖由批处理入口统一判读。

## 计算与结果定义

九项气动输入为CX0/CZ0/Cm0及各自的alpha、delta_e导数。使用局部公式`C=C0+C_alpha*(alpha-alpha0)+C_delta_e*delta_e`，`CL=CX*sin(alpha)-CZ*cos(alpha)`，不混用其他页的力系数。静态导数页仅通过构型/H/Ma唯一键提供局部攻角上下界。

主结果联立升力和质心俯仰力矩；`fixed_alpha_elevator_deg=-rad2deg(Cm0/Cm_delta_e)`只在原表参考攻角令Cm为零，其对应`L/(mg)`不保证等于目标n_z，不能替代主结果。保留超±30°或局部采样范围的数学解并明确标注。负CD原值保留并记录，不改成正阻力。

这里的n_z沿用源表“气动升力/(mg)”定义，不包含推力法向分量，也未解轴向推进平衡。尤其n_z<1时，不将结果称为完整直线定高匀速1g六自由度平衡。俯仰力矩平衡舵角不依赖惯量，本次不借用旧共同惯量、不求新模态或操稳指标。

状态`LIFT_AND_PITCH_BALANCED`表示本次数学方程残差通过；`NO_ALPHA_ROOT`为搜索中未找到根；`NO_ELEVATOR_PITCH_AUTHORITY`为舵效不足。无解保留NaN和原因。总状态为`COMPLETED_WORKBOOK_LOAD_TRIM`，若存在未解项则为`COMPLETED_WITH_UNSOLVED_ROWS`；两者不表示全部舵限或气动覆盖通过。输入校验、文件读取或残差断言失败时抛出MATLAB异常，`matlab -batch`返回非零退出码，不能凭旧结果文件宣称新运行成功。

## 常用操作

在MATLAB中实际计算全部工况：

```matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof');
summary = run_base_trim();
```

选择另一份完整配置（仍计算61×5，不提供单点筛选开关）：

```matlab
summary = run_base_trim('E:/Project/PanxDissertation/AeroCtrlStruc/project_config_base_trim.json');
```

只读已生成结果，不重算：

```matlab
folder = 'E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_Base_load_trim/results_analysis';
T = readtable(fullfile(folder,'trim_summary.csv'),'TextType','string');
T(T.shape_id==0,{'Mach','H_km','n_z','trim_alpha_deg','elevator_deg'})
```

只做源码静态检查，或运行临时解析夹具回归（不读取正式工作簿、不调用求解器）：

```matlab
checkcode('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof/base_load_trim.m','-id')
checkcode('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof/run_base_trim.m','-id')
r = runtests('E:/Project/PanxDissertation/AeroCtrlStruc/tests/matlab/test_base_load_trim.m');
assert(all([r.Passed]) && ~any([r.Incomplete]));
```

没有原生求解器的`--run`、失败自动重试、恢复检查点或复用旧解模式。修正输入后重新调用会重算305项，覆盖本入口的CSV、MAT、JSON及两份TXT说明，不归档旧结果、不新建时间戳目录；不删除其他文件。MATLAB运行不会重建Excel和报告，状态将其标为待更新，复算后不能把旧表/报告作为新结果。失败后须解决实际错误再重新调用；本入口不清理历史任务或输入目录。

固定产物位于`output/MA37B_Base_load_trim/results_analysis`：`trim_summary.csv`为逐项值，`condition_counts.csv`为数量，`trim_results.mat`含trims/inputs/cfg/summary，`analysis_summary.json`为本次状态，`trim_elevator.xlsx`为61×5舵角矩阵和305项明细，`trim_report.md`为本次报告。父级`任务说明.txt`说明来源和依赖，`文件说明.txt`解释具体字段。
