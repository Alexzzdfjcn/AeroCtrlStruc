# MATLAB 架构与整理说明

## 2026-12 现行 `MA37B_RT` MATLAB 7 模块架构说明

现行 12 分区三控制面—翼面三变形量构型（`MA37B_RT`）通过 [matlab/setup_aeroctrlstruc.m](../matlab/setup_aeroctrlstruc.m) 显式注册 7 个活跃模块（不递归加载测试、结果或 `private` 目录），并由 [matlab/runtests_aeroctrlstruc.m](../matlab/runtests_aeroctrlstruc.m) 统一运行 `tests/matlab` 隔离回归与全部 `.m` 语法检查（参见 [matlab/README.md](../matlab/README.md)）：

| 模块目录 | 职责与核心入口 |
| :--- | :--- |
| `rt_base_opt` | 第 3 章基准硬件 4 维混合代理与三通道 LQI 优化；`run_rt_base_fixed_opt`、`rt_backsubstitution_eval` |
| `rt_morph_coopt` | 第 3 章 12 分区翼面三维变构—控制协同优化与闭环指标；`rtm_matlab_simulate`、`verify_rt_morph_ch3_coopt` |
| `rt_morph_backsub` | 第 3 章变构采纳策略原生 Fluent 回代复验；`verify_rt_morph_backsub` |
| `ch4_static` | 第 4 章静气弹协同优化、Step 8/9 原生校核与报告；`run_ch4_coopt`、`ch4_verify_native_backsub`、`ch4_step9_aero_backsub_eval` |
| `ch5_rt_ase` | 第 5 章三通道伺服弹性、物理阵风协同及 `m6_symmetric_c5_closing` 对称化 `C5a` 收尾评估；`ch5_rt_ase_run_m2`、`ch5_rt_hardware_reference`、`run_ch5_rt_m6_c5_eval` |
| `rigid6dof` | 共享通用 Kriging 代理拟合与预测函数；`universal_kriging_fit`、`universal_kriging_predict` |
| `ma37b_multifidelity` | 共享五工况多保真校正预测函数；`ma37b_predict_correction` |

`+aeroctrl` 继续仅承担跨模块 Simulink 临时缓存管理；旧版 10 区/单点模块留存于 Git 历史提交 `0cc0219`。`MA37B_RT` 建模约定与跨章冻结真源见 [docs/ma37b_rt_modeling_conventions.md](ma37b_rt_modeling_conventions.md)。

---

## 历史归档：2026-11-22 MATLAB 整理记录

本说明对应 2026-11-22 的实际工作区。整理前对整个 `AeroCtrlStruc`（含隐藏、Git 忽略目录）扫描得到 43 个 `.m` 和 6 个 `.slx`，其中一个 `.m` 是测试文件；没有发现 `.mdl`、`.mlx`、`.mlapp`、`.p`、MEX、`.asv`、`.m~`、`.slxc` 或 MATLAB 文件的备份副本。整理后为 51 个 `.m`（49个程序、2个测试）及原6个 SLX，原有公开函数均保留。

## 目录和依赖约定

```text
matlab/
  setup_aeroctrlstruc.m            显式添加五个正式模块
  runtests_aeroctrlstruc.m         隔离回归和全部 .m 语法检查
  +aeroctrl/
    temporarySimulinkCache.m       跨模块的缓存生命周期
  ase_performance/                 通用连续 ASE 指标及导出
  sixdof/                          四元数六自由度/局部 ASE 滑翔
  rigid6dof/                       旧刚性 Euler/Simulink 算例
  ase_5s5a/                        锁定 0 号 5S/5A ASE 算例
    private/                       旋转、叉乘及作动器参数转换
  ma37b_multifidelity/              已有系数的融合和预测
    private/                       训练留一选择与回归拟合
tests/matlab/                      合成解析算例，不存放正式模型输入
```

`private` 函数只供同目录的所属模块使用；`+aeroctrl` 只承载已存在跨模块调用需求的通用功能。模型、气动来源及质量口径不放入共享包。公开命名继续沿用项目已有前缀，文件名与主函数名一致，不批量改为另一套命名风格。

```mermaid
flowchart LR
    setup[setup_aeroctrlstruc] --> modules[五个公开模块]
    ase[ase_5s5a] --> rigid[rigid6dof 的参数与独立方程]
    ase --> cache[aeroctrl.temporarySimulinkCache]
    rigid --> cache
    ase --> local[ase_5s5a/private]
    fusion[run_ma37b_ma06_fusion] --> fit[private/ma37b_fit_correction]
    fusion --> predict[predict_ma37b_ma06_fusion]
    fit --> correction[ma37b_predict_correction]
    predict --> correction
    six[sixdof] --> sixinputs[Python 准备的 sixdof_inputs.mat]
    performance[ase_performance] --> matrices[已验收 ASE 矩阵与索引]
```

各入口的配置、固定结果路径与 `P/L/E/S`、模型根端口、MAT 字段及 CSV 字段保持原约定。未引入新的运行目录规则或自动模型切换。

## 文件职责与实际调用

### 通用 ASE 指标：`ase_performance`

| 文件 | 职责与直接依赖 |
|---|---|
| `run_current_ase_performance.m` | 配置与源文件保留检查；调用准备、读取、评价和导出函数 |
| `ase_prepare_output.m` | 核对来源与输出隔离，仅清理该入口拥有的固定产物 |
| `ase_load_current.m` | 读取已验收 MAT、摘要、原生极点与状态/I/O 索引 |
| `ase_evaluate.m` | 组合谱、扫描、回路和阵风指标，形成原优化接口 |
| `ase_spectrum.m` | 特征根、身份匹配、留数及稳定系统 Gramian；使用 `ase_options` |
| `ase_speed_scan.m` | 共同基底下跟踪实际模型点；调用 `ase_spectrum` 和 `ase_options` |
| `ase_feedback.m` | 保留内部状态与直接项的负反馈互联 |
| `ase_loop_metrics.m` | 回路裕度和灵敏度；调用 `ase_feedback` 和 `ase_options` |
| `ase_gust_metrics.m` | 显式阵风通道的协方差与舵机约束；使用 `ase_options` |
| `ase_dryden_vertical.m` | 构建归一化垂向 Dryden 滤波器 |
| `ase_options.m` | 共同数值判据和设计目标的默认值 |
| `ase_export_results.m` | 必要表图、状态与报告；报告内容和导出接口未改动 |
| `ase_export_failure.m` | 失败状态及部分成功产物的失效处理 |
| `runtests_ase_performance.m` | 原 38 项回归及本模块语法检查，继续保留 |

本模块依赖 MATLAB、Control System Toolbox 及 Java 路径规范化功能，不要求 Simulink。配置仍为 `project_config_ase_performance_matlab.json`，正式结果仍为 `output/MA37_current_15km_ase_performance_matlab/results_analysis`。来源矩阵与索引由配置的 `source_dir` 指定，不由此模块生成。

### 四元数六自由度/局部 ASE：`sixdof`

| 文件 | 职责与直接依赖 |
|---|---|
| `run_current_sixdof.m` | 配置、模型构建、积分与物理检查、回收和导出 |
| `sixdof_build.m` | 组装 603 状态参数、插值气动与初始平衡；调用 frame/wrench |
| `sixdof_rhs.m` | 刚体、44 模态对、500 滞后和二阶舵机；调用 frame/wrench |
| `sixdof_frame.m` | 标量在前四元数的 FRD→NED 旋转 |
| `sixdof_rigid_wrench.m` | CBAERO 原 XYZ 六分量及实际质心力矩转移 |
| `plot_sixdof_results.m` | 根据已有时程重绘，不积分 |

前置输入来自 `scripts/prepare_current_sixdof_inputs.py`；该 Python 程序准备数据，不生成 `.m/.slx`。配置仍为 `project_config_sixdof_matlab.json`，固定结果为 `output/MA37_current_Ma4_15km_sixdof_matlab/results_analysis`。气动工作簿及分布载荷/native ASE 依赖继续按实际配置读取。此模块只需基础 MATLAB，未与另一个 Euler 刚体模型合并。

### 刚性 Euler/Simulink：`rigid6dof`

| 文件 | 职责与直接依赖 |
|---|---|
| `max37b_rigid6dof_parameters.m` | 工作簿、质量/惯量与参考状态；默认质量口径 23,373.610793 kg，显式惯量来源参数仍有效 |
| `max37b_rigid_rhs.m` | 独立 FRD/NED Newton–Euler 方程；保留自身数学表达以作独立核验 |
| `design_max37b_lqr.m` | 原配平、Simulink 线性化与原控制律计算；调用参数/RHS |
| `run_max37b_rigid6dof.m` | 原零控制 0.1 s 仿真及导出；调用参数及共享缓存 |
| `run_max37b_lqr.m` | 原四工况评价；调用原设计/RHS及共享缓存 |
| `verify_max37b_rigid6dof.m` | 原生模型与独立方程、自由落体和系数回收；调用参数及共享缓存 |

默认输入仍为相邻 `ModelDesign/Aerodynamic_calculation/MAX37B_AeroCoefficients.xlsx` 及既有六自由度任务的 `sixdof_inputs.mat`，两个正式输出目录仍为 `MA37_shape0_Ma4_rigid6dof_simulink` 和 `MA37_shape0_Ma4_rigid6dof_lqr`。模型仿真需要 Simulink、Aerospace Blockset；LQR 需要 Control System Toolbox，原 `linearize/operpoint` 路径还需要 Simulink Control Design。

### 锁定 0 号 5S/5A ASE：`ase_5s5a`

| 文件 | 职责与直接依赖 |
|---|---|
| `ase5_rigid_baseline.m` | 读取共同硬件质量与配平，沿用 `rigid6dof` 的参数/RHS和原刚性控制计算 |
| `ase5_hybrid_parameters.m` | 同点刚弹配平、RFA局部实现、舵机及补偿器组装；使用 baseline/filter 和三个私有工具 |
| `ase5_control_filter.m` | 原名义点补偿器参数，不与其他任务控制器合并 |
| `ase5_imu.m` | 冻结模态的传感器运动学；使用私有叉乘矩阵 |
| `open_ase5_baseline.m` | 参数加载并打开原模型/作动器，不启动 Nastran |
| `verify_ase5_rigid_baseline.m` | 原共同质量刚性模型核验；使用共享缓存 |
| `verify_ase5_interfaces.m` | 原作动器与IMU核验；共用作动器参数转换及缓存 |
| `verify_ase5_closed_loop.m` | 原实际模型线性化、小信号和刚性退化；使用共享缓存 |
| `evaluate_ase5_performance.m` | 原时域、静态效率及裕度；使用 RHS、IMU、私有旋转及共享缓存 |
| `evaluate_ase5_frequency.m` | 读取已保存 `loop/E/S`，做原弹性频带峰值评价 |
| `scan_ase5_pressure.m` | 使用 `evalc` 调用 hybrid 以保留原静默输出；此调用需人工补充到静态依赖图 |
| `plot_ase5_elastic_coordinates.m` | 读取已验证 `closed_loop_verification.mat` 并绘制阶跃响应；使用共享缓存 |
| `private/ase5_body_to_ned.m` | 本模块两处相同 Euler 旋转表达式的唯一实现 |
| `private/ase5_skew3.m` | 原两处相同叉乘矩阵的唯一实现 |
| `private/ase5_actuator_parameters.m` | 原两处相同作动器配置→SI参数转换的唯一实现 |

配置仍为 `project_config_locked_reference_ase.json`，当前来源和结果仍位于 `output/MA37_locked_reference_0_Ma4_5S5A_ASE/results_analysis`。主要输入为 `aircraft_inputs.mat`、`analysis_summary.json`、`roger_realization.mat` 及相应已验收快照。33,949.757737 kg 的共同硬件口径与旧刚体算例不同。读取、参数构建和若干验证入口原有的 MAT/SLX 保存副作用继续保留；不能把这些入口全部当作只读查询使用。

本模块矩阵/控制计算需要 Control System Toolbox；仿真需要 Simulink 和 Aerospace Blockset；实际模型线性化需要 Simulink Control Design。当前六个 SLX 的原生格式为 R2026b，不能由纯 `.m` 检查推断更早版本可以加载。

### 已有气动系数融合：`ma37b_multifidelity`

| 文件 | 职责与直接依赖 |
|---|---|
| `run_ma37b_5mach_fusion.m` | 五个Mach/高度配对工况的串行训练、逐工况验证和父级汇总 |
| `run_ma37b_ma06_fusion.m` | 共享单工况数据匹配、原划分、共同训练接口、独立验证和导出；保留历史名称 |
| `private/ma37b_fit_correction.m` | 从原脚本移动的候选、训练折归一化、留一选择及最终拟合；调用公开 correction |
| `ma37b_predict_correction.m` | 公开的已保存回归分量求值，签名和位置不变 |
| `predict_ma37b_ma06_fusion.m` | 公开预测及支持域判断；只需要模型和构型ID |
| `verify_ma37b_ma06_fusion.m` | 复现、原指标与训练泄漏核验，扰动试验使用临时目录 |

五工况入口使用同目录 `ma37b_5mach_fusion_config.json`，以完整Fluent CSV、CBAERO XLSX及manifest为输入，结果写入 `output/MA37B_Base_5Mach_multifidelity` 下的Ma0p6、Ma1p4、Ma4、Ma8、Ma12及父级results_analysis。共享单工况函数和验证函数均按Mach/高度筛选组合CSV；训练候选、超参数和12训练/4验证身份保持。预测表增加Mach/高度键，避免跨工况重名。旧无参数单工况入口仍使用 `ma37b_ma06_fusion_config.json` 和原Ma0.6结果目录。完整参数及调用示例见 `matlab/ma37b_multifidelity/README.md`；只用基础MATLAB，不调用CFD/Nastran。

## 六个 SLX 的保留依据

| 模型 | 用途与依赖 |
|---|---|
| `rigid6dof/MAX37B_Rigid6DOF_Ma4.slx` | 旧12状态刚体，工作区保存 P；原运行、独立方程核验和线性化使用 |
| `rigid6dof/MAX37B_Rigid6DOF_LQR_Ma4.slx` | 旧刚性LQR，工作区保存 P/L；原四工况运行使用 |
| `ase_5s5a/MAX37B_Locked0_Rigid_Ma4.slx` | 共同质量下早期刚性对照，独立打开使用；不能因缺少 `.m` 入边删除 |
| `ase_5s5a/MAX37B_Locked0_LQR_Ma4.slx` | 共同质量刚性LQR核验使用，工作区保存 P/L |
| `ase_5s5a/MAX37B_Locked0_ASE_Ma4.slx` | 314状态名义ASE；工作区保存 P/L/E；引用下一行作动器模型 |
| `ase_5s5a/MAX37B_ASE_Actuator.slx` | 被ASE模型的 `PhysicalActuators` 引用，模型名参数实际为 `ModelNameDialog`；工作区保存 A5及限制 |

六个模型都有 `modelWorkspace.mxarray`，并非空壳或备份。检查范围包括模型参数、非空回调、ModelReference、库链接和表达式。飞机模型保留原生 EOM6DOFBodyEuler 及 `aerolibasang/Incidence, Sideslip, & Airspeed` 库依赖。`requiredFilesAndProducts` 对本批 R2026b JSON/SLX 的自动结果未完整列出模型/工具箱依赖，文档据实际块引用补充；不能将其返回的“只依赖 MATLAB”作为删除或部署依据。

## 主要整理与兼容处理

1. 将三个刚体入口、五个 ASE 入口的八份相同缓存创建/恢复逻辑合并到 `aeroctrl.temporarySimulinkCache`。返回的 `onCleanup` 在入口整个作用域中保持存活；正常返回或异常退出时恢复原配置，并在核对绝对路径后删除本次临时目录；嵌套调用按层恢复。
2. 上述八个入口只在本次调用期间补充 MATLAB 根目录，并恢复该次补充之前的搜索路径。因此旧的“只添加单个模块目录”调用方式仍有效，用户无需改变已有脚本。
3. 两处叉乘、两处模块内 Euler 旋转及两处作动器参数转换合并到 `ase_5s5a/private`。独立刚体核验公式与四元数模型继续独立，避免破坏核验独立性或混淆模型。
4. 将多保真训练的 `selectRegressor/candidate/fitRegressor` 移到单一私有拟合文件，训练流程两处调用同一接口；公开训练和预测接口不变。
5. 新增显式路径入口、统一回归入口和本说明。无需递归 `addpath(genpath(...))`，测试和结果目录不会被统一入口加入正式路径。

没有必须迁移的公开接口，没有新增兼容弃用警告。共享包与私有函数是内部新实现，旧函数名、路径、输入输出数量及 SLX 名称/端口未变。

保留部分看似相近的实现有具体原因：`sixdof` 使用四元数、原XYZ气动及44阶弹性，`rigid6dof` 使用12状态Euler/FRD刚性气动，不能仅按六自由度名称合并；`evaluate_ase5_frequency` 逐通道闭合其他回路后取返回比峰值，通用 `ase_loop_metrics` 的多回路指标口径不同；独立刚体核验中的旋转和受力公式也不改成调用待核验实现。不同导出函数的精度、字段和失败处理约定继续各自保留，例如弹性坐标CSV的17位有效数字。

## 删除清单

本次删除的完整文件：**0 个**。扫描没有发现可确认无独立用途的 MATLAB 备份、临时或废弃文件；保留所有原42个正式 `.m`、原测试及六个 SLX。用户可直接调用的运行/绘图/验证函数不以内部入边数量作为删除依据。

已从原文件删除的重复局部代码：

- 八个入口末尾的 `restoreCache`，以及其重复缓存创建配置块，由共享实现替代。
- `ase5_imu` 与 `ase5_hybrid_parameters` 内的两份 `skew3`，由一份私有实现替代。
- `ase5_hybrid_parameters` 内的 `bodyToNED` 与 `evaluate_ase5_performance` 内的 `rotation`，由同一私有旋转替代。
- hybrid 与 interfaces 中重复的作动器参数结构体构造，由同一私有实现替代。
- 原融合脚本内三段训练局部函数移动到私有文件，不再在主脚本中保留副本。

没有删除历史结果、结构数据、旧质量口径模型或用户原有临时目录；本任务产生的测试副本和日志在完成核验后清理。

## 需要确认的已有输入问题

当前 `MAX37B_AeroCoefficients.xlsx` 中外形0/Ma4的力矩参考点为 BASIC 坐标 `(16.378175338875263, 0.00003662496666125486, 0.3702059075705487) m`；原 `max37b_rigid6dof_parameters` 仍要求参考点为 BASIC 原点，并固定 `P.refBasic=[0;0;0]`。整理前隔离运行即触发 `MAX37B:Reference`，会影响重新读取该表的 `rigid6dof` 和 `ase5_rigid_baseline→ase5_hybrid_parameters` 路径。

需要明确：后续模型应读取工作簿当前参考点并按实际CG转移，还是采用原点系数的历史输入。两者涉及气动数据采用关系，不属于本次纯目录/代码整理的接口变更；本次保留原断言与公式，没有擅自移动力矩或改正式工作簿。SLX内已保存参数与重新读取当前工作簿是两条不同路径。

上游 `DOE_Calcu_process/build_max37b_aero_coefficients.py` 的工作簿说明也已明确“力矩统一到指定质心、旧MATLAB读取器要求原点”的接口限制。本次交叉核对该来源，未改动制表程序。

另一个独立输入变化是外形0/Ma4的 `alpha_low/high` 当前为10°～15°，而既有 `rigid_baseline.mat` 的 `P.alphaLocalBounds` 为5°～10°，其中原刚性配平攻角约5.9054°。在临时副本修正参考点后，整理前的程序继续触发 `ASE5:TrimDomain`。需要同时明确局部导数区间及旧配平快照的采用关系，不能只去掉参考点断言后就认定输入已兼容。

静态工具无法证明项目外脚本、命令窗口或保存句柄没有调用某个公开函数。所有公开入口仍保留；本次没有需要用户批准才能完成的文件删除候选。

## 本次验证

整理前在 MATLAB R2026b Update 1 上完成全部43个 `.m` 的 Code Analyzer 检查及38项原ASE回归：38通过，0失败，0未完成。原有提示为融合脚本四处小规模数组增长，未发现语法错误。SLX另结合文件内容检查补全依赖。

整理后验证在同一 MATLAB R2026b Update 1 中完成：

| 检查 | 实际结果 |
|---|---|
| 原38项ASE＋新增6项基础设施/IMU回归 | 44通过、0失败、0未完成 |
| 全部51个 `.m` | 无语法错误；仅保留原融合实现的4处小规模数组增长提示，没有新增程序告警 |
| 既有42个正式函数及原测试主函数声明 | 名称、参数与返回值声明保持一致 |
| 受控输入下重新生成的 `P/L/E/S` | 与整理前逐字段 `isequaln` 完全一致，包括314状态矩阵、舵机参数和原补偿器 |
| 五组非零模态/传感器输入 | gyro、specificForce及elasticAcceleration与整理前完全一致 |
| 融合训练、选择、预测及结果结构 | 与整理前 `isequaln` 完全一致，原12训练/4验证及15系数保留 |
| 原融合9项复现/防泄漏检查 | 全部通过；指标复算、留出标签扰动和求解状态扰动的最大差异均为0 |
| 六个SLX短时仿真 | 均完成0.005 s；所有根输出有限，整理前后每个端口的数据与时间完全一致，最大差异0 |
| 旧单模块路径调用 | 刚体三项独立物理检查、ASE作动器/IMU核验通过；函数返回后补充的根路径已恢复 |
| 原SLX及公开位置 | 六个原文件逐字节一致，路径、模型名及根端口保持 |

数值对照与SLX短时回归使用自动清理的隔离副本，未写入正式结果目录。为检验旧接口下的等价性，受控副本的工作簿把外形0/Ma4力矩参考点设为旧接口要求的原点，并采用既有快照记录的5°～10°攻角范围；正式输入冲突另行保留，不将此受控检查称作当前正式输入已可运行。

本次没有重跑完整600 s控制算例、30 s正式ASE评价、21点动压扫描或603状态正式滑翔；这类正式任务的全部工程结论仍以其原有验收及输入采用关系为准。没有调用Nastran/CBAERO/Fluent，没有更改正式工作簿、物理参数、模型保存内容或既有计算结果。

## 后续独立入口：Base融合气动305项评价

`rigid6dof/run_base_fusion_assessment.m`读取另一份`MA37B_Base_AeroCoefficients_fusion.xlsx`，按用户确认的共同0号惯量评价61个Lhead/Hbody/Wbody构型及五个配对工况。它使用新增`base_fusion_parameters/trim/metrics`和既有`max37b_rigid_rhs`，不调用旧的原点力矩读取器，不改变上文旧模型的采用关系。固定输出为`output/MA37B_Base_fusion_rigid6dof_assessment`，说明见[逐构型6DOF评价](base_fusion_rigid6dof.md)。新增8项解析回归后，统一测试入口共52项，源文件数56；上文43→51计数仍为前一轮整理记录。
