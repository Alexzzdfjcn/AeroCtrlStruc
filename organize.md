# AeroCtrlStruc 当前使用索引

更新：2026-12-05。2026-12-04项目整理仅清理本仓库，外部目录当时只读核对；后续Fluent验证包及论文文档按各轮明确授权处理。清理范围及验收见 [项目整理记录](docs/project_cleanup.md)。

最新结果：[变构Fluent回代报告](output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_validation_report.md)。28例监控达标、18项同硬件正负割线回代已完成；负舵偏舵效与默认R1仍有限制，优先核查M00 Ma4局部配平。既有采用记录保留，当前不将名义变构包络视为已验证收益。

## 当前从哪里开始

当前论文计算主线为第三章先行的 `Lhead、Hbody、Wbody` 固定构型气动—质量配平优化，随后在采用外形基准上开展刚性翼尾变构—控制协同。固定外形变量记为 `x_g=(Lhead,Hbody,Wbody)`，先行优化保持翼尾参考状态 `x_m0`、结构参数 `x_s0`，联合考虑共同质量布置 `x_w`；现有实现为 `(Lhead,Hbody,Wbody,x_ns)` 四维联合设计。采用记录见 [x_b_star.json](output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json)，预测优选点、实算回代点和最终采用点分别登记。

第三章后半锁定 `(x_g*,x_s0,x_w^R*)`，优化翼尾状态 `x_m` 与控制参数 `x_c`；第 4、5 章沿用 `x_g*`，按各章路线 A 更新结构／质量硬件与策略。`(x_g*,x_m0)` 保留为长期固定参照，协同固定对照仍可在共同范围内另选一组跨工况不变的翼尾状态。章节关系见[现行大纲](E:/Project/PanxDissertation/大论文/大论文笔记本/大论文框架1202.md)和[总流程](E:/Project/PanxDissertation/大论文/大论文笔记本/气动-结构-控制一体化设计工作流程.md)。

该离散基准的裸结构质量为31535.26710577486 kg，另有共同4000 kg非结构质量，安装位置为BASIC [7.350,0,0] m。旧锁定结构的33949.757737 kg及其他历史质量口径分别保留；不同模型不可直接互换。工况、范围和约束以各入口的实际配置和结果摘要为准。

默认 [project_config.json](project_config.json) 仍是skin_flange_connection_revision，输出MA37_skin_flange_connection_sol103。它是保留的结构开发入口，不代表第3章当前固定底座。没有通过整理更换默认模型或接续求解。

| 工作 | 程序入口 | 主要结果和说明 |
|---|---|---|
| 五Mach系数融合 | matlab/ma37b_multifidelity/run_ma37b_5mach_fusion.m | output/MA37B_Base_5Mach_multifidelity；融合模型供Knee回代使用 |
| 融合气动刚性配平与筛查 | matlab/rigid6dof/run_base_fusion_assessment.m | output/MA37B_Base_fusion_rigid6dof_assessment；[使用说明](docs/base_fusion_rigid6dof.md) |
| 第三章§3.2：Lhead/Hbody/Wbody＋x_ns固定构型优化 | matlab/rigid6dof/run_base_fixed_4d_optimization.m | output/MA37B_Base_fixed_4d_kriging_optimization；[使用说明](docs/base_fixed_4d_kriging_optimization.md) |
| 五工况R1刚性闭环 | matlab/rigid6dof/run_rigid_r1_closed_loop_assessment.m | output/MA37B_Base_rigid_r1_closed_loop；[使用说明](docs/rigid_r1_closed_loop.md) |
| 第三章§3.2：Knee独立回代及离散基准采用 | DOE_Calcu_process/run_ma37b_knee_backsubstitution.py | output/MA37B_Base_knee_backsubstitution；[使用说明](docs/ma37b_knee_backsubstitution.md) |
| 采用固定外形上的翼尾九点变构筛查 | DOE_Calcu_process/run_ma37b_morph_9pt_screening.py；matlab/rigid6dof/run_morph_9pt_screening_eval.m | output/MA37B_Morph_9pt_Screening；[使用说明](docs/ma37b_morph_9pt_screening.md) |
| 锁定构型共同硬件与质量验证 | python -m Nastran.locked_morph_dual；Nastran.locked_morph_sample；Nastran.locked_morph_sample_sol103 | output/MA37_locked_morph_dual_config、MA37_locked_morph_41/42、MA37_random_morph_sol103；[共同硬件](docs/locked_morph_dual.md)、[新构型操作](docs/locked_morph_new_configuration.md) |
| 旧0号5S+5A ASE数值验证储备 | Nastran.locked_reference_ase及其refine/replay模块；matlab/ase_5s5a/open_ase5_baseline.m | output/MA37_locked_reference_0_Ma4_5S5A_ASE；[执行路线](docs/ase_5s5a_ma4_execution_route.md) |

4D优化摘要记录COMPLETED_AND_VALIDATED；Knee回代记录STAGE2B_REPLAY_COMPLETE及ADOPTED_DISCRETE_BASELINE；九点评价记录SCREENING_9PT_COMPLETED_WITH_LIMITATIONS、100行评价。它们的验证层次和适用范围分别保留，不由文件整理推定连续域或变构过渡可行。

## 输入、程序和结果职责

| 位置 | 保留用途 |
|---|---|
| DOE_Calcu_process | Sculptor、CBAERO、Fluent准备、提取、融合数据接口、底座回代与九点筛查；各独立入口的参数见对应文档 |
| Nastran | 结构生成、质量与Steiner惯量、连接、CAERO/SPLINE、原生读取、SOL101/103/144/145与ASE验证工具 |
| mesh、project_io | 几何预处理、Fluent/CBAERO/Tecplot输入读取；仍是现有生成器的依赖 |
| matlab | 刚性六自由度、气动融合、LQI/LQR、ASE及通用闭环指标；[模块入口](matlab/README.md)、[架构说明](docs/matlab_architecture.md) |
| scripts/prepare_current_sixdof_inputs.py | 既有六自由度模型的输入准备 |
| data | 原始或兼容输入；完整保留，不以历史命名为删除依据 |
| tests | 单元与接口检查；正式结果不通过测试重算。质量与连接自检现为test_skinless_model.py |
| docs、PROJECT_FLOW.md | 专题方法、接口和使用说明；较早专题文档的状态与输入口径须结合其日期阅读 |
| PROJECT_STATE.md | 当前使用入口与按日期保留的历史状态；新节优先，历史记录不构成运行授权 |
| output | 固定物理任务目录；保留结果的采用关系、来源和验证限制，不迁移历史路径 |

外部来源主要是ModelDesign/Aerodynamic_calculation中的融合工作簿、MA37B_DOE_Base_New、MA37B_Base_Knee_Validation、Knee Fluent包和九点几何/气动数据。外部目录本轮未修改。具体来源见当前配置、Knee与九点任务说明；不要把工作簿和结构版本混用。

梁板、skinless_model、局部刚度及wide_mach模块中的共享函数仍被锁定构型、质量、连接或ASE调用，继续保留。独立零根复现及官方验证工具也保留为诊断工具；缺少静态调用方不等于无用途。

## 保留的历史验证链

- 参考修正版1g SOL144：MA37_CBAERO_CAEROcontrol_Ma4_1g_reference_fix_sol144完整保留；所需原点参考mesh_7296、rigid_aero_7296、alpha_7296、control_7296、模态及载荷来源保留。不能把当前保留结果解释为新固定底座的独立SOL144验证。
- Ma3/Ma4独立动压扫描：MA37_internal_plate_Ma3_qscan_sol145、MA37_internal_plate_Ma4_qscan_sol145及其Ma4来源保留。已取消宽速域任务中的mach_4p00仍是来源，取消状态不变。
- 结构修订与验证：内部板、蒙皮连接、局部模态、翼盒SOL101/SOL103/SOL144、四档刚度敏感性及所需结构/角色/气动包保留。BG_test保留最终尾封板两档与0号来源。
- 早期ASE与频域验证：MA37_ase、MA37_ase_state_space、既有15 km模型、近零根诊断及其依赖保留，供算法验证或已存模型复查。
- 其他MA37B配平、旧固定优化、质心与载荷评估保留为小型对照结果，不自动视为当前采用方案。

本轮仅精简 [整理记录](docs/project_cleanup.md) 中明确列出的历史大文件。早期固定攻角混合配平、旧扫速/敏感性、未采用的粗试探及无蒙皮诊断保留输入、结论和原生文本，但不再保证完整原生后处理。被删除RAERO数据库的旧BDF需先恢复对应数据库，不能作为自足输入直接复查。

## main.py 完整命令行接口

main.py无交互菜单。无参数读取调用时当前目录下的project_config.json并进入其准备流程，可能更新对应输出；省略--run不等于只读。第3章DOE/MATLAB入口独立，不通过main.py分派。

| 参数及别名 | 类型、默认值和作用 | 组合与重复 |
|---|---|---|
| --config，无别名 | 单个字符串路径，默认project_config.json；选择JSON配置 | 相对路径以调用时工作目录解析；重复取最后一次；不接列表 |
| --solution，无别名 | 单个字符串，默认None，沿用配置analysis_solution；显式指定时覆盖它 | 可选值见下方；重复取最后一次；不支持多值、通配或工况范围 |
| --run，无别名 | 无值布尔开关，默认False；允许入口实际提交其配置的求解 | 与--postprocess-only互斥；重复仍为True。纯读取入口仍不调用求解器；取消任务的门禁继续有效 |
| --postprocess-only，无别名 | 无值布尔开关，默认False；读取对应入口已有结果 | 与--run互斥；重复仍为True；不补算缺失/过期结果。支持三个ase_ma4_1g_*入口、固定Mach动压扫描、旧Stage-1只读分支及sol144_cbaero_hybrid |
| -h / --help | 无值帮助动作 | 打印参数并退出0，不准备输入或求解；未知参数或无效选项退出2 |

当前--solution可选值（单选）：

`current_structure_15km_ase`、`skin_geometry_low_modes_sol103`、`skin_bending_regularization_sol103`、`skin_flange_connection_revision`、`equivalent_plate_structure`、`beam_plate_concept_sol103`、`ase_ma4_1g_rigid_root_diagnostic`、`ase_ma4_1g_pole_repair`、`ase_ma4_1g_trim`、`stage1_wide_mach_pathfinding`、`internal_plate_revision`、`shell_thickness_revision`、`sol145_current_flutter`、`sol145_flutter_speed`、`sol145_flutter_sensitivity`、`sol101`、`sol103`、`sol144`、`sol145`、`sol103_then_sol144`、`sol103_then_sol145`、`sol145_soft_verification`、`sol145_benchmark`、`sol145_rigid_elastic_validation`、`sol145_aero_mesh_convergence`、`ase_elevator_coupling`、`ase_elevator_actuator`、`ase_longitudinal_feedback`、`ase_single_point_validation`、`ase_state_space`、`ase_rfa_validation`、`ase_rfa_refinement`、`ase_rfa_weighted_validation`、`ase_native_low_k_validation`、`ase_elastic_state_space`、`ase_elastic_minimum_state`、`ase_stability_evaluation`、`structural_stiffness_verification`、`sol103_shell_wingbox`、`sol144_shell_wingbox`、`sol101_shell_wingbox_stiffness`、`shell_wingbox_stiffness_sensitivity`、`sol144_cbaero_hybrid`。

已停用的skinless_mass_retained_sol103不再是CLI选项；读取旧配置或通过Python覆盖到该入口会明确报错，不落入通用生成/求解。

JSON内相对输入/输出路径以配置文件所在目录为基准；--solution优先于JSON的analysis_solution。--run和--postprocess-only只选择执行方式，不扩大工况或模型授权。interpreter.py固定使用D:/anaconda3/envs/pyNastran/python.exe；通过其他Python启动main.py时会按原参数重启该解释器，没有解释器环境变量覆盖选项。

main.py没有核数、GUI、迭代次数、停止阈值、工况列表、自动重试或强制重算参数。MSC路径取nastran_executable；默认项目配置的nastran_command_args是memory=16gb、smp=8、sysfield=mapio=no,report=yes,timing=yes，超时nastran_timeout_seconds=18000。更改这些JSON字段不等于开启尚未实现的CLI参数。复用、覆盖、失败恢复和数值状态由各具体入口管理；正常进程退出不替代数值验收。

常用写法（以下为说明，本轮未执行求解或重做历史后处理）：

~~~powershell
# 查看全部可解析参数；不读取/重建正式算例
& 'D:/anaconda3/envs/pyNastran/python.exe' -B main.py --help

# 只准备指定结构开发任务；省略--run仍可能更新本任务输入/说明
& 'D:/anaconda3/envs/pyNastran/python.exe' -B main.py --config project_config_skin_flange_connection_revision.json

# 已有参考修正版1g结果的纯提取；不补算
& 'D:/anaconda3/envs/pyNastran/python.exe' -B main.py --config project_config_sol144_cbaero_hybrid_1g_reference_fix.json --postprocess-only

# 仅在另行明确授权计算后使用；核数/内存来自所选JSON
& 'D:/anaconda3/envs/pyNastran/python.exe' -B main.py --config project_config_skin_flange_connection_revision.json --run
~~~

## 本次验证与已知问题

本轮未提交真实求解。检查当前12个配置的52项引用以及保留原生/输入文件的元数据。220项相关unittest中219项通过；旧test_locked_reference_ase的配平括区测试出现f(a) and f(b) must have different signs，用未修改747f626源码在内存中独立复测得到相同错误。其读取当前外部工作簿时的再配平问题保留，不由本轮清理改参数、放宽门槛或宣称旧模型重新验证通过。

停用入口的4项拒绝检查、1项旧配置兼容检查和共享质量/连接的20项测试通过；含输出布局的收尾专项共36项全部通过；完整检查结果、清理体积及复查限制见 [整理记录](docs/project_cleanup.md)。
