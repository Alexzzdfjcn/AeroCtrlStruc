# CBAERO面元载荷与SOL144混合配平

当前1g最终采用`project_config_sol144_cbaero_hybrid_1g_reference_fix.json`及其`mesh_7296`，调用方法见“当前采用”一节；原1g点参考目录只读保留。

固定攻角任务在项目根目录执行：

```text
python main.py --config project_config_sol144_cbaero_hybrid.json --solution sol144_cbaero_hybrid --run
```

当前配置使用`control_effect_source="caero"`，只读取MA_elev_0。攻角为0°，CBAERO提供全表面基准净压力，CAERO/ZONA51提供舵偏直接增量及弹性反馈。总载荷为`F0 + B_delta * delta_rad + elastic_increment`。

无`--run`时仅准备导出控制文件；已有完整导出时检查结构并准备当前选择网格的小角度算例，不伪造尚未求得的舵效。带`--run`时执行CBTPS导出、必要的结构检查、原生舵效计算及MSC双配置SOL144。结构相同时从`reference_result_dir`只读复用已有SOL103，否则重算一次。纯读取已有结果另用下述`--postprocess-only`。

当前固定输出`output/MA37_CBAERO_CAEROcontrol_Ma4_AoA0_sol144`，历史两点差分结果保留在原`output/MA37_CBAERO_Ma4_AoA0_sol144`。`cbaero_elev_0`保存原生导出，根目录`structure.bdf`为共用结构；默认仅`control_7296`保存AEQR=0、±1°原生载荷，`rigid_aero_7296`保存外部配置及MASTER/DBALL，最终采用`mesh_7296`。29184及旧`tolerance_1e-9`目录保留为历史结果，本次未参与时不读取或验证。

原生文件直接放在算例目录。`results_analysis`保存舵效导数、基准压力、气动力/系数分解、配平、展向扭转、网格/容差比较、来源对照和报告。`caero_control_effectiveness.csv`的载荷导数单位为N/rad、N·m/rad，系数导数为1/rad。气动力表中`rigid`为同一舵偏下基准与舵偏直接增量之和，`cbaero_baseline`、`caero_control_increment`及`elastic_increment`分别保留三项来源。

增加了`input_format="cbaero_fem"`和`.fem`自动识别。`project_io.cbaero_fem_reader.read_cbaero_fem`可指定`lod_path`、`region_mesh`和`region_map`。原生FEM区域1010保留为元数据；本次物理分区需由原始MSH几何/拓扑恢复，不能将1010当作原始部件号。CAS和Tecplot读取接口保持可用。

压力采用LOD的Pa值，扣除同状态原生ADB的自由来流静压；CBAERO原始系数只用于核对。CAERO舵效以每弧度输入，核对原AESURF铰链、面元范围和LDW设置。状态为`CAERO_LINEAR_CONTROL`，保留±30°舵限及实际未截断解，不再给出CBAERO两点权重或外推状态。向上载荷因子按BASIC Fz/(mg)定义，原生URDD3另列。

未设置`control_effect_source`的历史配置保持两点差分方式；也可显式设置`"cbaero_secant"`。该模式仍要求0°、20°两个来源并保留外推标记。两种模式的来源要求严格区分，CAERO失败时不自动改用CBAERO差分。

## 固定向上1g、自由攻角的配平（原点参考基准）

```text
python main.py --config project_config_sol144_cbaero_hybrid_1g.json --solution sol144_cbaero_hybrid --run
```

新配置设置`trim_mode="fixed_load_factor"`和`target_upward_load_factor=1.0`，输出到独立的`output/MA37_CBAERO_CAEROcontrol_Ma4_1g_sol144`。工况采用Ma=4和数据库动压13406.99941 Pa，保留修正版E₀结构自重。BASIC向上法向载荷因子Fz/(mg)=1，对应原生URDD3=-1；ANGLEA与ELEV自由，PITCH及URDD5为0。未设置新字段的配置继续固定攻角。

载荷为`F0 + B_alpha*alpha_rad + B_delta*delta_rad + elastic_increment`。CBAERO提供攻角0°基准压力，九个CAERO/ZONA51升力面提供攻角、舵效和弹性反馈。默认采用7296、AEQR=0、±1°中心差分；一致的已有舵效和模态结果只读复用。`alpha_7296`、`control_7296`分别说明攻角与舵偏试算，`pilot_1g`用于1g符号、刚性退化和同算子复现。纯后处理不重新执行该小算例。

`caero_alpha_effectiveness.csv`记录每弧度攻角导数，`aerodynamic_forces.csv`增加攻角增量及`rigid_reconstruction_residual`。该余量反映角度打印和原生矩阵舍入，不作为弹性响应。BODY与实际攻角下的WIND系数分别输出，保留`native_*`原生系数及原始打印值。刚性和与弹性结果采用同一攻角、同一舵偏。超出±30°时保留实际解，单列舵限状态；不会通过截断舵偏宣称满足1g配平要求。

## 网格、验证与纯后处理

两份当前混合配置均默认`caero_mesh_convergence_enabled=false`及`sol144_cbaero_hybrid.tolerance_verification_enabled=false`，常规算例为7296、AESTOL=1e-8。用户明确要求网格验证时才打开前一开关，增加29184及±0.5°步长核对；明确要求容差复核时才打开后一开关，增加`tolerance_7296_1e-9`。两者独立，验证算例不自动替换`mesh_7296`。其他历史分析入口不随混合默认设置改变。

仅更新当前1g的已有结果与报告：

```text
python main.py --config project_config_sol144_cbaero_hybrid_1g.json --solution sol144_cbaero_hybrid --postprocess-only
```

此选项与`--run`互斥，只支持已有CAERO混合配平结果。在输出整理覆盖摘要前读取来源记录，检查原生结束、INCLUDE／数据库依赖及时间关系、质量、载荷和平衡；缺失或不一致时报错停止，不重建结构、不写原生输入、不调用求解或导出程序。需要时保留已有网格／容差对照表作为历史资料，本次状态为`NOT_RUN`，不重新计算或解释为新PASS。

父级`任务说明.txt`开头明确最终采用任务、算例、网格、AESTOL、状态和综合报告，并按“来源→使用任务”列出结构继承、模态／舵效复用、攻角导数及刚性数据库的用途和本次状态。`analysis_summary.json`的`final_case`和`final_directory`与报告及图表使用同一选择。综合产物位于`results_analysis`，`文件说明.txt`解释实际产物和单位。

## 当前采用：1g原生位移参考修复

修正版使用独立配置和目录：

```text
python main.py --config project_config_sol144_cbaero_hybrid_1g_reference_fix.json --solution sol144_cbaero_hybrid --run
```

`sol144_cbaero_hybrid.trim_reference_method`支持旧`point`（缺省）及新`fuselage_area_mean`。新方法以实际质心为原点，将机身蒙皮每个三角形面积的三分之一分配给节点，通过长度归一化的刚体运动基和加权最小二乘提取平均平移、转角；四条MPC约束平均X／Y平移、绕X／Z转角，保持两点竖向SUPORT与SUPDOF=35，释放升沉、俯仰。QR选择不与SUPORT、SPC或刚性单元从属自由度冲突的消元项。写卡后回读检查秩与释放运动，OP2残差按单精度累计舍入检查。旋转量除以基长度后报告为rad。

输出固定为`output/MA37_CBAERO_CAEROcontrol_Ma4_1g_reference_fix_sol144`，`reference_baseline_dir`指向原1g目录。该模式只读原1g摘要中准确记录的FEM／LOD及压力状态，不启动CBTPS／CBAERO；兼容既有SOL103时只读复核，不兼容则停止，不新增SOL103。新约束与旧导数输入不一致，7296的攻角±1°、舵偏±1°、刚性1g数据库及柔性1g结果需要重新计算。严格镜像小算例及微小非对称载荷检查先于全模型求解；检查失败即停止。

`mesh_7296/main_sol144.bdf`与`mesh_7296/main_sol144.op2`供pyNastranGUI直接加载。`left_right_displacement.csv`和`reference_displacement_comparison.png`对照同一组镜像蒙皮节点的原生Z位移及扣除同一机身平均参考后的差值；`reference_comparison.csv`及摘要记录参考转角、MPC残差、配平与平衡，报告另对照载荷分解和翼根相对变形。新结果采用状态为`adoption_status=ADOPTED`的任务；失败为`NOT_ADOPTED`，原有效结果保留。参考修复不强制全结构镜像，也不截断超限舵偏。

只更新修正版报告时，将上述命令的`--run`替换为`--postprocess-only`；该入口不改BDF／OP2、不重新执行小算例或调用求解器。默认仍为7296、AESTOL=1e-8，不新增网格验证或容差复核。

本轮参考修复已验收：495组镜像机翼节点的原生Z差RMS由36.847494 mm降至0.627981 mm，最大原生平移86.015227 mm；新攻角22.25019145°、舵偏−40.85931060°。数值与参考检查PASS，网格及容差NOT_RUN；保留OUTSIDE_ELEVATOR_LIMIT与SOURCE_RUN_COMPLETION_UNCONFIRMED。
