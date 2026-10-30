# MA37 SOL145 开环颤振分析

当前最新约23.49 t内部板修订结构使用`project_config_sol145_internal_plate_30km.json`及同一独立入口`sol145_current_flutter`的`flight_path_mode="constant_altitude"`模式，固定输出`output/MA37_internal_plate_30km_sol145`。30 km大气下Ma2～6、速度与Mach联动，先通过Ma4单点；只运行必要SOL145。具体见[最新结构30 km流程](sol145_internal_plate_30km.md)。以下保留原79 t及Ma0.6等历史工作流，不将其质量、气动网格、自动复核或结果沿用到新任务。

## 运行入口

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_sol145.json --solution sol103_then_sol145 --run
```

省略 `--run` 时只生成求解文件。`--solution sol145` 使用独立颤振路径；
默认顺序路径先验证自由—自由 SOL103，再运行 SOL145。
原有 SOL103、SOL144 配置及默认入口保持不变。

## 模型与单位

- 两个求解引用相同的结构及梁壳连接 INCLUDE，不重复生成质量或刚度。
- 九个真实翼面采用 CAERO1/SPLINE1，不生成机身气动单元。
- 正式批量分析使用1,824个气动 box，保持几何及结构插值不变。
  气动网格验证通过独立入口完成，fine不替换正式medium。
- 工作密度为0.52517 kg/m³，声速308.0655 m/s。正式配置使用
  `pressure_parameterization=fixed_mach_density_ratio`：各Mach固定`V=Ma×a`，
  `q_op=ρ_op V²/2`，FLFACT密度比为`2q/(V² AERO.RHOREF)`。
  每个物理动压点采用独立subcase，不以速度或POINT编号识别状态。
- 专用配置使用自适应动压搜索：
  始终实际计算`1.0、1.5、2.0、2.5 q_op`，另保留`0.5 q_op`作为稳定端搜索点。
  有过零时二分动压，直到宽度不超过`0.5% q_op`。最低点已经失稳时补测
  `0.25、0.125 q_op`；找不到稳定端则不报告颤振临界点。
  旧`fixed_density_velocity`路线继续兼容，但不是当前正式DOE路线。
- 结构阻尼及名义舵偏为零；不增加控制反馈、作动器、自由铰链或配平预载。
- SOL145显式使用`RESVEC=NO`，只采用请求的正常模态基底，避免默认残余向量
  构造引发不必要的自由结构KYY分解。模态截断通过增加正常模态阶数复核，
  不放宽矩阵阈值。[MSC残余向量说明](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2021.4_Reference_Guide/raw/resource/enus/MSC_Nastran_2021.4_Reference_Guide.pdf)

## 输出与判读

`output/MA37_flutter`只保留最新SOL103/SOL145结果，不生成时间戳目录或额外GUI BDF。
主要诊断文件如下：

- `flutter_points.csv`：约化频率、密度、速度、动压、频率、复特征值和Nastran g；
  特征值实部为正表示增长。非振荡实根没有可直接使用的振荡阻尼g值，留空记录。
- `flutter_summary.csv`：候选临界点，或明确标记扫描范围内未发现振荡零交叉。
- `flutter_branch_migration.csv`：全部有效弹性分支的g-q、f-q、相邻差分及斜率，
  首行差分留空。记录复MAC、匹配方式、模态参与度和根迁移状态。
  分支匹配使用质量归一化模态坐标，近重根使用子空间；不要求曲线单调。
  参与度优先读取F06原生PK模态坐标及实际广义质量，
  OP2平移和转角仅作公共MASS模态基底复核；参与度不是单元应变能占比。
- `flutter_modal_truncation.csv`：30→50，必要时50→70的公共分支比较。
  没有颤振时仍要求频率差≤1%，g差≤max(1e-6,3%最大|g|)；新增根不能更早失稳。
- `flutter_reduced_frequency_coverage.csv`：检查物理k=πf CREF/V、打印精度、
  MKAERO范围和Mach覆盖。越界最多扩表复算两次，不允许静默外推。
- `flutter_damping_audit.csv`、`flutter_numerical_checks.csv`：实际阻尼卡片、
  根完整性及原始F06错误/警告。OP2读取器自身提示不等同于Nastran求解警告。
- `flutter_search_history.csv`：首轮、扩展及局部细化各阶段的动压范围和根状态。
- `flutter_g_q.png`、`flutter_f_q.png`：按已匹配弹性分支绘制动压曲线。
  非振荡实根不定义振荡阻尼g，不将近零实根增长自动解释为弹性颤振。
- `flutter_doe_admission.csv`：官方阳性benchmark、数值覆盖和模态截断门槛。
  只有全部通过才计算Ma=0.6、0.8、0.9、0.95；结果汇总到`flutter_doe_summary.csv`。
  Ma0.9/0.95的线性DLM不包含激波与跨声速非线性。

`g_crit_at_qop/qreq`取实际求解点所有有效弹性振荡根的最大g，正值不稳定；
`q_req=1.5q_op`。未找到颤振时q_f留空。仅在完整根、匹配和数值检查通过且
无振荡/实根增长时记录`qf_lower_bound`及`RIGHT_CENSORED`。这是有限采样证据，
不是连续动压区间稳定性的数学保证；截断未通过时不输出有效下界。

## 刚体／弹性对照验证

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_sol145.json --solution sol145_rigid_elastic_validation --run
```

输出位于`output/MA37_flutter/rigid_elastic_validation`，不覆盖正式求解文件。
四个Mach各自采用完整50阶及排除刚体后的同一44阶弹性模态。
两组均提取50阶正常模态；排除组采用`LMODES=0, LFREQ=0.001`，
同时核对原生坐标实际数量及模式7～50映射，不能补入新的高阶模态。
动压采样从`0.01q_op`到`2.5q_op`，有匹配歧义时补测中点，最多32点。
验证工况采用`FLUTTER.IMETHOD=TCUB`：约化频率覆盖`1e-5`至高阶弹性根时，
默认全局插值可能出现FA1PKI 6300病态错误；局部三次插值避免对整张宽频率表求逆。
两组采用相同插值方法及k表，仍检查实际根覆盖，不利用范围外钳位获得通过。
正式MA37配置同样使用TCUB；官方benchmark仍遵循其参考设置。
完整轨迹采用PK容差`1e-5`；`1e-6`复核工作／要求动压、搜索上下端点及
最接近失稳的实际采样点，结果位于各基底的固定`pk_tolerance_check`子目录。
基底对照和容差复核都要求增长率与g的符号一致；即使绝对差小于误差容差，
跨零或零值仍阻止严格弹性下界确认。

`P_RB=sum_RB(m_j|c_j|²)/sum_all(m_j|c_j|²)`，`P_EL=1-P_RB`。
程序验证实际广义质量为正，MASS归一化应接近1；先按subcase、
特征值及速度关联F06坐标，再用物理OP2平移、转角独立复核。
实根采用`|Im(lambda)|<=1e-6/s`判定，不以低频剔除弹性根。

| `root_class` | 判据 |
|---|---|
| `ELASTIC_COMPLEX` / `ELASTIC_REAL` | `P_EL>=0.99`，分别为振荡／实根 |
| `RIGID_COMPLEX` / `RIGID_REAL` | `P_RB>=0.99`，分别为振荡／实根 |
| `MIXED_RIGID_ELASTIC` | 其余有效根 |

每个Mach分别记录`elastic_flutter_status`、`rigid_body_status`及`mixed_mode_flag`。
仅在对照、根完整性、PK容差及0.95/0.999参与度阈值敏感性检查通过，且无弹性实根
或增长混合根时，才输出`qf_elastic_lower_bound=2.5q_op`。
`RIGHT_CENSORED`是弹性振荡颤振的有限采样下界；不能替代整机动态稳定性。
小正刚体实根仍记录为`GROWING_REAL_ROOT`，不会归零或自动判为数值误差。
兼容字段`status`和`qf_lower_bound`仍保留包含刚体根的整体判定；优化弹性
指标应读取新的`elastic_flutter_status`及`qf_elastic_lower_bound`，不能混用。

重点读取`flutter_rigid_elastic_summary.csv`、`flutter_rigid_elastic_comparison.csv`、
`flutter_basis_selection.csv`、`rigid_mode_purity.csv`及模型哈希对照表。
各Mach的`full_basis/diagnostics/rigid_real_root_trajectory.csv`记录低动压下的
`lambda_R(q)`、`P_RB(q)`及结构近零特征值残差尺度。
`flutter_root_participation.csv`保留全部根；实根的g留空。
仅接RBE3-123、无实体及质量的参考节点转角单独列出，不用于刚体纯度否决。
实根按零频极限单独记录，不伪造正约化频率。

## 官方阳性验证

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_sol145_benchmark.json --solution sol145_benchmark --run
```

使用本机安装目录的`v14501q.dat`，保存源文件哈希，不修改原文件。先原样运行
官方K-method；再用相同质量、弹簧和精确Theodorsen气动力建立PK改编版本。
这是官方模型的PK验证版本，不是官方原始PK算例。原始英制输入在解析时换算SI。
弯曲平移与扭转转角共同参与质量归一化复MAC，避免只比较平移遗漏扭转根。

独立密集扫速为80～240 ft/s、步长0.5 ft/s。自动搜索和密集扫描使用同一PK模型，
临界动压和频率误差均要求≤1%，临界分支一致，并保留真实端点相反的g和增长率。
再收紧PK容差并加密k表，临界动压变化要求≤1%。
输出位于独立固定目录`output/MA37_flutter_benchmark`。
本轮不进行统一E或GJ软化，也不把benchmark临界值当作MA37设计边界。

未经独立网格验证的结果标记为`NOT_EVALUATED`或`UNVERIFIED`，不是`PASS`。数值求解完成不代表最终设计
安全边界。低频飞行动力学根、实根增长和弹性颤振应分开判断；F06中的`POINT`
是颤振根标签，不能直接当成同编号SOL103模态。达到`2.5 q_op`仍未找到过零，
只说明已测试范围内未发现振荡颤振，不能解释为更高动压下安全。

NASA的[CFD迭代临界动压方法](https://ntrs.nasa.gov/citations/20090025456)用于说明搜索动压
的动机；本项目仍使用线性DLM/PK，不等同于该论文的CFD加系统辨识算法。

## 三档气动网格验证与优化响应

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_sol145_aero_mesh_convergence.json --solution sol145_aero_mesh_convergence --run
```

结果固定写入`output/MA37_flutter/aero_mesh_convergence`，同名覆盖；不覆盖其他验证目录。
专用验证配置分配16 GB求解内存并启用8核SMP；正式1824-box配置仍使用原8 GB设置。
先运行共同50阶SOL103，再对Ma=0.6/0.8的四个动压倍率进行三档对照。
coarse为456 boxes，medium固定1824 boxes；fine从7296-box嵌套网格起步，
在父CAERO内部调整非关键展向分界并局部细分，最多16000 boxes。
父分区边界、折角、区域面积及SPLINE结构节点保持一致；新增子条带复用父节点集合及IPS/BOTH参数。

`flutter_caero_quality.csv`逐box记录最大弦向尺寸、展向尺寸、长宽比和每弦格数。
要求长宽比不超过3、每弦至少4格、最大端部弦向尺寸严格小于`0.08 V/f_max`。
f_max来自本次50阶共同基底，不能用低阶频率替代。
`flutter_wake_alignment.csv`检查主翼与副翼实际关联区域的展向分界，容差1e-5 m。
只有局部弦长小于区域最大弦长5%、累计面积不超过该区域0.1%的尖端，
才允许尾流分界警告；该例外不豁免尺寸、几何或耦合检查。

正式响应收敛仅以medium/fine为准：质量加权复MAC至少0.95，频率差不超过1%，
g差不超过`max(1e-8,0.03 max(|g_medium|,|g_fine|))`；四个g_crit单独复核。
符号不一致或落入1e-8的数值不确定范围时不得通过。
共同MKAERO表最多扩展两次，扩展后全部相关对照重算；PK 1e-6复核同样必须通过。
两档容差写在同一求解文件的独立SUBCASE，`flutter_pk_subcase_map.csv`记录实际动压及EPS。
每档四个动压点单独进行分支匹配，不能将不同EPS的同动压根混为一组。
coarse/medium只记录粗网格趋势，不能代替medium/fine验收。

`flutter_mesh_manifest.json`保存结构、质量、气动几何、耦合及求解设置摘要，
正式流程仅能引用完全相符且该Mach已通过的记录。fine质量审计和响应对照分开记录；
medium尺寸与尾流警告不会因响应通过而被改为PASS。超出预算或对照失败时停止准入。

`flutter_critical_responses.csv`输出各实际动压点的最大弹性振荡根g和主导分支；
`flutter_design_summary.csv`的G_ASE仅取Ma=0.6/0.8在1.5 q_op处的最大g。
R_f_min定义为最小弹性临界动压倍率：全部找到可靠q_f才有确定值，
存在右删失时仅输出独立保守下界；未验证工况不产生有效下界。
刚体正实根状态仍单独保留，不能以弹性响应正常替代整机稳定性。

`kriging_ase_training.csv`只导出验证通过的g_crit趋势响应，不进行拟合。
右删失的q_f为空，搜索上限不能作为真实临界值；缺失、未验证或高Mach记录进入
`kriging_ase_excluded.csv`。Ma=0.9/0.95标记TRANSITIONAL/REFERENCE_ONLY，
不借用Ma=0.6/0.8的网格结论，不参与设计汇总或正式安全响应训练。
`flutter.aero_method_by_mach`当前选择dlm；zona51/mach1_plus/piston_theory为预留标识，
选择未实现方法将明确报NOT_IMPLEMENTED，不静默回退。

## 本次网格验证结果（2026-10-02）

实际完成共同50阶SOL103及六组SOL145，每组同时计算四个动压点的两档PK容差。
结构、梁壳连接和1824-box气动文件哈希未变；首阶弹性频率为9.334716 Hz。
fine最终为14928 boxes，尺寸及长宽比审计通过，尖端尾流例外单独保留。

| Mach | 最小复MAC | 最大频率差 | 四点g_crit差异 | 超限分支对照 | 响应准入 |
|---|---:|---:|---:|---:|---|
| 0.6 | 0.999814 | 0.0199% | 6.95%～7.08% | 152/176 | FAIL |
| 0.8 | 0.999832 | 0.0140% | 2.44%～2.61% | 124/176 | FAIL |

六组求解的数值检查和PK容差复核通过，但medium/fine阻尼响应未满足约定标准。
Ma=0.8的g_crit通过不代表全部分支通过。准入失败时命令非零退出，
应在`analysis_pipeline_summary.csv`区分求解阶段PASS与网格验收FAIL，不能把两者混为一谈。
本次`kriging_ase_training.csv`只有表头，8条响应保留在排除表；G_ASE、R_f_min及有效下界均留空。
刚体正实根仍记录为GROWING_REAL_ROOT，不以弹性根未过零替代整机稳定性。
这些数值是本次固定模型的结果快照，后续运行以同名诊断文件及签名相符的验收记录为准。
