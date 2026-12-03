# 新基准构型 DOE、结构质量与 CBAERO 流程

当前来源：E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/sculptor/MA37B_Base_New。
当前准备入口：run_Base_DOE_Prepare.bat；原生气动求解由用户手动启动。

1. 沿用 seed=42、60个三维LHS样本，加0号原始参考，共61个外形。Lhead[-1000,1000]、Hbody[0,500]、Wbody[-500,500]，均为Sculptor原生毫米增量。每个外形重新加载工程，非采样组及舵偏显式清零。
2. 新0号零舵偏MSH调用当前蒙皮/内部梁板生成器，作为统一内部布局。其它60个外形按同一原生Sculptor机身控制体（6×2×2、三次/一次/一次B样条）映射全部结构GRID及梁方向，保持GRID/EID/PID/连接身份、材料、板厚和名义截面；再按实际新面积/长度和原密度重新积分结构自重、BASIC质心及惯量。61个原生外形的映射最大误差约1.02e-11m。这里不冻结参考逐单元质量，也不沿用旧33949.757737kg。本口径不含燃油/设备等全机质量预算。
3. 将本构型质量/CG传入全部五个高度/Mach项目；CBAERO力矩参考点直接为本构型CG。工况表保留原17列并新增Mass (kg)、n_z，原CG列改用实际BASIC质心m。
4. 原生求解完成后，以本构型质量与工况n_z求q*Sref*CL=n_z*mass*g的唯一有界参考攻角。只做升力平衡；不联立Cm=0，不外推。

| Ma | 位势高度km | n_z | alpha列表deg | beta列表deg |
|---|---:|---:|---|---|
| 0.6 | 5 | 1.0 | 0,5,10,15,20 | 0,2,5 |
| 1.4 | 13 | 1.0 | 0,5,10,15,20 | 0,2,5 |
| 4 | 29 | 1.0 | 0,5,10,15,20,30,40 | 0,2,5 |
| 8 | 44 | 0.89 | 0,5,10,15,20,30,40 | 0,2,5 |
| 12 | 52 | 0.75 | 0,5,10,15,20,30,40 | 0,2,5 |

大气沿用US1976；q=0.5*rho*(Ma*a)^2，表中kPa、CBAERO主控bar。没有把n_z乘到气动系数上，n_z只改变目标升力。

计算顺序（DATA为Aerodynamic_calculation）：

推荐双击DATA/run_Base_AeroWorkflow.bat。它用call同步串行调用以下六个分任务BAT；任一步非0立即停止，后续不会启动；子任务不暂停，总入口结束时暂停一次。本次只设置入口，未启动总流程。入口从已经准备好的首批CBAERO开始，不重复DOE/结构生成。

1. run_Base_Zero_CBAERO.bat：计算305个项目/5673个零舵偏工况，然后检查原生完成、有限输出和方法，提取本批系数及各Ma的L=n_z*mg参考攻角。Ma0.6必须为Low AR。
2. run_Base_Delta_Prepare.bat：在各构型各Ma参考攻角生成新舵偏几何和915个CBAERO项目；升降舵±15deg，差动副翼左+10/右-10deg。
3. run_Base_Fluent_Prepare.bat：读取各Ma自己的参考攻角、质量与CG，生成16构型×5Ma×5状态=400工况。调用Pointwise生成/复核48份共用外流场网格，生成400份journal及Linux计算包；不运行Fluent。需要时可单独点击此BAT，舵偏几何缺少时会先生成。
4. run_Base_Delta_CBAERO.bat：计算并提取本轮915个舵偏项目。
5. run_Base_FastPanel_Beta.bat：由本轮Ma0.6 Low AR参考攻角准备并计算Fast Panel beta=0/+5；61项目/122工况，负beta采用左右对称延拓。
6. run_Base_AeroCoef.bat：只提取本轮已检查的零舵偏、舵偏、Fast Panel结果，生成DATA/MA37B_Base_AeroCoefficients.xlsx；Ma0.6纵向和舵效保持Low AR，仅替换CY/Cl/Cn的beta导数；其它Ma沿用本批自身结果。

首批CBAERO完成并得到有效参考攻角后，即可生成Fluent文件，不依赖舵偏CBAERO或Fast Panel的计算结果；五状态中的舵偏几何是必要依赖，因此总流程先生成舵偏几何。Fluent包位于DATA/MA37B_Base_New_Fluent_5Mach_5states。整个目录上传Linux后，无参数run_fluent_batch.sh提供交互菜单；--mach 0.6 4选择某些Ma，--all-mach选择全部，--extract-only仅提取已有结果。不同Ma的结果与汇总分别保存。详见同目录运行说明.md和父级run_Base_AeroWorkflow_README.md。

Solution Steering设置0.6/subsonic、1.4/supersonic、4/8/12/hypersonic；Ma4依照Fluent手册的Steering分类建议选取。其它显式Steering参数、空气/湍流模型和网格生成方法沿用当前流程；高焓及网格工程精度不因设置Flow Type而视为已验证。

若手动分步，原零舵偏/Delta/FastPanel目录下的run_cbaero_batch.bat和提取/准备BAT仍可使用。原生项目重复运行按resume核对复用；修复失败原因后可从对应分任务BAT继续，不必重跑成功的求解。总流程不会自动删除失败现场或覆盖内容不同的输入。

参考攻角依赖本轮原生结果，因此本次准备时不填入旧构型的攻角、舵偏计算结果或侧滑导数；依赖不足时脚本明确停止并指出下一步。

当前文件：

- MA37B_DOE_Base.xlsx：本次61点DOE，原6列与采样说明。
- MA37B_Base_flight_points.xlsx：本次五组高度/Mach、角度列表和n_z；旧MAX37B工况信息.xlsx保留给历史任务。
- MA37B_DOE_Base_conditions.xlsx：本次5673行工况，19列，实际CG、Mass (kg)、n_z。
- MA37B_DOE_Base_New/编号/structure/structure.bdf：本外形单个完整结构输入；其results_analysis/mass_properties.json为回读质量/CG/惯量和输入检查，structural_property_roles.csv保留构件语义。
- MA37B_DOE_Base_New/structure_config.json：新零号材料/厚度/截面和内部布局配置，继承project_config_BG_test_internal_structure.json；其它样本共用该布局并按本机身场映射；不改变全项目默认结构采用关系。
- MA37B_DOE_Base_New/编号/CBAERO/H...：独立气动输入、网格、设置和后续原生结果。
- MA37B_DOE_Base_New/results_analysis：准备/原生计算/提取状态；文件说明解释实际产物。
- MA37B_DOE_Base_New/FastPanel_reference：必要的原有参考设置/网格/标签；使用时将尾迹锚点映射到本构型，不能仅改LowSpeedMethod。

旧DOE/工况表已保存在MA37B_DOE_Base根部，旧最终汇总表移入该目录results_analysis；旧配置仅更新这些搬移路径。原来的CBAERO、Delta、FastPanel、Fluent/fusion和结构/ASE原生成果均保留，不参与新基准求解或提取。新气动数据尚未求解时，父级旧最终系数文件不冒充新结果。

结构通过几何、材料、输入连接、质量/质心回读，不代表已经通过模态、刚度或强度验证；本次不启动MSC Nastran。CBAERO输出检查与独立工程精度验证分别报告，负CD、Trefftz非有限值等问题按实际结果保留提示。
