# 独立双梁—薄板全机模型

本入口建立新设计的单层薄板、前后闭口箱梁、横向箱形梁肋及分段机身梁，按新材料积分结构自重。它与原23.489 t结构、约4.96 t首版及广义等效板任务隔离；不执行SOL101等效识别或继承旧模态频率。

固定配置为`project_config_beam_plate_physical_sol103.json`，入口仍为`beam_plate_concept_sol103`，分支为`physical_box_beam`。未指定新分支的旧配置保持原流程。

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_beam_plate_physical_sol103.json --solution beam_plate_concept_sol103
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_beam_plate_physical_sol103.json --solution beam_plate_concept_sol103 --run
```

第一条只准备；第二条才允许执行MSC Nastran 2024.1。结果固定写入`output/MA37_beam_plate_physical_sol103`。重复执行仅在本目录输入一致、原生文件正常完整并重新通过验收时复用，不能以文件存在判断完成。内存设置4 GB，原生命令保留`mapio=no/report/timing`。

## 参数与连接

- 材料为E=70 GPa、ν=0.33、ρ=2700 kg/m³，G一致；翼面及舵面板厚1.5 mm，主翼及尾翼贯通板厚4 mm。
- 配置显式列出五类箱梁高度、宽度和四壁厚度，以及各面板的物理肋站BASIC Y坐标。原五个外形厚度只定义新结构可用高度，不作为实心板厚度。梁肋高取当地前后梁高80%，宽取自身高度25%。
- 面积及惯性矩按空心矩形计算；J采用壁中线闭口薄壁公式。有效剪切面积由闭合截面单位剪流的能量积分求取，并写入PBEAM的K1、K2。长边沿翼面法向，梁局部轴接受定向测试。
- 前后梁沿翼段和直边贯通板连续通过中心站，以当地RBE2直接接入机身梁。板梁优先共节点，网格加密线不额外生成梁肋。
- 副翼接缝节点与机翼分开，分站采用机翼后梁GN—副翼前梁GM的RBE2，约束123456；升降舵前部安装线锁定，其余结构保持弹性。
- 机身不生成蒙皮壳。有效闭合框仅提供新单室梁的截面轮廓，壁厚2 mm；框间插值属性，端部依据实际外形包络缩放，不叠加旧框梁质量。
- 来源结构及单元角色用于外形、构件和闭合框识别，`MA37_analysis/diagnostics/wing_skeleton_summary.csv`用于前后梁线及主要截面站位；不引用它们的计算响应。

## 求解与验收

仅开展自由—自由SOL103，无SPC、气动、外载或预应力。EIGRL的V1、V2为空，ND=50，NORM=MASS，SHFSCL=8 Hz只作为数值设置。COUPMASS=1；截面横向转动惯量由已知梁材料计算，通过零质量CONM2补充，不重复计算结构自重。

检查模型写卡回读、空心截面与剪切面积、强弱轴、贯通梁材料连续性、副翼独立节点、约束秩、从属自由度和依赖环。组件相对运动检查必须仅剩六个全机刚体运动。原生结果要求正常结束、50阶F06与OP2编号一致、数据有限，以及六阶物理刚体拟合、秩和频谱间隔通过。

质量、质心和完整惯量采用项目1e-3相对范数判据。原生弹性模态应变能必须覆盖全部材料单元，总和与MASS归一化λ/2的相对差小于1e-3。ESE阈值取0，XFLAG=16384仅取消能量输出的微量筛选，不改变结构刚度或质量。

前20阶解释由振型图、有符号截面运动和部件应变能共同确定；自动生成的峰值位置说明不等于形态审查完成。独立频率估算使用本版EI、GJ、材料质量与跨度，按已经检查的形态身份关联，不按最近频率关联。超过一个数量级而未解释的差异阻止工程通过。未识别到的参考族不伪造对应关系；例如机身估算频率高于提取频带时，报告其未单独动态验证。

`analysis_summary.json`分别记录原生、数值及工程解释状态。工程通过仅指结构自重概念模型及本轮低阶动力学，不能替代飞行载荷、强度、屈曲或实际飞行器验证。未运行网格、模态数量和容差收敛研究。

## 产物

根目录只保留一份`structure.bdf`；`sol103/main_sol103.bdf`通过相对INCLUDE引用它，原生F06/F04/log/OP2在同目录。pyNastranGUI可加载该主BDF和对应OP2。

`results_analysis`保存实际构件截面、肋站、板厚、分部质量、安装连接、50阶频率、全部弹性阶应变能、前20阶截面运动和形态解释、独立频率估算、模型及振型图、中文报告与最终摘要。每张振型图说明归一化和显示倍数；有符号截面幅值仍是MASS归一化特征向量，不是实际响应。

定向验证命令：

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m unittest tests.test_beam_plate_physical tests.test_beam_plate_concept tests.test_output_layout tests.test_task_description tests.test_modal_energy
```

测试使用临时目录和模拟求解，不调用真实求解器。实际结果与本次复用情况见固定目录的`任务说明.txt`及`results_analysis/physical_modal_report.md`。
