# 壳厚修订整机SOL103与固定10°静气弹配平

配置为 `project_config_shell_thickness_revision.json`，独立入口为
`shell_thickness_revision`，在通用模型生成和清理前分派。

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_shell_thickness_revision.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_shell_thickness_revision.json --run
```

第一条仅准备输入，不运行求解器；第二条先运行自由—自由SOL103，通过本次原生验收后，
再运行一个7296网格SOL144。只允许在同一新目录内复用输入一致、正常完成且本次重新读取通过的原生结果。
旧厚度的SOL103／144结果不能作为新模型求解结果复用。

结构来源为 `output/MA37_CBAERO_CAEROcontrol_Ma4_1g_reference_fix_sol144/structure.bdf`。
读取来源摘要确认实际采用的7296算例和数值完成状态；舵偏越限不否定已完成的结构来源。
原构件角色与162条壳面修正角色合并，完整覆盖130,798个材料单元。

| 角色 | 新厚度 | 修改壳单元数 |
|---|---:|---:|
| 机身蒙皮 | 2 mm | 7,278 |
| 主翼、变形翼、副翼、尾翼及升降舵蒙皮 | 1.5 mm | 7,284 |
| 翼面前、中、后梁及对应尾翼、操纵面腹板 | 2 mm | 16,954 |
| 翼面翼肋及对应尾翼、操纵面翼肋 | 1.2 mm | 32,940 |

选择依据是构件角色，包括延伸到机身内部的尾翼根部翼肋。
机身内贯通承力板、纵向承力盒和隔框保持原厚度；材料、梁截面与偏置、连接、节点坐标和拓扑不变。
修改PSHELL的t与±t/2应力恢复位置，壳中面不动；共享属性只拆分必要分支。
遇到未处理的单元厚度覆盖直接停止，避免属性厚度与实际厚度不一致。

固定输出为 `output/MA37_thickness_revised_Ma4_AoA10`。根目录仅保留一份
`structure.bdf`，由 `sol103/main_sol103.bdf` 和 `mesh_7296/main_sol144.bdf` 共同INCLUDE。
原生BDF、F06、F04、log、OP2位于对应算例目录；综合产物在父级 `results_analysis`。

SOL103提取50阶，检查六维刚体空间、六阶刚体和44阶弹性频谱、异常特征值、完整性及质量口径。
报告解释前20阶弹性振型并提供归一化振型图；不要求与旧频率匹配，不自动排除局部振型。

SOL144采用九个CAERO/ZONA51升力面及实际7296气动box／SPLINE，忽略机身气动力。
高度为**30 km**，Ma=4、ρ=0.01801 kg/m³、a=301.8057 m/s、V=1207.2228 m/s、
q=13123.768934 Pa、侧滑0°、攻角10°。固定PITCH／URDD5为0，自由求解ELEV与URDD3，
不增加1g条件。原生URDD3的相反数为BASIC向上法向载荷因子。
基于新质心重建机身面积加权平均X／Y平移和绕X／Z转角的四条MPC，保留两点竖向SUPORT，
释放升沉和俯仰；回读检查约束秩，并按OP2舍入精度检查原生MPC残差。

AESTOL=1e-8，网格、容差及模态数量复核分别记录为NOT_RUN。
不生成29184，不运行SOL101、SOL145、CBTPS或CBAERO，不读取旧定常压力或混合刚性数据库。
数值状态与±30°舵限状态分开，实际解保留且不截断。

阅读 `results_analysis/thickness_revision_report.md` 和 `analysis_summary.json`。
摘要明确 `final_case=mesh_7296`、`final_directory`、来源及采用状态。
厚度分区、质量对照、模态、载荷／系数及其贡献、原生位移和翼根相对挠度／扭转统一在父级汇总。
GUI先加载根目录 `gui_geometry.bdf`，再加载 `sol103/main_sol103.op2`
或 `mesh_7296/main_sol144.op2`；模态通过后正常使用，未通过配平验收的OP2仅供诊断显示。

旧1g与颤振任务均保留为修改前厚度版本。新厚度10°配平不能替代旧1g工况；
本次也没有重算新厚度版本的1g或颤振速度。

## 2026-10-19原生结果与采用边界

材料质量为24764.531556 kg，自由模态检查通过：六阶刚体＋44阶弹性，弹性频率9.283121～48.50039 Hz。
SOL144原生正常结束，实际调用ZONA51；攻角输入10°，原生舵偏约−15.592685°、向上载荷因子0.6552862，
最大原生平移约104.224174 mm。垂向／俯仰平衡及机身平均参考MPC残差通过相应检查。

配平整体数值状态仍为**FAIL**，`adoption_status=NOT_ADOPTED`：原生五次迭代的最后MAX. ERROR为
5.376484e-10，满足AESTOL=1e-8；独立MAXIMUM LOAD EPSILON为1.009912e-6，略高于沿用的1e-6门槛。
两项检查分别记录，未将该偏差改判为通过。此结果不说明结构模型必然不合理，也不能作为已通过全部验收的配平解。

完整有限的原生载荷、位移和扭转按**诊断用、未采用**交付；配平CSV中的`numerical_status`和
`adoption_status`记录整算例状态，`status`仅表示表内局部检查或数据提取状态。
来源和原生结果复核不重新调用求解器。原厚度1g及颤振结果继续作为各自历史工况保留。
