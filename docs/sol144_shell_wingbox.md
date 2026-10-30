# 新结构20阶模态检查与Ma=4配平

本页记录此前翼盒入口的历史流程。当前壳厚修订任务采用独立的
[shell_thickness_revision](shell_thickness_revision.md)入口，工况高度统一为30 km，
只运行新厚度SOL103和7296网格、10°配平；本页所述旧网格／容差对照不由新入口触发。

```text
python main.py --config project_config_sol144_shell_wingbox.json --solution sol144_shell_wingbox
python main.py --config project_config_sol144_shell_wingbox.json --solution sol144_shell_wingbox --run
```

第一条读取已完成的新结构SOL103并准备输入，第二条依次执行三个真实SOL144算例。
`sol144_shell_wingbox.modal_source_dir` 明确指定包含结构BDF、SOL103 F06/F04/log/OP2的目录。
`caero_bundle` 指定已有九升力面气动模型；入口沿用它的嵌套加密方法生成7296和29184个box。

检查六阶独立刚体运动和前20阶弹性振型，不进行新旧MAC匹配，不要求44阶弹性模态才能继续。
频率、振型形态、质量、质心、惯量及连接用于判断概念设计模型是否可用。
局部幅值集中和弦向变形比例是形态解释的辅助信息，不是结构验收门槛。
明确机构、断连、异常特征值或无效原生结果会阻止配平。

配平采用新结构壳、梁材料自重及其质心。Ma=4、攻角10°，九升力面ZONA51，机身气动力忽略。
舵偏与垂向载荷因子自由求解，保留原生SOL144设置，不增加1g条件，不以20阶诊断范围截断静力计算。
刚性与弹性结果采用相同配平变量，弹性增量为弹性总量减刚性量。

固定输出目录 `output/MA37_shell_wingbox_Ma4_AoA10_sol144` 包含 `mesh_7296`、`mesh_29184`、
`tolerance_1e-9`，原生输入输出直接存放。综合模态图、载荷、系数、贡献分解、位移、网格与容差比较
位于父级 `results_analysis`；各算例保留必要配平和气动力表。每个结果目录含 `文件说明.txt`
与 `analysis_summary.json`。不创建时间戳、jobs/models包装目录或哈希／审计台账。

网格比较沿用相关相对量严格小于5%的规则，近零量采用现有绝对量判据。
求解容差比较沿用既有判据。未收敛与求解失败分别记录，命令以非零退出码结束；
重复运行不继承上次成功状态。历史结构与Ma=4结果只读。
