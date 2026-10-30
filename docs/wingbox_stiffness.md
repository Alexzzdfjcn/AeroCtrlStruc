# MA37翼盒SOL101刚度与连接诊断

在项目根目录执行：

    python main.py --config project_config_sol101_shell_wingbox_stiffness.json --solution sol101_shell_wingbox_stiffness
    python main.py --config project_config_sol101_shell_wingbox_stiffness.json --solution sol101_shell_wingbox_stiffness --run

第一条只准备输入和截面参考，第二条调用真实MSC Nastran SOL101。
来源由配置中的Ma=4汇总和结构图册汇总指定，数值属性以当前结构BDF为准。
不读取流场生成新模型，不执行SOL103/144，也不调用旧梁帽校准流程。

固定目录为 `output/MA37_shell_wingbox_sol101_stiffness`，包含：

- `local_left`、`local_right`：独立夹根翼盒；左侧同时包含两倍载荷缩放子工况。
- `assembled`：保留机身、贯通结构及原连接，分别加载左右翼。
- `assembled_interface_localized`：仅在变形翼接口相邻肋间区域缩小原支持节点集合的诊断副本。
- `results_analysis`：必要结果表、图、报告、最终状态和UTF-8文件说明。

每个算例直接保存BDF和原生F06/F04/log/OP2，没有jobs/models或时间戳目录。
再次执行更新本入口管理的文件；旧结果不作为本轮求解成功的证据。

载荷为竖向1000 N、绕该侧向外Y轴1000 N·m，分布节点力不增加刚性连接。
报告同时给出实际加载截面及几何翼尖位置。装配夹持为机身闭合框原有支持补丁，
不将静力试验夹持解释为飞行状态的真实固定边界。

由截面平移拟合获得参考运动；柔度互等性使用与载荷功共轭的原始翼尖运动，
分离翼盒响应时另扣除根部平移及转动。整体表观EI/GJ使用投影测试长度；
多室薄壁截面参考保留实际壁厚及几何，RBE3连接用无材料、零参考剪流柔度的链接表示，
不把几何间隙补成金属壁，也不把E加权形心当作已知剪心。

数值检查包括静力平衡、半外功和原生总应变能、载荷缩放、柔度互等性及接口自由体传力。
这些数值容差不作为结构刚度的统一工程验收门槛。数值检查失败或原生求解异常时保留证据，
不发布刚度合理性通过结论；局部化副本不自动替换当前结构。

## 当前1g结构的蒙皮连接对照

使用独立配置，不覆盖以上历史诊断：

    python main.py --config project_config_sol101_current_skin_connection.json --solution sol101_shell_wingbox_stiffness
    python main.py --config project_config_sol101_current_skin_connection.json --solution sol101_shell_wingbox_stiffness --run

`comparison_mode="current_skin_connection"`在通用模型生成前分派。读取当前已采用7296／1g参考修正版的
`structure.bdf`和原生完成记录，合并原构件角色与162条壳面修正角色；当前数值状态必须为PASS。
`OUTSIDE_ELEVATOR_LIMIT`和`SOURCE_RUN_COMPLETION_UNCONFIRMED`作为来源限制保留，不等同于原生结构计算失败。

固定输出为`output/MA37_current_skin_connection_sol101`。`baseline`保留当前连接，
`wing_interface_localized`仅调整主翼—变形翼接口附近的蒙皮补丁，
`skin_connections_localized`调整全机可安全缩小的蒙皮补丁。三个全机装配模型共16个子工况，
采用完全相同的184节点机身闭合框夹持和翼尖节点力；基准模型含两倍载荷检查。
该夹持用于机械对照，不复现1g飞行参考或实际配平位移。

局部化仅使用原支持节点的子集，按蒙皮属性和连通片保留各传力分支，在分支内选最近完整三角形。
原权重、REFGRID、REFC和Ci不变；没有完整三角形或数值条件不合格时保留相应原分支。
夹持框直接连接及非蒙皮内部连接不调整。修改前后和写卡回读后均检查材料／坐标／质量、
运动基秩、条件数、刚体重现、从属冲突和依赖环；不通过扩大固支范围完成算例。

综合结果在父目录`results_analysis`：`connection_stiffness_report.md`说明判断与边界，
`stiffness_comparison.csv`比较原始与翼根相对响应、表观EI/GJ和应变能，
`connection_patch_changes.csv`记录必要调整范围和保留原因，
`connection_region_response.csv`给出各蒙皮区域在同一夹持下的节点平移差。
`strain_energy_comparison.csv`按相同加载侧和载荷类型关联各构件组，给出能量变化和占比变化。
其余响应、能量和传力表沿用原诊断的单位。任务说明列明实际输入依赖和本次原生状态。

本模式只调用SOL101；不调用SOL103／144、CBTPS或CBAERO，不进行网格或容差复核。
对照百分比是连接表示的敏感性，不是实际接头误差，也不直接等于1g配平结果的变化。
诊断副本不替换当前最终采用的1g任务。
