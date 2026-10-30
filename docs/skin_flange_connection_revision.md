# 三维蒙皮缘条连接修订与 SOL103

当前结构开发使用 `skin_flange_connection_revision`。默认 `project_config.json` 和专用
`project_config_skin_flange_connection_revision.json` 均进入该独立入口，在通用模型生成、
质量预算和清理之前分派。默认配置仍保存旧79 t预算定义，但未激活，也不会被此入口读取。

## 输入与保护范围

只读来源为 `output/MA37_internal_plate_revised_Ma4_AoA10/structure.bdf` 及其
`results_analysis/revised_element_roles.csv`。来源的23,489.480352 kg材料自重、所有材料单元、
材料、属性、梁截面及偏置保持不变；外蒙皮14,562个原三角形和相关GRID不重新划分、不移动。
去除8个已无材料及MPC引用的辅助点。此前简化板梁和90 t模型仍为独立成果，已在
`ba758b0` 检查点保存并推送 `origin/codex/skin-flange-rbe3`。

翼梁/翼肋按真实拓扑边界与上下厚度列筛选，排除腹板内部、根部中面板和隔框内孔。
翼面沿来源BASIC Z列投影，仅使用对应翼面同侧的一个原三角形，不借用共享标签下的机身皮。
10 μm面内边界容差处理来源截面站位和外皮边界的坐标精度差异，不跨越开口建立虚构壁面。
机身外缘先检查截面方向的蒙皮覆盖，再选最近的一个实际机身三角形；尾端框允许连接邻近封板。

每个缘条REFGRID使用 `REFC=123456`，单个三角形的3个非共线支持点仅使用 `Ci=123`，等权为1。
这是局部RBE3运动插值，不能表述为所有壳变形场的精确标量线性插值，也不能据此保证接头没有任何离散刚化。
两个平动支持点缺少绕两点连线的转动信息，因此不作为六自由度接口。
可参见[MSC的RBE3说明](https://nexus.hexagon.com/documentationcenter/en-US/bundle/MSC_Nastran_2022.2/page/Nastran_Combined_Book/linear/rtype/TOC.The.RBE3.Element.xhtml)。

最终直接蒙皮连接13,900条替换、369条移除、68条新增，5,751条内部接口保留。
写卡回读保护检查、重复从属与依赖环检查通过；24个材料连通片的组件约束秩为138，
仅允许六维整体运动。连接图连通本身不作为通过依据。

## 执行

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_skin_flange_connection_revision.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_skin_flange_connection_revision.json --run
```

无 `--run` 仅准备。`--run` 时，只有本目录输入时间关系有效、F06/OP2完整且重新验收通过，
才复用原生结果，否则运行MSC Nastran 2024.1。输入或原生验收失败不发布数值通过。
固定目录 `output/MA37_skin_flange_connection_sol103`：根部唯一结构BDF，`sol103` 保存主输入、
F06/F04/log/OP2，`results_analysis` 保存表、模型图、前20阶振型和中文报告。
不创建时间戳运行目录，不修改来源或历史输出。

采用SI、自由—自由、无SPC/配平/外载/气动/预应力，50阶MASS，V1/V2空、SHFSCL=8 Hz，
4 GB、8线程，保留 `mapio=no/report/timing`。本轮连接修正过程中实际执行3次SOL103，
交付目录只采用最终输入对应的最后一次结果。

## 已核验结果与边界

最终原生正常结束，无未解释的原生消息。50阶完整、6刚体＋44弹性，弹性频率
5.434473～31.40379 Hz；全部弹性原生应变能完整，ΣE与λ/2最大相对差约4.03e-7。
质量、质心、完整惯量与原生相对差分别为1.50e-8、4.03e-8、1.10e-4，均小于本项目1e-3判据。

前3阶弹性模态是X≈28.3 m尾端壳面的局部鼓动；主翼同相/反相面外弯曲位于原生MODE 10/11，
频率分别为8.467632、9.212759 Hz。前20阶还含尾翼、全机耦合及局部翼面模态，不删除局部模态，
不以旧频率或MAC作为通过门槛。

工程状态为 `REVIEWED_WITH_GEOMETRIC_OFFSET_LIMITATIONS`：来源机身网格存在最大0.382 m的
连接偏置，几何真实性未在本轮验证；不能把数值验收通过扩大为实际飞行器结构已验证。
旧配平、颤振及ASE继续对应原结构，本轮不运行SOL101/144/145、优化或控制。

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m unittest tests.test_skin_flange_revision tests.test_beam_plate_concept tests.test_beam_plate_physical tests.test_beam_plate_mass_sol103
```

64项定向及简化模型回归测试通过，测试不会调用真实求解器。
