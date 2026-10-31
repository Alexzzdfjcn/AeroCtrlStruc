# 局部蒙皮面外刚度工程化对照

入口为 `skin_bending_regularization_sol103`，配置为
`project_config_skin_bending_regularization_sol103.json`，固定输出
`output/MA37_skin_bending_regularization_sol103`。默认三维任务及其专用配置也已将
`memory=4gb` 改为 `memory=16gb`，其分析入口和结构采用关系保持不变。

## 来源与固定选区

只读继承 `output/MA37_skin_flange_connection_sol103/structure.bdf` 及其已验收50阶原生模态。
基准日志实际为4 GB；配置改为16 GB不会重算基准。新两档均以16 GB、8线程原生完成，未降级内存。

参考冒森等（2023）《太阳能无人机机翼颤振动力学建模与分析》第2.1节，分别将选区PSHELL
`12I/T³` 乘以10和100。原论文是预紧薄膜蒙皮；当前承力铝壳的正频率局部振动不据此判为屈曲。
本轮属于整体低阶动力学的工程化对照，不验证局部应力、屈曲或真实接头。

尾端封板为X≈28.3 m的366个原三角形。主翼按实际梁线、肋站和上下表面分区，跨界三角形按形心归属。
局部候选采用高幅值GRID比例低于1%且原生蒙皮应变能比例至少90%的联合指标；完整板区累计覆盖
各确认候选主翼蒙皮应变能的95%，再补齐左右对应区。最终23个板区、3,932个原三角形，两档一致。
基准MODE 33、36为能量混合候选，不据其扩大选区；它们列为未确认。选区参数、原单元编号、面积、
证据模态及左右对应关系见 `results_analysis/skin_regions.csv` 和 `selection_energy_coverage.csv`。

仅复制选区共享PSHELL并改变弯曲比例，原属性继续保留。膜厚、密度、NSM、面内/横剪属性、
节点、拓扑、梁、全部连接和材料质量矩不变。各档写卡回读逐卡检查；组件运动矩阵与实际复核的
基准相同（24材料组件、秩138、仅6个整体刚体运动）。

## 执行与复用

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_skin_bending_regularization_sol103.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_skin_bending_regularization_sol103.json --run
```

无 `--run` 只准备、读基准及检查，零求解器调用。`--run` 串行执行 `bending_x10` 与 `bending_x100`，
各算例目录直接保存唯一 `structure.bdf`、引用它的 `main_sol103.bdf` 及F06/F04/log/OP2。
主输入使用 `INCLUDE 'structure.bdf'`。已有结果必须输入时间关系有效、正常完整，并重新通过
质量、物理刚体、50阶编号与能量检查后才复用；失败不自动降内存或扩展倍率。

采用SI、自由—自由、50阶MASS、V1/V2空、SHFSCL=8 Hz，保持
`mapio=no/report/timing`，无SPC、外载、气动或预应力。未执行其他求解序列。

## 实际结果与验收边界

两档原生与数值检查通过，材料积分质量均为23,489.480352 kg，六阶刚体及44阶弹性完整。
在基准频带0～31.40379 Hz内，按统一联合指标识别的局部模态数为：基准34、10倍3、100倍0；
完整50阶仍分别保留18、14阶局部模态，局部模态没有从物理模型中被删除。比较频带未写入EIGRL。

参考基准MODE 10、11、15、17、19、21、27、28，以扣除整体运动后的截面平移/转角曲线及构件
应变能确认身份，不使用相同阶号或MAC匹配。自动确认条件为曲线残差≤0.10、能量总变差≤0.20，
且与次优曲线残差差≥0.05；本轮16项对应均确认。

10倍方案的主翼前两阶频差为+0.668%、+0.630%，但基准MODE 27、28为+3.324%、+4.077%。
100倍方案的基准MODE 10、27、28超出1%，最大+4.947%。两档均未满足全部8阶参考模态的1%目标，
状态为 `COMPLETED_WITH_TARGET_NOT_MET`，不是求解失败，也不标为工程目标通过。

当前三维基准和既有配平、颤振、ASE采用关系不变；来源最大约0.382 m机身连接偏置继续作为限制。
本轮不继续加倍率或扩选区追逐频率。报告为 `results_analysis/skin_bending_report.md`。

## 测试

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m unittest tests.test_skin_bending_regularization tests.test_skin_flange_revision tests.test_beam_plate_concept tests.test_beam_plate_physical tests.test_beam_plate_mass_sol103
```

80项定向及回归测试通过，含能量95%整区选择和左右对应、共享属性隔离、两档倍率、质量/面内保护、
六维整体运动去除、物理身份与频差分离、固定目录、无运行零求解、复用/失效和失败状态。测试不运行真实求解器。
