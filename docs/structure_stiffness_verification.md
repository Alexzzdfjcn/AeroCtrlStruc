# MA37 翼盒预研结构验证

独立入口：

```text
python main.py --config project_config_structure_stiffness_verification.json --solution structural_stiffness_verification
python main.py --config project_config_structure_stiffness_verification.json --solution structural_stiffness_verification --run
```

第一条准备独立结构与审计；第二条仅在前置验收通过后运行 SOL101、SOL103、SOL144。
每次运行写入 `output/MA37_structure_stiffness_verification/run_<timestamp>`，不清理旧目录。
`latest_run.json` 指向最新阶段结果。原始 `output/MA37_analysis` 及已完成的 Ma=4 原生结果受哈希保护。

## 截面与质量口径

目标为主翼、变形翼、操纵面、平尾与贯通结构，机身骨架沿用历史等效模型。
目标梁帽保留未增强名义面积，采用宽厚比 5 的矩形截面；主翼帽为 200×40 mm。
截面扭转常数独立按 Saint-Venant 解计算，梁局部轴及形心偏置与实体几何一致。
蒙皮、腹板和梁帽分别代表材料，不能将整体翼盒惯性矩再次赋给每条帽梁。

本轮质量仅计结构自重，移除 NSM 和非结构补偿质量，不补足到 79 t。
质量、质心、惯量使用新结构账目；后续原生求解与账目交叉核对。
标签为 `PRELIMINARY_STRUCTURE_VERIFICATION`，不能解读为实物结构已完成标定。

## 顺序与停止规则

1. 截面容纳性、重叠、闭合及连接审计。
2. 在相同边界下用独立显式帽材参考核对单位弯曲、扭矩柔度，最多三轮参考网格加密。
3. 自由模态：六阶刚体、至少 44 阶弹性模态，并检查振型及额外机构。
4. Ma=4、10°下结构自重配平；九升力面，忽略机身气动力；自由求解 ELEV、URDD3。

几何无法容纳已确认截面时记为 `SECTION_GEOMETRY_INFEASIBLE`，不自动缩小截面或改变宽厚比。
几何、静力、模态任一阶段未通过，后续阶段输出 `NOT_RUN`，其数值表仅保留表头。
静力与主要参考模态的内部比较阈值为严格小于 5%，模态 MAC 至少 0.9。
新配平用 7296、29184 两档气动网格的严格 5% 判据，AESTOL 核对保留既有规则。

## 产物

独立目录包含截面属性、截面几何审计、连接审计、质量/质心/惯量、阶段状态、原生作业及哈希、
静力/模态对比、气动力分项和 `structure_validation_report.md`。
未运行阶段不能由历史数据替代；失败证据也保留。

`generated_model_hashes.csv` 保存候选输入与配置快照哈希；`protected_hashes.csv` 核对冻结输入、
截面来源元数据及历史原生证据。几何或后续验收失败时，命令保留报告并以退出码 2 结束。

当前显式梁帽参考还检查原有 RBE3 的从属自由度。若实体参考需要重复使用已被原连接约束的
节点，记为 `REFERENCE_CONNECTION_NOT_SUPPORTED` 并停止，不自动删除蒙皮连接。
原连接审计证明拓扑保留及材料单元可达性，不等于实际接头刚度已标定。

材料重叠审计包括帽梁与帽梁，以及帽梁与壳厚度三角棱柱的体积交集。
交集记录中的 `max_violation_m` 为 SAT 轴上的最小投影区间重叠量，
它证明正体积交叠，不作为精确嵌入深度或最小分离位移。
