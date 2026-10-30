# MA37 单状态 ASE 严格报告入口

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_feedback.json --solution ase_single_point_validation
```

此入口只读取阶段1–5的真实求解证据，不启动MSC Nastran，不重新生成结构、气动模型或反馈工况。即使传入`--run`也不会启动求解器，返回值中明确记录`solver_invoked=False`。

输出固定在`output/MA37_ase/stage6`。主要文件为`ase_single_point_validation_summary.csv`和`ase_single_point_validation_report.md`，另有逐根开闭环极点对照、动态气动力、传感器、根分类、MKAERO及原始警告审计表。所有报告同名覆盖，不覆盖阶段1–5。

每次启动先撤销旧TRUE，再仅清理阶段6已知诊断文件；未知用户文件不删除。证据清单同时记录当前配置、审计源码和冻结清单引用文件的SHA256，所有受保护文件在审计前后保持一致。

## 验收含义

只有八项功能门禁及冻结证据、开环复现、模型块一致性、MKAERO覆盖、源文件未变检查全部PASS，才设置`ASE_SINGLE_POINT_VALIDATED=TRUE`。缺失文件、哈希失配、未分类警告、根集合不完整或无法可靠分类／匹配时，结果为FAIL或UNVERIFIED，总标志为FALSE。

总标志证明单状态闭环链路有效，不证明系统稳定。所有正实部刚体根仍保留原值并在稳定性表中报告；不能因链路通过而把它们归零或解释为数值误差。

## 数据来源与单位

- 工况固定为Mach=0.6、q=8971.365 Pa，动态参考为未变形、零名义舵偏模型。
- 广义气动力范数基于冻结的50阶MASS归一化模态，当前动压只乘一次，不是全机物理合力。
- 传感器是GRID 11040321的局部全局Y俯仰角速度，单位rad/s，包含弹性转动。
- 五档Kq为−0.001、−0.0005、0、+0.0005、+0.001 s；执行机构和增益均为VERIFICATION_ONLY。
- 极点差值以不含控制系统的原始开环SOL145为基准。新增执行机构极点及无唯一身份的近重根，其一对一开环差值留空。
- 补表实根的特征值来自原生F06，坐标来自经审计的低频算子重构；不能称为直接输出的原生特征向量。共轭重构与独立输出分别标记。
- pyNastran会把PK的IMETHOD对象值重置为L，因此审计使用原始FLUTTER卡片中的MSC输入字段验证TCUB，不改写卡片。
- F06开头的完整版权声明标记为COPYRIGHT_NOTICE/INFO，原文保留；其他未分类WARNING不自动放行。

当前任务不计算颤振边界，不进行DOE、网格收敛、软化或Mach扫描，报告不得据此宣称颤振速度提高、颤振抑制或颤振边界扩大。
