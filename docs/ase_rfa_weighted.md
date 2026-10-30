# MA37 加权与分块 Roger 验证

本入口只读取现有36点真实MSC GAF并执行有界数值拟合，不运行MSC、不生成气动网格或结构模型。

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_rfa_weighted.json --solution ase_rfa_weighted_validation
```

结果固定写入 `output/MA37_ase_state_space/weighted_roger_diagnostics`；阶段1–6、原24点和36点数据及旧候选按SHA256冻结。缺失证据或审计失败会撤销旧TRUE。

## 训练与独立验收

- 27个TRAIN、5个OLD_HOLDOUT、4个NEW_BLIND按已有实际k值读取，不按新数组序号选择。
- uniform、平滑低频加权和训练残差自适应三种目标。自适应权重由同轮uniform/A/12的TRAIN残差一次生成，在log(k)上平滑，限制1–5，不根据测试结果修改。
- HH、控制列、双向交叉块分别用训练集均方范数归一化。交叉块仅在目标中额外加权，矩阵装配不重复相加。
- k≤0.1的真实相邻点仅在两端均为TRAIN时参与斜率训练；线性系数及lag优化使用相同设计矩阵。独立低频留出斜率采用原测试点邻接区间。新盲检没有低频区间，明确记为NOT_APPLICABLE。
- 原5点与新4点分别沿用锁定log区间验收权重。值与斜率RMS≤1%，逐点/区间≤5%；近零部分保持原绝对误差门禁。不用训练权重改变验收结论。

## 候选规模

比较三种权重、三种布局、每组6/8/10/12项，共36个候选。每个lag组有三组固定初值、每初值100次迭代/1500次目标计算上限，不扩大预算。

| 布局 | 分组 | 总状态数 |
|---|---|---|
| A | HH与控制共享 | 102+50r |
| B | HH和控制分别拟合 | 102+100r |
| C | EL–EL、其余HH、控制分别拟合 | 102+144r |

C中的其余HH完整包含RR、RB–EL、EL–RB。使用互斥掩码及各组有效输出行装配，不压缩残差、不删除结构模态。候选按总状态数、训练目标、标识排序；测试集只作门禁。

## 阶段状态

1. `RFA_FIT_VALIDATED`：独立值/斜率验收、固定lag/权重全点重拟合及证据通过。
2. `RFA_FREQUENCY_MODEL_VALIDATED`：上述拟合通过且原生36点PK根闭合通过。
3. `ASE_STATE_SPACE_VALIDATED`：再通过A/B Schur回收、指令频响及分层极点门禁。

无拟合候选通过时E–H不执行。只有全部36个候选完成且不存在实现/数据审计未决问题，才可标记 `ROGER_MODEL_INADEQUATE_FOR_CURRENT_GAF=TRUE`；该结论只适用于本轮有限候选族。拟合通过但PK闭合失败单独报告。

主要产物为候选汇总、各测试集子块误差、权重与归一化审计、低频值/斜率和主导模态表、逐频点和控制列残差、状态规模、冻结清单及Markdown报告。所有正刚体实根保留原值，不据拟合改善宣称系统稳定。Minimum-State/Karpel仅作为失败后的下一阶段建议，本入口不实现该模型。
