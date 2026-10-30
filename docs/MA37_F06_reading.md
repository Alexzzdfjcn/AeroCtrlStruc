# MA37 固定攻角配平：F06 阅读说明

本工况是 Ma=0.6、动压 8971.365 Pa、79 t、固定攻角 10°，求解 `ELEV` 和
`URDD3`。不是同时满足 1g 的平飞。只使用真实翼面 CAERO1，不含机身气动力、
黏性阻力或 Fluent 压力。10°下需注意线性小扰动模型的适用性。

## 阅读顺序

| 搜索内容 | 应关注的结果 |
|---|---|
| `FATAL`、`WARNING`、`MAXIMUM LOAD EPSILON` | 确认求解完成、各右端项最终残差≤1e-6。矩阵警告按模块及矩阵名判断；OP2存在本身不等于合格。 |
| `AEROSTATIC DATA RECOVERY` | 配平变量与 `FIXED/FREE` 状态。ANGLEA固定为0.174532925 rad；ELEV单位为rad。URDD3是载荷因子量，不转换成角度；本参考系 `n_z=-URDD3`。 |
| 舵面位置、`HINGE MOMENT` | 实际舵偏及铰链力矩，检查30°筛选限值。力矩必须结合网格收敛及作动器模型，不直接作为定型载荷。 |
| 结构总量监测点 | `BALANCE`包括惯性项，是平衡残差；法向力应与 `n_z×79000×9.80665` 对应，俯仰力矩在重心处检查。 |
| 气动总量监测点 | `BALANCE`是合气动力/力矩；惯性项为N/A，不能要求升力系数为零。按表头的加减号读取各列。 |
| `TRIM VARIABLE / COEFFICIENT` | 稳定性和控制导数，不是当前10°工况总系数。ANGLEA/ELEV导数按每rad读取；`REF. COEFF.`是参考截距。 |
| 压力、分部件载荷、位移及应力 | 检查尖峰、左右对称及局部变形；当前SI模型为N、m、Pa、rad。放大显示不是实际位移幅值。 |

## 六列导数

| 一级 / 二级表头 | 含义 |
|---|---|
| `RIGID / UNSPLINED` | 不计弹性变形，气动网格直接积分，尚未映射到结构。 |
| `RIGID / SPLINED` | 不计弹性变形，经过气动—结构映射；与上一列差异用于检查载荷传递。 |
| `ELASTIC / RESTRAINED` | 计入弹性变形，在SUPORT定义的结构参考下表达；不是整机地面固支。 |
| `ELASTIC / UNRESTRAINED` | 自由飞行平均轴表示，去除弹性位移中的刚体分量。 |
| `INERTIAL / RESTRAINED` | 结构参考下的惯性/加速度耦合项。 |
| `INERTIAL / UNRESTRAINED` | 平均轴表示下的对应惯性项。 |

这是六套相关表示，不能把三组列任意相加。配平答案读配平变量及总量平衡，
不从某列导数中挑选。定义参考 [MSC 静气弹理论及输出说明，第2、5、7章](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide.pdf)。

当前结构全局轴为X向后、Y向右、Z向上；配平重心参考轴为X向前、Y向右、Z向下。
因此参考轴中的负 `BODY CZ` 可对应全局向上法向力。不要混用参考轴和全局监测点符号。
`CL`是风轴升力系数，不等于 `BODY CZ`。

例如，若某一列 `dCMY/dELEV=-0.24028/rad`，其他输入保持不变时，
舵偏增加1°对应 `ΔCMY≈-0.24028×π/180=-0.00419`。这只是导数读法，
不是在自由配平过程中同时改变所有自由变量后的总变化。

## 哪些文件决定结果可信度

- `analysis_pipeline_summary.csv`：分别记录求解、数值、物理及网格验收，不能只看求解PASS。
- `trim_solution_summary.csv`：最新固定/自由配平量、rad/deg和载荷因子。
- `trim_stability_derivatives.csv`：跨页读取的六列导数；角度与载荷因子单位分开。
- `trim_moment_balance.csv`、`trim_component_loads.csv`：有量纲的重心处载荷及分部件贡献。
- `trim_numerical_acceptance.csv`、`trim_solver_tolerance.csv`：最终残差及同网格容差复核。
- `caero_mesh_levels.csv`、`caero_mesh_convergence.csv`：每级数值和相邻级比较；必须至少三级、连续两次通过。
- `caero_box_quality.csv`：面板实际尺寸及长宽比。

最终数值以这些同名覆盖的最新文件为准。若总网格收敛FAIL，所有配平数值仅为
诊断用暂定结果，即使无FATAL、力矩平衡接近零，也不应作为已验证的工程配平解。
