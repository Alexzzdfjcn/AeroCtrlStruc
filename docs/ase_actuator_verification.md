# MA37 阶段3：原生 TF 二阶执行机构验证

本入口验证单向通道“执行机构 → 升降舵动态气动力 → 刚体与弹性机体”。
没有传感器、反馈增益或气动铰链力矩反驱动，不是完整 ASE 闭环。

## 运行

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_actuator.json --solution ase_elevator_actuator --run
```

不加 `--run` 只生成输入，阶段状态为 `NOT_RUN`，不能作为验证通过。
默认配置及原 `ase_elevator_coupling`、SOL103、SOL144、SOL145 入口不变。
结果位于 `output/MA37_ase/stage3`，固定名称覆盖；阶段1、2及正式分析结果不覆盖。

入口检查阶段1、2的验收记录及冻结输入哈希；不通过时停止。
复用现有升降舵输出 EPOINT，分配独立命令 EPOINT，不重建气动面或结构。
保持 Ma=0.6、q=8971.365 Pa、79 t、50阶结构模态和1824个气动 box。

## 方程与参数

参数从配置的 `ase_elevator` 字典读取：

| 配置项 | 当前值 |
|---|---:|
| `actuator_natural_frequency_hz` | 20.0 Hz |
| `actuator_damping_ratio` | 0.7 |
| `actuator_dc_gain` | 1.0 |
| `actuator_parameter_status` | `VERIFICATION_ONLY` |

原生 TF 方程为：

\[
(1+2\zeta_a s/\omega_a+s^2/\omega_a^2)\delta_e-K_a\delta_{e,c}=0,
\qquad \omega_a=2\pi f_a.
\]

同一 TFL 集合的另一条代数 TF 给出 `delta_e,c=0`，关闭自由极点问题的命令端。
命令端不添加 SPC、人工质量或额外动态；二阶 TF 系数不计入实体结构质量。
只有输出 EPOINT 的 D1JE/D2JE 列包含升降舵直接下洗，命令列为零。

当前理论极点为 `-87.9645943005 +/- j89.7418363490 s^-1`。
F06 中对应的阻尼振荡频率约为14.2828569 Hz，不应与20 Hz自然频率混淆。

## 验收顺序

1. `isolated`：仅将 extra-point 直接下洗置零，仍保留机体气动模型。
2. 第一项验收通过后运行 `coupled`：恢复阶段2已验证的升降舵控制列。

两项均采用原生 MSC SOL145/PK、TCUB及 `EPS=1e-6`；不调用颤振搜索或扫速。
现有 MKAERO 表覆盖执行机构阻尼振荡频率，对应约化频率约2.0242。

极点身份由原生 PK 模态坐标确认：输出坐标非零、命令坐标近零、TF残差合格。
不根据 POINT 编号或接近某个频率的结果直接认定为执行机构根。
若 F06 只输出共轭对的一侧，另一侧明确记录为 `CONJUGATE_RECONSTRUCTED`。

极点相对误差不超过1e-3；实部和虚部分别满足
`abs(error) <= max(1e-3, 1e-3*abs(theoretical_component)) s^-1`。
归一化 TF 方程残差不超过1e-6。

机体弹性根匹配要求质量加权复 MAC不低于0.99、频率变化不超过0.1%，
g差不超过 `max(1e-6, 0.001*max(abs(g_baseline),abs(g_current)))`。
刚体/弹性参与度只在原50阶结构子空间内计算；执行机构根单列为 `ACTUATOR`。
保留小正刚体实根的实际值与分类，不归零、不筛掉、不解释为数值误差。

## 输出读取

| 文件 | 用途 |
|---|---|
| `stage_acceptance.csv` | 两个算例及最终阶段门禁；只有两项均通过才为PASS |
| `actuator_parameters.csv` | Hz、rad/s、TF系数、EPOINT编号及验证用途标记 |
| `actuator_tf_audit.csv` | 原生 MHH/BHH/KHH、e-set位置和直流系数比审计 |
| `actuator_matrix_index.csv` | OP4矩阵维度及结构、输出、命令的列位置 |
| `actuator_pole_comparison.csv` | 理论/数值极点、误差、TF残差和共轭来源 |
| `system_roots.csv` | 原生PK摘要中全部分支代表根及原结构参与度；完整原生输出另见F06 |
| `vehicle_root_comparison.csv` | 机体根匹配、MAC、频率和g变化，含刚体实根 |
| `actuator_gaf_invariance.csv` | 各约化频率下原结构气动力块、控制列及零命令列的一致性 |
| `solver_warnings.csv` | 求解警告索引；完整原始内容见各算例F06 |
| `frozen_inputs.csv` | 阶段3使用的已验收输入及矩阵文件哈希 |

每个算例的 `native_matrices.op4` 保存原生方程矩阵；`gaf_01.op4` 等保存QHH。
原生 h-set共有52列：结构模态1～50、升降舵输出51、命令52。
命令的代数方程不产生独立有限动态极点，不应人为增加第二组执行机构极点。
D1JE/D2JE的两列属于e-set：第1列为输出、第2列为命令；不是h-set的第51、52列。
GDKI仅包含原50阶结构模态列；EPHI显式关联e-set与h-set位置。

直流增益仅通过TF卡片及原生系数比 `-KHH[output,command]/KHH[output,output]`
核对，不把自由极点验证称为受迫响应或真实执行机构性能验证。

## 实现注意事项

- pyNastran 的 PK 构造函数会将插值方法改为L；生成时显式保持已验证的TCUB。
- DMAP的单位置 ALTER 为插入语义。导出QHH时不能再次调用原有SDR1，否则会重复装配频率表。
- DMI完整写入1824行、两列，包括零项，防止稀疏写卡改变行地址。
- F06正常模态表解析在后续格式化诊断表开始处停止，不能把坐标表当成广义质量。

原生TF方程及TFL/EPOINT架构参考
[MSC Aeroelastic Analysis User Guide](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide.pdf)
中的HA145J/HA110A说明，命令端代数置零参考
[MSC Dynamic Analysis User Guide](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2022.2_Dynamic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2022.2_Dynamic_Analysis_User_Guide.pdf)。
本实现不复制参考模型的控制器、阻尼、连接或人工刚度。

## 本轮真实求解结果

2026-10-03，隔离与联合算例均由MSC Nastran 2024.1完成，阶段3门禁为PASS。

| 指标 | 隔离 | 联合 |
|---|---:|---:|
| 原生正虚部极点 / s^-1 | -87.964594 + j89.741836 | -87.964594 + j89.741836 |
| 极点相对误差 | 3.66491e-9 | 3.66491e-9 |
| 归一化TF残差 | 1.53957e-9 | 1.53957e-9 |
| 命令/输出坐标幅值比 | 0 | 0 |
| 44条弹性分支最小复MAC | 0.99881655 | 0.99881655 |
| 最大弹性频率相对变化 | 4.10416e-8 | 4.10416e-8 |
| 最大弹性g差 | 7.5e-9 | 7.5e-9 |

负虚部极点为共轭重构，不是第二次独立原生输出。
两项均无USER/SYSTEM FATAL、未收敛或影响精度的矩阵错误。
原生系数比对应直流增益1.0，尚未进行受迫响应验证。
原生方程为52维，F06输出51条PK代表分支；代数命令端无独立有限动态极点。
两个OP2均由pyNastran API实际读取，包含51阶复特征向量。
32个冻结输入哈希核对不变；原结构气动力块和控制列的最大相对差约1.57e-16。

联合模型仍保留两条小正刚体实根：
`3.9300718e-7 s^-1`与`5.7558872e-4 s^-1`，质量加权刚体参与度约为1。
没有把它们归零、过滤或解释为数值误差；本阶段通过不代表整机动态稳定。
全量单元测试共226项，225项通过，1项跳过。
