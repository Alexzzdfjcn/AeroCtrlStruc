# MA37 升降舵动态气动力输入通道

## 范围

本入口仅验证升降舵定义及 extra-point 动态气动力耦合，不是 ASE 闭环。
固定 Mach=0.6、q=8971.365 Pa，复用现有 1824 个 box、50 阶质量归一化模态（含六个刚体模态）及结构/质量/连接 INCLUDE。
不使用配平后的变形，不增加传感器、执行机构、反馈、机械铰链或人为质量/刚度。

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_elevator.json --solution ase_elevator_coupling --run
```

不带 `--run` 时只准备阶段 1，状态为 `NOT_RUN`。每次启动清理本入口已知旧结果，不能在失败后复用旧 OP4/OP2。结果固定在 `output/MA37_ase`；正式分析目录不被修改。

## 阶段 1

按 `ELEV` 查找 AESURF/AELIST/CAERO/SPLINE/SET1，不按属性编号重新创建控制面。当前为一个完整跨越 y=0 的升降舵，而不是两个独立气动面。

- 逐 box 检查 SOL144 与 SOL145 的编号、四角、面积及 SPLINE/结构集合。
- 导出 box 编号、左右镜像和铰链线 VTK。
- 真实复算原 SOL144 与当前动压点的 SOL145。
- 检查 OP2、六个刚体模态、50 阶模态及配平结果；记录全部 PK 根及质量加权 `P_RB/P_EL`。
- 小正刚体实根保持原求解值及分类。近零刚体子空间中的逐根 MAC 只作诊断，不能把它们删除或自动解释为数值误差。

## 阶段 2

额外坐标为 `u_e=delta_e`，单位 rad。只给 EPOINT 的运动生成气动下洗，不重复计入已有升降舵结构柔性。

对于沿全局 +Y 的铰链，正偏转为右手旋转，后缘向 -Z 移动。MSC 下洗约定与蒙皮法向运动相反：

```text
D1JE = -n · (a_hinge × e_X)
D2JE = -n · (a_hinge × (r_control-r_hinge)) / b
b = AERO.REFC / 2
k = omega*b/V
w = (D1JE + i*k*D2JE)*delta_e
```

`r_control` 使用每个 box 的 3/4 弦控制点。两矩阵均为 1824×1，只有升降舵的 64 行非零；其他翼面载荷由全机气动干扰计算产生。

另外真实导出现有 SOL144 的 ADG `WJVBRL/UXVBRL`，独立验证 D1JE 的原生行序和正方向。DMI 写入完整列，避免当前 pyNastran 的稀疏写法丢失起始行地址。原生 DMI 回读必须与实际 BDF 输入逐项一致；16 字符卡片相对解析值的舍入误差单独记录，不与求解器回读误差混淆。

本机 MSC 2024.1 `PFAERO` 原生读取 D1JE/D2JE，`FLUTTER` 的 AMP 计算 QHH/QKH。DMAP alter 只用于导出及正常提前结束，不在 Python 中替代原生气动力求解。输出后必须在 FA1/CEAD 前退出。

原生 QHH 为 51×51：前 50 行列对应结构模态，第 51 列为升降舵。控制方程零行保留，不等于控制力列为零；此时不求控制系统极点。

## 验收

- 原生 EPHI 确认 EPOINT 的单位模态坐标；MHH 的额外行列不得添加人工质量。
- 弹性控制列必须有限且明显超过数值噪声，部分对称模态允许零耦合。
- 先对齐物理模态子空间并检查广义质量及质量加权刚体/弹性子空间 MAC，再对比结构 QHH 块；相对误差不超过 1e-6。子空间比较容许近重根内部的基底旋转，不将正常符号或基底变化误判为模型改变。
- 反向输入的控制列必须反号，结构块保持不变。
- 最低 k 的 QKH 按原生 k-set、各 box 的局部法向/弦中点汇总力及重心俯仰力矩；与 SOL144 刚性直接控制导数的符号一致、误差不超过 1%。
- QHH/QKH 归一化为单位动压；当前动压只乘一次。单位 rad 是导数审计，不是实际大角度偏转工况。

NACA 参考轴为 `(-X,+Y,-Z)`，因此 NACA CZ 与全局 FZ 反号，MY 不反号。正舵偏不应直接等同于正俯仰指令，应读取已验证的俯仰控制导数后再设计反馈。

## 主要输出

| 文件 | 用途 |
|---|---|
| stage_acceptance.csv | 分阶段 PASS/FAIL/NOT_RUN；矩阵求解不以 OP2 存在判成功 |
| frozen_inputs.csv | 正式源文件与副本 SHA256 |
| elevator_aero_definition.csv、elevator_boxes.vtk、elevator_hinge.vtk | 区域、左右镜像、覆盖及正方向 |
| stage1_open_loop_roots.csv、stage1_root_comparison.csv | 全部根、刚体/弹性分类及基准对照 |
| elevator_downwash_audit.csv、elevator_j_set.csv、elevator_downwash_summary.csv | 下洗行映射、非零分布和范数 |
| elevator_dmi_readback.csv | 解析值到输入卡片的舍入误差、卡片到原生矩阵的回读误差 |
| stage2/*/basis.op4、gaf_*.op4、elevator_matrix_index.csv | 原生矩阵与 Mach/k/模态列索引 |
| elevator_dynamic_coupling.csv、elevator_generalized_force.csv | 刚体/弹性控制列及单位 rad 广义力 |
| elevator_modal_alignment.csv、elevator_structural_gaf_invariance.csv、elevator_input_reversal.csv | 子空间、结构块不变性和反号检查 |
| elevator_static_dynamic_comparison.csv | 最低频率 FZ/MY 的静动态对照 |
| solver_warnings.csv | 原始求解警告；原始 F04/F06 同时保留 |

只有阶段 2 通过，才可在下一轮接入执行机构和传感器。本入口不报告闭环稳定性、控制器性能或颤振安全边界。
