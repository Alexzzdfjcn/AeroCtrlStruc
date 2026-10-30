# Ma4／30 km单点ASE模态基底与暂定IMU

本接口只读复核23,489.480352 kg带蒙皮整机、SOL103的50阶MASS模态，以及7296 box的Ma4非定常气动和升降舵数据。工况为Ma4、30 km、ρ=0.01801 kg/m³、V=1207.2228 m/s、q=13123.768934 Pa。既有Ma4、400 kPa SOL145仅用于独立核对坐标映射，不改变单点工况。

运行命令：

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m Nastran.ase_single_point_resolution
```

程序不调用求解器，也不改变结构、传感器连接或来源任务；输出固定为 `output/MA37_ase_single_point_ma4_interface_resolution`。此前单点审计和已取消宽Mach任务保持原状，仅读取已完成的Ma4气动／控制导出。失败时摘要报告具体原因，并移除本入口上一次生成的变换文件和传感器表，防止误用旧结果。

## 坐标变换

该方法把30 km原生的46条振荡根和4条实根一并纳入。每条根的F06模态坐标及OP2物理振型先配对，再使用1000个物理节点拟合50阶坐标变换；另1000个节点及已验收的400 kPa独立算例用于检查。该方法利用原生物理振型实现基底对应，并未恢复PHDH的D集GRID／分量顺序。需要完整D集顺序的其他用途仍须另行核实。

`results_analysis/basis_transform.npz` 中，`sol103_from_aero` 满足：

```text
eta_SOL103 = sol103_from_aero @ eta_aero
```

`sol103_from_30km` 给出30 km SOL145到SOL103的同方向变换。变换按MASS基底的正交条件校正，并检查拟合秩、条件数、物理振型重现以及模态刚度。`imu_pitch_angle_per_aero_coordinate` 和 `imu_z_displacement_per_aero_coordinate` 已经变换到既有Ma4气动矩阵的原生坐标。若使用SOL103坐标，不能再把这两个气动坐标向量直接与SOL103广义坐标相乘。

`imu_modal_mapping.csv` 每行分别列出对应编号的SOL103和气动坐标映射；同一行的两列并不单独证明两个模态相同，特别是刚体子空间，须使用完整变换矩阵。角位移映射的单位为rad／模态坐标，位移映射的单位为m／模态坐标。

原有 `Qhh`、`Qhδ` 保持气动原生基底，按单位动压归一化：在频域使用时，广义气动力为 `q * (Qhh @ eta_aero + Qhδ * delta_e)`，其中舵偏单位为rad，动压只乘一次。`D1JE/D2JE` 是下洗算子，不等同于广义舵面力。

## 暂定传感器

用户确认实际安装点尚未确定。本模型暂定机身框梁节点 `GRID 11031272`，由 `CBEAM 12061162/12061163` 支撑，传感器轴沿未变形BASIC坐标轴。它是仿真设计假设，不声称实物安装已经确认；需要调整安装点或方向时，应重新生成传感器映射并验收。

对模态小扰动，+Y陀螺仪的角速率为 `C_ry @ eta_dot`，+Z位置的运动学加速度为 `C_uz @ eta_ddot`。一般情况下真实加速度计比力应按 `R_sensor_from_basic @ (a_basic - g_basic)`，并纳入基准姿态及加速度；只在水平基准轴与BASIC一致、基准惯性加速度为零且重力沿BASIC −Z的假设下，Z向比力增量一阶等于该运动学加速度增量。传感器噪声、带宽、延迟、安装座及实际硬件配置尚未建模。

这项核对只验证数据接口。RFA、状态空间实现、控制律和闭环性能未运行，不能将接口通过当成ASE状态空间或闭环通过。
