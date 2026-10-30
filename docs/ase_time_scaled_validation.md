# Ma4 ASE低频根的等价时间单位复核

`Nastran.ase_time_scaled_validation` 在独立目录 `output/MA37_ase_state_space_nearzero_resolution` 准备或分析当前带蒙皮模型的Ma4／30 km 单点SOL145。结构来源为内部板修订模型，50阶MASS模态、7296个气动box及物理工况保持；已有1g配平和气动／舵面矩阵只读复核。

## 时间单位及命令

整机对照把一个数值时间单位设为100 s。长度和质量单位不变，因而材料弹性模量与动压的数值乘以10000，速度、EIGRL `SHFSCL`和PK复特征值乘以100，结构模态的平方频率特征值乘以10000；Mach、密度、几何和约化频率保持。原生频率及增长率除以100、动压除以10000后才是SI值。输出的状态空间矩阵使用秒、米、千克和弧度，不直接使用换算单位的矩阵。

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m Nastran.ase_time_scaled_validation
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m Nastran.ase_time_scaled_validation --run
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m Nastran.ase_time_scaled_validation --postprocess-only
```

默认只准备；`--run`须有用户对必要SOL145的授权；`--postprocess-only`不会调用求解器，输入或结果缺失时记录缺项。已登记失败或中断的算例不能自动覆盖或复用。原生调用使用16 GB、8线程、独立scratch、`sysfield=mapio=no,report=yes,timing=yes`及`sysfield=SCR*(BUFFIO=YES,RAW=YES)`。

## 证据与模型发布

隔离双自由度对照用于检查原生PK对低频根的记录；它不包含飞行器结构。整机对照必须重新检查原生完成、50阶共同模态基底、质量与惯量、100个结构极点、原生物理振型、低频力尺度残差以及近重根子空间。变换后的KHH按实际原生输出使用，不能把刚体项截零或反号以制造通过。

Roger拟合、有效质量、频域实现闭合与完整原生极点对照满足当前检查后，才生成标记验证通过的 `results_analysis/ase_state_space.npz` 和 `.mat`。极近零实根如仅在计入有限频点外推敏感性后满足检查，状态和模型中的 `validation_qualification` 会明确标记 `FINITE_K_SENSITIVITY`；该敏感性不是严格物理误差界，不能单独据此判断极小增长率的符号。未通过时输出仅供诊断的 `ase_state_space_candidate`；状态和原因以 `analysis_summary.json` 和中文报告为准。开环正增长根如实保留，不以开环稳定作为通过条件。

当原基底气动力投影不能解释低频残差时，`Nastran.ase_low_frequency_native_export` 在 `aircraft_low_frequency_gaf_export_only` 导出同一结构与工况下的9个原生结构广义气动力矩阵；到明确的矩阵完成标志后退出，不执行PK根扫描。默认只准备，`--run`启动SOL145，`--postprocess-only`只读核对。导出必须通过频点索引、完整性、有限性、同一模态基底与原生完成检查，不能仅凭文件存在复用。先前 `aircraft_low_frequency_gaf_export` 进入稀疏频点PK后未收敛，保留为失败记录，不用于正式验收。

本次状态空间的结构气动力低频项可由实际原生导出约束，其他频率及升降舵列仍以已验收来源经基底变换取得；两类数据来源必须分别记录。保留原有训练／留出／盲检，并用独立于低频锚点的原生频点检查1% RMS、正常幅值点5%和近零绝对误差，不能把几个已拟合点当作全部频带的原生验证。

低频核查保留直接导出的 `KXHH` 模态坐标，避免先变换再逆变换时的舍入对刚体力平衡造成干扰。对极近零实根，以原生导出的双精度矩阵为输入，另用50位十进制算术计算力尺度残差；该过程不会提高原始矩阵的数据精度。

本模型以1g配平量作为小扰动参考，但仍采用未变形结构和线性气动，不含配平变形／预应力切线更新、完整飞行动力学或闭环验证。暂定IMU与执行机构参数仅用于当前建模。网格、模态数量及完整容差收敛复核未开展。
