# 当前结构15 km、Ma4纵向1g配平与ASE

入口：`current_structure_15km_ase`。配置：`project_config_current_structure_15km_ase.json`。
固定输出：`output/MA37_current_structure_Ma4_15km_1g_ase`。独立入口在通用生成／清理之前分派。

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_current_structure_15km_ase.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_current_structure_15km_ase.json --run
```

无`--run`只准备。带`--run`串行执行必要SOL144、两项单点气动力导出、原生矩阵重放和独立原生根对照，再进行后处理。
输入完全相同、原生正常完整并重新验收通过时复用本目录结果；不拿旧30 km矩阵或极点代替新工况。
本入口目前不暴露`--postprocess-only`命令行选项。

## 来源与条件

- 当前结构／SOL103：`MA37_skin_geometry_low_modes_sol103/local_bending_refined`，只读。
- 角色：该任务`results_analysis/revised_element_roles.csv`。
- 气动几何／SPLINE／控制：`MA37_internal_plate_revised_Ma4_AoA10/mesh_7296`，仅继承输入定义。
- 几何高度15,000 m，US1976位势高度14,964.6879687672 m。
- Ma4，T=216.65 K，rho=0.19475489234355559 kg/m³，V=1180.277974036286 m/s，q=135652.24500203948 Pa。
- 纵向法向1g：URDD3=−1，PITCH=URDD5=0，ANGLEA/ELEV自由，舵限±30°。
- 九升力面、7296 box、ZONA51；不含机身气动力、完整阻力或推力平衡。
- 16 GB、8线程、mapio=no/report/timing；静力AESTOL=1e-8，残差1e-5；PK TCUB EPS=1e-5。

机身平均参考由角色定义的全部机身蒙皮建立，包含拆分PSHELL后的壳面。
气动力矩参考平移至本次质心，保留原−X、+Y、−Z坐标方向。

## ASE与验收

保持50阶MASS、自由—自由、无气动预载／热预应力、零结构阻尼。
未变形线性算子加配平攻角／舵偏偏置，不建立变形切线结构。

气动力导出使用100 s数值时间单位：E/G和动压数值乘10⁴，V及SHFSCL乘100。
最终原生根对照使用10 s时间单位：E/G、KHH和动压数值乘100，V及SHFSCL乘10。
质量、几何、Mach和k不变；交付矩阵／极点转回SI秒制。不手动置零或翻转刚体KHH。

`ase_native/pk_reference`导出Qhh、原生PK极点及物理复振型；`control_export`增加一个无质量EPOINT，
导出每rad升降舵Qhδ后退出，不求额外根。91个k样本含三个低频锚点；实际采用写卡回读值。
两次原生的机体气动力块、质量、刚度及物理基底分别核对。

首个含Qhh输出钩子的作业根未通过导出算子核验，不作为最终参考。
`pk_operator_replay_time10`通过INPUTT4导入同一MHH/KHH/PHDH及91点Qhh，交由原生FA1求根；
`pk_independent_time10`采用相同冻结MASS基底，重新生成ZONA51气动力，且不设置Qhh输出钩子。
最终采用路径由摘要`ase.native_reference_case`指定，原生完成与ASE匹配分别记录。
100 s与1 s矩阵重放仅用于解释近零根数值敏感性，未作为其他质量或飞行工况。
`numerical_time_unit_check.csv`记录这些路径的根分类、矩阵及力残差；未通过路径保留实际原因。

重放与独立对照使用缓冲／原始scratch设置及`D:/SCRATCH/MA37_current_15km_pk_replay`，
不改动原始材料、质量或气动力。仅运行本工况必要的对照，不进行速度扫描。

采用独立GRID训练／留出组重建当前SOL103到原生PK的50维变换。
暂定IMU为有实际CBEAM支撑的GRID 11031272；20 Hz、阻尼比0.7、增益1的二阶执行机构为验证参数。
Roger候选为6／8／10／12个滞后根，训练和留出集选型后独立验盲点；检查有效质量、频域实现闭合、
原生极点、近零力平衡、有限k敏感性及重根子空间。

`ASE_STATE_SPACE_VALIDATED`仅表示本次线性算子的数值重构通过。传感器／执行机构实测参数、
完整飞行力学、闭环、网格／模态数／容差收敛复核均未因此验证。
对称性检查与守恒检查分列：原2%左右载荷判据保留，超限标为未解决工程问题；
法向与俯仰平衡通过不能当作六自由度飞行配平通过。

## 交付

根目录唯一物理SI结构`structure.bdf`；静配平原生文件在`sol144`；ASE原生文件在`ase_native`对应阶段目录。
100 s和10 s换单位结构文件为实际求解需要的INCLUDE，不作为额外物理模型。
参数、原生气动力、基底与IMU映射、拟合及极点验收、NPZ/MAT矩阵、图和中文报告在`results_analysis`。
通过时发布`ase_state_space`，未通过时保留`ase_state_space_candidate`及具体原因。
大型原生文件仅本地保留。既有30 km、静气弹、颤振、ASE任务及采用关系保持原状。

MATLAB中可直接读取交付文件并建立连续系统；输入为rad舵面指令增量，输出单位按`input_output_index.csv`：

```matlab
p = 'E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37_current_structure_Ma4_15km_1g_ase/results_analysis';
r = load(fullfile(p, 'ase_state_space.mat'));
sys = ss(r.A, r.B, r.C, r.D);
```

模型及报告保留实际开环正增长根。这里的`validated`仅指本次数值重构验收，不是全机稳定性或闭环验证标志。

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m unittest tests.test_current_structure_flight tests.test_current_structure_ase tests.test_current_structure_pk_replay tests.test_ase_ma4_1g_trim tests.test_ase_time_scaled_validation
```
