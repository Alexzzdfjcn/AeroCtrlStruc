# 第三章采用变构策略独立原生回代

入口 `DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py` 以冻结机身与共享硬件生成六个采用连续外形，建立十个工况组的60例 Fluent 校核，并将完整原生气动和质量送入第三章三通道 LQI 回放。固定策略 $P_F^{R*}$ 在五个马赫数共用 `G1`；变构策略 $P_M^{R*}$ 的五个工况依次对应 `G2` 至 `G6`。输入采用策略 JSON 中的原精度三维变构参数和8维权重。

## 输入与固定口径

冻结硬件来自 `output/MA37B_RT_Base_knee_backsubstitution/results_analysis/x_b_star_rt.json`；采用策略来自 `output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_adopted_morph_strategies.json`，只选择 `strategies.P_F_R_star_knee` 和 `strategies.P_M_R_star_knee`。固定机身参数为 $x_g^*=(-529.2413116911972,11.28417323822065,-299.6594620526876)\ \mathrm{mm}$，结构厚度为 $x_{s0}=[7,7,7,5]\ \mathrm{mm}$。参考裸质量31665.30723232659 kg，非结构质量4000 kg，安装位置为 BASIC $[8.55,0,0]\ \mathrm{m}$。

每个外形生成 `Zero`、`De_p15`、`De_m15`、`Da_p10`、`Dr_p15` 五份 Sculptor 表面。代码保留参考流水线的目录大小写。Fluent 使用其中四份体网格，计算 `REF`、`ALPHA_p5`、`BETA_p5`、`DE_p15`、`DA_p10`、`DR_p15` 六个状态；负升降舵表面用于本地 CBAERO 双侧舵效。

结构继承冻结基准 `MA37B_RT_Base_Knee_Validation/Zero/structure/structure.bdf`，按实际 Sculptor 控制体映射。弹性材料、属性、单元连接、MPC和RBE身份保持，逐单元质量通过正 NSM19103 及截面本征惯量表示；材料密度质量在这一表示中置零。参考攻角用原生裸结构质心和总质量按 $L=n_zmg$ 求取。参考工况如下。

| $\mathrm{Ma}$ | 高度/km | $n_z$ | 回放时长/s |
| :--- | ---: | ---: | ---: |
| 0.6 | 5 | 1 | 15 |
| 1.4 | 13 | 1 | 15 |
| 4 | 29 | 1 | 15 |
| 8 | 44 | 0.89 | 20 |
| 12 | 52 | 0.75 | 20 |

低速 FastPanel 仅提供 $C_Y,C_l,C_n$ 的侧滑增量；其纵向阻力与 Trefftz 数据不进入建模系数。CBAERO/FastPanel 的21个建模系数及载荷平衡单独检查有限性。Pointwise核对12壁面区域、逐面几何、远场尺寸、棱柱层和正最小单元体积。

## 全部命令行参数

命令行必须选择下列六个阶段之一，各阶段互斥，不可重复指定。没有交互菜单；无参数或参数错误由 `argparse` 返回退出码2。除 `--status` 外，省略 `--run` 只核对采用输入并打印6外形、10工况、24网格、60例的计划。

| 参数 | 类型、默认值 | 作用与前置条件 |
| :--- | :--- | :--- |
| `--stage-a` | 布尔，默认关闭 | 执行几何、结构、CBAERO/FastPanel、Pointwise、质量代理比较与Stage-A报告。已验证几何直接读取检查点，不重新生成；原生项目有匹配完成记录时只核对复用。 |
| `--deploy` | 布尔，默认关闭 | 必须先有完整本地包；三节点预检、节点专用上传、SHA-256和大小检查后启动四个detached nohup worker。等待60秒核对，必要时再等待60秒。 |
| `--status` | 布尔，默认关闭 | 只读SSH查询全部三节点，扫描原生六分量状态、worker进程树、Fluent核数与迭代日志。本地更新进度JSON和逐节点迭代上限CSV。无须 `--run`。 |
| `--collect` | 布尔，默认关闭 | 与 `--run` 组合，远端生成CSV/JSON汇总后只下载轻量CSV/JSON；逐文件大小与SHA-256验证。完整60例、10组通过物理量、缩放、差分、有限性检查后写入合并原生表。 |
| `--stage-b` | 布尔，默认关闭 | 与 `--run` 组合，要求完整收集检查点；再次检查原生表后运行MATLAB继承权重与原生重整定回放，导出比较表、时程及报告。 |
| `--verify` | 布尔，默认关闭 | 与 `--run` 组合，执行 `verify_rt_morph_backsub`，包括全部新增MATLAB文件的 `checkcode`、合成原生模型转换、重整定、15/20 s MATLAB/MEX一致性。 |
| `--run` | 布尔，默认关闭 | 启用所选阶段的实际执行；`--status` 始终查询。 |
| `--workers` | 整数，默认4，可选1至8 | 本地CBAERO独立项目并发数；只影响 `--stage-a` 的CBAERO/FastPanel项目，单项目超时固定3600 s。结构映射固定三路进程，Pointwise按网格逐一准备。 |
| `-h`、`--help` | 布尔 | 打印解析器帮助并退出，退出码0。 |

所有路径在源码中相对脚本定位到项目根目录，与启动命令的当前目录无关。没有可调输出目录、网格参数、马赫数、核数、求解容差、远端节点或模型通道的CLI选项。成功退出码0；验证失败或外部程序失败退出码1，错误类型与简短原因写入 `analysis_summary.json`。真实求解器失败现场保留；已有不一致输入会停止并给出路径，核对后再恢复，不自动覆盖不一致输入或归档历史目录。

## 环境、软件与节点

本机 Python 为 `D:\anaconda3\envs\pyNastran\python.exe`，需安装仓库现有依赖，包括 NumPy、SciPy、pyNastran、Paramiko、Matplotlib。Sculptor、Pointwise、CBAERO及FastPanel的程序定位与许可证环境沿用只读参考流水线 `ma37b_rt_base_aero_pipeline.py` 的实际接口；Stage B固定调用 `D:\Program Files\MATLAB\R2026b\bin\matlab.exe`，需要Control System Toolbox。MEX沿用 `matlab/rt_morph_coopt/rtm_mex.m`，只在系统 `tempdir` 下编译并锁定，项目和输出目录不产生C/OBJ/MEX文件。

SSH只读取 Windows `HKEY_CURRENT_USER\Environment` 中以下用户环境变量，不回退到进程环境或系统环境：

| 节点 | 主机 | 端口 | 用户 |
| :--- | :--- | :--- | :--- |
| `3389` | `MA37B_HOST_3389` | `MA37B_PORT_3389` | `MA37B_USER_3389` |
| `6001` | `MA37B_HOST_6001` | `MA37B_PORT_6001` | `MA37B_USER_6001` |
| `6002` | `MA37B_HOST_6002` | `MA37B_PORT_6002` | `MA37B_USER_6002` |

共同密码来自 `MA37B_SSH_PASSWORD`，只在内存中交给Paramiko。上述十个变量均必填；端口按整数解析。已知主机密钥从系统SSH配置读取，首次连接使用Paramiko的AutoAddPolicy。启动远端子进程前移除密码环境变量。

| 节点与worker | 核数 | 完整六状态工况组 | 例数 | Fluent程序 |
| :--- | ---: | :--- | ---: | :--- |
| `3389` / `worker_3389_a` | 64 | `G1`：0.6、4、12 | 18 | `/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent` |
| `3389` / `worker_3389_b` | 64 | `G1`：1.4、8；`G3`：1.4 | 18 | 同上 |
| `6001` / `worker_6001_a` | 44 | `G2`：0.6；`G4`：4 | 12 | `/ansys_inc/v241/fluent/bin/fluent` |
| `6002` / `worker_6002_a` | 36 | `G5`：8；`G6`：12 | 12 | `/opt/ansys/ansys_inc/v241/fluent/bin/fluent` |

部署前核对SSH、可执行文件、磁盘、三秒CPU空闲核采样和冲突作业。本用户或本次目录已有Fluent作业时停止新增部署；其他用户会话作为预检证据记录，并要求实测空闲核数足够。节点各只上传8份网格及所需脚本、清单和journals。远端使用显式 `nohup ... < /dev/null > ... 2>&1 &`，固定Fluent24.1，3000步上限、800步开始监控、200步窗口、容差 $10^{-4}$、每50步检查，自动首轮失败重试与FMG关闭重试沿用参考worker逻辑。

`6002` 的许可证服务器沿用只读参考配置 `1055@192.168.110.5`，通过 `ANSYSLMD_LICENSE_FILE` 传给远端worker；`FLUENT_BIN` 由各节点清单设置。这两个求解环境设置为源码固定配置，不属于SSH凭据。

## 执行与恢复

在PowerShell中可直接运行：

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py --stage-a
D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py --stage-a --run --workers 4
D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py --deploy --run
D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py --status
```

等三个节点60例均已保存后，执行收集及Stage B：

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py --collect --run
D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py --stage-b --run
```

`ITERATION_LIMIT_SAVED` 数据直接进入回代，和 `MONITOR_CONVERGED` 分别计数。每次查询及收集均导出 `iteration_limit_cases_by_node.csv`，逐例给出 `node`、`worker`、`worker_id`、`worker_process`、`case_id`、`geometry_id`、`mach`、`state`、`iteration`、`status`，以及 `max_scaled_residual`、`max_coefficient_range`、`min_courant`、`max_courant`、`stop_reason`、`monitor_request_iteration`。`worker`为清单字母别名，`worker_process`为实际数字编号，例如 `worker_3389_a` 对应 `worker_3389_0`。没有上限算例也保留完整表头。各节点汇总文件按该节点实际马赫数组合命名，收集程序据节点责任清单匹配文件。未完成数据收集会保留轻量现场和迭代上限清单，在完整性检查处停止，不生成可执行Stage B的通过检查点。

Stage A中断后重用匹配完成记录恢复；验证过的Sculptor表面不再生成，结构质量JSON通过后复用，Pointwise已有网格重新进行质量核验。远端再次部署会因现有worker/Fluent冲突而停止，查询进度使用 `--status`。脚本没有强制重算、停止远端作业或迁移队列选项。

MATLAB可直接运行如下函数，无可选参数：`verify_rt_morph_backsub` 执行合成自检；`rtmb_mass_comparison` 输出六外形代理质量比较；`run_rt_morph_backsub` 执行完整原生回放。后两者依赖原生结构表和只读第三章代理缓存，完整回放另需已验证的原生气动表。回放采用8增广状态、三组二阶舵机、14闭环状态，输入为升降舵、副翼与方向舵，时步固定0.002 s；低中马赫指令时刻为 `[15,1,1.5,8,8.5,15]`，高马赫对称指令为 `[20,1,1.5,10.5,11,20]`。

## 输出与验证

本地求解目录固定为：

- `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MA37B_RT_Morph_Knee_Backsub_Validation`：30份表面、6份映射结构、CBAERO/FastPanel项目和必要原生结果。
- `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MA37B_RT_Morph_Knee_Backsub_Fluent_60cases`：24份体网格、60例清单、节点队列、journals和便携worker脚本。
- 各节点远端固定为 `/home/panx/Documents/MA37B_RT_Morph_Knee_Backsub_Fluent_60cases`，流场文件留在服务器。

Sculptor表面保留已验证的原目录与名称；为适配Windows路径长度，舵偏CBAERO项目位于验证目录的 `Delta/G1_De_m15` 等短目录，FastPanel项目位于 `FastPanel/G1` 和 `FastPanel/G2`，各项目直接引用对应已验证表面的内容。结构的 `full_containment_status` 与继承机身、翼尾舵失败采样分别记录在 `structure_validation_summary.csv`，继承超限与本次新增超限分别判断。

仓库输出集中在 `output/MA37B_RT_Morph_Knee_backsubstitution/results_analysis/`。根部 `任务说明.txt` 解释来源、依赖和采用任务；`results_analysis/文件说明.txt` 解释实际表格与单位。Stage A报告为 `MA37B_RT_Morph_Knee_backsub_stage_a_report.md`；启动、实时进度分别见 `remote_launch_status.json` 和 `remote_status.json`。完整Stage B输出 `native_replay_comparison.csv`、指令时程CSV、重整定权重搜索CSV、`chapter3_rt_morph_knee_backsub_summary.json` 和 `MA37B_RT_Morph_Knee_backsub_stage_b_report.md`。

Stage B以同一采用外形比较代理继承权重、原生继承权重、原生重整定权重，报告 $K_A$、$J_C$、配平、$\mathrm{SM}$、$\det(L,N)$、三通道增益/相位裕度及高马赫滚转达到时间、保持/末端误差。`roll_t90_s`为达到90%指令幅值的时间；新增 `roll_settling_2pct_s` 为进入2%误差带后持续保持至保持段末端的时间，两者均从指令起始1 s计时，未稳定时写为无穷大。原生减代理的逐项绝对差及相对误差写入 `surrogate_native_discrepancies.csv`。单工况配平失败将停止并保留原因，结果按冻结点模型解释。

回放后自动导出7组300 DPI PNG及矢量PDF：效率/代价比较、静态匹配比较，以及五个马赫数的俯仰、滚转和三气动输入时程。时程文件保留原始0.002 s时间步。最终报告由已完成的回放CSV生成；`vnote_validation.json` 记录报告和本说明的定界符、数学符号、花括号、表格竖线和科学计数法检查。

自检命令：

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 -m unittest discover -s tests -p "test_ma37b_rt_morph_knee_backsubstitution.py" -v
D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_morph_knee_backsubstitution.py --verify --run
```

Python测试不启动求解器，覆盖60例、36/12/12节点分配、完整六状态组、四worker核数与迭代验证、每个节点的上限算例归属、有限性与系数/载荷缩放、CLI、几何复用、密码泄漏及VNote定界符。MATLAB验证要求新增文件零 `checkcode` 警告，合成15/20 s回放一致性误差严格小于 $10^{-10}$。
