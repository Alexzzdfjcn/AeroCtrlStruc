# MA37B_RT 第五章 ASE 与物理阵风：M1／M2 工程说明

Round 2 采用按频率选取最低 12 阶全局升力面／全机弹性模态的口径：升力面最大振幅比至少 0.05，且升力面面积加权振幅平方占比至少 10%。`M00_ref_S` 已选中 M7、M8、M9、M10、M12、M14、M15、M16、M17、M19、M21、M22，基底状态为 `PASS`。镜像相关只作诊断，不强制组成 6S+6A。首阶 5.890877 Hz 为右 V 尾／方向舵主导的混合模态，V 尾占比 62.648%、方向舵 33.359%，镜像相关系数为 0.013493。左134／右92条 RBE 桥接差异按用户本轮确认的审计记录保留，冻结结构不修改。

翼尖恢复严格扣除翼根平移与转动参考运动。原生 WRBM 在 M2 重新导出网格点力或物理质量矩阵后恢复；原 M1 的位移型 SOL103 仍作为只读摸底来源。弹性频带同时考核 MIMO 与逐回路闭合其余两环后的单通道峰值，采样按全部物理极点的 $\max(\lvert\sigma_m\rvert,10^{-4})$ 半带宽加密并局部精修，滤波器触发使用同一搜索结果。当前用户已授权第二阶段远程 `--run`，程序仍要求显式执行标志。

## 1. 来源、目录与运行约束

项目根目录为 `E:/Project/PanxDissertation/AeroCtrlStruc`。以下命令均在该目录执行，Python 使用 `D:/anaconda3/envs/pyNastran/python.exe`，依赖本环境已安装的 NumPy、SciPy、pyNastran 和本仓库公共模块。MATLAB 使用 R2026b Update 1 和 Control System Toolbox；不要求 Statistics and Machine Learning Toolbox。Python 使用 `-B`，只读加载第 4 章模块时也临时关闭字节码写入。

| 路径 | 本次用途 |
| :--- | :--- |
| `project_config_ch5_rt_ase.json` | 五工况、阵风、硬件候选、权重与资源参数 |
| `Nastran/ch5_rt_ase/` | 配置、模态、面板／阵风、活塞、MS-RFA、远程准备与就绪检查 |
| `matlab/ch5_rt_ase/` | 三通道混合模型、控制／滤波、阵风、时域、动压与判决 |
| `tests/unit/test_ch5_rt_ase_core_unit.py`、`tests/integration/test_ch5_rt_ase_core_integration.py` | Python 零求解单测与只读几何/结果集成检查（统一入口 `tests/run_tests.py`） |
| `tests/matlab/test_ch5_rt_ase.m`、`tests/matlab/test_ch5_rt_c5_units.m` | MATLAB 构造模型与 C5 单元验证 |
| `output/MA37B_RT_Ch5_ASE/m1_modal_baseline/` | 固定的 M1 模态摸底输出；重复执行更新同名文件 |
| `output/MA37B_RT_Ch5_ASE/m2_pilot_and_inheritance/` | 七构型原生复验、气动力、降阶与综合验收；各物理算例独立固定目录 |

第 4 章交接、`M00_ref_S/structure.bdf`、`sol103/main_sol103.op2`、`main_sol103.f06` 及 `aero_sub3/` 均按 JSON 中的绝对路径只读。`chapter4_module` 仅加载 `ch4_config`、`ch4_structure`、`ch4_aero_static` 三个上游模块。旧第五章代码与旧输出不参与新包分派。

Round 3 使用独立对齐的 V 尾／方向舵宏面、严格位于全部面板前缘上游（$10.008\ \mathrm{m}$）的因果阵风相位参考点 $x_{\mathrm{ref}} = 10.0\ \mathrm{m}$、刚体—弹性广义坐标 Frobenius 平衡缩放（$a_r = \alpha_F^{1/2},\, a_c = \alpha_F^{3/4}$）以及结构／三舵与阵风分离的降阶模型。七构型 SOL103/GPFORCE 和静载 WRBM 继续复用，低三马赫气动力按新面板在 `sub6`（8820 面板）／`sub7`（12005 面板）完成 `< 5%` 网格独立性验证。每次原生求解后重新建立模态投影，避免原生特征向量符号或子空间旋转造成旧缓存失配。

求解或远端回收须同时满足配置 `solver_enabled=true` 与命令行 `--run`；缺省仅准备输入。远端所有批次共用资源锁，总核数不超过 72，原生任务数不超过 32；实测 `NA_Parallel` 的 32 个许可按 SMP 线程计费，多线程任务的线程数之和另限 32。原生 `NSM=19103` 从冻结 Case Control 继承。完整继承评价依次检查最后两档网格、15 个模型的一次盲检及原生／解析 PK，实际状态以本轮 JSON 为准。

## 2. 命令行入口及完整参数

```powershell
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.modal_basis --config project_config_ch5_rt_ase.json
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --config project_config_ch5_rt_ase.json
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B tests/run_tests.py --fast -k ch5_rt_ase -v
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B tests/run_tests.py --all -k ch5_rt_ase -v
```

| 入口 | 参数及别名 | 类型、默认值与实际行为 |
| :--- | :--- | :--- |
| 全部入口 | `--config`，无别名 | 每次接收单个路径；重复时最后一次生效，不接收单次多值。默认本项目根目录的 `project_config_ch5_rt_ase.json`。显式相对路径以当前工作目录解析。 |
| 全部入口 | `-h` / `--help` | 显示 argparse 帮助并退出，不分析、不写输出。 |
| `pilot_runner` | `--stage` | 单个枚举，默认 `check`；`geometry/sol103/smoke/gaf/static/pk/collect` 分别为本地参考网格生成、原生模态、单点导出、28 点气动、静载、矩阵 PK 回灌、回收。除 `check` 外须先通过 M1 审计。 |
| `pilot_runner`、`postprocess`、`m2_fit` | `--case` | 可重复，每次一个七构型枚举；不能在一次参数后写多个值。省略时：`postprocess` 取七构型，`m2_fit` 取当前 `aero.subdivision` 气动数据及六个高超解析数据，先导模态／静载／模态回收取七构型，气动／PK 取 M00、PF 和低三马赫 PM 构型。`geometry` 默认 M00，也接受指定构型；PM 仅计算自身对应马赫。 |
| `pilot_runner` | `--mach` | 可重复单值浮点，仅 0.6、1.4、4.0；气动／PK／相应回收生效。省略时 M00/PF 取三工况，PM 取其对应工况。其余阶段不使用。 |
| `pilot_runner`、`postprocess` | `--subdivision` | 单个整数 3～8；前者省略时取 `aero.subdivision`，用于网格、冒烟、气动、PK 及回收；交接构型仅允许采用档位，M00 可对照各档。后者省略时气动读取已有全部档位，冒烟取采用档位。 |
| `postprocess` | `--mach` | 可重复单值 0.6、1.4、4.0；筛选气动后处理或冒烟。冒烟省略时取 0.6、1.4，气动省略时取全部已有工况。 |
| `pilot_runner` | `--pk-method` | `PK/PKS`，默认 `PK`；仅 PK 提交及回收生效。PKS 是同一物理矩阵的原生扫频方法，目录增加 `pk_sweep`，用于直接 PK 换序不收敛的复核。 |
| `pilot_runner` | `--collect-kind` | 单个 `sol103/smoke/gaf/static/pk`，默认 `sol103`；仅 `--stage collect` 生效，回收不重新生成输入。 |
| `pilot_runner` | `--run` | 无值布尔标志，默认关；求解阶段显式上传并提交，回收阶段显式建立 SSH。`check/geometry` 不启动求解。 |
| `pilot_runner` | `--smp` | 单个整数，省略使用配置 3；总线程范围 1～72，多线程任务还须不超过 32 个 Parallel 许可。实际可提交 1～32，并发按全部批次的核数、任务数与许可预算减小。 |
| `postprocess` | `--stage` | 必填，单个 `modal/gaf/piston/static/smoke`；本地解析，不连接远端。分别处理已回收原生模态、气动、同源高超解析、静载 WRBM、单点矩阵校验。 |
| `m2_fit` | `--finalize` | 无值标志，默认关。关时只训练／留出检验；开时仅对留出通过的锁定模型消费一次最终盲检并检查显式状态空间。已存在最终盲检记录时复用，不重选模型、不再次查看盲点。 |
| `native_checks` | `--stage` | 必填，`mesh/tracking/piston-pk/pk/rfa-pk`；分别对三工况网格与 PK、七构型追踪、已有合格高超解析模型双口径 PK、全部原生回灌根完整性／收敛性、以及当前采用网格的 MS-RFA 与原生 PK 双口径闭环做本地复核。 |
| `native_checks` | `--mesh-levels` | 一次接收两个严格递增整数，如 `--mesh-levels 6 7`；默认 `3 4`，只用于 `--stage mesh`。 |
| `sharded_gaf` | `--stage`、`--target`、`--batch`、`--smp`、`--memory`、`--max-workers`、`--poll-seconds`、`--run` | `--stage` 必填（`prepare/submit/collect/assemble/watch`）；`--target` 必填且可重复，格式 `CASE:MACH:SUB`（如 `M00_ref_S:1.4:7`）；`--batch` 批次名默认 `sharded_ma1p4`；`--smp` 默认 2、`--memory` 默认 `8gb`、`--max-workers` 默认 14、`--poll-seconds` 默认 180（`watch` 至少 60）；`--run` 无值布尔标志，提交／回收／监控必需。用于将 28 频点精细网格 `Ma=1.4` 算例按 $28\times 1$ 单频点并行分片并在本地精确拼装 `physical_gaf.npz` 与 `gust_training_kernel.npz`。 |
| `round3_native` | `--run`、`--once`、`--poll-seconds` | `--run` 必需且无值，授权回收及矩阵 PKS 提交；`--once` 默认关，开时只推进一轮；`--poll-seconds` 为整数秒，默认 180，至少 60。读取已经准备并提交的 M00 第 6、7 档及交接构型第 7 档共 12 个算例，完成一个就回收、重建投影、校验并提交 PKS；不重跑 SOL103。全部原生结果完成时返回 0，单轮尚未完成或求解失败返回 2。 |
| `report` | 无其他参数 | 根据现存原生验收产物更新固定 CSV、JSON、MAT、300-DPI 图件及研究报告。必须先完成七构型静载、网格与降阶检查。 |

没有交互菜单。`modal_basis` 无参数只读室温原生基底并登记五工况热缩放频率，通过返回 0，失败返回 1。`pilot_runner` 无参数只打印就绪 JSON，就绪返回 0，阻塞返回 2；提交返回 0 表示已提交，最终原生状态看 `solver_state.json`。`postprocess/native_checks/m2_fit` 的验收失败返回 2；异常非零。`postprocess/native_checks` 省略必填阶段时 argparse 返回 2；`m2_fit` 无参数扫描已有数据，`report` 无参数生成本轮综合结果。所有入口均无界面、停止或自动重试开关；对已终止任务重复显式 `--run` 是同目录重算，不能对仍在运行的算例重复提交。

七个 `--case` 值为 `M00_ref_S`、`PF_S_star`、`PM_S_star_Ma0p6`、`PM_S_star_Ma1p4`、`PM_S_star_Ma4p0`、`PM_S_star_Ma8p0`、`PM_S_star_Ma12p0`。`geometry` 读取只读基准表面网格和结构，对应 `M00_ref_S`；后处理的 `piston` 阶段自动对 M00/PF 取高两马赫、对高马赫 PM 取自身工况，其余 PM 跳过。`gaf` 后处理使用现有算例目录，不隐式生成原生结果。内部远端脚本 `remote_worker.py` 仅有必填 `--manifest`（独立第五章远端根内的绝对 JSON 路径）和 `-h/--help`；它由提交器管理，不在 Windows 本地直接运行。

所有 Python 求解／后处理调用在启动时将 `TEMP/TMP/TMPDIR`、`tempfile`、`MPLCONFIGDIR` 与 `XDG_CACHE_HOME` 指向 D 盘 scratch；环境变量中只有 `MA37B_SSH_PASSWORD` 负责凭据，命令行值覆盖配置中的默认 SMP。密码不进入 manifest 或输出。上传采用临时文件原子改名，提交前检查 INCLUDE，回收按原生尝试起始时间识别重算，避免同尺寸 OP2 被错误复用。求解结束后保留本次原生文件；再次运行覆写同一算例，MSC 自带旧版原生备份可能产生 `.1` 后缀。

### 分阶段常用命令

以下均用前述 Python 路径、`-X utf8 -B -m Nastran.ch5_rt_ase.` 前缀；命令保持各阶段独立，先读取状态再继续，不自动串联未通过的物理门禁。

```powershell
# 准备、提交和回收七构型模态；回收期间不重新提交
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage sol103
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage sol103 --run --smp 12
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage collect --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.postprocess --stage modal
# 原生单点冒烟必须先回收并验收
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage smoke --run --smp 8
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage collect --collect-kind smoke --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.postprocess --stage smoke
# M00 的 sub4 只生成气动模型，不求解；实际非定常单点示例
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage geometry --subdivision 4
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage gaf --case M00_ref_S --mach 0.6 --subdivision 4 --run --smp 6
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage collect --collect-kind gaf --case M00_ref_S --mach 0.6 --subdivision 4 --run
# 静载 WRBM、物理气动与同源活塞后处理
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage static --run --smp 6
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage collect --collect-kind static --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.postprocess --stage static
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.postprocess --stage gaf
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.postprocess --stage piston
# 已有数据的留出选阶；--finalize 只消费留出通过的模型
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.m2_fit --finalize
# 原生 PK 回灌/回收方式与 GAF 相同；数值比较和图表报告不启动求解
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage pk --case M00_ref_S --run --smp 3
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage collect --collect-kind pk --case M00_ref_S --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage pk --case M00_ref_S --mach 0.6 --subdivision 4 --pk-method PKS --run --smp 3
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.pilot_runner --stage collect --collect-kind pk --case M00_ref_S --mach 0.6 --subdivision 4 --pk-method PKS --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.native_checks --stage mesh
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.native_checks --stage mesh --mesh-levels 6 7
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.round3_native --run --once
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.native_checks --stage tracking
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.native_checks --stage pk
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.native_checks --stage rfa-pk
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.native_checks --stage piston-pk
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.sharded_gaf --stage prepare --target M00_ref_S:1.4:7
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.report
```

`run_ch5_rt_inheritance(configPath,Budget=48)`（亦可经 `run_ch5_rt_pilot_study(configPath,Budget=48)` 分派）读取冻结交接与已验收 `sub7`＋高超活塞模型，以工程主站位 `imu_fwd`（$6.614\ \mathrm{m}$）执行三策略、五马赫、双结构阻尼和四路控制对照（120 组）及 `M00_ref_S` 三站位 IMU 敏感性扫描（30 组）；原回调接口仍可用于独立算法测试。`Budget` 是 C3、C4 各自同等的候选数。鉴于自由飞开环全五马赫存在刚体不稳定极点，当 `M00_ref_S` 继承基准闭环 $C_1$（$\zeta_s=0$，零弹性传感器反馈）的阵风 WRBM RMS 与非线性 BTT 机动翼尖 RMS 均有限且为正时，冻结全五马赫归一化基准并回填 `M2_NATIVE_REFERENCES_FROZEN`。

`modal_basis` 在固定输出目录写入：

- `modal_baseline_summary.json`：全部状态、质量与惯量比较、首阶诊断、热缩放频率、IMU／翼尖测点、WRBM 缺口。
- `all_native_modes.csv`：36 阶原生记录及每阶筛选原因。占比是面积加权振幅平方比例，不是模态质量或应变能比例。
- `selected_modes_global12.csv`：实际选中的最低 12 阶物理弹性模态；旧名 `selected_modes_6S6A.csv` 在本入口管理目录中删除。
- `imu_station_slopes.csv`：3 个主框腹脊站位、原生 GRID 编号、FRD 转角斜率，单位 rad／单位广义坐标。
- `modal_basis.mat`：原生振型、所选刚体／弹性模态、FRD IMU 位移／转角及相对翼尖恢复；有效标志随原生验收状态写入。
- `任务说明.txt`、`文件说明.txt`：当前任务、引用关系与产物说明。

中间读取失败时进程抛出异常，不把已有输出当成本次成功证据。重复运行不归档、不建立时间戳目录、不删除上游文件。

## 3. JSON 全部配置字段

配置从 `--config` 指定文件读取；不叠加旧第五章配置。`output_dir` 和 `m2_output_dir` 相对本项目根目录解析，均须位于 `output/MA37B_RT_Ch5_ASE/` 子树；输入路径使用已登记绝对路径。冻结规格与命令行设置分别说明。

| 字段 | 类型、单位、当前值及约束 |
| :--- | :--- |
| `schema` | 字符串，固定 `ch5_rt_ase_m1_v1`。 |
| `solver_enabled` | 布尔，当前 `true`；远程访问仍需显式 `--run`。 |
| `handoff` | 字符串，第 4 章 `results_analysis/ch4_to_ch5_rt_handoff.json` 绝对路径。 |
| `ch4_root` | 字符串，第 4 章工作树绝对路径，用于加载同源源码。 |
| `source_case` | 字符串，第 4 章 `step8_backsubstitution/M00_ref_S` 绝对路径。 |
| `output_dir` | 字符串，固定 `output/MA37B_RT_Ch5_ASE/m1_modal_baseline`。 |
| `m2_output_dir` | 字符串，固定 `output/MA37B_RT_Ch5_ASE/m2_pilot_and_inheritance`。 |
| `local_scratch` | 字符串，固定 `D:/SCRATCH/MA37B_RT_Ch5_ASE`；拒绝 C 盘。MATLAB 测试使用其 `tmp` 子目录。 |
| `thrust_N` | 数值，0 N，$T\equiv0$。 |

### 工况 `conditions`（恰好五条）

| `mach` | `height_km` | `n_z` | `E_GPa` | `sigma_allow_MPa` | `aero_method` | `sigma_w_m_s` | `U_ref_m_s` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.6 | 5 | 1.0 | 70 | 233.333333 | `dlm` | 3.0 | 14.7 |
| 1.4 | 13 | 1.0 | 70 | 233.333333 | `zona51` | 2.2 | 15.5 |
| 4.0 | 29 | 1.0 | 56 | 186.666667 | `zona51` | 1.2 | 12.0 |
| 8.0 | 44 | 0.89 | 35 | 116.666667 | `piston` | 0.8 | 9.0 |
| 12.0 | 52 | 0.75 | 35 | 116.666667 | `piston` | 0.5 | 6.0 |

每条还包含 `rho_kg_m3`（密度，kg/m³）、`speed_m_s`（TAS，m/s）、`q_nom_Pa`（名义动压，Pa），数值逐项承接 `ch4_config.py`。`profile_s` 为起升、升至平台、开始回落、回零、观察结束的 5 元秒数组：低三马赫 `[1,1.5,8,8.5,15]`，高两马赫 `[1,1.5,10.5,11,20]`。所有角度接口进入动力学前转换为 rad。

### 模态、作动器与命令

| 对象／字段 | 当前值、类型及含义 |
| :--- | :--- |
| `modal.elastic_count` / `rigid` / `selection` | 整数 12／6，选择名 `lowest_global_elastic`。 |
| `modal.mirror_min` / `mirror_area_min` | 0.95／0.95，沿用诊断参考值，均不强制左右对称门禁。 |
| `modal.lifting_amplitude_min` | 0.05，升力面相对全机最大位移门槛。 |
| `modal.lifting_area_norm_min` | 0.10，升力面面积加权振幅平方占比门槛。 |
| `modal.reference_E_GPa` | 70 GPa，热频率按 $f_k=f_0\sqrt{E_k/E_0}$ 登记。 |
| `modal.imu_targets_m` | `[7,16.5,24]`，目标纵向位置；选实际主框，不插造节点。当前选中 6.613577、17.346991、24.352618 m。 |
| `modal.mass_relative_tolerance` | $10^{-6}$，基底质量门禁；质心误差范数另固定小于 $10^{-5}\ \mathrm{m}$。 |
| `modal.inertia_norm_tolerance` | $10^{-3}$，惯量张量范数门禁；同时保留主对角差异。 |
| `actuator.labels` | `ELEV,AIL,RUDDER`，顺序固定。 |
| `actuator.frequency_Hz` / `damping_ratio` | 20 Hz／0.70，三路二阶舵机。 |
| `actuator.position_deg` / `rate_deg_s` | `[40,20,30]` deg／`[60,60,60]` deg/s，物理限幅。 |
| `actuator.trim_elevator_deg` / `extrapolation_elevator_deg` | 20 deg／15 deg，静态配平门槛和气动外推提示阈值。 |
| `command.alpha_deg` / `phi_deg` | 2 deg／5 deg，余弦平滑指令。 |

当前模态实现固定使用真实蒙皮三角形 32 个近邻投影、5 mm 几何间隙、蒙皮区域 `1..12`、刚体几何拟合残差 $10^{-4}$ 和主框 PID `13000005`；这些值不是命令行开关。实际 IMU 中站在 17.346991 m，保留真实站位。左右翼尖以实际最大展向位置选取，位移扣除各自翼根。

### 阵风、RFA、目标与门禁

| 字段 | 类型、单位、固定值／行为 |
| :--- | :--- |
| `gust.L_w_m` | 533.4 m，连续垂直 Dryden 长度尺度。 |
| `gust.gradient_base_m` | 正数数组 `[9,25,45,75,107]` m。 |
| `gust.gradient_rule` | 字符串规则：追加 $H_g=V/(2f_1)$，共六档；调谐值即使超出固定范围也保留。 |
| `gust.x_ref_basic_m` | 10.0 m，严格位于全部 7 构型全部气动面板前缘（最小 $10.008\ \mathrm{m}$）上游的因果相位参考，配合奇异值岭正则（`1e-3..1e-5`）与带外有界性门禁（宽带／带内范数比 $\le 2.0$、$\lVert D_g\rVert_F / \text{带内峰值} \le 2.0$），消除非因果高频增益放大。 |
| `gust.gust_input` / `normalization` | 字符串，记录向上物理阵风、BASIC 下游方向、$\alpha_g=w_g/V$ 与单位动压归一化。 |
| `rfa.lag_counts` | `[12,16,20,24]`，共享标量气动状态候选数，可大于输出维数 18。 |
| `rfa.form` | `DECOUPLED_REAL_HC_STABLE_REAL_COMPLEX_GUST`，前 21 列采用纯实极点 MS，阵风独立采用实系数稳定状态块。 |
| `rfa.gust_complex_blocks` / `gust_real_poles` | 二阶共轭块候选 `[2,4,6,8,10,12,16,20,24]`，另有 2 个实极点。按留出集选择首个通过的阶数；较长的面板贯穿相移允许增加独立阵风状态，不污染结构／三舵共享残差。 |
| `rfa.rms_tolerance` / `point_tolerance` | 0.01／0.05，分块频域相对 RMS 与逐点误差门槛。 |
| `rfa.structural_damping` | `[0,0.01]`，主模型与敏感性对照。 |
| `rfa.external_A2_zero` | `true`；控制／阵风二次多项式项约束为零，避免裸外部输入的非真有理速度响应。混合阵风入口还要求阵风一次多项式项为零。 |
| `rfa.pk_frequency_relative_tolerance` / `pk_damping_ratio_absolute_tolerance` / `pk_minimum_mac` | 0.01／0.0001／0.99；虚轴 MS-PK 采用绝对阻尼门槛，离轴 MS-p 另检查下述连续化误差。 |
| `rfa.pk_damping_ratio_relative_tolerance` | 0.05；沿用既有 `ch5_unpowered_ase_gaf_rfa.py` 的 MS-p 标准，允许阻尼差为绝对值与原生阻尼绝对值的 5% 两者中较大者。 |
| `rfa.pk_growth_absolute_tolerance_per_s` / `pk_growth_relative_tolerance` | 0.001 每秒／0.05；MS-p 增长率差取二者所给限值的较大者，并要求增长率同号。 |
| `objective.w_k` | 五个 0.2，等工况权重。 |
| `objective.omega_m` / `omega_g` | 0.4／0.6，机动与阵风子权重。 |
| `objective.gamma_M` / `gamma_w` | 0.5／0.5，WRBM 与翼尖阵风子权重。 |
| `objective.w_ref_m` / `M_ref_Nm` | 五个正实数，已由 M2 `M00_ref_S` 继承基准闭环 $C_1$（$\zeta_s=0$）实测冻结：$w_{\mathrm{ref}}=[0.00665, 0.01280, 0.00638, 0.01113, 0.01207]\ \mathrm{m}$，$M_{\mathrm{ref}}=[20097.0, 13985.2, 3231.4, 2106.2, 1356.5]\ \mathrm{N\cdot m}$。 |
| `objective.normalization_status` | `M2_NATIVE_REFERENCES_FROZEN`（已冻结）。 |
| `gates.gm_min_dB` / `pm_min_deg` | 6 dB／45 deg，三回路门禁。 |
| `gates.L_peak_el_max_dB` | -6 dB，MIMO 及三个闭合其余两环后单通道峰值须同时满足。 |
| `gates.q_flutter_ratio_min` | 1.44，定马赫动压比门槛。 |
| `gates.mode_damping_loss_max` | 0.001，阻尼非恶化允许差。 |
| `gates.low_mach_damping_min` | 0.005，低两马赫最小弹性阻尼。 |
| `gates.lyapunov_residual_max` | $10^{-8}$。 |
| `gates.mesh_relative_max` | 0.05，M2 最后两档相关指标均严格小于此值。 |
| `aero.subdivision` / `pilot_subdivision` | 7／6，M2 对齐 V 尾精细网格对照（`sub6` 8820 面板 vs `sub7` 12005 面板，全三马赫指标严格 $< 5\%$）。 |
| `aero.frequency_count` | 28，静态锚点 3 个、弹性带 25 个。 |
| `aero.collocation_fraction.dlm` / `zona51` | 0.75／0.95，弦向控制点。 |
| `aero.export_validation` | `NATIVE_QHJ_J_BY_H_VERIFIED`，详细状态以 `M00_ref_S/export_smoke/smoke_validation.json` 为准。 |

上述冻结 JSON 中的规格供模块与后续编排读取或登记。当前 MATLAB 算法中的舵机、指令、时窗、权重和 P1 门槛按同一冻结值实现；不是任意修改 JSON 就能重配置 MATLAB 模型，变更规格须同步源码与测试。

目标使用最不利左右侧恢复量，按每个工况登记后计算：

$$
J_S^D=\sum_{k=1}^{5}0.2\left[0.4\frac{w_{\mathrm{maneuver},k}}{w_{\mathrm{ref},k}}+0.6\left(0.5\frac{M_{\mathrm{gust},k}}{M_{\mathrm{ref},k}}+0.5\frac{w_{\mathrm{gust},k}}{w_{\mathrm{ref},k}}\right)\right].
$$

### 硬件与远程配置

| 字段 | 类型、当前值及前置条件 |
| :--- | :--- |
| `hardware.mass_struct_max_kg` | 31665.30723232659 kg。 |
| `hardware.group_baseline_mass_kg` | 顺序为内翼、外翼、尾翼、翼内梁肋；`[1803.4951947425518,977.7046815582487,313.8892635673989,518.0964609933792]` kg。 |
| `hardware.nonstructural_mass_kg` | 4000 kg。 |
| `hardware.stations_m` | `[6.614,6.849,7.540,8.457]` m，候选站位的三位小数标签；M2 挂重时须绑定真实隔框坐标。 |
| `hardware.structures` | `S0=[1.0543,0.5186,1.0091,1.5]`；`S1=[1.0543,0.63,1.0091,1.5]`；`S2=[0.95,0.8,1.0091,1.5]`；`S3=[0.98,0.65,1.25,1.5]`；四维无量纲壳厚缩放，范围 $[0.5,1.5]$。 |
| `hardware.candidates` | 10 个对象，每个有 `id`、`structure`、`x_w_m`；`S0` 配四站位，`S1/S2/S3` 各配 6.849 m，再追加 `S1/7.540`、`S2/6.614`、`S3/8.457`。 |
| `remote.host` / `port` / `username` | `10.181.116.53`／6002／`panx`，当前 JSON 值。 |
| `remote.password_environment` | 仅 `MA37B_SSH_PASSWORD`。不读取第 4 章备用密码变量，不写密码文件。 |
| `remote.remote_root` | `/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE`（全量原始 `.op4`/`.op2` 归档与远端计算数据根）；另配 `remote.remote_workspace_root = /home/panx/Documents/Nastran/workspace` 供 6002 远程 MATLAB 直接运行。 |
| `remote.remote_scratch_root` | `/tmp/panx_ch5_rt_scratch`。 |
| `remote.nastran_bin` / `matlab_bin` | `/opt/MSC.Software/MSC_Nastran/2024.2/bin/nast20242` 与 `/opt/matlab/MATLAB/R2026b/bin/matlab`（后续 MATLAB 计算与单测通过 6002 节点 `matlab_linux` MCP 执行）。远端 Python 解释器内部缺省为 `/opt/anaconda3/bin/python`；可选 `remote.python_bin` 以绝对路径替换。 |
| `remote.max_total_threads` / `max_licenses` | 72／32。 |
| `remote.smp_per_job` / `max_workers` | 3／24；同时受总线程、任务数和 Parallel 许可约束，默认 SMP=3 时最多 10 个多线程任务。 |
| `remote.max_parallel_tokens` | 32；全部 SMP 大于 1 的运行任务占用线程数之和不超过该值。单线程任务仍计入 72 总线程和 32 任务限制。 |
| `remote.memory_per_job` / `timeout_seconds` | `10gb`／7200 s，单个任务启动后的超时；排队不消耗该求解超时。第 7 档交接批次使用 20 GB，实际值登记在批次 manifest。 |

四结构候选的质量分别为 31554.474610、31663.390912、31641.496159、31624.561236 kg，均不超过基准。候选 `S0` 使用任务指定四位小数缩放；原生交接硬件仍保留更高精度，其结构质量为 31554.421043 kg，两者不混称同一精确硬件。

## 4. Python 数学接口与 M2 原生数据契约

以下函数没有交互输入，也不隐式启动求解。除注明默认值外，其余参数均必需。

| 模块／接口 | 参数、维度与返回值 |
| :--- | :--- |
| `config.load_config(path=CONFIG)` | 单个 JSON 路径，返回配置字典；`hardware_mass(config,scales)` 接收 4 元缩放并计算 kg。`output_path(path)` 仅接受本轮 RT 第五章输出子树。 |
| `modal_basis.modal_mac(reference,candidate,weights=None,frequency_ref=None,frequency_new=None)` | 振型按列、共同物理 DOF 按行；`weights` 为非负行权，默认全 1。提供参考频率时也需提供候选频率，单位一致且均正；频率惩罚系数固定 0.02。返回匈牙利一一匹配、MAC、最小值及换序诊断。 |
| `modal_basis.track_by_grid(reference_ids,reference_shapes,candidate_ids,candidate_shapes,frequency_ref,frequency_new)` | 按 GRID 自动对齐，振型为节点×3×模态；公共节点至少覆盖较大网格的 95%。不同拓扑不足覆盖时拒绝匹配。 |
| `modal_basis.section_inertia_recovery(xyz,nodal_force,origin)` | BASIC 节点坐标为节点×3，力为节点×3×模态，切口原点 3 元 m；返回平衡截面矩和换原点独立校验相对残差。 |
| `modal_basis.native_wrbm(mass_matrix,eigenvectors,omega,xyz,outboard_indices,origin)` | 原生完整 6 DOF 质量矩阵及同序振型、rad/s 频率、BASIC GRID 坐标、真实切口外侧节点索引、原点；含平动／转动耦合和节点力偶，返回 BASIC 三轴截面矩及残差。需自行转换 FRD 并逐模态核对，不能传标量集总质量。 |
| `aero_gaf.frequency_plan(k_elastic_min,k_elastic_max)` | $10^{-4}<k_{\min}<k_{\max}$；返回 28 个严格递增频点和 20/4/4 的 `train/holdout/final_blind` 标签。前三点为 $10^{-6},10^{-5},10^{-4}$。 |
| `aero_gaf.read_panel_geometry(config,subdivision=3)` | 只读已有 `sub3` 或 `sub4` 的 BDF／缓存，核对面板编号、法向与中心；返回两种控制点、面积、法向、三舵下洗。目录不存在则失败。 |
| `aero_gaf.collocation_points(corners,method)` | 原生顶点顺序为前缘内／外点、后缘外／内点，数组为面板×4×3；`method` 仅 `dlm` 或 `zona51`，输出 SI BASIC 控制点。 |
| `aero_gaf.physical_gust_column(qhj,points_basic_m,normals_basic,k,cref_m,x_ref_m=0)` | $Q_{hj}$ 为广义坐标×面板，面板行序一致；单位法向、正弦波 $e^{i\omega t}$、$k\ge0$。返回单位向上阵风角的复广义力列。 |
| `aero_gaf.validate_gust_static(qhj_zero,points,normals,cref,q_alpha,tolerance=1e-10)` | 与独立单位攻角列比较，超过容差抛异常；不能用非零近似频点冒充精确零频。 |
| `aero_gaf.static_even_limit(k,samples)` | 三个规定锚点，对实部按 $k^2$ 外推至零频。 |
| `aero_gaf.align_native_basis(native_phi,physical_phi,tolerance=1e-8)` | 同一 DOF 表的原生／目标振型，返回子空间变换和残差；不能用未经对齐的行号。 |
| `aero_gaf.project_native_gaf(qhh,qhj,transform,n_control=3)` | 原生最后 3 个 EPOINT 已核验为单位三舵；对广义力和输入分别左右投影，返回物理结构／三舵矩阵及面板力矩阵。 |
| `aero_gaf.validate_export(qhh,qhj,box_ids,native_mode_count=36)` | 检查原生 39 维结构／控制输出及面板行序唯一性，验证通过后还须做零频物理核对。 |
| `aero_gaf.sol145_export_text(mach,k,structure_include,aero_include,parameter_include,control_include)` | 马赫仅 0.6/1.4/4，1 点冒烟或 28 点；返回 DMAP 文本，不写文件。4 个 INCLUDE 文件须具有同一 36 模态／3 EPOINT／三舵下洗。使用安全缓存键导出 `QHH,QHJ`，参数 INCLUDE 设置 `GUSTAERO=-1`；`prepare_deck_bundle` 另继承原生 NSM 选择。 |
| `aero_gaf.prepare_deck_bundle(config,mach,k,cref_m,subdivision=3,structure_include='../structure.bdf',aero_include='aero.bdf')` | 从已有网格缓存读取三舵下洗，内存生成完整 SOL145、频率参数及 3 EPOINT／D1JE／D2JE 文件文本；`cref_m` 必须为真源参考弦长。`subdivision` 仅 3 或 4，返回 `files` 字典和面板编号；不写文件。M2 需先生成目标构型和网格，再写出文本并验证原生导出。 |
| `piston_unsteady.static_from_chapter4(config,centers,normals,areas,components,phi,skin_xyz,cg,controls,*,mach,alpha_ref_rad)` | 同源调用第 4 章三阶静态压力函数；`phi` 为节点×3×12、三舵下洗为面板×3，长度 m，角度 rad。 |
| `piston_unsteady.unsteady_piston(static,centers,normals,areas,k,cref_m,x_ref_m=0)` | 返回频率×18×22；静态项逐项保留上游矩阵，加入当地法向速度的耗散项和阵风延迟。当前上游压力导数由参考攻角与背风真空限得到，未另造厚度修正；若 M2 要求逐面板厚斜率压力基准，须先提供相应同源静态定义。 |
| `ms_rfa.fit_joint(k,samples,roles,zero,ranks=(12,16,20,24))` | 18×22 复样本，频点唯一、标签互斥，`zero` 为实静态矩阵。只训练集拟合；选留出通过的最小阶，无满足项则 `passed=false` 并不查看盲点；通过后只评价一次盲集。文件级持久锁由 `m2_fit.finalize_case` 实现。 |
| `ms_rfa.fit_decoupled(k,samples,roles,zero,...)` | 分离结构／三舵与阵风，缺省实滞后候选 12／16／20／24、共轭块候选 2／4／6／8／10／12；生产入口按配置扩展共轭块数。`mechanical=None`：给出质量、当前热刚度、动压、时间尺度和参考弦长时，约束刚体零频速度斜率并以训练集 TCUB 物理根作切向保持；`gust_training=None`：可提供仅从训练 QHJ 插值、再乘精确空间相位的稠密训练数据。该函数始终不评价最终盲集。 |
| `ms_rfa.fit_gust_cascade(k,values,zero,complex_blocks,decay_scale=.3,ridge=0,frequency_scale=1)` | 两个实极点和指定数目的二阶共轭块，实系数稳定级联基；后三项为正衰减／中心频率尺度及非负岭系数。只传训练数据，线性恢复输出矩阵并精确固定直流。生产选阶依赖留出数据，带外响应另行核验。 |
| `ms_rfa.realize_joint(mass,stiffness,model,pressure,tau,zeta=0)` | 结构质量／刚度、单位 Pa 动压、时间尺度 s，`zeta` 仅 0 或 0.01；返回 `A,B_delta,B_g`、位移／速度输出与速度直通项。此处阵风输入为阵风角，物理 m/s 输入须再除 TAS。 |
| `ms_rfa.recovery_error(packet,mass,stiffness,model,pressure,tau,k)` | 比较四输入的频域位移传递与原始二阶算子，返回最大相对误差；要求小于 $10^{-6}$。 |
| `ms_rfa.pk_residual(pole,vector,mass,damping,stiffness,model,pressure,tau,convention='MS-PK')` | 归一化复算子残差；`convention` 仅 `MS-PK` 或 `MS-p`。 |
| `ms_rfa.solve_pk(seed,mass,damping,stiffness,model,pressure,tau,convention='MS-PK')` | 同名双口径迭代，最多 80 次，收敛尺度 $10^{-10}$，返回极点、向量、迭代数、残差；未收敛抛异常。原生根身份与增长率仍由 M2 核对。 |
| `remote_runner.resource_plan(config,jobs,smp=None)` | 非负整数任务数；`smp` 默认配置值，范围 1～72；并发取核数、许可证、最大并发及任务数的最小值。 |
| `remote_runner.prepared_command(config,relative_case,deck='main_sol145.bdf',smp=None)` | 远程根内的相对算例和单个 BDF 文件名，拒绝越级路径；返回命令文本及与配置一致的 `execution_enabled`，该函数本身不执行。 |
| `remote_runner.password_from_environment(config)` | 仅按指定环境变量读取，缺失抛异常；不自动打印返回值。 |
| `pilot_runner.readiness(config)` | 优先读取已存在的 M2 原生 M00 基底，缺省回退 M1 摘要；结合 M2 网格／降阶实际验收状态返回硬件质量、资源计划与阻塞。 |
| `modal_basis.gp_section_resultant(node_element,values,coordinates,boundary_nodes,eids,origin)` | 原生单元对节点的力／力偶、精确拓扑切口与 SI 原点；返回截面合力／矩及换原点平衡残差。 |
| `modal_basis.recover_gp_wrbm(model,gp,mode_ids,points,cut_abs_y_m=2)` | 按实际翼面单元和跨接 RBE3 划定左右离散切口，返回 FRD 翼根弯矩和完整截面定义。 |
| `modal_basis.thermal_operators(frequency,wrbm,E_GPa,reference_E_GPa=70)` | 正模量，GPa；频率按 $\sqrt{E/E_0}$ 缩放，单位模态截面力按 $E/E_0$ 缩放，振型／翼尖／IMU 几何恢复不缩放。原生室温 CSV 保留原值，混合 MAT 包写当前热模量恢复。 |
| `postprocess.validate_smoke(config)` | 核对原生矩阵维数、盒顺序、三舵和近零攻角／阵风恒等式；原生面板映射容差为 0.00000001。 |
| `m2_fit.export_hybrid_packet(config,directory)` | 只对盲检通过的模型导出三站位恢复数据，不重开盲点。 |

阵风全链路采用：

$$
Q_{hg}(ik)=Q_{hj}(ik)\left[n_{z,j}\exp\left(-ik\frac{2(x_j-x_{\mathrm{ref}})}{C_{\mathrm{ref}}}\right)\right].
$$

此处使用面板法向对向上阵风的投影，倾斜 V 尾不能统一替换成全 1。DLM 75% 弦长点、ZONA51 95% 弦长点和 $Q_{hj}$ 的 j-set 顺序逐项对应。[MSC 气动弹性手册](https://help-be.hexagonmi.com/bundle/MSC_Nastran_2023.1_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2023.1_Aeroelastic_Analysis_User_Guide.pdf)给出两种控制点定义；[DMAP 手册](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2022.2_DMAP_Programmer_Guide/raw/resource/enus/MSC_Nastran_2022.2_DMAP_Programmer_Guide.pdf)区分 `QHJ`、`QHJL` 与阵风矩阵族。

Minimum-State 形式为：

$$
Q(p)=A_0+A_1p+A_2p^2+D(pI+\operatorname{diag}\beta)^{-1}Ep.
$$

每个分母对应一个标量气动状态，$D\in\mathbb{R}^{18\times r}$、$E\in\mathbb{R}^{r\times22}$。实现用实／虚部堆叠、物理分块归一化、投影消除多项式、交替线性最小二乘与正滞后根优化，方法依据 [NASA TP-2776](https://ntrs.nasa.gov/citations/19880015239)。无代数环装配保留外部一次项造成的速度直通，不将其丢弃。

## 5. MATLAB 接口、全部选项与数据契约

各函数均使用 MATLAB `arguments` 检查；Name-Value 名称无别名，以下为完整公开选项。除 RFA MAT 读取与指定交接 JSON 读取外，算法函数不写结果文件。

### `ch5_rt_parameters(packet,rigid,Name=Value)`

`packet` 是结构体或 MAT 文件名；`rigid` 是来自第 3／4 章接口的当前硬件刚性参考结构，必需字段：`A`（6×6）、`B`（6×3）、`mass`（kg）、`I`（FRD 3×3，kg·m²）、`speed`（m/s）、`mach`、`trim_deg`（3×1 舵角）、`trim_x`（6×1 平衡状态），非线性仿真另需 `rhs(x,u)`。状态顺序为 $[\alpha,\beta,p,q,r,\phi]$，舵序固定为升降舵／副翼／方向舵。`rhs` 应采用 `rtm_rhs` 的三舵奇偶分解与当前质心 Steiner 惯量，不传入已叠加静态弹性的矩阵以免重复计数。

| Name-Value | 类型、默认值、作用 |
| :--- | :--- |
| `Zeta` | 标量，0；仅允许 0 或 0.01。 |
| `HandoffPath` | 字符串，空；非空时读取交接 JSON 并核对采用硬件总质量，容差 $10^{-8}$。D3 新硬件应使用其自己的硬件接口。 |
| `IMUStation` | 字符串，默认 `"imu_fwd"`（前航电主框 $6.614\ \mathrm{m}$），允许 `imu_fwd/imu_mid/imu_aft`；原生包按站位选择斜率、弹性位移和安装臂。单站构造包仍可直接使用。 |

MAT 包字段：`polynomial`（3×18×22）、`D`（18×滞后数）、`E`（滞后数×22）、`beta`（正列向量）、`cref_m`、`qbar_Pa`、`frequency_Hz`（12 元，当前热模量）、`native_basis_valid`、`wrbm_native_valid`、单站的 `imu_slopes_frd`、`imu_displacement_frd`（3×12）、`imu_arm_frd_m`（3×1）、`tip_up_m`、`wrbm_Nm`（左右 2×12）。原生 `validated_hybrid_packet.mat` 改存 `imu_slopes_frd_all`、`imu_displacement_frd_all`（3 站×3 轴×12 模态）及 `imu_arm_frd_m_all`（3 轴×3 站），由 `IMUStation` 自动选取。`validated_state_zeta00/01.mat` 为完整 18 维二阶物理坐标的显式矩阵包，其 `A` 不能直接替代 BTT 混合接口。未通过盲检的模型仅保存未验收拟合结果，不生成上述合格包。

分离阵风包另含实矩阵 `Ag`、`Bg`、`Cg`、`Dg`，维数分别为阵风状态数方阵、状态数×1、18×状态数、18×1，以及 `Qhg0`（18×1）和 `x_ref_basic_m`。`polynomial/D/E/beta` 的末列置零，阵风仅从独立端口进入。装配检查全部阵风极点严格位于左半平面，并核对 $D_g-C_gA_g^{-1}B_g=Q_{hg}(0)$。阵风状态排在舵机状态之后；它们不参与十二支物理弹性根追踪，也不进入三舵回路返回比的最小实现。

输出状态顺序为刚体 6 态、12 模态位移、12 模态速度、共享气动滞后态、三路二阶舵机 6 态；闭环再增加两个积分态及滤波态，实际数量为 $38+r+n_{\mathrm{filter}}$。刚体退化为 14 态。刚性直流气动由当前参考接口给出，刚体 GAF 的静态角度／三舵部分精确扣除；保留速率、非定常、弹性耦合和阵风。要求平移速度斜率与刚体转角静态列零频一致性误差小于 $10^{-6}$。IMU 加速度包含刚体运动、安装位置角加速度及弹性加速度。

### 控制、滤波、阵风与时域

| 函数 | 必需输入与完整 Name-Value |
| :--- | :--- |
| `ch5_rt_closed_loop(model,xc,...)` | `xc` 为 1×8 正有限权重，依次为纵向姿态／积分／升降舵、侧滑／横向积分／副翼／方向舵／滚转。`Filter=[]`：默认三通道单位滤波器；`K=[]`：默认 LQR 综合，可传 3×8 物理增益原样继承；`Diagnostics=true`：计算裕度、回差与物理根，设 false 仅返回快速稳定性；`ModalOnly=false`：设 true 时仅返回完整矩阵、增益、稳定性及开闭环物理根，优先于 `Diagnostics`，供动压扫描使用。 |
| `ch5_rt_elastic_peaks(loop,frequency,modalPoles=[])` | 3×3 返回比、正频率列 Hz、可选物理复极点列；600 对数点叠加极点半带宽加密，局部极大值精修。返回 MIMO／三路峰值、逐模态峰值与频率及实际采样网格。 |
| `ch5_rt_design_filter(loop,frequency,...)` | 3×3 返回比和正列向量频率 Hz；`LowpassScale=0.5`，正标量；`NotchTriggerDB=-6`，有限 dB；`ModalPoles=[]`，可传实际物理模态复极点列。先构造二阶 Butterworth 低通，在低通后回路 `F*loop` 上识别超限弹性峰并按峰值超限量自适应设定陷波分子阻尼 $\zeta_z \in [0.0015, 0.03]$（分母阻尼固定 0.25）。 |
| `ch5_rt_gust_lyapunov(cl,sigmaW,...)` | 湍流 RMS 非负，m/s；`LengthScale=533.4` m，正数；求解前对增广矩阵执行相似平衡 `[T,Ab]=balance(A)` 保证高刚度多尺度数值精度；`StressMap=[]`（应力对完整闭环状态线性恢复，Pa／状态）、`TrimStress=[]`（相同截面配平应力 Pa）、`AllowStress=[]`（正许用应力 Pa，可逐截面给定）。提供应力恢复时后两项必需；未提供时应力比为 `NaN`，P1 不通过。 |
| `ch5_rt_gust_lyapunov` 原生应力选项 | `StressTensorMap=[]`：原生壳单元上下表面的 von Mises 二次型因子，纤维数×3×12，Pa／单位广义坐标；`TrimVM=[]`：同序纤维配平 von Mises 应力 Pa。与许用应力共同提供时，按模态协方差计算应力 RMS 并叠加配平，与第 4 章统一采用基础 MATLAB 线性插值 `p99.5` 分位作为门禁指标 `stress_ratio`（同时保留单点极值 `stress_ratio_max` 作诊断）。 |
| `ch5_rt_simulate(cl,...)` | 必须提供真实非线性 `rigid.rhs`；`Mode="btt"`，仅 `btt/gust`；`GradientM=[9,25,45,75,107]`，正行向量 m，阵风模式自动追加调谐档；`Uref=0`，非负 m/s，实际阵风调用应传该工况值；`Dt=0.01` s，正输出采样间隔；`RelativeTolerance=1e-6`，正步长加倍相对误差容差。 |
| `ch5_rt_scan_pressure(builder,...)` | `builder(qRatio)` 返回同马赫重装配后 `[openElasticGrowth,closedGrowth]`，单位 1/s；`Refine=false`：仅 1.0／1.44 两点；`MaxRatio=4`，不得小于 1.44；`Tolerance=0.001`，正二分动压比宽度。需由 builder 保留弹性根身份，不把刚体实根当成弹性颤振。 |

逐回路裕度闭合其余两环，幅值裕度采用与第 3／4 章一致的对数距离 $\min\lvert 20\log_{10}(\mathrm{GM})\rvert$（排除 `NaN`），回差峰值采用整个 3×3 返回比的最大奇异值及 2×2 Schur 补解析单通道闭合峰值，弹性频带为 $[0.85f_{\min},1.15f_{\max}]$。正虚部特征根按弹性坐标 MAC 与频率经匈牙利最优匹配；跟踪 MAC 下限 0.8，阻尼非恶化条件为 $\zeta_{\mathrm{cl},i}\ge\max(0,\zeta_{\mathrm{ol},i}-0.001)$，低两马赫对开环阻尼已达 0.5% 的模态再施加 $\zeta_{\mathrm{cl},i}\ge0.005$（并同步输出全部 12 阶模态均满足 0.5% 的透明标志 `low_mach_all_modes_ge_0p005`）。BTT 分别执行纯攻角与纯滚转两次机动，`trial=1/2`，同时记录翼尖弹性动位移 RMS（`tip_rms_m`）与峰值，不将两个指令合并为同时阶跃。

回差搜索还输出三个闭合其余两环后的单通道 `L_peak_el_channels_dB`，1×3 数组，与 MIMO 峰同时按 -6 dB 门禁。全部物理极点以 $\max(\lvert\sigma\rvert,10^{-4})$ 半带宽加密并精修；定向陷波读取相同峰值搜索。Dryden 滤波器按单位双边 Itô 白噪声归一化至垂直速度 RMS；与闭环级联后解 Lyapunov 方程。输出左右 WRBM、翼尖、IMU 加速度 RMS、三舵位置／速率 $3\sigma$ 余量和配平加阵风应力比。1-cosine 在 $0\le V(t-1)\le2H_g$ 内为 $U_{\mathrm{ref}}[1-\cos(\pi V(t-1)/H_g)]/2$，其余为零；RK4 保留物理位置／速率投影和指令饱和时积分冻结。

### 判决、重整定与四路对照

| 函数 | 必需字段／选项 |
| :--- | :--- |
| `ch5_rt_evaluate_verdict(cl,gust,sim,pressure,metrics,references)` | 无 Name-Value。`metrics` 必须有 `r1_pass`、三舵 `eta_delta`，以及五工况 `maneuver_tip_m`、`gust_wrbm_Nm`、`gust_tip_m`；`references` 有五个 `w_ref_m`、`M_ref_Nm`。要求最不利左右值；未冻结的数值参考用 `NaN` 表示，目标返回 `NaN`。门禁缺失／非有限应力不能通过。 |
| `ch5_rt_retune_xc(evaluator,inherited,...)` | `inherited` 为正 1×8；`evaluator(xc,filterParameters,stage)` 返回 `pass,score`。`Budget=48`：正整数候选数；`Filter=false`：是否协同两滤波超参。三级 evaluator 应依次执行极点预筛、裕度／MAC／阻尼、完整阵风与非线性 P1。继承点也计预算。 |
| `run_ch5_rt_pilot_study(adapters,inherited,...)` | `Budget=48`，C3/C4 相同正整数预算；`adapters` 有 `native_basis_valid`、`native_wrbm_valid`、`shared_hardware` 和 `evaluate(label,xc,filter,stage)` 回调。 |
| `run_ch5_rt_pilot_study(configPath,...)` / `run_ch5_rt_inheritance(configPath,...)` | 也可直接传配置 JSON 路径；`Budget=48`（正整数）；`run_ch5_rt_inheritance` 另提供 `Resume=false`（布尔，设 true 时核验 `model_revision` 与 `shared_search_budget` 一致后跳过已完整落盘的 4 路 `C1..C4` `.mat` 块并断点续算）。读取第 4 章冻结原生质量、六分量／三舵奇偶分解、配平、8 维权重与 3×8 增益，按模型门禁执行 120 个主评价及三站位敏感性；固定输出写入配置的 M2 路径。 |
| `ch5_rt_inherited_reference(configPath)` | 无可选参数。返回三策略×五工况 cell，分别登记刚性气动、静弹增量、热工况与继承控制真源。冻结配平的常量弹性预载荷通过平衡项显式登记。 |
| `ch5_rt_case_evaluate(reference,packet,label,xc,filterParameters,zeta,stress,...)` | `label=C1/C2/C3/C4`，8 维正权重、2 维滤波参数、结构阻尼 0／0.01；`Stage=3` 为三级漏斗末级，1 仅稳定性、2 裕度／阻尼、3 加连续阵风；`Full=false`，设 true 时额外执行二分动压边界、两次 BTT 和六梯度阵风；`IMUStation="imu_fwd"`，允许前／中／后三站位。输出精确门禁、可行性及实际完成的响应。 |

权重对数盒固定为下界 `[-2,-2,-2,0,-2,-2,-3,-2]` 与上界 `[3,4,2,4,4,2,3,3]`；不增加控制自由度。重整定采用确定性的盒内局部候选，不调用额外优化工具箱。协同滤波搜索范围为低通比例 $[0.25,2.0]$、陷波触发 $[-11,-4]$ dB。

四路标签按已锁定定义：`C1` 为刚性原生基准，`C2` 为 ASE 原样继承，`C3` 仅重整定 8 维权重，`C4` 再协同规则滤波超参。编排器将标签传给适配器；适配器必须实现 C1 的刚体退化、C2 原样继承以及相同硬件、构型、输入、约束与搜索预算。C1/C2/C3 的滤波禁用由标签确定，不能把默认滤波参数误作已启用滤波。

## 6. 可直接使用的 MATLAB 自测命令

在 PowerShell 中启动独立 MATLAB 批处理，临时文件与日志位于 D 盘；测试夹具恢复 MATLAB 内部路径和临时目录环境：

```powershell
$env:TMP='D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp'
$env:TEMP=$env:TMP
& 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe' -logfile 'D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp/matlab_tests.log' -batch "r=runtests('E:/Project/PanxDissertation/AeroCtrlStruc/tests/matlab/test_ch5_rt_ase.m'); assertSuccess(r);"
```

首次运行前可用 PowerShell `New-Item -ItemType Directory -Force D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp` 创建临时目录。静态检查只读取代码：

```matlab
files = dir('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/ch5_rt_ase/*.m');
for j = 1:numel(files)
    issues = checkcode(fullfile(files(j).folder,files(j).name),'-id');
    assert(isempty(issues),files(j).name);
end
```

Python 测试包含真实 CAERO 几何只读核对，MATLAB 测试使用独立构造模型。两类测试验证算法实现；M2 就绪检查仍依据原生模态与 WRBM 状态决定。原共享 MATLAB 会话曾发生服务错误 5006，独立 R2026b 批处理已能正常获取 Control System Toolbox 并完成测试。

构造模型的 Lyapunov 残差为 $1.80\times10^{-16}$，频域积分与 Lyapunov 的 RMS 相对差为 $3.83\times10^{-13}$。实际交付测试计数见 M2 的 `analysis_summary.json`，研究验收看各原生算例和综合报告。

## 7. M3：十组有限硬件与双外形回代

M3 入口为 `Nastran.ch5_rt_ase.d3_hardware`，固定父目录为 `output/MA37B_RT_Ch5_ASE/m3_hardware_screening`。`M00` 算例直接置于 `D3_01` 至 `D3_10`；代表变构置于 `D3_01_PF_S_star` 等目录。配置若包含 `m3_output_dir` 则读取该值，其解析结果仍须为本工作树上述 M3 父目录。配置文件放在项目根目录，输出路径按项目根目录解析；命令行相对输入路径按当前工作目录解析。

M00 读取 `ch4_config.BASE_KNEE_BDF`。PF 使用第 4 章 `PF_S_star/sculptor_geom/structure/structure.bdf`：已核实四组壳厚为原始 7/7/7/5 mm，采用 NSM19103 冻结质量，且无已挂载的正质量点。两种外形均由同一上游函数施加本次壳厚、4000 kg 质量及真实主框 RBE3，不对 S0 成品再次定厚。写出后独立重读结构，按同一分组质量及 Steiner 约定核对质量、质心、BASIC／FRD 惯量，相对误差须小于 $10^{-10}$。

气动面板从 M2 同外形的已对齐档位复制；缺少的 PF `sub4` 在 M3 内由原始面板独立构造。面板几何可在同外形间复用，模态基底、面板模态映射、WRBM、GAF、RFA 与 PK 均按每组硬件重新计算。每个频率分片用各自原生特征向量投影到同一候选的 18 维物理基底。

### Python 全部命令行参数

无交互菜单，无参数时 argparse 因缺少 `--stage` 返回 2。全部参数无额外别名，`-h/--help` 显示帮助并退出。

| 参数 | 类型、默认值、范围与行为 |
| :--- | :--- |
| `--config` | 单个路径，默认项目根目录的 `project_config_ch5_rt_ase.json`；仅读取。重复时最后一个生效。 |
| `--stage` | 必填单值：`prepare/sol103/sol101/gaf/gaf-sharded/pk/collect/postprocess/fit/report`。`prepare` 生成结构、两种结构求解输入及指定档位气动面板；`sol103/sol101` 也会先补齐结构准备；`gaf` 生成 28 频点输入；`gaf-sharded` 生成 28 个单频输入；`pk` 准备原生 PKS 回灌；`collect` 只回收；其余阶段本地后处理、降阶和报告。 |
| `--candidate` | 可重复，每次一个 `D3_01` 至 `D3_10`；省略取全部十组，重复候选合并。 |
| `--geom` | 单值 `M00/PF_S_star`，默认 `M00`；分别采用原始基准／代表变构结构与同外形气动来源。 |
| `--subdivision` | 单个整数 4 或 7，默认 4；控制准备、GAF、分片、PK、相应回收和拟合的档位。 |
| `--mach` | 可重复，每次一个 0.6、1.4、4.0；省略取三工况。用于 GAF、分片、PK、对应回收和 GAF 后处理。高两马赫由 `postprocess/fit` 自动处理。 |
| `--collect-kind` | 单值 `sol103/sol101/gaf/gaf-sharded/pk`，默认 `sol103`，仅 `--stage collect` 使用。 |
| `--smp` | 单个正整数，默认 `None`；提交时按阶段取结构求解 6、GAF／分片 4、PKS 3。实际并发同时受 72 总线程、32 任务及 32 Parallel 许可约束；单个多线程任务最多 32 核。回收不使用该值。 |
| `--memory` | 单个 Nastran 内存字符串，默认 `10gb`，仅远端提交使用。 |
| `--max-workers` | 单个正整数，默认 8；并发还受共享资源锁约束。 |
| `--timeout` | 单个正整数（秒），默认 `None`（沿用配置 `remote.timeout_seconds = 7200`）；仅远端提交使用，用于覆盖单个作业启动后的求解超时（如 `sub7` $\mathrm{Ma}=0.6/4.0$ 取 `14400`）。 |
| `--run` | 无值标志，默认关；远程提交／回收的必要条件。其余阶段即使给出该标志也只执行本地工作。`collect` 缺少该标志时立即返回 2。 |

Python 各入口将临时目录和图形缓存指向 `D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp`。未来远程提交仅使用 `/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE/m3_hardware_screening`，远端 scratch 仍在 `/tmp/panx_ch5_rt_scratch`，密码仅从 `MA37B_SSH_PASSWORD` 读取。`--run` 不从文件或参数接收密码。

### 准备、复用及验收顺序

`prepare` 发现同编号已有硬件时先核对壳厚、站位和外形，保留其结构与原生结果，仅补齐所需面板档位。新原生尝试回收时，按尝试起始时刻识别结果，重新下载同尺寸文件并使本候选的派生缓存失效；其他候选及 M1/M2 不参与清理。求解提交返回 0 表示已提交，实际正常结束看本候选 `solver_state.json`；本地准备返回 0，失败／拟合未通过返回非零。

首次后处理需要已完成的 SOL103 和五工况 SOL101。模态验收从 `hardware_mass_properties.json` 生成质量接口，筛选最低十二阶全局弹性模态并进行原生 GPFORCE 恢复，再严格检查静载 WRBM 差异小于 5%。五工况 2.5g 壳应力的 99.5 分位分别对热许用值检查；均匀模量折减下，给定外力的静应力不随模量改变，模态频率、刚度及单位模态 WRBM 仍按实际热模量同步缩放。

`modal_basis.mat` 登记共同硬件质量／惯量真源和独立原生 FE 惯量；MATLAB 以 $10^{-6}$ 检查共同接口的一致性，原生 FE 与分组质量约定的差异继续按既有模态验收口径单独登记。精确壳应力张量恢复以双精度保存于 `native_modal_stress.mat`，其五列配平应力来自本候选五个 SOL101 子工况。跨硬件追踪以 M2 `M00_ref_S` 为参考，频率间距、前站 IMU 斜率和完整 MAC 保留在候选分析目录。

高超解析压力使用本候选重新配平后的攻角、质心及自身振型。`postprocess` 首次需要时调用本地 MATLAB `ch5_rt_hardware_reference` 生成五工况刚性参考，然后完成高两马赫解析数据；该调用不连接远端。`postprocess` 只处理已完成的低三马赫气动力，尚缺气动力时登记 `PENDING_NATIVE_GAF`。`fit` 按候选自身的质量与热刚度，调用统一坐标平衡、因果分离 MS-RFA，一次最终盲检通过后导出 MAT，再核对原生 PKS／解析 PK；缺少原生 PK 时登记 `PENDING_NATIVE_PK` 并返回 2。

以下本地准备和报告命令可直接执行；各带 `--run` 的命令留待另行授权实际计算后使用：

```powershell
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage prepare --candidate D3_01 --candidate D3_02
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage sol103 --candidate D3_01 --smp 6 --memory 10gb --max-workers 8
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage sol101 --candidate D3_01
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage collect --collect-kind sol103 --candidate D3_01 --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage collect --collect-kind sol101 --candidate D3_01 --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage postprocess --candidate D3_01
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage gaf --candidate D3_01 --subdivision 4 --mach 0.6 --mach 1.4 --mach 4.0
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage collect --collect-kind gaf --candidate D3_01 --subdivision 4 --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage pk --candidate D3_01 --subdivision 4
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage fit --candidate D3_01 --subdivision 4
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage report
```

`sol103/sol101/gaf/gaf-sharded/pk` 命令缺省只准备，实际提交需加 `--run`；省略 `--candidate` 将覆盖全部十组。气动力回收后再次后处理，再准备／提交／回收 PKS，最后拟合与核对。M3 归一化始终只读取已冻结的 M2 数值。

Stage B 从 `selected_d3_hardware.json` 读取前二，对同一候选分别执行 M00 和 PF。M00 可复用同硬件已通过的结构模态／静载，只升级气动网格；PF 必须独立生成与求解其结构。以 D3_02 为示例，Ma=1.4 的精细网格分片命令如下，其他两马赫使用普通 `gaf`：

```powershell
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage prepare --candidate D3_02 --geom PF_S_star --subdivision 7
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage gaf-sharded --candidate D3_02 --geom PF_S_star --subdivision 7 --mach 1.4
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage collect --collect-kind gaf-sharded --candidate D3_02 --geom PF_S_star --subdivision 7 --mach 1.4 --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d3_hardware --stage postprocess --candidate D3_02 --geom PF_S_star --subdivision 7
```

### MATLAB 全部 M3 选项

| 入口与选项 | 默认值、类型与行为 |
| :--- | :--- |
| `ch5_rt_retune_xc(...,Mode=...)` | 新增字符串 `"m2_legacy"`／`"m3_enhanced"`，默认 `"m2_legacy"`。原 `Budget=48`、`Filter=false`、搜索序列及默认结果字段保持兼容。增强模式另输出实际预算对应的参数表和三个阶段累计用时。 |
| 增强模式的固定搜索规则 | 64 次预算下（`algorithm_revision="m3_enhanced_v3"`），前 12 次是继承权重处的低通比例 `[0.45,0.75,1.05,1.45]` 与触发值 `[-10.5,-8,-5.5]` 笛卡尔积；第 13–24 次为四档结构化带宽降阶梯（前两档侧重抑制纵向弹性溢出并保持滚转跟踪，后两档三通道联合降带宽，配 `[0.25,0.45,0.85]` 低通比例与 `[-10.0,-9.0,-7.5]` dB 触发值）；第 25–48 次以确定性 Halton 序列及 $1.6/\sqrt{1+(j-25)/8}$ 半径开展全局探索；末 16 次交替精修滤波与七项关键权重。权重对数盒沿用第 5 节，滤波盒为低通 `[0.25,2.0]`、触发值 `[-11.5,-4.0]` dB。其他正整数预算按同一序列截断或继续局部打磨；对照须统一预算。 |
| `ch5_rt_case_evaluate(...,FastBTT=...)` | 新增逻辑值，默认 false，保持 M2 行为。true 时三次漏斗调用共享相同候选的线性装配，在第三级加入线性 BTT 品质与 $J_C$；稳定且各 PM 至少 35 度时允许计算品质罚项，P1 的 45 度门槛仍完整保留。`Full=true` 始终执行非线性 BTT 和六梯度阵风回代。 |
| `ch5_rt_hardware_reference(configPath,candidateId,Geom=...)` | 前两项为必填单个字符串；候选为 D3_01 至 D3_10；`Geom="M00"`，也可 `"PF_S_star"`。返回五个工况 cell，按源参考点作完整 FRD 外积力矩转移，更新本候选质量／惯量，再用五个冻结点平衡方程求解零侧滑配平、线性化和静稳指标。无需 Optimization Toolbox。保存 `hardware_rigid_reference.json` 供解析活塞使用。 |
| `run_ch5_rt_d3_screening(configPath,...)` | 必填配置路径字符串；仅本地评价。每个候选工况先检查最终 RFA、原生／解析 PK 和 MAT 存在，再评价。 |
| `Candidates` | 1×N 字符串，默认 D3_01 至 D3_10，不允许重复。 |
| `Geom` | `"M00"`／`"PF_S_star"`，默认 M00。 |
| `Subdivision` | 数值 4／7，默认 4。 |
| `Budget` | 正整数，默认 64；全部候选逐工况享有相同候选数。 |
| `Mode` | `"m3_enhanced"`／`"m2_legacy"`，默认前者。 |
| `Resume` | 逻辑值，默认 true；仅复用外形、档位、预算、模式、阻尼、硬件和原生验收一致的逐工况结果。false 时在同一物理目录重评。 |
| `Dampings` | 1×N 数组，元素仅 0／0.01，默认 `[0,0.01]`，不允许重复。C2 原样继承诊断仅在包含零阻尼时执行。 |

```matlab
addpath('matlab/ch5_rt_ase');
study = run_ch5_rt_d3_screening("project_config_ch5_rt_ase.json", ...
    Candidates=compose("D3_%02d",1:10),Subdivision=4,Budget=64,Mode="m3_enhanced");
% 用实际 Stage A 前二替换下例候选；M00 与 PF 均须完成 sub7 模型验收。
fine = run_ch5_rt_d3_screening("project_config_ch5_rt_ase.json", ...
    Candidates=["D3_01","D3_02"],Geom="PF_S_star",Subdivision=7,Budget=64,Resume=true);
```

Stage A 的 `Subdivision=4` 使用线性 BTT 代理、Dryden 和 $q/q_{\mathrm{nom}}=1.0/1.44$ 两点检查进行快速排序，记录 `RAPID_LINEAR_BTT_PROXY`，六梯度非线性阵风登记为 `DEFERRED_TO_SUB7`。Stage B 的 `Subdivision=7` 执行完整非线性 BTT、六梯度 1-cosine 阵风及动压边界精修，记录 `FULL_NONLINEAR_REPLAY`，以其双外形结果判定硬件锁定。快速搜索耗时与最终回代耗时分别保存，完整回代耗时不受两分钟搜索目标限制。

各候选五工况的 $J_S^D$ 沿用 M2 定义：机动取左右最不利翼尖 RMS，连续阵风取左右最不利 WRBM／翼尖 RMS，按配置工况权重及子权重归一化；GLA 比较同一冻结 WRBM 基准。Stage A 机动项采用上述代理，Stage B 采用非线性实测值。输出同时包含 $J_C$、逐模态／逐通道 P1 门禁、静载应力分位、连续阵风、相应层级的动压结果与运行时间。未通过项目保留 `infeasible` 及具体门禁，缺少原生模型则标记 `BLOCKED_NATIVE_MODEL`。

### M3 产物与选用规则

- 每个候选根目录：`structure.bdf`、`hardware_mass_properties.json`；`sol103/sol101`、`aero_sub*`、`gaf_sub*_Ma*`、`gaf_sub*_Ma*_shards/k01..k28`、`pk_sweep*`、`piston_Ma*` 保存对应原生输入／结果。
- 每个候选 `results_analysis`：最低十二阶模态、独立质量接口、MAC、前站 IMU、严格 WRBM／五工况应力、精确应力恢复 MAT，以及 `m3_rfa_pk_summary_sub4/sub7.json` 和当前档位摘要。
- `ase_sub4/sub7_Ma*`：C4 双阻尼与 C2 零阻尼的完整 MAT、精简复数安全 JSON。候选汇总为 `D3_candidate_sub*.mat/.json`；复数 JSON 显式保存实部／虚部，非有限数值为 JSON null。
- 父级 `results_analysis/D3_hardware_screening_sub{sub}_{geom}.json/.mat`：MATLAB 独立维护的公平评价与排序。Python 报告只读这些文件，并再次检查 Python 原生验收文件；未完成原生模型的候选不进入前二。
- `selected_d3_hardware.json`：登记 Stage A 前二、双构型 `sub7` 完整非线性汇总及锁定硬件参数；双构型全五马赫 $\zeta_s=0$ 均通过时写 `M3_HARDWARE_LOCKED`，若前二均已完成双构型 `sub7` 原生闭环与完整非线性回代但高超非变构／固定构型仍留有 `r1_quality` 等门禁待 M4 变构闭合时，诚实登记 `strict_all5_dual_geom_pass=false`、`status="M3_HARDWARE_LOCKED_CONDITIONAL_HIGH_MACH_MORPHING"` 及 `open_high_mach_gates` 并锁定双构型综合最优硬件。
- `D3_hardware_candidates.csv`、`D3_native_modal_stress_rfa.csv`、`D3_stage_a_ranking.csv`、4 张 300-DPI 图件与 `m3_hardware_screening_report.md`：本次实际准备／筛选状态与机理结论；`任务说明.txt` 和 `文件说明.txt` 说明来源、依赖及目录。

M3 全流程已实际完成：十组零增重硬件 `D3_01`–`D3_10` 完成独立 `SOL 103/101`、对齐 `sub4` 五马赫气动与 50 组 MS-RFA/PK 一次闭环（Stage A），前二 `D3_04` 与 `D3_03` 完成 `M00` 与 `PF_S_star` 双构型 `sub7` 全量分片气动、20 组 MS-RFA/PK 闭环与完整非线性回代（Stage B），最终锁定共享硬件 `D3_04`（`S0` 壳厚配比、$x_w^{D*} = 8.457\ \mathrm{m}$）并交付 M4。两个新 MATLAB 入口均将 `TEMP/TMP/TMPDIR` 固定到 D 盘 scratch。


## 8. M4：D4–D6 稀疏变构 DOE、可用域与三目标协同设计

M4 固定写入 `output/MA37B_RT_Ch5_ASE/m4_morph_coopt/`，形状目录直接使用 `M00_ref`、`M07`、`PF_D_star`、`PM_D_star_Ma0p6`、`BND_01` 等物理名称。只读采用 M3 `selected_d3_hardware.json` 中的 `D3_04`，壳厚缩放为 $[1.0543,0.5186,1.0091,1.5]$，4000 kg 挂载站位为 $8.457\ \mathrm{m}$。锁定文件记录的高马赫条件仍需由 D4–D5 检验。

训练外形编号固定为 `0,7,9,12,13,16,19,20,27,39,40,41,43,47,48,49,54,55,56,58`；双盲编号固定为 `3,31,36,60`。坐标从第 4 章 `step5_doe_7d/ch4_doe100_plan.json` 读取；同外形多个结构样本中，采用计划中首次出现的明确 `source_sample`，从其 `shape_stage0_meta.json` 质量与 `samples/<sample>/sol101_2p5g/sol101_loads.bdf` 成对读取载荷，再按本硬件总质量缩放。原始结构严格检查 7/7/7/5 mm，独立定厚、真实主框挂载并验证写出 BDF 的质量、质心及惯量，误差须小于 $10^{-10}$；裸结构质量不得超过 31665.307232326591 kg。

### Python 原生准备与回代入口的全部参数

入口 `Nastran.ch5_rt_ase.d4_morph_doe` 无交互菜单；缺少必填 `--stage` 时 argparse 返回 2。所有选项仅有下表名字，帮助选项为 `-h/--help`。单值参数重复时最后一个生效，`--shape/--mach` 可重复，每次一个值。

| 参数 | 类型、默认值、范围、作用与前置条件 |
| :--- | :--- |
| `--config` | 单个路径，默认项目根目录 `project_config_ch5_rt_ase.json`；读取冻结五工况、M2 归一化、远端及 D 盘 scratch。相对输入路径按工作目录解析，M4 输出固定按模块所在项目根目录解析。 |
| `--stage` | 必填：`prepare/prepare-d5/sol103/sol101/gaf/gaf-sharded/pk/collect/postprocess/fit`。`prepare` 独立准备结构、SOL103/SOL101 与气动几何；`prepare-d5` 生成连续形状；后三个原生气动入口准备输入；`collect` 回收；`postprocess` 恢复及投影；`fit` 拟合并核对 PK。 |
| `--shape` | 可重复字符串，省略为所选组全部形状；不属于该组或非法路径名时拒绝。示例 `--shape M07 --shape M09`。 |
| `--group` | 单值 `all/train/holdout/d5`，默认 `all` 是全部 24 个 DOE 形状；`d5` 从 `results_analysis/d5_backsub_plan.json` 读取。`prepare-d5` 自动采用 `d5`，其余阶段处理 D5 时需明确给出 `--group d5`。 |
| `--subdivision` | 整数 4 或 7，默认 4；控制对齐几何、GAF、分片、PK、投影和拟合所用档位。D5 完整回代使用 7。 |
| `--mach` | 可重复浮点数，取 `0.6/1.4/4.0`；省略时采用形状元数据的 `machs`，与当前阶段适用范围求交。`postprocess/fit` 省略时也处理该形状的高两马赫；显式指定低马赫时仅处理所列低马赫。单工况 `PM_D_star_Ma8p0` 不会产生多余低马赫任务。 |
| `--collect-kind` | `sol103/sol101/gaf/gaf-sharded/pk`，默认 `sol103`，仅回收阶段使用。 |
| `--smp` | 正整数，默认 None；实际提交缺省为 SOL103/SOL101 6 核、GAF/分片 4 核、PKS 3 核。由既有资源规划器同时约束 72 总线程、32 许可及 Parallel token 预算。 |
| `--memory` | Nastran 内存字符串，默认 `10gb`，仅实际提交使用。 |
| `--max-workers` | 正整数，默认 8；实际并发仍受核数和许可限制。 |
| `--timeout` | 正整数秒，默认 None，省略继承冻结远端 `timeout_seconds`。只改变本次原生任务超时。 |
| `--reuse-m00` | 无值标志，默认 false；仅 `prepare` 的 `M00_ref` 可复制硬件完全相同的 M3 D3_04 原生结构/结果及现有面板至 M4。通过验收的 `gaf_sub{sub}_Ma*`、`pk_sweep_sub{sub}_Ma*` 与 `piston_Ma*` 也会复制；重复 prepare 时可补齐这些目录。使用普通独立副本，不建立可写硬链接；M3 的旧刚性参考 JSON 不覆盖 M4 自身参考，D4 配平入口仍重新写入完整刚性字段。其他形状不受影响。 |
| `--run` | 无值标志，默认 false。原生提交、SSH 回收必须显式给出；`collect` 缺少该标志立即返回 2。`prepare-d5` 将其传给上游 `allow_run`，无标志仅接受已存在的 Sculptor 原生几何；缺少几何会明确停止。其余本地阶段不触发外部求解。 |

`prepare` 可重复运行：已准备形状核对坐标及锁定硬件，仅补缺失面板；身份冲突拒绝覆盖。结构模态/WRBM 必须属于本外形和本硬件；气动力不能从其他外形直接继承。`postprocess` 使用自身 GPFORCE、五工况 2.5g 静载、精确壳应力张量与热许用检查；MATLAB 本地配平生成 `hardware_rigid_reference.json` 后，高超活塞采用自身振型与质心。跨模态跟踪参考为 M4 `M00_ref`（未准备时只读 D3_04）。结构与五静载始终完整准备；`machs` 只限制非定常、拟合与控制评价。静载应力随均匀模量缩放保持不变，弹性刚度、频率及模态内力按热模量更新。

D5 `d5_backsub_plan.json` 的 `shapes` 数组每项包含 `shape_name`、三维 `x_m`、`machs` 和 `split="d5"`。连续几何以参考单元材料质量守恒映射，原始几何和所有派生输入保存在自身 M4 目录；无 `--run` 时不启动 Sculptor。本地 MATLAB 预配平使用 `RequireModal=false`，然后用自身刚性升力斜率和升降舵斜率调用同源机动载荷分配器。

未来远端任务全部位于 `/home/panx/Documents/Nastran/MA37B_RT_Ch5_ASE/m4_morph_coopt/`，全部非分片任务合并为一个工作池，批名为 `m4_<kind>_<first_shape>_n<len>`；每个 28 频率分片组按 POSIX 父目录单独建批，批名为 `m4_<shape>_<parent_name>`。输入、工作脚本及全部批清单上传共用一个 SSH 连接；工作脚本、批清单和日志也在该命名空间，统一资源锁沿用 Ch5 基础设施。远端 scratch 为 `/tmp/panx_ch5_rt_scratch/m4_morph_coopt/`。凭据只从 `MA37B_SSH_PASSWORD` 环境变量读取；本地 `TEMP/TMP/TMPDIR` 和绘图缓存指向 `D:/SCRATCH/MA37B_RT_Ch5_ASE/tmp`。

以下命令分别为本地准备、指定工况准备、未来回收与后处理。带 `--run` 的示例只用于后续获准实际计算时执行：

```powershell
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage prepare --shape M00_ref --reuse-m00 --subdivision 4
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage prepare --group train --shape M07 --shape M09 --subdivision 4
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage sol103 --group train --shape M07 --smp 6 --max-workers 8 --memory 10gb --timeout 28800
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage collect --collect-kind sol103 --shape M07 --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage postprocess --shape M07
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage gaf --shape M07 --subdivision 4 --mach 0.6 --mach 4.0
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage fit --shape M07 --subdivision 4
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage prepare-d5 --group d5 --shape PF_D_star --subdivision 7
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage gaf-sharded --group d5 --shape PF_D_star --subdivision 7 --mach 1.4
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage postprocess --group d5 --shape PM_D_star_Ma8p0 --subdivision 7
```

实际顺序为结构准备、SOL103/SOL101 提交与回收、后处理、GAF 或分片提交与回收、再次后处理、PKS 准备/提交/回收、fit。原生入口省略 `--run` 只列出或准备任务；原生输入必须已由相应准备阶段生成。正常本地准备/后处理返回 0；fit 未完整通过返回 2，异常输入/缺失必要来源抛出异常并返回非零。原生启动返回值仅表示提交成功，正常结束与数值验收分别检查自身 solver_state 和验证 JSON。新原生尝试回收时清除本 M4 算例对应派生模型缓存，保留原生结果和其他任务。

### MATLAB D4/D5 全部选项

| 入口/选项 | 类型、默认值与作用 |
| :--- | :--- |
| `ch5_rt_d4_reference(configPath,shapeName,...)` | 两个必填单字符串；形状身份、坐标及 Mach 范围由自身 `shape_metadata.json` 读取，质量/CG/惯量由自身 `hardware_mass_properties.json` 读取。采用 `rtm_predict(...,"smooth")`，按源力矩参考点进行完整 FRD 外积转移；多起点阻尼 Newton 求解五个无动力平衡方程，返回五工况 cell，并输出刚性参考 JSON。 |
| `RequireModal` | 逻辑值，默认 true；校验自身 modal_basis 的质量、CG、惯量和模态/WRBM 状态。false 仅用于连续几何预配平。 |
| `run_ch5_rt_d4_doe(configPath,...)` | 必填配置路径，输出至其所在项目根目录 M4。所有工况先检查最终 RFA/原生或解析 PK/MAT；未通过则写 `BLOCKED_NATIVE_MODEL`。 |
| `Shapes` | 1×N 字符串，默认空数组，即扫描所有已准备、属于所选 Group 的形状。不允许重复或路径逃逸。 |
| `Group` | `"doe"` 或 `"d5"`，默认 `"doe"`；控制形状来源与输出汇总名字。 |
| `Subdivision` | 4 或 7，默认 4；4 使用快速线性 BTT 代理，7 使用完整非线性 BTT、多梯度阵风与压力精修。 |
| `Budget` | 正整数，默认 64；C3、C4 使用同一个冻结预算和相同重整定器。 |
| `Mode` | `"m3_enhanced"` 或 `"m2_legacy"`，默认前者。 |
| `Controllers` | 1×N 字符串，默认 `["C1","C2","C3","C4"]`，只允许四者、不允许重复。C1 静弹/刚体参考、C2 原样增益、C3 仅权重重整定、C4 权重+滤波。 |
| `Dampings` | 1×N 数值，默认 `[0,.01]`，元素只允许 0 和 .01，不允许重复；默认仅 C4 使用全部阻尼。 |
| `AllControllerDampings` | 逻辑值，默认 false；true 时四控制器均使用 Dampings，false 时 C1/C2/C3 仅零阻尼。 |
| `Resume` | 逻辑值，默认 true；仅当形状、硬件、RFA/PK、完整数据包、应力、控制预算、种子及归一化等 provenance 一致时复用逐点 MAT；Round-1 裕度版本为 `m4_round1_v2`，旧版 M4 缓存自动重评。false 在同一物理目录重评。 |
| `WriteSummary` | 逻辑值，默认 true。false 只保存本次逐工况缓存并返回 study，不写共享的 D4/D5 JSON/MAT；分组并行评价使用 false，全部组完成后由一次 Resume=true、WriteSummary=true 调用生成正式汇总。 |

`K_A_mach` 为自身配平 $L/D$ 除以第 3 章 `referenceLD`，五工况采用冻结权重汇总。`J_S_D_component` 沿用 M2 的机动翼尖 RMS 与连续阵风 WRBM/翼尖 RMS 定义；快速筛查的机动项来自线性代理，D5 完整回代取非线性响应。GLA 使用同一 M2 冻结 WRBM 基准。静弹控制效率从第 4 章静弹代理读取，文件不存在时明确登记单位效率来源。

有符号裕度分别为 GM 减 6 dB、PM 减 45 度、$-6-L_{\mathrm{peak}}$、$q_F/q_{\mathrm{nom}}-1.44$、模态阻尼减阈值、$1-\sigma_{\mathrm{trim+gust}}/\sigma_{\mathrm{allow}}$、$20-\lvert\delta_{e,\mathrm{trim}}\rvert$。R1 裕度由相同响应时间、超调、保持/回零误差、侧滑与解耦阈值归一化后取最小值；非负对应通过。`margin_min_p1` 纳入上述归一化裕度及稳定、舵偏/速率、静载强度、Lyapunov 残差与静弹效率；裕度输出采用有限边界：GM 最高 40 dB、PM 最高 180 度、弹性回差最低 -40 dB、动压比最高 4；C1 的回差、弹性阻尼与动压裕度分别取非约束正值 34、0.05、2.56。未测物理裕度使用有限负哨兵；Stage-1 不稳定或无下游测量时，最小裕度为 $-1-\min(20,\max(0,\sigma_{\max}))$。R1 非有限分项取 -5，最终裕度限定在 $[-10,1]$，失败时严格为负。上述映射仅服务代理输入，保持原始 feasible 与 failed_gates 不变。

```matlab
addpath('matlab/ch5_rt_ase');
refs = ch5_rt_d4_reference("project_config_ch5_rt_ase.json","M07");
study = run_ch5_rt_d4_doe("project_config_ch5_rt_ase.json", ...
    Group="doe",Subdivision=4,Budget=64,Mode="m3_enhanced", ...
    Controllers=["C1","C2","C3","C4"],Resume=true);
fine = run_ch5_rt_d4_doe("project_config_ch5_rt_ase.json", ...
    Group="d5",Shapes=["PF_D_star","PM_D_star_Ma8p0"],Subdivision=7, ...
    Budget=64,AllControllerDampings=true);
```

### 代理、可用域与协同优化入口

`Nastran.ch5_rt_ase.d4_surrogate_coopt` 仅有 `--config`（同上）及必填单值 `--stage`，取 `fit-surrogate/coopt/report`；帮助为 `-h/--help`。无参数返回 2，无菜单、无远端与求解选项。三个阶段成功返回 0，缺少必要数据或违反隔离条件抛异常返回非零。

```powershell
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_surrogate_coopt --stage fit-surrogate
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_surrogate_coopt --stage coopt
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_surrogate_coopt --stage report
```

每组按 20 个训练外形均有限的列拟合；C1/C4 要求全部 13 项有限，C2/C3 至少要求 `K_A_mach`、`margin_trim_de`、`margin_min_p1` 有限。`fitted_metrics` 登记实际拟合列，未拟合列在模型存档与预测中为 NaN，不用目标指标缺测阻断 C2/C3 可用域。缺少必要约束指标的组单独登记阻塞。三维坐标归一化至 $[-1,1]^3$。超参数仅通过 20 折训练留一校验选取：thin-plate-spline/cubic（degree=1，smoothing=0 或 $10^{-6}$，另含 thin-plate-spline 的 .001）及 linear（degree=0，smoothing=0 或 .001）。核、阶数与平滑量均为源码内冻结候选，无额外 CLI；不使用 4 个盲检形状调参。缺少盲检响应时先冻结训练模型为 `TRAINING_SELECTED_PENDING_BLIND`，补齐响应后不重调超参数；每个控制器/阻尼/工况模型只评估盲检一次。全部请求组完成后封存结果，重复调用直接读取，并拒绝训练数据发生改变，避免重新消耗盲检。报告分别登记训练误差、盲检误差和原生 D5 状态，不以拟合完成代替原生验收。

可用域采用固定 $41\times41\times41$ 网格（68,921 点），按 `margin_min_p1>=0` 判定。输出网格节点计数和体积分数；体积分数是完整矩形变构盒上的张量梯形加权求和，边界半权，含端点的节点比例另行登记。固定策略的五工况共同可行交集为空时，先最大化可行工况数，再保留最坏归一化裕度距该池最佳值不超过 0.10 的全部点，在这个候选池上选择三目标 Pareto 膝点，并保留 `strict_all5_feasible=false`。逐工况策略先求各工况精确三目标 Pareto，再采用精确的 2+3 最近加和搜索：两个最小前沿组合建立 KD 树，其余三个前沿分块查询，以合计三目标盒归一化后的乌托邦距离确定联合膝点，避免展开五重笛卡尔积。两个 BND 验证点分别靠近低/中、高马赫最小裕度边界。全部最优坐标都是代理候选，直接写入 D5 计划供独立回代。

形状目录保存原生文件及 `results_analysis` 模态/应力/RFA摘要；综合结果固定保存在父级 `results_analysis`。MATLAB 维护 `D4_doe_evaluation_sub4.json/.mat`、`D5_backsub_evaluation_sub7.json/.mat`，Python 只读这些文件，输出 `D4_surrogate_validation.json`、`D4_surrogate_models.npz`、`D4_usable_domain_and_coopt.json`、`d5_backsub_plan.json`、最多六张 300-DPI 图及 `m4_d4_d6_report.md`。缺少 D5 时报告保持 pre-D5 状态并据实列出已有数据；不会生成伪造的最优形状或原生可行性。


### D5 接续与 D6 原生结果汇总

D5 固定采用原计划的 8 个连续构型、15 个构型—马赫组合；C1/C2/C3 在零结构阻尼下评价，C4 同时评价零及 1% 结构阻尼，共 75 条。全部采用自身 sub7 原生模态、静载、GAF、PKS 和高超活塞数据，控制预算保持 64。`gaf-sharded` 可用于低三马赫的 28×1 频率分片；每片使用同一自身物理模态基底，回收后必须通过质量／刚度一致性与静态阵风校验。仅补算缺失组合，已通过的结构和高超数据按本算例原生验收复用。

`d4_surrogate_coopt --stage report` 经 `d6_report.py` 生成 D6 报告，不增加命令行参数。报告优先读取正式 D5 汇总，并用同一计划中的逐工况缓存更新已完成记录；`BLOCKED_NATIVE_MODEL` 不计作完成。只有全部 75 条控制评价及全部 15 组模态、WRBM、静载、RFA、PK、数据包验收齐全时，登记 `D5_NATIVE_COMPLETE`；该状态表示评价完成，P1 是否通过仍分别由 `feasible` 和 `failed_gates` 表达。报告保持训练模型、一次性盲检、D5 计划及 MATLAB JSON/MAT 原样，仅更新 D6 产物。

主要汇总为 `D5_native_metrics.csv`（逐工况原始门禁、机动、阵风、动压、应力）、`D5_model_validation.csv`（模型验收）、`D5_mode_diagnostics.csv`（逐模态开闭环根及结构基底 MAC）、`D5_feasibility_comparison.csv`（代理与原生判定）、`D4_blind_metric_errors.csv`（封存代理双盲误差）、`D5_prediction_native_errors.csv`（独立原生预测误差）、`D6_strategy_comparison.csv`（固定／逐工况五马赫加权目标）、`D6_native_comparison.csv`（M2、M3、D5 基准），以及六张 300-DPI PNG、`m4_d4_d6_report.md`、`analysis_summary.json` 和说明文件。C1 的刚体裕度域与完整 P1 原始可行标记分开列示；应力同时保存既定 $p_{99.5}$ 与局部最大值。

```powershell
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage collect --collect-kind gaf-sharded --group d5 --shape BND_01 --subdivision 7 --mach 0.6 --mach 4.0 --run
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_morph_doe --stage fit --group d5 --subdivision 7
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.d4_surrogate_coopt --stage report
```

```matlab
addpath('matlab/ch5_rt_ase');
fine = run_ch5_rt_d4_doe('project_config_ch5_rt_ase.json', ...
    Group='d5',Subdivision=7,Budget=64,Mode='m3_enhanced', ...
    Resume=true,WriteSummary=true);
```

`run_ch5_rt_d4_doe` 的单工况缓存 `*_imu_fwd.mat` 在 `provenance.stress` 中改存逐数值字段的精确无损摘要（`stress_digest`），消除 69.7 MB 模态应力张量在 675 份缓存中的重复存储，同时完整保留 `row`（含时域状态轨迹）；`run_ch5_rt_d3_screening` 与 `run_ch5_rt_d4_doe` 共用 `ch5_rt_provenance_equal` 执行跨平台缓存核验（仅对求解器派生连续浮点字段 `rigid_A/B`、`trim`、`K_A_mach`、`L_over_D`、`static_P`、`eta_delta` 施加 $10^{-9}$ 相对/绝对容差以吸收 Windows/Linux 浮点舍入微差，其余元数据、硬件质量惯量、门禁及 `stress_digest` 均严格逐位一致），确保 Windows 生成缓存可在 6002 Linux MATLAB R2026b 中无损命中 `Resume=true`；Linux（6002 节点）下自动适配 `/tmp/panx_ch5_rt_scratch` 与 `project_config_ch5_rt_ase_linux.json`。

已启动批次的接续入口保存在 `output/MA37B_RT_Ch5_ASE/m4_morph_coopt/d5_resume.py`，仅用于当前冻结 D5 计划。唯一运行参数 `--run` 为无值标志，必填；`-h/--help` 只显示帮助。缺少 `--run` 返回 2；成功完成 75 条评价和十五组模型闭合返回 0，原生失败或校验不通过返回非零并写入 `results_analysis/d5_resume.log`。入口复用已通过的 RFA/PK 和 provenance 一致的控制缓存，等待远端已提交的 BND_01 分片，再接续回收、PKS、C1–C4 及正式报告；不重新提交既有气动力求解，不重调封存盲检。运行时只允许一个本地接续进程；同一计划重复执行采用固定目录。

```powershell
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B output/MA37B_RT_Ch5_ASE/m4_morph_coopt/d5_resume.py --run
```

## 9. M5：收官对比研究、诊断审计与第 5 章综合交接

第 5 章收官阶段（M5）在不重跑 MSC Nastran 的前提下复用既有 M2/M4 `sub7` 原生模型与数据包，完成四项扩展分析并生成面向第 6 章的交接真源：
1. **双指标模态身份审计与适应刚体基准（`subspace_and_c1opt`）**：由 `ch5_rt_modal_subspace_diagnostics` 对 D5 既有 30 条 `C4` 记录复核单基底 MAC、$\Delta f/f < 1\%$ 传递闭包近重根子空间投影 MAC 及闭环—开环 12 自由度配对 MAC，并在 `D3_04` 上补充 32 评估纯刚体适应基准 `C1_opt`；
2. **解耦定向滤波与惯导测站对比（`d5_c4p_*`）**：在 `ch5_rt_design_filter` 中新增通道解耦分支（纵向单通道与横航向 $2\times 2$ 子块独立带宽、`balreal` ＋分块精确 DC 归一），按 `Budget=64` 对比 `C4+` 在 `imu_fwd`（$\zeta_s=0$ 与 $0.01$）及中体 `imu_mid`（$\zeta_s=0$）的性能，仅当 `imu_fwd`（$\zeta_s=0$）闭合高马赫全套 P1 时才会触发 Stage-2 扩张（实测因 5.89 Hz 非对称 V 尾斜率耦合未闭合而跳过）；
3. **同预算公平硬件重评（`sstar_fair64_*`）**：以统一 `Budget=64` 在 `M00_ref_S`、`PF_S_star`、`PM_S_star` 上重跑 `C4` 与 `C4+`，消除早期 `Budget=48` 对 $S^*$ vs $D^*$ 硬件比较的偏差；
4. **应力热点定位与权威汇总（`ch5_closing_diagnostics` / `ch5_synthesis`）**：本地纯只读解析 253,762 条壳单元纤维应力分布及 `RBE3` 空间距离，并聚合 M1–M5 全链产出输出至 `output/MA37B_RT_Ch5_ASE/results_analysis/`。

### MATLAB 收官扩展参数（零 Nastran 求解）

| 函数 / 选项 | 类型、默认值与实际作用 |
| :--- | :--- |
| `ch5_rt_design_filter(..., Decoupled, LowpassScaleLat, LowpassScaleRud, NotchPasses, NotchDenominatorZeta)` | `Decoupled`（logical，默认 `false`）：开时启用纵向单通道 + 横航向 $2\times 2$ 独立滤波并保持逐块直流增益精度；`LowpassScaleLat` / `LowpassScaleRud`（scalar double，默认 `NaN`，`NaN` 时自动跟随 `LowpassScale`）；`NotchPasses`（正整数，默认 `2`）与 `NotchDenominatorZeta`（正双精度，默认 `0.20`）控制多通增强二阶陷波阻尼。 |
| `ch5_rt_case_evaluate(..., label, weights, filterParameters, ...)` | 新增控制器标签 `"C4p"`（接受 4 元滤波器超参 `[lpLon, lpLat, lpRud, notchDB]` 并兼容 2 元回退）与 `"C1_opt"`；既有 `"C1"`–`"C4"` 行为不变。 |
| `ch5_rt_retune_xc(..., Mode="c4p_decoupled")` | 新增 12 维 Halton + 坐标精修搜索分支（覆盖 4 维解耦滤波超参及高马赫横航向放宽阶梯）。 |
| `ch5_rt_modal_subspace_diagnostics(cl, ClusterRelTol=0.01)` | 必填 `cl` 结构体；`ClusterRelTol`（正实数，默认 `0.01`）为频率相对聚类容差。返回 `single_*_mac`、`subspace_*_mac`、`min_cl_ol_mac` 及 `physical_subspace_tracking_pass`。 |
| `run_ch5_rt_closing_studies(configPath, Task, Budget, Resume)` | `configPath` 必填单字符串；`Task` 枚举（默认 `"summarize"`），可选 `"subspace_and_c1opt"`、`"d5_c4p_fwd_z0"`、`"d5_c4p_fwd_z1"`、`"d5_c4p_mid_z0"`、`"sstar_fair64_c4"`、`"sstar_fair64_c4p"`、`"summarize"`；`Budget`（正整数，默认 `64`）；`Resume`（logical，默认 `true`，校验 `v2_decoupled_64` / `v1_fair64` 版本戳后复用）。Linux 6002 节点下使用 `project_config_ch5_rt_ase_linux.json`。 |

### Python 收官诊断与综合出口参数

`Nastran.ch5_rt_ase.ch5_closing_diagnostics` 与 `Nastran.ch5_rt_ase.ch5_synthesis` 均只读解析现有本地结果、不连接远端且不调用求解器，无交互菜单；异常或缺少必要输入返回非零退出码，正常完成返回 0。

| 入口 | 参数及别名 | 类型、默认值与实际行为 |
| :--- | :--- | :--- |
| `ch5_closing_diagnostics` | `--config` | 可选路径，默认 `project_config_ch5_rt_ase.json`。 |
| `ch5_closing_diagnostics` | `--top-k` | 可选整数，默认 `20`；控制每工况—构型对导出至 `stress_hotspot_top_elements.csv` 的峰值纤维条目数。结果固定写入 `output/MA37B_RT_Ch5_ASE/m5_closing_studies/results_analysis/`。 |
| `ch5_closing_diagnostics` | `-h` / `--help` | 打印参数说明并退出，不写文件。 |
| `ch5_synthesis` | `--config` | 可选路径，默认 `project_config_ch5_rt_ase.json`。 |
| `ch5_synthesis` | `--output-dir` | 可选自定义输出目录；省略时写入 `output/MA37B_RT_Ch5_ASE/results_analysis/`（生成 `ch5_rt_ase_summary.json`、`ch5_ase_chapter_synthesis_report.md` 及 `Ch5_S1..Ch5_S3` 300-DPI PNG）。 |
| `ch5_synthesis` | `-h` / `--help` | 打印参数说明并退出，不写文件。 |

```powershell
# 本地零求解运行应力热点定位与第 5 章权威汇总综合
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.ch5_closing_diagnostics --config project_config_ch5_rt_ase.json --top-k 20
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -m Nastran.ch5_rt_ase.ch5_synthesis --config project_config_ch5_rt_ase.json
D:/anaconda3/envs/pyNastran/python.exe -X utf8 -B -W error::UserWarning tests/run_tests.py --all -k ch5_rt_ase -v
```

## 10. M6 对称化收口流水线、RFA 历史缓存规则与集群配置优先级

`Nastran.ch5_rt_ase.m6_symmetric_pipeline` 承接冻结的 `m4_morph_coopt` 构型几何，在独立输出目录 `output/MA37B_RT_Ch5_ASE/m6_symmetric_c5_closing/` 下执行 $y = 0$ 镜像对称化、高超声速非定常活塞力矩标定、`sub7` 分片 GAF/MS-RFA/PKS 验收与双节点（`6002`、`3389`）调度；不提供无参数交互菜单，正常完成退出码为 0，参数非法或验收未通过返回非零退出码。

### 10.1 `m6_symmetric_pipeline` 命令行参数

| 参数 | 类型与默认值 | 作用、适用范围与组合约束 |
| :--- | :--- | :--- |
| `--config PATH` | 路径，默认根目录 `project_config_ch5_rt_ase.json` | 单值；指定五工况、阵风、模态与 `solver_enabled` 配置。相对路径按当前工作目录解析。 |
| `--stage STAGE` | 必填单值枚举 | 可选：`prepare`、`submit-struct`、`collect-struct`、`postprocess-struct`、`piston-fit`、`rebuild-aero`、`prepare-gaf`、`submit-gaf`、`collect-gaf`、`assemble-fit-pk`、`submit-pk`、`collect-finish-pk`。 |
| `--shape NAME` | 可重复枚举，省略时取全部 6 构型 | 可选：`PF_D_star`、`PM_D_star_Ma0p6`、`PM_D_star_Ma1p4`、`PM_D_star_Ma4p0`、`PM_D_star_Ma8p0`、`PM_D_star_Ma12p0`。`piston-fit` 要求所选构型至少含一个 $\mathrm{Ma} \ge 8$ 目标，低中马赫阶段（`prepare-gaf`、`submit-gaf`、`collect-gaf`、`assemble-fit-pk`、`submit-pk`、`collect-finish-pk`）要求至少含一个 $\mathrm{Ma} \le 4$ 目标，空目标集合直接报错拒绝。指定子集时任务清单与阶段摘要分别写入 `*_partial_tasks.json` / `*_partial.json`（标记 `scope="PARTIAL"`），不会覆盖全量 6 构型的 `gaf_all_tasks.json`（168 分片）、`pk_all_tasks.json`（6 算例）与综合验收摘要。 |
| `--run` | 布尔开关，默认关闭 | 显式远端求解/执行授权，须同时满足配置 `solver_enabled=true`。必填阶段：`submit-struct`、`submit-gaf`、`submit-pk`，以及 `prepare` 阶段在本地 `hardware_rigid_reference.json` 缺失或与当前硬件质量/质心/惯量/变构参数不一致而需触发远端 `6002` MATLAB 生成参考模型时。本地已有全部有效参考文件时，`prepare` 不带 `--run` 即可离线完成；回收与本地后处理阶段无需 `--run`。 |
| `--refit` | 布尔开关，默认关闭 | 仅对 `assemble-fit-pk` 生效。默认关闭时严格保护既有 RFA 产物（`rfa_holdout_validation.json`、`rfa_final_validation.json`、`ms_holdout_selected.npz`、`validated_*.mat`）：若检测到 GAF/模态不一致或 RFA 缓存不可复用且未传 `--refit`，程序直接报错并保留原文件不删除；仅在显式传入 `--refit`（或目录尚无 RFA 产物）时才清理旧拟合文件并重拟合。 |
| `-h` / `--help` | 帮助开关 | 打印完整命令行帮助并退出 0，不读写任何算例目录。 |

```powershell
$py = 'D:/anaconda3/envs/pyNastran/python.exe'
# 仅检查 CLI 参数
& $py -B -m Nastran.ch5_rt_ase.m6_symmetric_pipeline --help
# 全量远端提交（需设置 MA37B_SSH_PASSWORD 且配置 solver_enabled=true）
& $py -B -m Nastran.ch5_rt_ase.m6_symmetric_pipeline --stage submit-gaf --run
# 单构型局部回收与组装（输出至 *_partial*.json，不覆盖全量清单；自动执行只读离线极点复核）
& $py -B -m Nastran.ch5_rt_ase.m6_symmetric_pipeline --stage collect-gaf --shape PM_D_star_Ma0p6
& $py -B -m Nastran.ch5_rt_ase.m6_symmetric_pipeline --stage assemble-fit-pk --shape PM_D_star_Ma0p6
# 显式授权重拟合单构型 RFA 模型
& $py -B -m Nastran.ch5_rt_ase.m6_symmetric_pipeline --stage assemble-fit-pk --shape PM_D_star_Ma0p6 --refit
```

### 10.2 RFA 缓存判定状态与历史缓存无损恢复流程

`Nastran.ch5_rt_ase.m2_fit.audit_rfa_cache_entry` 统一服务于 `fit_case`、`finalize_case`、`export_hybrid_packet`、`rfa_native_pk` 及 M2/M3/M4/M6 批处理入口，严格核对 `rfa_holdout_validation.json`（`HOLDOUT_PASS_PENDING_FINAL_BLIND` 且 `holdout_score` $\le 1.0$）、`rfa_final_validation.json`（`PASS`）、`ms_holdout_selected.npz` 与 JSON 布尔类型的 `training_msp_pass`：

- `PASS`：缓存文件齐全、留出与终盲一致通过，且已记录 JSON 布尔值 `training_msp_pass` 为 `true`，可直接复用。
- `VERIFIED_OFFLINE_PASS`：历史已通过终盲的 `gaf_*` 缓存（如 M2/M3/M4/M6 早期冻结的 137 组缓存）未在 JSON 中记录 `training_msp_pass`，但在传入 `config` 时由 `verify_rfa_training_msp_offline(config, directory)` 基于本地 `physical_gaf.npz` 与 `ms_holdout_selected.npz` 在内存中完成只读离线核验（训练样条参考根 120 步内严格收敛至 $\lvert\Delta p\rvert < 10^{-9}$、最小训练 $\mathrm{MAC} \ge 0.99$ 且离轴 `MS-p` 增长率/阻尼/符号全部达标）。该状态在保持磁盘历史文件零改动的前提下允许后续流程安全复用。
- `NEEDS_REVERIFY`：历史缓存缺少 `training_msp_pass` 且当前调用未提供离线核验所需的 `config` 或 `physical_gaf.npz`。单算例直接调用抛出 `RFACacheError` 阻断盲目复用；M2/M3/M4 批处理入口按单工况记录 `NEEDS_REVERIFY` 并继续汇总其余独立算例。恢复方式为传入完整 `config` 执行离线核验，或在确认需要更新模型时显式传入 `--refit`。
- `FAIL` / `MISSING`：文件缺失、留出与终盲状态矛盾、`training_msp_pass` 为 `false` 或非布尔类型、或离线极点核验未收敛/未达标，所有入口一律拒绝复用（单算例抛 `RFACacheError(status="CACHE_VALIDATION_FAIL")`，绝不回退读取旧留出记录）。

### 10.3 集群注册表与环境变量优先级

公共模块 `Nastran/rt_common/baseline.py` 与 `Nastran/rt_common/cluster.py` 统一管理跨章冻结路径与三节点（`6002`、`6001`、`3389`）连接配置，优先级从高到低如下：

1. **调用方显式参数与授权硬上限**：节点线程数始终受授权硬上限约束（`3389` $\le 64$、`6002` $\le 72$、`6001` $\le 56$，自定义配置仅可进一步收紧、不可突破）；第 5 章 Nastran 并行令牌缺省按 32 限流。M2–M4 单节点入口 `Nastran.ch5_rt_ase.remote_runner` 按 `project_config_ch5_rt_ase.json` 的 `remote` 段连接（其 `host_key_policy` 缺省沿用该入口既有 `'auto'`），而 M6 双节点 `dual_node_runner`、第 4 章 `ch4_remote` / `ch4_step9_aero_backsub` 及 `DOE_Calcu_process` RT Fluent 脚本统一读取节点注册表（未显式指定 `host_key_policy` 时采用注册表的 `default_host_key_policy="reject"`）。
2. **进程环境变量覆盖**：
   - `MA37B_CLUSTER_NODES_JSON`：覆盖默认节点注册表路径（默认根目录 `cluster_nodes.json`）。
   - `MA37B_HOST_<node>` / `MA37B_PORT_<node>` / `MA37B_USER_<node>` / `MA37B_SSH_USER`：逐节点或全局覆盖主机、端口与用户名。
   - `MA37B_REMOTE_MATLAB_WS`：覆盖 `6002` 节点远端 MATLAB 工作区路径（默认 `/home/panx/Documents/Nastran/workspace/AeroCtrlStruc`）。
   - `MA37B_SSH_PASSWORD`（次选 `CH4_SSH_PASSWORD`）：仅从进程环境读取 SSH 密码，不在任何配置文件或日志中持久化。
   - `MA37B_MAIN_REPO_ROOT`：隔离工作树下覆盖只读上游冻结真源根目录（未设置时，若当前工作树自身已含 `x_b_star_rt.json` 与 `chapter3_rt_adopted_morph_strategies.json` 则取当前工作树根，否则回退主仓库路径；当前工作树输出始终写入本地 `REPO_ROOT/output/`）。
   - `MA37B_MODEL_DESIGN_ROOT` / `MA37B_SCULPTOR_EXE`：覆盖外部气动/网格数据源根目录与 Sculptor 可执行文件路径。
3. **节点注册表默认值**：根目录 `cluster_nodes.json`。

