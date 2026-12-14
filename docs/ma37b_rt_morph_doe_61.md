# 冻结 RT Knee 的12区61构型变构计算

本任务采用 Stage-B 原生 Fluent 回代通过后的固定机身与硬件，在外翼上反、翼尖扭转、外翼后掠三维空间生成60个新构型，并只读复用零号冻结参考构型。优先完成15个 Fluent 构型的几何、锁定质量、参考攻角与外场网格，启动三节点计算，再完成本地全部低保真数据库。

## 物理输入与数据接口

冻结输入为 `output/MA37B_RT_Base_knee_backsubstitution/results_analysis/x_b_star_rt.json`，须同时满足 `freeze_status=ACCEPTED` 与 `native_backsubstitution_status=STAGE_B_FLUENT_R1_PASSED`。固定机身为 $x_g^*=(-529.2413116911972,11.28417323822065,-299.6594620526876)\ \mathrm{mm}$，结构厚度为 $x_s^0=[7,7,7,5]\ \mathrm{mm}$。质量和几何均读取冻结文件，脚本内的核对值用于拒绝输入漂移。

裸结构质量为31665.30723232659 kg，共同非结构质量4000 kg，安装位置为 BASIC $[8.55,0,0]\ \mathrm{m}$。结构来源为 `MA37B_RT_Base_Knee_Validation/Zero/structure/structure.bdf`。各新构型通过 `CombinedMap` 与 `FromFrozenMap` 映射既有材料坐标，采用参考逐单元质量与 `NSM=19103`，重新积分质心与惯量；逐单元写卡回读相对误差不得超过 $10^{-10}$，裸质量与冻结值之差小于 $10^{-6}\ \mathrm{kg}$。`ClosedSurfaceMargin` 检查翼、尾、舵内部结构，要求 `wing_tail_rudder_failed_samples=0`，继承机身失败样本不得恶化。惯量CSV沿用原表的惯性积约定，完整张量非对角项与惯性积符号相反。

三项变构参数如下；左右控制组同值，尾翼变构组保持零值。

| 参数及控制组 | 范围 | 单位 |
|:---|:---|:---|
| `m_wing_SF_deg`，`L_m_wing_SF_deg` / `R_m_wing_SF_deg` | $[-40,40]$ | deg |
| `m_wing_TW_deg`，`L_m_wing_TW_deg` / `R_m_wing_TW_deg` | $[-15,15]$ | deg |
| `m_wing_HL`，`L_m_wing_HL` / `R_m_wing_HL` | $[0,2500]$ | mm |

零号 `M00_ref` 为 $[0,0,0]$，只读复用 Knee 的结构、CBAERO、FastPanel和30例已收敛 Fluent。编号1至60使用 `generate_max37b_doe.latin_hypercube` 原算法，按上表维度顺序取60点，随机种子42。Fluent选点先将三维归一化到 $[0,1]^3$，从零号开始逐次最大化与已有选点的最小欧氏距离，同距取小编号；前11个新点为拟合、后4个为独立验证。加零号后共12个拟合与4个独立验证构型，选点记录见 `design_metadata.json`。

| $\mathrm{Ma}$ | 高度 / km | $n_z$ |
|---:|---:|---:|
| 0.6 | 5 | 1.0 |
| 1.4 | 13 | 1.0 |
| 4 | 29 | 1.0 |
| 8 | 44 | 0.89 |
| 12 | 52 | 0.75 |

每构型参考攻角按 $\bar q S_{\mathrm{ref}}C_L(\alpha_{\mathrm{ref}},0)=n_z(m_{\mathrm{bare}}+4000)g$ 求取。各气动力矩参考点为该构型实算裸结构质心，供后续按统一 Steiner 合成与三维力矩转移处理4000 kg质量布置。

每个新构型生成 `Zero, De_m15, De_p15, Da_p10, Dr_p15` 五套7407节点、14810三角面的表面网格。升降舵为 $\delta_e=-15^\circ,+15^\circ$；副翼为左 $+10^\circ$、右 $-10^\circ$；方向舵左右同为 $+15^\circ$。本地每构型5项Zero、20项Delta与1项亚声速FastPanel，共1560项新增原生项目。FastPanel只提供侧力、滚转、偏航侧滑增量，纵向系数沿用CBAERO。

Fluent每个新构型使用 `Zero, De_p15, Da_p10, Dr_p15` 四套外场网格，10 mm T-Rex、12壁面。逐份要求最小体积为正、表面面片一致性误差 $\le10^{-4}\ \mathrm{mm}$。标准六状态为 `REF, ALPHA_p5, BETA_p5, DE_p15, DA_p10, DR_p15`。每构型30例，新增450例与60份网格；加零号复用后为480例与80个构型工况组。

## 环境与完整命令行参数

入口为 `DOE_Calcu_process/run_ma37b_rt_morph_doe_61.py`。推荐解释器为 `D:/anaconda3/envs/pyNastran/python.exe`；本地依赖沿用仓库已安装的NumPy、SciPy、openpyxl、pyNastran与Paramiko。Sculptor、CBAERO与Pointwise路径复用现有原生工具检测配置，不由本入口新增路径参数。远端为Python 3.8或更新版本与Fluent 24.1。

所有选项均为命令行设置；无交互菜单。无位置参数时由argparse显示错误并返回2。省略 `--run` 只读取冻结文件、计算选点并打印计划，不建目录、不运行求解器、不连接网络。

| 参数 | 类型、默认值 | 作用、取值与前提 |
|:---|:---|:---|
| `stage` | 必填字符串，无默认值 | 单次一个阶段，取值见下表；不重复、不接受多值 |
| `--subset` | 单值字符串，`all60` | `fluent15` 为15个新Fluent点，`rest45` 为其余45点，`all60` 为全部新点；用于geometry/mass/zero/reference/delta/fastpanel；重复时取最后一次 |
| `--cbaero-workers` | 单值整数，8 | 1至16个独立CBAERO/FastPanel项目进程；重复时取最后一次 |
| `--structure-workers` | 单值整数，4 | 1至16个锁定结构映射进程；重复时取最后一次 |
| `--nodes` | 多值字符串，`3389 6001 6002` | 远端阶段节点筛选；空格分隔，可选3389、6001、6002；重复该选项时最后一组覆盖前面各组，最后一组内部节点不可重复 |
| `--run` | 布尔开关，关闭 | 执行所选阶段，包括会写汇总文件的只读提取/检查阶段；无参数值，重复开启的效果相同 |
| `-h`, `--help` | 布尔开关 | 显示实际解析器帮助并返回0 |

选项之间无互斥组；阶段不使用的资源/筛选选项不改变该阶段行为。`plan`记录完整61点与选点；`coefficients`、`check`始终针对全库；`fluent-prepare`始终准备全部15个新点；`fluent-merge`始终合并三节点新增结果及零号复用。CBAERO单项目超时固定3600 s，Sculptor和Pointwise单次超时固定600 s，未开放为命令行选项。

| 阶段 | 实际行为与依赖 |
|:---|:---|
| `plan` | 校验冻结文件，生成61点、15点选取与设计元数据 |
| `geometry` | 生成所选新构型五套表面；既有CAS核对日志和拓扑后复用 |
| `mass` | 映射冻结结构、锁定参考质量、核验包容，汇总已验收质量行 |
| `zero` | 几何和质量就绪后准备并运行所选构型Zero CBAERO |
| `reference` | 读取所选Zero原生结果，求五工况精确参考攻角 |
| `delta` | 表面、质量和参考攻角就绪后运行四种舵偏CBAERO |
| `fastpanel` | 参考攻角就绪后运行亚声速两侧滑状态并保留采用范围 |
| `coefficients` | 提取全部60个新构型系数，加零号只读数据，生成305行表 |
| `fluent-prepare` | 15个新点参考攻角就绪后生成60份外场网格、450份Journal并执行本地 `--all-mach --check` |
| `fluent-deploy` | 检查远端Python、路径、磁盘、目录归属，上传并核对SHA-256，执行远端检查，nohup启动watchdog |
| `fluent-status` | 读取所选节点watchdog、worker与进程状态，写本地状态JSON |
| `fluent-extract` | 远端按最新责任队列调用原生 `export_results`，使用共享清单锁与排他汇总写锁，仅下载汇总CSV/JSON到对应node目录；历史迁出项不进入导出，未完成工况保留实际状态和空系数字段 |
| `fluent-merge` | 核对新增三节点物理输入、载荷与系数，再合入零号30例/5组原生结果 |
| `check` | 校验本地61行质量、305行系数、完整工况、有限数值、质量守恒及全部包容状态 |

远端连接参数只读取Windows用户级环境变量（`HKCU/Environment`），忽略当前进程中的同名值。各节点支持 `MA37B_HOST_<node>`、`MA37B_USER_<node>`、`MA37B_PORT_<node>`；节点专用主机与用户优先于 `MA37B_NODE_HOST`、`MA37B_SSH_USER`，端口省略时采用3389、6001、6002。口令只读取 `MA37B_SSH_PASSWORD`，入口立即从当前进程环境移除，远端操作时仅在内存中传给Paramiko，不写入命令、脚本、清单或说明。没有口令CLI参数。

仓库根目录由脚本位置确定，所有输出根目录固定，不受当前工作目录影响。结构配置固定为仓库 `project_config_rudder_twist_7775.json`。几何源固定为 `ModelDesign/Aerodynamic_calculation/sculptor/MA37B_Base_New_RudderTwist`，只读使用。

## 三节点实际分配与求解设置

| 节点 | 新构型 | 例数 | 新网格 | worker与核数 | 预留核数 | Fluent路径 |
|:---|---:|---:|---:|:---|---:|:---|
| `3389` | 11 | 264 | 44 | 3个，各72核，90/90/84例 | 16 | `/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent` |
| `6001` | 5 | 120 | 20 | 1个，后续56路；保留当前90路限56CPU的单例 | 8 | `/ansys_inc/v241/fluent/bin/fluent` |
| `6002` | 3 | 66 | 12 | 1个，68核/66例 | 4 | `/opt/ansys/ansys_inc/v241/fluent/bin/fluent` |

2026-12-12实时核查时，原责任量为246/132/72例，3389的246例均已保存并退出；6001剩余14例未开始，6002剩余6例未开始。本次将6001队尾构型60的 $\mathrm{Ma}=8,12$ 两个六状态组，以及6002队尾构型43的 $\mathrm{Ma}=8$ 六状态组迁至3389的worker 0、1、2，共18例，形成上表264/120/66例分配。其余已保存、在途及待重试项保留原节点。3389所需8份网格与18份Journal已存在，本次逐份SHA-256核对26份输入后复用，远端264例/44份网格通过 `--all-mach --check`。每个构型/马赫数的六状态始终在同一worker，三节点并集为450例。

两个迁出节点的 `queue_handoff` 已持有12/6项迁出锁，旧worker自然完成当前队列、FMG重试及汇总后才释放并接续。保留迁出节点的历史工况清单供旧worker查找锁定项；`fluent-extract`按最新责任队列筛选导出，避免将历史迁出项的 `NOT_RUN` 混入合并输入。迁入节点清单保留原246例，再增补18例并连续重排 `index`，物理字段逐项保持一致。

耗时估计采用各节点近期分马赫数保存态均值；在途项使用实测步进速度及当前监控窗口推算，重试单列。6001的90路MPI仍受原56CPU亲和性约束，当前单例步进明显慢于历史完成均值，保留其自然结束，后续按56路启动。三个可迁移完整组已全部迁出；在途单例和重试耗时使三节点结束时差无法保证在一个单例量级，实际采样及预计时间见 `results_analysis/server_launch_summary.json` 与 `server_status_report.md`。

`node_split_manifest.json`保存实际队列，已有清单在`fluent-prepare`中保留并校验。新目录无清单时初始按9/3/3个整构型分配270/90/90例。三节点使用同一远端目录 `/home/panx/Documents/MA37B_RT_Morph_DOE_Fluent_5Mach_6states`。

12月11日的分配切换由`run_ma37b_rt_node_worker.py`在3389持有114个迁出工况的排他锁，再原子替换两节点清单；旧worker保持当前求解并跳过迁出项，覆盖首轮、FMG重试和汇总全过程。接续进程按PID及进程启动标识等待旧worker自然结束，再按当前清单启动worker。12月12日实测6001的42例已接续，`handoff_6001.json`为`RELAUNCHED`；3389原迁出锁在旧worker退出前继续保留。该次历史责任量为246/132/72例；本次以清单264/120/66例为准。

## 平滑接续与保存结果复用

12月12日早先提核前，6001的其他任务与系统负载实测约4.8核，90核启动前复核约4.5核。随后另一用户30路Fluent转为活跃，其他实占升到约22.4核，且存在4路ANSYS进程。按其他任务的并行预算将本任务后续设为56核；本次预留8核，入口默认值、清单校验上限与watchdog同步采用56核/预留8核。已启动的90路单例保留迭代，其所属101个进程的CPU亲和性限制为56个逻辑CPU，下一例自动读取56路设置。CPU集合与复核结果写入`server_launch_summary.json`的`core_change`；未来增核需重新核查其他任务预算并同步调整入口及亲和性。3389和6002保持三路72核与一路68核，原采样其他占用分别约2.2核和0.2核。

三节点实际运行脚本的`settings`只包含迭代上限、最少迭代步、窗口、容差、检查步距、TUI版本和求解配置，`nproc`只决定Fluent的并行启动参数。提高核数不改变保存结果的兼容判定，物理参数与收敛参数仍由原校验严格核对。已有`MONITOR_CONVERGED`及`ITERATION_LIMIT_SAVED`结果继续复用；FMG关闭重试针对worker启动时尚未保存、且首轮结束后满足原重试条件的算例。`fresh`包含既有失败项；即使其保存了检查点、首轮 `--retry-failed` 保留现场，尾部 `--fmg off --rerun` 仍会归档重试。重启前已有的保存态由 `fresh` 排除，保留原收敛状态；本次6002的构型19/马赫数1.4/`ALPHA_p5`失败项与构型43/马赫数1.4/`BETA_p5`新限步项仍由原worker处理。离线回归专门验证失败项接续后的两阶段重试以及既有保存态不重算。

对已缓存旧核数的worker，接续函数先持有本节点除当前在途项外的工况锁，使旧worker在单例自然结束后跳过后续派发并正常退出。新worker在启动门锁处等待，兼容3389原迁出接续进程；释放门锁前再次采样CPU，目标核数与其他实际占用之和超过总核数时等待容量恢复。该过程不向Fluent发送终止信号。

`core_resize_<node>.json`记录`DRAINING`、`WAITING_CAPACITY`、`READY`、`RELAUNCHED`或`HANDOFF_DELEGATED`；同名日志记录接续异常，`.core_resize_<node>.lock`为启动门锁。新版worker逐例读取清单中的`nproc`，下一例自动采用最新值。已完成节点、仅剩一个在途收尾算例的节点直接保持现状。

实时进度按原生进程工作目录与监控文件确认在途项，工况锁用于核验派发与门控；接续器锁住的排队项不计为在途。保存态、失败和未运行项分别统计，历史失败重试目录保留为原尝试记录。实测速率使用保存时间统计最近一小时完成量，并给出各马赫数单例耗时。未启动项按分马赫数耗时和核数比例推算，例如$t_{\mathrm{new}}\approx t_{\mathrm{old}}n_{\mathrm{old}}/n_{\mathrm{new}}$；6001受限在途单例结合最新步进速率及同马赫数历史平均步数修正，形成新核数完成样本后再用实际耗时校准。

6002实测为Python 3.8.10、72核，`/ansys_inc`指向`/opt/ansys/ansys_inc`。其本地许可证服务未运行，本批使用6001现有浮动许可证`1055@192.168.110.5`；6002清单的`license_server`由watchdog设置到原生`ANSYSLMD_LICENSE_FILE`。6001许可证服务和节点间网络是6002运行的依赖。首次许可证失败均无数值迭代，既有`--retry-failed`保留失败记录后自动重试。

watchdog按CPU、归一化load与预计空闲核数逐路启动worker。首路连续两次低于50%负载，后续仍须满足本路核数加预留核数。`watch_and_launch_fluent.py`完整参数如下；无参数显示缺少必填参数并返回2，无交互菜单，无互斥组，重复单值选项取最后一次。

| 参数 | 类型、默认值 | 作用、范围与前提 |
|:---|:---|:---|
| `--node` | 必填字符串 | `3389`、`6001`、`6002`，读取同目录清单 |
| `--threshold` | 浮点数，50 | 首路CPU与load的百分比门槛，$0<\mathrm{threshold}\le100$，两项均严格低于门槛 |
| `--interval` | 浮点数，60 s | 不满足启动条件时的采样周期，有限正数 |
| `--sample-sec` | 浮点数，10 s | `/proc/stat`采样时长，有限正数 |
| `--consecutive` | 整数，2 | 连续满足条件次数，至少1 |
| `--reserve-cores` | 浮点数，省略按节点16/8/4核 | 预留空闲核数，有限非负数 |
| `--stagger-sec` | 浮点数，90 s | 同节点多路启动间隔，有限正数 |
| `-h`, `--help` | 开关 | 显示帮助并返回0 |

`run_ma37b_rt_node_worker.py`仅有必填`--node`（上述三节点）、`--worker`（整数，须存在于清单；3389为0/1/2，其余为0），以及`-h`/`--help`；重复单值取最后一次，无互斥组或交互菜单。核数读取清单的`nproc`。`FLUENT_BIN`和PATH由watchdog设置，口令环境变量在子进程中移除。远端脚本均以自身所在目录为相对路径基准。

每例固定 `min_iterations=800, iterations=3000, window=200, tol=1e-4, check_every=50, gui=off, tui_version=24.1`。首轮未收敛或发散按既有worker规则关闭FMG重试一次，保留首轮结果与重试标记。运行包内 `run_fluent_batch.py` 提供原生运行/提取/恢复能力，本入口将其统一用于队列管理。

## 执行顺序与断点恢复

以下为PowerShell可直接执行的命令；每阶段成功后再执行依赖阶段。

```powershell
$py = 'D:/anaconda3/envs/pyNastran/python.exe'
$tool = 'DOE_Calcu_process/run_ma37b_rt_morph_doe_61.py'
& $py -B -X utf8 $tool plan --run
& $py -B -X utf8 $tool geometry --subset fluent15 --run
& $py -B -X utf8 $tool mass --subset fluent15 --structure-workers 4 --run
& $py -B -X utf8 $tool zero --subset fluent15 --cbaero-workers 8 --run
& $py -B -X utf8 $tool reference --subset fluent15 --run
& $py -B -X utf8 $tool fluent-prepare --run
& $py -B -X utf8 $tool fluent-deploy --nodes 3389 6001 6002 --run
& $py -B -X utf8 $tool fluent-status --run
& $py -B -X utf8 $tool geometry --subset rest45 --run
& $py -B -X utf8 $tool mass --subset rest45 --structure-workers 4 --run
& $py -B -X utf8 $tool zero --subset rest45 --cbaero-workers 8 --run
& $py -B -X utf8 $tool reference --subset all60 --run
& $py -B -X utf8 $tool delta --subset all60 --cbaero-workers 8 --run
& $py -B -X utf8 $tool fastpanel --subset all60 --cbaero-workers 8 --run
& $py -B -X utf8 $tool coefficients --run
& $py -B -X utf8 $tool check --run
```

只检查、仅提取与合并示例；合并须等待新增450例全部形成可采用保存态。

```powershell
& $py -B -X utf8 $tool fluent-deploy --nodes 6001
& $py -B -X utf8 $tool fluent-extract --run
& $py -B -X utf8 $tool fluent-merge --run
```

本地结果位于 `MA37B_RT_Morph_DOE_61/results_analysis`，Fluent包、回传与服务器状态位于 `MA37B_RT_Morph_DOE_Fluent_5Mach_6states/results_analysis`。成功返回0；参数错误返回2；输入不符、求解或检查失败以异常非零退出，保留独立现场。再次执行同一阶段使用固定目录：通过的Sculptor、结构与CBAERO结果先核对再复用；已有不一致输入或未验收CBAERO现场停止并报告，不自动清理。Pointwise已存在网格重新验证后复用。远端非空目录须与本批节点清单一致，已有输入须通过SHA-256核验；watchdog和worker使用排他锁避免重复启动。Fluent失败重试由既有worker的一次FMG关闭策略控制；入口不提供任意强制覆盖或额外求解重试参数。

2026年12月12日，用户采用40号和60号 `Ma4/BETA_p5` 在3389各88线程独立重算的第3000步数据，停止后续重算。`fluent-merge --run` 在合并后自动复核并应用 `Ma4_BETA_stability_retry/results_analysis/adopted_results.json` 中已明确采用的两条记录，同时同步两组侧滑导数；未有采用文件时按原流程合并。对应数据保留限步保存状态，原节点提取表和原生流场保留为来源；总工况480条、模型80组，数值配置一致组78组、初始化一致组75组。两例配置、参数、验收及采用规则见 [独立重算说明](ma37b_ma4_beta_stability.md)。

离线回归使用临时目录与mock，不调用原生求解器或网络。

```powershell
& $py -B -X utf8 -m unittest tests.test_ma37b_rt_morph_doe_61 tests.test_ma37b_rt_knee_backsubstitution tests.test_ma37b_rt_base_fixed_opt -v
```
