# NSGA2_Knee 阶段 2A/2B 独立回代

本入口仅管理 Knee 的隔离目录，不修改原 DOE、Sculptor、Pointwise Glyph、已有 Python/MATLAB 源码或历史结果，也不调用 MSC Nastran。当前原生计算状态以 `output/MA37B_Base_knee_backsubstitution/results_analysis/analysis_summary.json` 为准。脚本存在或检查通过不表示原生计算完成。

## 固定输入、输出及环境

已实算物理几何固定为 `Lhead=-521.6359493701269 mm`、`Hbody=16.90827800412832 mm`、`Wbody=-321.7924703273953 mm`，原设计 `x_ns=7.8816379661041145 m`。Fluent本包独立使用数值构型编号61，不增加或覆盖原DOE的0～60号。其余翼/尾变构组为0。

2026-12-02本地刷新后，新版优化代表点从 `best_designs.csv` 与同目录 `kriging_4d_opt_results.mat` 的数值四维坐标独立核对；不再要求它等于旧物理几何。新版NSGA2_Knee为 `(-496.87880033458924, 5.443043079346488, -332.92305296362116) mm`，`x_ns=7.992612453666932 m`。SciPy不解码MATLAB string对象，仅按CSV唯一Knee的数值坐标核对MAT代表及87模型数；MATLAB再检查代表名和预测值。

2026-12-03本轮仅用本机MATLAB执行 `--stage evaluate --run --fluent-coefficients ... --manual-monitor-evidence CASE_ID=PATH --freeze --freeze-xns 7.35`，采用已实算物理几何及固定离散基准 `x_ns=7.350 m`；外部求解器及SSH调用均0。Ma0p6_ALPHA_p5手动关闭FMG重算的监控文件只读归档并独立核验，原始CSV不改。下面保留的几何、网格、服务器阶段说明属于此前流程，本轮不执行。

| 项目 | 实际路径或设置 |
|---|---|
| Python 主入口 | `DOE_Calcu_process/run_ma37b_knee_backsubstitution.py` |
| MATLAB 评价入口 | `matlab/rigid6dof/run_knee_backsubstitution_eval.m` |
| 推荐本地 Python | `D:\anaconda3\envs\pyNastran\python.exe`；需要 NumPy、SciPy、pyNastran、openpyxl 及项目已有依赖 |
| SSH 上传 Python | 本机已检查 `D:\anaconda3\python.exe` 有 Paramiko；`pyNastran` 环境当前没有 Paramiko。`server` 阶段使用前者，其余本地阶段使用前述 pyNastran 环境 |
| Sculptor | `D:\Program Files\Optimal Solutions Software\Sculptor-3.8\Sculptor.exe`；沿用已安装许可证，`SCULPTOR_EXE` 可覆盖已有查找逻辑；单几何超时 600 s |
| Sculptor 只读源 | `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\sculptor\MA37B_Base_New` |
| 几何/结构/CBAERO 隔离根目录 | `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MA37B_Base_Knee_Validation` |
| Fluent 本地包 | `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MA37B_Base_Knee_Fluent_5Mach_5states` |
| 回代输出根目录 | `E:\Project\PanxDissertation\AeroCtrlStruc\output\MA37B_Base_knee_backsubstitution` |
| 结构来源 | `MA37B_DOE_Base_New/MA37B_DOE_Base_New_0/structure/structure.bdf` 及对应 PID 角色；只映射结构输入，不继承求解结果 |
| 气动工况/设置来源 | 只读 `MA37B_DOE_Base_New/workflow_config.json` 中的 `flight_points`、`templates_by_mach`、`setup`；`FastPanel_reference/reference.stp` 提供同拓扑尾迹参考 |
| 冻结多保真模型 | `output/MA37B_Base_5Mach_multifidelity/results_analysis/fusion_models.mat`；通过原 `ma37b_predict_correction.m` 查询，不重新训练 |
| 87 模型 | 原优化 MAT 中的 `models`、`data`、`reference`；几何输入 mm；多保真回归几何输入 m |
| Pointwise | 已有 `prepare_ma37b_fluent_meshes.py`，默认 `D:\Program Files\Cadence\FidelityPointwise2023.2.2\win64\bin\tclsh.exe`；单份超时 360 s |
| CBAERO | 已有 `batch_max37b_cbaero.py`，默认安装 `D:\cbaero\CBAERO\cbaero605-cygwin`；`--solver-mode auto --resume --run`，单项目默认超时 3600 s |
| MATLAB | 优先 PATH 中 `matlab`，否则 `D:\Program Files\MATLAB\R2026b\bin\matlab.exe`；需 Control System Toolbox 的 `lqr/lyap/ss/allmargin` 等原 R1 依赖 |
| 远端 | `panx@10.181.116.53:3389`；仅写 `/home/panx/Documents/MA37B_Base_Knee_Fluent_5Mach_5states` |
| 实测远端 Python/Fluent | `/usr/bin/python3` 3.10.12；`/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent`，TUI 24.1。`server --run` 核对这两个本次实测路径后使用 |

根目录均由脚本位置推导，不受当前工作目录影响，不开放历史目录重定向。`--fluent-coefficients` 和 `--manual-monitor-evidence` 中PATH的相对路径均基于调用时工作目录。脚本子进程启用 `PYTHONDONTWRITEBYTECODE=1`；`TEMP/TMP`沿用调用环境或系统临时目录，不再指向Validation或正式results_analysis。evaluate只创建/更新本任务输出目录，不改写Validation和Fluent源数据或其说明。

Sculptor 优先继承 `optimalsol_LICENSE`，缺省读取 Windows 已配置同名变量；Pointwise 优先继承 `CDS_LIC_FILE`，缺省读取 Windows 原有环境。本入口不修改系统环境或许可证服务。CBAERO 子进程环境由现有兼容层构造。MATLAB PATH/工具箱沿用安装，评价临时增加多保真源目录并恢复 MATLAB 搜索路径。

## 主入口的完整参数

无参数没有交互菜单，`argparse` 显示错误并返回 2。所有阶段都需明确给出位置参数 `stage` 或选项 `--stage`，两种写法不能同时使用。

| 参数及别名 | 类型、作用 | 默认/范围与限制 |
|---|---|---|
| `stage` / `--stage STAGE` | 阶段选择，必填单值：`zero`、`fluent`、`server`、`remaining`、`evaluate`、`check` | 无默认；位置参数与选项二选一，下表说明每个阶段的实际行为 |
| `-h` / `--help` | 布尔，显示帮助 | 默认关闭；不写输出，不启动程序 |
| `--run` | 布尔，允许所选阶段的实际计算/传输 | 默认关闭；`check` 不接受。`zero/remaining` 启动 CBAERO；`fluent` 启动 Pointwise；`server` 上传并启动 Fluent；`evaluate` 启动 MATLAB。**省略此参数时 `zero/fluent/remaining` 仍会调用 Sculptor 准备必要几何** |
| `--fluent-coefficients PATH` | 单个 CSV 文件或目录；阶段 2B 的 15 系数输入 | 默认无，即阶段 2A；只用于 `evaluate`。目录须唯一包含一个 `*_model_coefficients.csv`，递归查找；不拼接多个分 Mach CSV |
| `--manual-monitor-evidence CASE_ID=PATH` | 可重复的字符串参数（`action='append'`）；手动关闭FMG重算并经 `--extract-only` 提取后，独立核验该case_id的六分量监控 `.out` | 默认空列表 `[]`，不读取额外监控文件；仅用于 `evaluate`，必须提供 `--fluent-coefficients` 及同前缀完整25例伴随明细。每个ID仅一次且须唯一对应manifest/明细中的工况；每次参数只接受一个 `CASE_ID=PATH`，多工况须重复选项，不用逗号或多值列表；无别名。PATH可含空格或等号，含空格时整体加引号 |
| `--freeze` | 布尔，在阶段 2B 生成 `x_b_star.json` | 默认关闭；必须同时给出 `--fluent-coefficients` 和 `--freeze-xns`。准备阶段仅写请求，`evaluate --run` 才执行最终采用检查 |
| `--freeze-xns X` | 单个有限正浮点数，最终采用的非结构质量 BASIC x，单位 m | 无默认；必须与 `--freeze` 同用。MATLAB要求匹配本轮已评估档位且该Native Fluent行通过全部既有判据；任意未评估位置不得冻结。不自动选择位置，不进行新优化 |
| `--ssh-password-stdin` | 布尔，`server` 从 stdin 读取一行密码 | 默认关闭，即终端 `getpass` 隐藏输入；仅用于 `server`。不从环境或命令行密码参数读取，不生成 ASKPASS 文件 |

除 `--manual-monitor-evidence` 可重复累加外，其余选项均为单值或布尔开关；阶段选择为单值。没有未列出的核数、网格、材料、求解容差、气体模型或控制器整定选项。

| 阶段 | 不带 `--run` | 带 `--run` |
|---|---|---|
| `check` | 只读检查优化CSV与MAT中唯一数值代表、87模型数，返回旧实算几何、新代表、几何差及评价位置；不写状态 | 参数错误 |
| `zero` | Sculptor 零舵偏几何、CAS→米制 MSH、结构映射/质量与五个 CBAERO 项目准备 | 同前并串行求解/原生验收五项目共93工况，提取五个 `alpha_ref` |
| `fluent` | 依赖五个精确 `alpha_ref`，运行 Sculptor 三种舵偏几何；写工况表、manifest 和包内独立启动器；列出 Pointwise 计划 | 同前并生成/完整回读三份体网格、写25份 `prepared_journals/*.jou`、本地 `--all-mach --check` |
| `server` | SSH认证后只读检查环境，并在本地写脱敏环境记录；不创建远端任务目录 | 先检查本地网格/25例；上传到空的目标目录，核对文件数、三网格传输完整性，远端 `--check`，nohup启动并25秒后抽查，不等待25例完成 |
| `remaining` | 复核/生成三种舵偏几何，准备15个舵偏项目和一个Fast Panel项目 | 求解/验收上述16项目；回读零舵偏与舵偏原生结果，输出本构型15系数工作簿与CSV |
| `evaluate` | 核实原生工作簿、优化MAT/CSV及可选Fluent CSV/伴随明细，写导入诊断和 `evaluation_request.json` | 同前并调用MATLAB，在旧实算几何查询新版模型；评价全部位置，与新版收敛Ma12的0号/55号作同口径对比；按显式冻结参数决定是否执行采用检查 |

几何复用要求 CAS、正常结束日志、DEF 及拓扑一致。仅对**本任务**未生成CAS且日志明确为 `License Error:` 的失败，将日志保留为固定名 `*.license_failure.log` 后允许重试；其它不完整现场拒绝覆盖。结构已存在时核对候选参数与表面误差；CBAERO由 `--resume` 重新验收成功结果，不因为文件存在就判通过，失败现场保留。Pointwise已存在网格按原日志完整回读验收，不自动替换不同输入。

远端目标目录非空时 `server --run` 停止，以免覆盖正在运行或来源不同的包。上传失败会保留现场，需检查该指定目录后恢复；没有自动清空目录或重复启动。服务器密码只经隐藏输入或stdin管道进入认证，不记录到文件、日志、JSON或启动命令。禁止将密码拼入 PowerShell/bash 命令。

退出码：成功为0；主入口执行异常为1并写失败原因；参数错误为2；帮助为0。原生程序的退出码及独立验收仍须分别检查。主入口更新本任务的状态与说明，不清理历史目录。`check`、帮助及参数错误不更新运行状态。

## 可直接使用的阶段 2A 命令

从仓库根目录执行以下 PowerShell 命令。按顺序运行，服务器正常启动后立即做 `remaining`，无需等待远端25例结束。

```powershell
$pyKnee = 'D:\anaconda3\envs\pyNastran\python.exe'
$kneeEntry = 'DOE_Calcu_process\run_ma37b_knee_backsubstitution.py'
& $pyKnee -B -X utf8 $kneeEntry check
& $pyKnee -B -X utf8 $kneeEntry zero --run
& $pyKnee -B -X utf8 $kneeEntry fluent --run
& 'D:\anaconda3\python.exe' -B -X utf8 $kneeEntry server --run
& $pyKnee -B -X utf8 $kneeEntry remaining --run
& $pyKnee -B -X utf8 $kneeEntry evaluate --run
```

`server` 会提示隐藏输入密码。自动化时可以通过内存管道调用 `server --ssh-password-stdin --run`；此文档不提供把密码写入命令历史或临时文件的示例。

`candidate_from_mat.json`由evaluate在SciPy读MAT、与CSV数值核对后更新，包含新版四维 `x`、87模型数、旧物理几何及几何差；MATLAB评价随后再次原生load核对。它不是check的输入，不应手工替代优化MAT/CSV。

仅检查/准备的组合如下；注意前三个准备阶段会运行 Sculptor。

```powershell
& $pyKnee -B -X utf8 $kneeEntry zero
& $pyKnee -B -X utf8 $kneeEntry fluent
& 'D:\anaconda3\python.exe' -B -X utf8 $kneeEntry server
& $pyKnee -B -X utf8 $kneeEntry evaluate
```

## 独立 Fluent 包的全部参数

包内只对 `run_fluent_batch.py` 修改工程名与受检查的网格父目录两处字符串，其余物理设置保持源版本；`fluent_case.jou.in` 与集群启动器保持一致。包括 HSN、Ma12五个solution limits、Fluent21.1 `rp-var-object` FMG兼容块、六分量逐步输出和保存时复核。`mesh_path`仍验证相对路径、几何状态、文件名和目录边界。

固定飞行点为 `(Ma,H_km,n_z)=(0.6,5,1),(1.4,13,1),(4,29,1),(8,44,0.89),(12,52,0.75)`；三份共用网格为 `Zero/De_p15/Da_p10`，五状态为 `REF/ALPHA_p5/BETA_p5/DE_p15/DA_p10`。Flow Type为0.6/subsonic、1.4/supersonic、4/8/12/hypersonic。源CAS和体网格坐标mm，Fluent读取后只缩放0.001一次。参考量、CG为m制本构型精确值。

直接运行包内 `bash ./run_fluent_batch.sh`，有TTY时提供原四项菜单：全部Ma计算、指定Ma计算、全部Ma提取、指定Ma提取。指定Ma菜单接受空格或逗号分隔；菜单没有全部参数设置。无TTY且无参数返回2。给出任何CLI参数即不进入菜单；Python脚本无参数默认全部Ma计算。

| 参数及别名 | 类型与默认值 | 范围、互斥及行为 |
|---|---|---|
| `-h/--help` | 帮助 | 不求解 |
| `--all-mach` | 布尔，默认选择全部5Ma | 与 `--mach` 互斥 |
| `--mach M [M ...]` | 浮点多值 | 可选0.6/1.4/4/8/12，不是独立Mach/高度自由组合 |
| `-n/--nproc N` | 正整数，默认8核 | 本任务server入口显式传88；每次一个算例占用N核，25例串行 |
| `--gui on/off` | 默认on | Linux无DISPLAY需off；本任务为off |
| `--plot-coefficients on/off` | 默认off | 仅gui on生效 |
| `--plot-every N` | 正整数，默认20步 | 仅控制图刷新，不改文件输出或停止判据 |
| `--monitor-coefficients top3/all/off` | 默认top3 | 仅终端显示范围；停止始终使用全部六分量 |
| `--monitor-every N` | 正整数，默认50步 | 终端显示间隔，不改停止检查间隔 |
| `--case ID` | 字符串，可重复 | 与Mach及序号范围取交集；必须为本清单工况 |
| `--start N` / `--end N` | 整数，默认1/25 | 含两端；满足1≤start≤end≤25 |
| `--retry-failed` | 布尔，默认关闭 | 只归档重试无有效保存流场/检查点的FAILED或INTERRUPTED；与rerun互斥 |
| `--iterations N` | 正整数，默认2000 | 单工况上限；与window/min满足下述顺序 |
| `--min-iterations N` | 默认1000步 | 最早允许监控停止的迭代号 |
| `--window N` | 默认200步 | 2≤window≤min-iterations≤iterations，要求完整连续窗口 |
| `--tol X` | 正有限数，默认2e-5 | 六个无量纲系数窗口max−min的绝对上限；本任务server显式为1e-4 |
| `--check-every N` | 正整数，默认50步 | 外部收敛判断间隔；Fluent连续迭代 |
| `--idle-timeout N` | 正整数，默认900 s | 原生输出无更新超时 |
| `--tui-version XX.X` | 默认24.1 | 格式如21.1/24.1；只设TUI兼容，不替代FLUENT_BIN |
| `--check` | 布尔 | 生成检查所有所选journal，核查网格存在，退出；不启动Fluent |
| `--extract-only` | 布尔 | 仅从已有当前算例目录提取；不读取归档当新结果 |
| `--recover-checkpoint` | 布尔 | 核对现存检查点并恢复结果/提取，不从网格重新求解 |
| `--rerun` | 布尔 | 必须用可重复 `--case` 明确范围；先归档当前目录再重算；与retry-failed互斥 |
| `--cluster-worker` | 布尔，内部入口 | 必须显式case；不能与check/extract-only/recover-checkpoint同用，不写公共汇总 |

`check/extract-only/recover-checkpoint/rerun` 四者互斥。除 `--case` 可重复、`--mach`支持一次传多个值外，其余均为单值。脚本不开放湍流模型、材料、FMG、HSN、solution limits等物理参数；它们固定继承源代码和journal。

环境变量：`PYTHON_BIN` 由shell包装器选择Python，默认 `python3`；`FLUENT_BIN` 默认从PATH找 `fluent`，本轮显式为实测v241路径；`DISPLAY`决定gui on可用性；`TMPDIR`在本轮nohup设为包内tmp。包的ROOT为启动器自身所在目录；manifest、journal模板、网格相对路径均相对ROOT。实际求解子目录为 `MA37B_Base_Knee/<variant>/H...km_Ma.../<state>`，不是 `prepared_journals`。

本轮远端启动命令如下，脚本在目标目录内先创建tmp，然后执行；启动命令不含密码。

```bash
nohup env PYTHON_BIN=/usr/bin/python3 FLUENT_BIN=/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent TMPDIR=/home/panx/Documents/MA37B_Base_Knee_Fluent_5Mach_5states/tmp bash ./run_fluent_batch.sh --all-mach -n 88 --tol 1e-4 --gui off --tui-version 24.1 < /dev/null > nohup_fluent_knee.log 2>&1 & echo $!
```

包内常用命令，均从包根目录执行：

```bash
PYTHON_BIN=/usr/bin/python3 bash ./run_fluent_batch.sh --all-mach --check
PYTHON_BIN=/usr/bin/python3 bash ./run_fluent_batch.sh --mach 4 --check
PYTHON_BIN=/usr/bin/python3 bash ./run_fluent_batch.sh --all-mach --extract-only
PYTHON_BIN=/usr/bin/python3 bash ./run_fluent_batch.sh --mach 12 --retry-failed -n 88 --tol 1e-4 --gui off --tui-version 24.1
PYTHON_BIN=/usr/bin/python3 bash ./run_fluent_batch.sh --mach 4 --case MA37B_Fluent_61_Ma4_REF --rerun -n 88 --tol 1e-4 --gui off --tui-version 24.1
```

保存结果状态分别为 `MONITOR_CONVERGED`、`ITERATION_LIMIT_SAVED`，其余可能为 `FAILED/INTERRUPTED/NOT_RUN`。达到上限保存不等于满足监控阈值；最终保存后的完整窗口仍重查。批处理遇单例失败保留现场并继续，其退出码非0；`--check`缺网格返回非0。结果文件包括 `fluent.log/trn`、`forces_moments.out`、`solution.cas/dat`、`case_result.json`；结果按原脚本一致性规则复用，指定重算/失败重试归档到其父目录 `results_analysis/solver_attempts`。

集群脚本 `run_fluent_cluster.sh/.py` 保留上述批处理参数，gui默认off；另有下列参数。无参数显示帮助，没有交互菜单。本轮单机88核任务不用集群入口。

| 额外参数 | 默认与行为 |
|---|---|
| `--nodes NODE [NODE ...]` | 需明确节点，可逗号/空格分隔；禁止重复，不自动改变别名 |
| `--launch ssh/manual` | 默认ssh；manual只打印每节点命令 |
| `--output summary/stream` | 默认summary；两者均保留每节点日志，stream实时交错显示全文 |
| `--dry-run` | 默认关闭；只检查/分配/打印，不SSH、不求解、不提取 |
| `--worker-node NODE` | 手动终端内部参数，运行共同nodes列表中此节点份额；不提取 |
| `--remote-dir PATH` | 默认本脚本目录；Linux共享目录绝对路径 |
| `--remote-python PATH` | 默认当前控制器Python绝对路径；必须存在于节点，不接受附加参数 |
| `--fluent-bin PATH` | 默认节点自身FLUENT_BIN/PATH；指定则传给节点 |

每个节点内部串行，节点间并行；N个节点各n核会占N×n核。共享manifest锁与逐工况锁避免冲突，worker不写公共汇总；结束后普通extract-only统一提取。节点日志位于 `results_analysis/cluster_logs/...`。完整原有细则随包复制为 `运行说明.md` 与 `集群运行说明.md`，本包目录与工程名按本说明使用。

## MATLAB 评价、误差口径与阶段 2B

`run_knee_backsubstitution_eval(requestFile)`可传一个JSON路径；省略时读取固定 `output/MA37B_Base_knee_backsubstitution/evaluation_request.json`。Python入口生成该JSON，不需要手写。

| 请求字段 | 类型、单位、默认与前置条件 |
|---|---|
| `native_workbook` | 必填文件路径，包含本任务已验收的五行“模型系数”；不是历史0号/55号或代理表 |
| `mass_json` | 必填精确映射结构质量JSON；kg、BASIC CG/m、原pyNastran质心惯量/kg·m² |
| `fluent_coefficients` | 字符串路径；阶段2A为空，阶段2B为通过Python身份/完整性检查的单个CSV；MATLAB再次检查构型、Ma、质量、攻角及五状态保存状态 |
| `freeze_xns_m` | 空数组 `[]` 为不采用；否则须为本次评估位置之一，且必须有Native Fluent并满足全部既有判据。仅输出采用文件，不修改全局配置、历史模型或PROJECT_STATE |
| `physical_geometry_mm` | evaluate写入固定已实算三维几何；MATLAB必须与原生工作簿及固定物理几何一致，不跟随新代表点迁移 |
| `x_ns_m` | evaluate写入评价档位；固定含7.350、7.8816379661041145 m，新版最优x_ns与两者均差超过1e-4 m时加入第三档。MATLAB独立重建并核对该数组；不是新CLI选项 |

结构惯性积按原 `base_structure_inertia_from_json.m` 转为BASIC张量，再映射FRD。非结构质量固定4000 kg，放在给定x、裸结构自身y/z处，使用原Steiner和力矩迁移函数。全部位置分别按旧物理几何的精确结构+新版固定融合、同点87代理、原生Fluent0号/55号评价；阶段2B再加该物理几何Native Fluent。本轮三档为7.350、7.8816379661041145、7.992612453666932 m，共5来源×3位置×5工况=75个工况、150次姿态试验。工况、权重、作动器、时间窗、dt、命令、R1默认Bryson LQI与原配置一致，不新增整定搜索。

结构表包括质量、三维CG、三参考量和六个FRD惯量分量的绝对/相对误差。气动表包含75项（5Ma×15），代理常数项先从原优化共同攻角换算到本构型精确alpha_ref，再统一CG、Sref/Cref/Bref以比较。代理自身6DOF评价保留其预测结构、CG和参考量。相对误差分母为精确结构量或冻结修正量；绝对值小于1e-12时输出NaN并保留绝对误差，不给近零量编造百分比。

主载荷n_z下报告K_A、峰值配平舵偏、静裕度、LCDP、Cn_beta_dynamic；严格1g下报告R1的J_C、sigma_max、各通道GM/PM、非线性舵角/速率/侧滑峰值、饱和和有界状态。0号/55号原生Fluent对照重新按相同全部位置和相同规则评价，不能把原BH1指标混入本位置比较；其Ma12来自本轮刷新后的原生Fluent列。K_A分母沿用新版优化MAT的共同reference，不把该不可行参考当作已通过约束的设计。

CBAERO与Fluent原来就使用不同差分：前者攻角为分段风轴插值后旋转的局部导数、升降舵为±15°中心割线；后者为alpha+5°、De+15°单边割线。β除Ma0.6外分别为0→2°和0→5°。保留这套冻结模型的实际口径，误差含方法及差分定义差异，不额外重算导数。

Fluent25例完成后先在远端执行全部Ma的 `--extract-only`，将提取CSV（或仅含这一模型CSV的回传目录）拉回本地本任务隔离根目录，再执行：

```powershell
& $pyKnee -B -X utf8 $kneeEntry evaluate --run --fluent-coefficients 'E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MA37B_Base_Knee_Fluent_5Mach_5states\returned_results'
& $pyKnee -B -X utf8 $kneeEntry evaluate --run --fluent-coefficients 'E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MA37B_Base_Knee_Fluent_5Mach_5states\returned_results' --freeze --freeze-xns 7.35
```

CSV必须五Mach各一行，完整五状态，旧物理几何参数、构型61、质量、载荷因子、alpha_ref和Flow Type一致，15项有限，solver_profile一致。自动检查同目录同名前缀的 `*_coefficients.csv`（若存在）：必须一一覆盖25个Mach/状态，身份、状态一致，窗口范围、缩放残差、CFL等诊断有限。缺少伴随明细时记NOT_PRESENT，不假设已读远端原生流场；有明细而缺项、重复、状态冲突或诊断非有限时拒绝导入。

`fluent_import_validation.json`含 `convergence_warnings`，逐项保留所有ITERATION_LIMIT_SAVED的case_id、Mach/状态、max_coefficient_range、max_scaled_residual、min/max_courant及iteration。允许上限保存且不筛除或降权；本轮原始计数仍为23例MONITOR_CONVERGED、2例ITERATION_LIMIT_SAVED，导入状态维持PASS_WITH_CONVERGENCE_WARNINGS。Ma0p6_ALPHA_p5的902.34、max_scaled_residual=1.0045、min_courant≈0.007487为用户已说明的旧FMG脚本case_result.json残留；手动关闭FMG重算的实际最后200步系数最大峰峰值约1.36e-5，末步六分量与CSV完全一致。手动运行未生成脚本残差日志，不做残差数值推断。Ma1p4_ALPHA_p5范围约1.60e-4的轻微告警及原status保持。

手动监控核验复用 `ma37b_fluent_multimach.py` 的 `.out` 表头解析器，按manifest的 `(qS,qS,qS,qSB,qSC,qSB)` 将FRD力/力矩无量纲化，顺序为CX/CY/CZ/Cl/Cm/Cn。要求完整连续迭代 `1..iteration`、所有六分量有限、末步等于伴随CSV的iteration，且六分量与 `FX_FRD_N..MZ_FRD_Nm` 一致（`rel_tol=1e-12, abs_tol=1e-9`，力N、力矩N·m）。为计算完整1000步窗口，伴随CSV的iteration须为至少1000的整数。JSON的 `manual_monitor_evidence` 列表记录证据路径、连续性、末步匹配、最后200/1000步最大系数峰峰值、200步六分量各自峰峰值、末步减200步均值的物理量及系数差、1e-4窗口目标判断，以及原status/旧诊断与缺失残差日志的说明。窗口阈值判断单列，不改写原CSV状态或既有采用判据。

指定证据后，格式错误、重复/未知ID、缺少或不匹配的伴随明细、文件缺失、迭代不连续/不足、非有限值或末步力/力矩不匹配均抛出 `ValueError`，入口返回1并记录失败，不启动MATLAB；阶段或必需选项组合错误由argparse返回2。证据文件只读，脚本不自动复制、修改或删除原文件，也不自动修补CSV/case_result.json；先将用户文件只读复制到本任务results_analysis，再用参数引用归档文件。没有额外环境变量、配置覆盖或自动文件搜索。省略参数只执行原有CSV检查，不推定已核验手动监控。

本轮常用命令如下（从仓库根目录执行；第一条只核验并准备请求，不运行MATLAB；第二条实际本地评价并冻结）：

```powershell
$kneeCsv = 'E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MA37B_Base_Knee_Fluent_5Mach_5states\results_analysis\MA37B_Base_Knee_Fluent_5Mach_5states_Ma0p6_1p4_4_8_12_model_coefficients.csv'
$manualEvidence = 'MA37B_Fluent_61_Ma0p6_ALPHA_p5=output\MA37B_Base_knee_backsubstitution\results_analysis\manual_rerun_Ma0p6_ALPHA_p5_forces_moments.out'
& $pyKnee -B -X utf8 $kneeEntry --stage evaluate --fluent-coefficients $kneeCsv --manual-monitor-evidence $manualEvidence
& $pyKnee -B -X utf8 $kneeEntry --stage evaluate --run --fluent-coefficients $kneeCsv --manual-monitor-evidence $manualEvidence --freeze --freeze-xns 7.35
```

所有25例仍参与评价，证据参数只选择附加核验的监控文件，不缩小评价工况或重算差分。重复评价更新固定输出目录中的请求、导入核验、CSV/MAT、报告和说明；不建时间戳目录、不归档或清理来源。`--freeze` 成功后 `x_b_star.json.status=ADOPTED_DISCRETE_BASELINE`、`x_ns_m=7.35`，`freeze_status=FROZEN_AFTER_NATIVE_FLUENT_AND_EXISTING_CRITERIA`；不带冻结选项则本轮NOT_FROZEN，即使已有历史采用文件也不将其作为本轮冻结成功。没有单独“仅提取”或失败自动重试选项，修正证据/输入后重用同一evaluate命令；核数、GUI、迭代/停止等不属于本地评价可设置项。

最终采用需显式指定x，并通过原优化设计约束和R1稳定性、GM/PM、无饱和、有界要求；失败不生成新的x_b_star.json。未给定额外逐系数工程误差门槛，阶段2B报告逐项误差，不自行宣称满足某个百分比。`x_b_star.json`仅为本任务离散基准采用记录，不替换项目全局基准，不表示连续变构过渡或ASE可用域通过。

采用记录的 `conditions` 在MATLAB中为1×5结构体数组，JSON中为5个对象的数组；每个对象仅含标量字段 `height_km`（高度km）、`mach`、`load_factor`。列定义来自 `base_fixed_4d_data.m` 的 `data.env(:,1:3)`，依次为高度、马赫数、载荷因子；采用具名字段避免将该5×3矩阵直接传给 `writestruct`。MATLAB `readstruct` 与Python `json.load` 均按此具名数组读取。

## 产物与验收

Validation下的Zero含唯一结构BDF、质量JSON和五个原生CBAERO项目；三种舵偏各五项目；FastPanel一个两工况项目。其results_analysis保存alpha_ref、原生提取、15系数工作簿/CSV及文件说明。Fluent包保存三份外流场CAS、工况工作簿、manifest、25份准备journal及逐网格Pointwise日志/验收摘要。

回代results_analysis保存结构/气动误差、`sixdof_R1_by_condition.csv`、`sixdof_R1_group_comparison.csv`及MAT/摘要。阶段2B的 `aero_Fluent_validation.csv`完整75项，`optimization_geometry_shift.csv`给出旧实算设计/新版代表及四维差值，`optimization_prediction_comparison.csv`并列旧几何旧位置、旧几何新位置、新几何新位置的同模型预测性能。`knee_stage2b_freeze_report.md`完整嵌入这些表及五Mach原生Fluent对照，并按本轮freeze_status及x_b_star.json是否存在输出采用信息；`analysis_summary.json.stage2b`完成后为 `STAGE2B_VALIDATED_WITH_KNEE_NATIVE_FLUENT`。本轮归档 `manual_rerun_Ma0p6_ALPHA_p5_forces_moments.out`，JSON、报告、任务说明和文件说明一致登记FROZEN状态与x_b_star.json；未指定冻结则 `freeze_status=NOT_FROZEN`。

原阶段2A报告保留为历史，本次未重写。`server_launch.json`只作历史启动证据，明确不是当前进程状态，也不是25例完成证明；阶段2B采用本地导入明细状态。`verification.json`分别记录任务内测试、全仓回归、源保护及密码扫描，实际日志为 `python_unit_tests.log`、`python_repository_tests.log`和 `matlab_refresh_tests.log`。`任务说明.txt`与`文件说明.txt`按本轮状态更新。

隔离测试不调用Sculptor/CBAERO/Pointwise/SSH/Fluent：

```powershell
& $pyKnee -B -X utf8 -m unittest discover -s tests -p test_ma37b_knee_backsubstitution.py -v
```

MATLAB入口需checkcode。`tests/matlab/test_knee_backsubstitution.m`在tests下建立临时微型工程，复制只读模型，以0.02 s合成试验检查阶段2A/2B、旧几何与新代表点解耦、第三位置、FRD惯量及几何身份拒绝，结束删除临时工程；合成结果不作为物理回代结论。临时目录使用系统TEMP/TMP或tests目录，新测试不在正式results_analysis创建临时子目录；旧matlab_test_tmp如被占用则保留。本轮测试版本为MATLAB R2026b Update1。最终摘要分别记录本任务回归、全仓回归失败、密码扫描及受保护源文件核对；不以局部PASS覆盖全仓FAIL，不保存内容哈希台账。
