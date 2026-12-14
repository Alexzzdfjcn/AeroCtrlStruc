# 无动力 M00＋M09 精简配对 Fluent 验证包

本入口规划 **24 个新增点＋12 个历史只读复用点＝36 点**，仅使用 Ma 1.4／13 km 和 Ma 4／29 km。正式入口为 `DOE_Calcu_process/prepare_ma37b_unpowered_m09_fluent_validation.py`；固定独立包目录为：

```text
E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Unpowered_M09_Fluent_Validation
```

本轮只执行无参数准备。Sculptor、Pointwise、Fluent、CBAERO、MATLAB、MSC Nastran、SSH 实际调用数应全部为 0。源码提供的 `--run` 留待另行授权；本轮仅以 mock 验证该路径。`INPUTS_PREPARED` 不表示六个待生成外流场网格或24个新增 Fluent 计算已经完成。

## 1. 固定口径、来源与验证边界

- 冻结机身 `[Lhead,Hbody,Wbody] = [-521.6359493701269,16.90827800412832,-321.7924703273953] mm`，裸结构质量 `31535.26710577486 kg`。M00 变构参数为 `[0,0,0]`；M09 为 `[40°,2500 mm,30°]`。不更换采用的 `x_b*`。
- `T≡0`，没有推进或推力控制通道。非结构质量预算4000 kg、参考布置 `x_ns=7.35 m` 仅登记；气动计算仍使用各构型原生裸结构参考矩心。下游全机配平须另行合成质量／惯量并作三维矩转移，不能直接混加不同参考量的系数。
- `M00` 从 `MA37B_Base_Knee_Validation/results_analysis/alpha_reference.json` 读取；`M09` 从 `MA37B_Morph_9pt_Screening/M09_p40_2500_p30/alpha_reference.json` 读取各自 `Sref/Cref/Bref/cg_m/alpha_deg`。不将显示用小数代替原生数值。
- M00 `α_ref` 为 `3.063121083429576°`／`10.918559501382703°`；M09 为 `3.3984287467837766°`／`11.895358109318487°`，按 Ma 1.4／4 顺序。参考攻角来自既有升力平衡，并非本次 Fluent 联立无动力配平结果。
- 大气、速度、动压、载荷因子、Flow Type 逐项继承 `MA37B_Base_Knee_Fluent_5Mach_5states/cases_manifest.json` 同 Ma 的 `REF`。同时核对 `alpha_reference` 的高度、质量、密度、声速和动压。Ma 1.4 为 `supersonic`，Ma 4 为 `hypersonic`。
- 网格源单位 mm；Fluent journal 只缩放 `0.001` 一次。参考量为 SI，攻角／舵偏为 deg，导数为每 rad。风向 BASIC 为 `[cosα cosβ, -sinβ, sinα cosβ]`；FRD 力／矩轴为 BASIC 的 `[-X,+Y,-Z]`。
- 六分量使用 `qS`、`qSBref`、`qSCref` 归一化。journal 的原生报告输出未归一化的物理载荷及实际矩心；原生 reference-values 的 length 设为 Cref。Bref 分别用于执行器的滚转／偏航系数归一化，不假设 Fluent 有独立的 span 设置。
- 继承理想气体、常比热、Sutherland、Spalart–Allmaras、密度基隐式及现有 Solution Steering／单次平滑设置；不增加气体模型、网格参数、控制器或配平自由度。
- 选点承接 `output/MA37B_Morph_unpowered_unlock_prescreen/results_analysis/recommended_next_fluent_matrix.csv`，按本次精简规格执行。只引用 M00/M09 的 Ma 1.4/4 四行预筛记录，不将其余建议点加入任务。

M09 Ma 4 的 `α_ref−2°/α_ref × δe=−15°/0°` 矩形包含预筛轨迹 `[10.5588738417758°,11.3640106010135°] × [−13.7686436436376°,−8.61834433794871°]`。Ma 1.4 按指定 `α_ref/α_ref+2°` 构建局部矩形；它不覆盖预筛全部轨迹的最低攻角。准备、离散CFD结果和预筛均不证明连续变构过渡、全弹道或闭环工程可行，也不在本轮计算 `SM`／`Cn_beta_dynamic` 或重新设计控制器。

## 2. 24 个新增点

工况 ID 统一为 `MA37B_Fluent_<geometry_id>_Ma<Ma标签>_<state>`，其中 M00 的 `geometry_id=0`、M09 为9，Ma 标签为 `1p4` 或 `4`。表中 Δα 相对于各自完整精度的 `α_ref`，β、δe、δa 单位均为度；未列角度为0。副翼左 `+δa`、右 `−δa`。

| 序号 | 批次 | 构型 | Ma | state | Δα | β | δe | δa | 网格 variant |
|---:|---:|---|---:|---|---:|---:|---:|---:|---|
| 1 | 1 | M09 | 1.4 | REF | 0 | 0 | 0 | 0 | Zero |
| 2 | 1 | M09 | 1.4 | ALPHA_p5 | 5 | 0 | 0 | 0 | Zero |
| 3 | 1 | M09 | 1.4 | BETA_p5 | 0 | 5 | 0 | 0 | Zero |
| 4 | 1 | M09 | 1.4 | DE_p15 | 0 | 0 | 15 | 0 | De_p15 |
| 5 | 1 | M09 | 1.4 | DA_p10 | 0 | 0 | 0 | 10 | Da_p10 |
| 6 | 1 | M09 | 1.4 | DE_m15 | 0 | 0 | −15 | 0 | De_m15 |
| 7 | 1 | M09 | 4 | REF | 0 | 0 | 0 | 0 | Zero |
| 8 | 1 | M09 | 4 | ALPHA_p5 | 5 | 0 | 0 | 0 | Zero |
| 9 | 1 | M09 | 4 | BETA_p5 | 0 | 5 | 0 | 0 | Zero |
| 10 | 1 | M09 | 4 | DE_p15 | 0 | 0 | 15 | 0 | De_p15 |
| 11 | 1 | M09 | 4 | DA_p10 | 0 | 0 | 0 | 10 | Da_p10 |
| 12 | 1 | M09 | 4 | DE_m15 | 0 | 0 | −15 | 0 | De_m15 |
| 13 | 2 | M09 | 4 | ALPHA_m2 | −2 | 0 | 0 | 0 | Zero |
| 14 | 2 | M09 | 4 | ALPHA_m2_DE_m15 | −2 | 0 | −15 | 0 | De_m15 |
| 15 | 2 | M09 | 1.4 | ALPHA_p2 | 2 | 0 | 0 | 0 | Zero |
| 16 | 2 | M09 | 1.4 | ALPHA_p2_DE_m15 | 2 | 0 | −15 | 0 | De_m15 |
| 17 | 2 | M00 | 4 | ALPHA_m2 | −2 | 0 | 0 | 0 | Zero |
| 18 | 2 | M00 | 4 | ALPHA_m2_DE_m20 | −2 | 0 | −20 | 0 | De_m20 |
| 19 | 2 | M00 | 4 | DE_m10 | 0 | 0 | −10 | 0 | De_m10 |
| 20 | 2 | M00 | 4 | DE_m20 | 0 | 0 | −20 | 0 | De_m20 |
| 21 | 2 | M00 | 4 | ALPHA_p2 | 2 | 0 | 0 | 0 | Zero |
| 22 | 2 | M00 | 4 | ALPHA_p2_DE_m20 | 2 | 0 | −20 | 0 | De_m20 |
| 23 | 2 | M00 | 1.4 | DE_m20 | 0 | 0 | −20 | 0 | De_m20 |
| 24 | 2 | M00 | 1.4 | ALPHA_p2_DE_m15 | 2 | 0 | −15 | 0 | De_m15 |

第一批核实 M09 的标准气动与双侧舵效，特别关注 Ma 1.4 静稳定性失配和 Ma 4 负舵解锁。第二批补局部 α−δe 耦合及 M00 负舵非线性曲面。M00 Ma 4 的0／−10／−15／−20度四点由本表和历史复用点共同组成；Ma 1.4 的 −20度点用于后续检验接近 −19.47／−19.98度响应峰值处的真实舵效。

## 3. 12 个只读复用基准

每个 Ma 分别复用下表6点，共12点。它们只进入 `reused_baseline_cases.csv` 和 manifest 的 `reused_baseline_cases`；**不进入可执行的 `cases` 数组**，服务器入口不会重算它们。

| state | variant | α | β | δe | δa | 历史来源 |
|---|---|---|---:|---:|---:|---|
| REF | Zero | α_ref | 0 | 0 | 0 | Knee Fluent，两个Ma |
| ALPHA_p5 | Zero | α_ref+5° | 0 | 0 | 0 | Ma1.4采用Morph Fluent关闭FMG后的记录；Ma4采用Knee Fluent |
| BETA_p5 | Zero | α_ref | 5 | 0 | 0 | Knee Fluent，两个Ma |
| DE_p15 | De_p15 | α_ref | 0 | 15 | 0 | Knee Fluent，两个Ma |
| DA_p10 | Da_p10 | α_ref | 0 | 0 | 10 | Knee Fluent，两个Ma |
| DE_m15 | De_m15 | α_ref | 0 | −15 | 0 | Morph Fluent，两个Ma |

来源均为 `Aerodynamic_calculation` 下的 `MA37B_Base_Knee_Fluent_5Mach_5states` 或 `MA37B_Morph_Fluent_Validation`。逐点核查 manifest、CSV 的攻角、侧滑、舵偏、参考量、矩心、大气与质量、物理载荷归一化、`MONITOR_CONVERGED`、迭代号和窗口峰峰值。Knee 的历史构型号61在本清单标为 M00_ref／0，原始 ID 保留在 `source_case_id`。

本机9个 Knee 点只有历史原生提取CSV及manifest，`evidence=NATIVE_EXTRACTED_CSV_AND_MANIFEST`。另外3个 Morph 点还逐项回读 `case_result.json`、`forces_moments.out`、日志、CFL历史、保存标记和200步窗口，`evidence=NATIVE_MONITOR_METADATA_LOG_AND_CSV`。这不宣称本机具有或重新验收了12套完整 cas/dat 流场。

Ma1.4 `ALPHA_p5` 必须采用 `M00_ref/Zero/H13km_Ma1p4/ALPHA_p5` 下关闭FMG后第1506步的 `MONITOR_CONVERGED`，在 `replacement_note` 明确替代旧 Knee 的轻微收敛警告记录。原记录、归档和目录保留原状；不同FMG配置的 `solver_profile` 保持原值。

## 4. 8 个外流场网格

| 构型／variant | surface_action | 准备态与未来动作 |
|---|---|---|
| M00_ref/Zero | REUSE_EXISTING_EXTERNAL | 只读验证并复制 Morph Fluent 的 `M00_ref_Zero_external.cas` 及原Pointwise日志 |
| M00_ref/De_m15 | REUSE_EXISTING_EXTERNAL | 只读验证并复制 Morph Fluent 的 `M00_ref_De_m15_external.cas` 及原Pointwise日志 |
| M00_ref/De_m10 | NEW_SCULPTOR_AND_POINTWISE | --run时Sculptor生成 −10度表面，严格检查后Pointwise生成外场 |
| M00_ref/De_m20 | NEW_SCULPTOR_AND_POINTWISE | --run时Sculptor生成 −20度表面，严格检查后Pointwise生成外场 |
| M09_p40_2500_p30/Zero | REUSE_EXISTING_SURFACE_NEW_POINTWISE | 复制3A验收表面；--run时只调用Pointwise |
| M09_p40_2500_p30/De_p15 | REUSE_EXISTING_SURFACE_NEW_POINTWISE | 复制3B验收表面；--run时只调用Pointwise |
| M09_p40_2500_p30/De_m15 | REUSE_EXISTING_SURFACE_NEW_POINTWISE | 同上 |
| M09_p40_2500_p30/Da_p10 | REUSE_EXISTING_SURFACE_NEW_POINTWISE | 同上 |

Ma与攻角／侧滑变化共用几何网格，第二批M09不新增网格。manifest 的 `source_cas/source_external_mesh/source_pointwise_log` 为只读来源，`surface_mesh/mesh/pointwise_log` 为包内相对路径。历史日志实际位于来源 `results_analysis` 下；本包沿用该位置。两份复用外场检查包括壁面与源表面一致、远场范围、T-Rex棱柱数和正最小体积标记。

两份新表面复用 `run_ma37b_morph_9pt_screening.native_geometry`、`surface_check/field_check/oriented_area_check/hinge_check`。临时重定向该模块的 `EXTERNAL/OUTPUT/ANALYSIS` 至本包，完成后恢复；从 `Sculptor_source` 工作副本运行，不改原来源。保持7283节点、14562三角形、分区4～13、相同拓扑、闭合单连通流形、无绕向冲突，解析场映射误差严格小于 `1e-6 m`，每个解析法向有向面积严格大于0，铰链公共节点／边存在且无节点台阶。两份表面全部通过后，才允许生成六个新外场。任一失败即停止，不继续Pointwise或服务器检查。

Pointwise沿用现有 `GLYPH`：mm坐标，以包围盒中心设置远场 x−100～+500 m、y/z±100 m；T-Rex初始值10 mm、最大100层、完整1层；仅导出外流场块。参数固定，不通过本入口调整。每个Pointwise调用超时360秒，Sculptor沿用600秒；不构成网格收敛检验。

## 5. 本地入口全部参数与无参数行为

Python建议使用 `D:/anaconda3/envs/pyNastran/python.exe`。准备和单测需要本仓库及已安装的 numpy、openpyxl 等现有依赖；不安装新依赖。脚本由自身位置定位项目与固定包目录，与当前工作目录无关。

| 参数／别名 | 类型、默认值、范围 | 行为与前置条件 |
|---|---|---|
| `-h/--help` | 无值开关 | 显示帮助并退出0，不准备或调用软件 |
| `--run` | 无值开关，默认False | 未来经授权后执行两表面＋六外场流水线、校验两复用外场，最后调用包内Python `run_fluent_batch.py --all-mach --check -n 128 --iterations 3000 --tol 1e-4 --gui off`；始终不运行Fluent／SSH |
| `--tclsh` | 单路径，默认 `D:/Program Files/Cadence/FidelityPointwise2023.2.2/win64/bin/tclsh.exe` | 仅--run使用；相对路径相对启动时cwd解析。需要对应Pointwise及许可证；省略用固定默认路径 |

无必填参数，无交互菜单，无工况筛选，无可调质量／几何／网格／Sculptor超时参数，也没有本地Fluent启动或单独提取模式。以上参数均不接受多个值；重复的路径参数取最后一个值，开关重复仍为True，`--run`与`--tclsh`可组合。

**无参数行为：**检查来源及冻结状态 → 内存来源快照 → 核验12复用记录 → 复制6份已有表面、2份复用外场／日志及Sculptor工作源 → 打包脚本／清单／说明 → 离线渲染24份准备journal → 再查来源 → 写出 `INPUTS_PREPARED`。不调用Python子进程或任何外部软件，不生成六个新外场，不在缺网格时假报服务器全输入检查通过。

本地无参数准备命令（本轮唯一正式准备方式）：

```powershell
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/prepare_ma37b_unpowered_m09_fluent_validation.py
```

未来经另行授权的本地网格命令（本轮不执行）：

```powershell
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/prepare_ma37b_unpowered_m09_fluent_validation.py --run
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/prepare_ma37b_unpowered_m09_fluent_validation.py --run --tclsh "D:/Program Files/Cadence/FidelityPointwise2023.2.2/win64/bin/tclsh.exe"
```

`--run`复用已存在且输入／日志一致、重检通过的本包表面与网格，不强制重算。Sculptor def/log/cas不一致、Pointwise残留失败日志或不同文件冲突均保留现场并退出；无自动清理、自动覆盖或本地强制重试参数。需人工检查后另行授权处理失败现场，不能删除历史来源恢复运行。

## 6. 服务器顺序入口全部参数

本地网格完成并另行授权传输后，将整个独立包保留相对目录上传Linux。服务器只需 Python≥3.10、Fluent与许可，不需要Windows来源路径、Sculptor、Pointwise或本仓库。manifest的绝对Windows路径仅为来源说明，求解使用包内相对 `mesh`。

`python3 -B -X utf8 run_validation_sequence.py` **无参数即计算**：无菜单；逐例128线程、每轮3000步、tol=1e-4；先Batch1的12例，再Batch2的12例。全部首轮完成后，对既有策略识别为可重算的未收敛项关闭FMG从网格重算一次。不存在Batch0任务，12个历史复用点始终不进入计算。

| 参数／别名 | 类型、默认值、范围 | 行为 |
|---|---|---|
| `-h/--help` | 无值开关 | 帮助并退出0 |
| `-n/--nproc` | 单整数，128，1～128 | 每次只运行1例，设置该例线程数 |
| `--iterations` | 单整数，3000，≥1000 | 每轮每例上限；FMG关闭的重算独立计数 |
| `--tol` | 单浮点，1e-4，有限正数 | 六个归一化系数各自的窗口峰峰值上限，无量纲 |
| `--check` | 无值开关，False | 只检查全部24例并生成准备journal，不计算、不取锁、不做重算 |

均非必填；单值重复取最后一个值。`--check`可与其余数值参数组合。顺序入口固定 `--all-mach --min-iterations 1000 --window 200 --check-every 50 --gui off --tui-version 24.1`，首轮FMG开启；其它选项须通过下面的直接执行器使用。顺序入口没有Ma／state筛选、提取模式或GUI选项。

未来服务器命令示例（本轮不运行或连接服务器）：

```bash
cd ~/Documents/MA37B_Unpowered_M09_Fluent_Validation
python3 -B -X utf8 run_validation_sequence.py --check -n 128 --iterations 3000 --tol 1e-4
nohup python3 -u -B -X utf8 run_validation_sequence.py -n 128 --iterations 3000 --tol 1e-4 > nohup_validation.log 2>&1 &
```

自动重算仅处理 `ITERATION_LIMIT_SAVED/SAVED_MONITOR_INVALID` 或含浮点异常／发散／迭代监控问题的 `FAILED`，排除已关闭FMG的记录；许可、缺网格等失败不自动重试。旧现场归档至工况父级 `results_analysis/solver_attempts/<state>_rerun_N`，不续接旧流场。`.validation_sequence.lock` 防止同包同时启动顺序任务，运行中不能删除锁文件。

## 7. 包内直接执行器全部参数

`run_fluent_batch.py` 由现有 `ma37b_fluent_multimach.py` 严格一次匹配适配：工程名、`{0:M00_ref,9:M09_p40_2500_p30}` 目录映射、14种state至variant的映射、CSV的构型／批次字段，以及 `--check` 写出journal。保留原路径防越界、物理设置、结果校验及标准割线规则。journal写到 `prepared_journals/<morph_case>/<variant>/H<H>km_Ma<Ma>/<state>/run.jou`；不预建真实算例叶目录，以免阻止首次求解。

`python3 run_fluent_batch.py` 无参数直接按默认8线程、GUI on、2000步、tol=2e-5计算全部24例，没有菜单。`bash ./run_fluent_batch.sh` 无参数且有交互终端时才提供4项菜单（全部Ma计算／指定Ma计算／全部Ma提取／指定Ma提取），Ma可用空格或逗号输入；非交互无参退出2。菜单没有核数、GUI和停止阈值设置；带任意参数均绕过菜单，转交Python解析。

| 参数／别名 | 类型／默认值／范围 | 用途、组合或前置条件 |
|---|---|---|
| `-h/--help` | 开关 | 显示帮助 |
| `--mach` | 一个或多个float；未给则全部1.4、4 | 空格多值如 `--mach 1.4 4`，不使用逗号；与--all-mach互斥 |
| `--all-mach` | 开关，未指定Ma时等效全部 | 本包全部2个Ma，不扩展其它Ma |
| `--case` | 单ID，可重复append；默认所选Ma全部 | 如 `--case ID1 --case ID2`，必须属于所选Ma |
| `--start` | 单int，默认1 | 全局清单起始序号，包含；不随Ma筛选重编号 |
| `--end` | 单int，默认24 | 全局结束序号，包含；1≤start≤end≤24；上述筛选取交集，空集报错 |
| `-n/--nproc` | 单int，8，>0 | 每例线程数；直接执行器不设128上限，顺序任务要求≤128 |
| `--gui` | on/off，on | on需Linux DISPLAY；本任务服务器建议off |
| `--plot-coefficients` | on/off，off | 仅GUI on时绘制六系数监控 |
| `--plot-every` | 单int，20，>0步 | 绘图刷新间隔，不改文件输出或停止判断 |
| `--monitor-coefficients` | top3/all/off，top3 | 终端显示窗口峰峰值最大的三项／全部／关闭；不改停止判据 |
| `--monitor-every` | 单int，50，>0步 | 终端显示间隔，不改check-every |
| `--iterations` | 单int，2000 | 单轮上限；须满足下方窗口关系 |
| `--min-iterations` | 单int，1000 | 允许提前停止的最小迭代号 |
| `--window` | 单int，200 | 连续监控窗口步数，2≤window≤min-iterations≤iterations |
| `--tol` | 单float，2e-5，有限且>0 | 六个归一化系数峰峰值分别≤tol方可提前保存 |
| `--check-every` | 单int，50，>0步 | 外部停止判据检查间隔 |
| `--idle-timeout` | 单int，900，>0秒 | 原生输出无更新超时 |
| `--tui-version` | 单字符串，24.1，格式两位数字.一位数字 | TUI兼容版本，不选择Fluent安装路径 |
| `--fmg` | on/off，on | 初始化开关；off保留Hybrid并使用独立_no_fmg求解profile |
| `--retry-failed` | 开关，False | 仅对无已保存流场和检查点、工况身份一致的FAILED/INTERRUPTED归档重试；与--rerun互斥 |
| `--check` | 开关，False | 只查选中输入、渲染并写准备journal；缺网格返回1；不调用Fluent |
| `--extract-only` | 开关，False | 只回读本包已存在结果；不因缺项补算 |
| `--recover-checkpoint` | 开关，False | 只整理已写出的配套检查点并汇总，不运行Fluent |
| `--rerun` | 开关，False | 必须显式--case；归档身份一致旧记录后，从网格重算；不与--retry-failed同用 |
| `--cluster-worker` | 开关，False | 继承的内部计算参数，需明确--case；与check/extract/recover不兼容，使用共享锁且不写公共汇总；本包不提供集群调度脚本 |

`--check/--extract-only/--recover-checkpoint/--rerun`四者互斥。除--mach的空格多值和--case的重复追加外，其余均为单值或开关；单值重复取最后值。所有参数均无必填值，--rerun／cluster-worker所需--case属于条件必填。可先 `--help` 核对包内实际接口。

仅检查、指定Ma／工况、提取、失败重试与重算示例：

```bash
bash ./run_fluent_batch.sh --all-mach --check -n 128 --iterations 3000 --tol 1e-4 --gui off
bash ./run_fluent_batch.sh --mach 1.4 --start 1 --end 6 -n 128 --iterations 3000 --tol 1e-4 --gui off
bash ./run_fluent_batch.sh --case MA37B_Fluent_9_Ma4_ALPHA_m2_DE_m15 --check --gui off
bash ./run_fluent_batch.sh --all-mach --extract-only
bash ./run_fluent_batch.sh --mach 4 --recover-checkpoint
bash ./run_fluent_batch.sh --case MA37B_Fluent_0_Ma4_DE_m20 --retry-failed -n 128 --iterations 3000 --tol 1e-4 --gui off
bash ./run_fluent_batch.sh --case MA37B_Fluent_0_Ma4_DE_m20 --rerun --fmg off -n 128 --iterations 3000 --tol 1e-4 --gui off
```

上面计算／重试／恢复命令用于将来经授权后的服务器操作，本轮均不执行。检查和计算仅作用于筛选交集；**提取范围始终为所选Ma的全部新增工况**，不由--case／start／end进一步缩小。缺结果保留NOT_RUN／INPUT_MISSING等状态，六分量空白；`--extract-only`返回0不代表24例均收敛。

## 8. 环境、路径优先级与输出状态

| 环境／配置 | 生效入口与优先级 |
|---|---|
| `cases_manifest.json`、`fluent_case.jou.in` | 相对打包脚本所在目录读取；manifest为工况唯一执行清单；模板为journal物理设置；不是本地CLI可调参数 |
| `FLUENT_BIN`、`PATH` | 直接执行器用FLUENT_BIN或默认名fluent，经PATH解析；不由tui-version指定二进制 |
| `DISPLAY` | Linux GUI on必需；off不需要 |
| `PYTHON_BIN` | 仅bash包装器，默认python3；直接用python命令或顺序入口不读取该变量 |
| `SCULPTOR_EXE`、`PATH` | 仅未来本地--run，依次尝试SCULPTOR_EXE、PATH的Sculptor.exe、固定 `D:/Program Files/Optimal Solutions Software/Sculptor-3.8/Sculptor.exe`；路径必须含Sculptor-3.8且日志确认3.8，无本入口--sculptor-exe选项 |
| `optimalsol_LICENSE` | Sculptor优先继承环境，缺失时仅读Windows用户再系统已配置值；`RLM_EXTENDED_ERROR_MESSAGES`缺省1；不改注册表 |
| `COMSPEC` | Sculptor BAT宿主，默认C:/Windows/System32/cmd.exe，隐藏窗口；仅未来--run |
| `CDS_LIC_FILE` | Pointwise优先继承环境，缺失时读取Windows用户再系统既有值；不改来源配置 |

包内执行器的相对网格／结果路径均相对脚本目录，与服务器shell cwd无关；本地`tclsh`相对路径相对启动cwd。没有本任务配置文件、隐藏工况覆盖、远程地址、密码、上传或SSH选项；其它软件许可环境按已有安装继承。

主要产物：

- `cases_manifest.json`：24个`cases`、12个`reused_baseline_cases`、8个`geometries`及来源。`计算工况.csv`为24点表，`reused_baseline_cases.csv`为12个历史点、六分量与证据说明。
- `run_validation_sequence.py/run_fluent_batch.py/run_fluent_batch.sh/fluent_case.jou.in`：独立服务器包。`运行说明.md`逐字节同步本文件。
- `prepared_journals/<构型>/<variant>/<飞行点>/<state>/run.jou`：24份离线输入。`--check`也更新该处；正式算例由执行器首次求解时创建。
- `M00_ref`、`M09_p40_2500_p30`：各variant源表面、外流场以及未来原生解。计算目录严格为 `<构型>/<variant>/H13km_Ma1p4或H29km_Ma4/<state>`；同名state跨构型／Ma／舵偏不碰撞。原生cas/dat/trn/log/out和case_result.json直接存放于算例内。
- `Sculptor_source`：原Sculptor工程文件的包内副本；新def/bat/cas/log/msh仅写本包的M00两舵偏目录。
- `results_analysis/analysis_summary.json`、`results_analysis/文件说明.txt`、根`任务说明.txt`：本次状态、计数、来源关系和实际目录用途。Pointwise原生日志也放此处。
- 服务器提取的 `MA37B_Unpowered_M09_Fluent_Validation_Ma1p4_4_coefficients.csv` 含所有24点原生FRD六分量和物理载荷；按Ma筛选时文件Ma标签相应改变。`*_model_coefficients.csv`只对标准 `REF/ALPHA_p5/BETA_p5/DE_p15/DA_p10/DE_m15` 按既有规则计算单边割线，正／负升降舵分别导出。不对局部点拟造标准导数，缺REF的M00局部组不生成标准模型。标准五状态完整性字段仍叫`complete_five_states`，第六个负舵单独记录。不同solver_profile的割线按既有保护规则留空。

本地状态 `INPUTS_PREPARED` 为本轮成功；未来 `LOCAL_CHECK_PASSED`表示表面／外场及Python全输入检查通过。`PREPARATION_FAILED/INTERRUPTED/SOURCE_PROTECTION_FAILED`分别保留失败原因。计划计数与实际`external_calls`分开，不能把计划2／6当成实际调用数。本地退出0为成功、1为检查／准备失败、2为参数解析错误、130为中断。

直接执行器退出0表示所选操作正常结束（包含上限保存，不保证监控收敛），1为缺输入／运行失败／恢复未通过等，2为参数错误，130为用户中断；其它输入异常打印错误并非零退出。顺序入口退出0要求最终24例全部`MONITOR_CONVERGED`，有限制完成返回1；参数错误为2，其它未处理异常或中断按Python返回非零。顺序状态写入摘要的`sequence`，保留实际逐例状态与未收敛原因。

## 9. 来源保护、重复运行与自测

对五个历史Fluent／Screening／Sculptor来源目录及相关项目output目录的全部文件在内存比较 **size、mtime_ns、SHA256**，含新增／删除；记录`checked_files/changed_files`和PASSED／FAILED，不落盘哈希台账。保护在失败路径也执行；有变化即失败，保留现场，不回滚用户文件。本入口不写任何历史目录，不创建时间戳运行目录、jobs/models或latest_run指针。

遇操作系统独占锁定的历史临时文件（如 `matlab_test_tmp/tsp4.0`），仅当 `open('rb')` 抛出 `PermissionError` 时回退记录 `(size, mtime_ns, 'LOCKED_STAT_ONLY')`，在 `source_protection` 的 `locked_stat_only_files`／有序 `locked_stat_only_paths` 显式列明前后快照中使用该回退的文件数量和路径，绝不静默忽略；文件增删或元数据变化仍判为来源保护失败，其余可读文件继续全量SHA256校验，其它OSError或目录缺失仍严格报错。

重复准备只更新本包管理的脚本、说明、清单与准备journal；相同输入文件逐字节核对后复用，不覆盖不同网格或Sculptor源副本。工况规划不同、存在任何服务器case_result/流场/原生日志/监控或顺序锁文件时拒绝重新准备，不写入已有求解现场。服务器本身保留原有同工况／同设置结果复用与显式归档重算规则，不能以本地准备覆盖求解结果。

规定单测命令：

```powershell
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 -m unittest tests/test_ma37b_unpowered_m09_fluent_validation.py tests/test_ma37b_morph_fluent_validation.py -v
```

测试包含：精确24/12/8清单与完整精度、历史证据核对与篡改拒绝、临时假CAS上实测打包Python执行器和顺序入口`--check`、24份journal风向／攻角／侧滑／Ma／参考量／矩心数值、所有局部状态六分量的合成原生提取及标准割线隔离、mock的两表面／六网格成功与失败阻断、无参数零外部调用、重复运行／不覆盖与内存内容保护。假CAS与合成监控仅用于接口测试，不能用作物理网格或Fluent结果验收。
