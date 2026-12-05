# 新基准五Ma Fluent Linux计算与参数说明

适用入口：本目录的 `run_fluent_batch.sh` 和 `run_fluent_batch.py`。本文参数已按当前脚本核对（2026-11-25）；服务器副本可用 `bash ./run_fluent_batch.sh --help` 查看其实际接口。

## 1. 计算范围与输入

16个构型（12拟合、4独立验证）×5个Ma×5个状态，共400工况。REF、alpha+5和beta+5共用Zero网格，De+15和差动Da+10使用各自网格，共48份Pointwise外流场CAS。不同Ma共用同一几何的网格，求解目录按高度/Ma及状态分别保存。

| Ma | 位势高度 km | n_z | Solution Steering Flow Type |
|---|---:|---:|---|
| 0.6 | 5 | 1.00 | subsonic |
| 1.4 | 13 | 1.00 | supersonic |
| 4 | 29 | 1.00 | hypersonic |
| 8 | 44 | 0.89 | hypersonic |
| 12 | 52 | 0.75 | hypersonic |

各Ma分别采用本轮CBAERO的 `L=n_z*mg` 参考攻角，Ma0.6必须来自Low AR。这是升力平衡参考点，没有联立Cm=0，也不是在Fluent中重新配平。五状态均为单变量扰动：REF、alpha_ref+5°、beta+5°、De+15°、差动Da左+10°/右−10°。质量/质心取各构型结构材料质量与BASIC质心，不含燃油/设备全机质量预算。

## 2. Windows准备与上传

在Aerodynamic_calculation运行 `run_Base_Fluent_Prepare.bat`，或通过总入口 `run_Base_AeroWorkflow.bat` 调用。Fluent文件准备依赖本轮CBAERO原生结果和有效参考攻角；舵偏几何缺少时先生成，然后调用Pointwise生成或复核48份外流场网格，生成400份journal并执行不求解的检查。

将整个 `MA37B_Base_New_Fluent_5Mach_5states` 目录上传Linux，并保留相对目录。服务器需要Python>=3.10、Fluent及有效许可；无需Windows的Sculptor、Pointwise、原CAS或本项目源码。manifest中的Windows路径仅作来源说明，实际求解使用包内相对网格路径。不能只上传工况xlsx。

以下命令均在上传的包目录中执行：

~~~bash
cd ~/Documents/MA37B_Base_New_Fluent_5Mach_5states
bash ./run_fluent_batch.sh --help
bash ./run_fluent_batch.sh --all-mach --check
~~~

使用 `bash ./run_fluent_batch.sh` 无需给脚本增加执行权限。若希望直接用 `./run_fluent_batch.sh`，先执行一次 `chmod +x run_fluent_batch.sh`。两种调用方式接受完全相同的参数。

## 3. 交互菜单与命令行的区别

不带参数运行 `bash ./run_fluent_batch.sh` 才显示菜单：

1. 计算全部5个Ma并自动提取。
2. 计算指定Ma并自动提取，按提示输入空格或逗号分隔的Ma。
3. 仅提取全部5个Ma的已有结果。
4. 仅提取指定Ma的已有结果。

**当前菜单没有核数、GUI、绘图、终端监控或迭代参数的输入项。**菜单计算默认8核、GUI开启、六分量绘图关闭、迭代上限2000步；终端默认每50步输出窗口峰峰值最大的三项（详见4.5节）。需要修改这些值时，使用下一节的命令行参数。

**只要带任意参数就绕过菜单。**例如只写 `-n 32 --gui off` 时不会再询问Ma，而是按默认选择全部5个Ma并计算。要限制Ma，必须在同一命令中加 `--mach`。没有图形环境的服务器使用 `--gui off`。

## 4. 全部命令行参数

通用格式：

~~~text
bash ./run_fluent_batch.sh [Ma选择] [工况筛选] [核数/界面] [迭代控制] [运行模式]
~~~

### 4.1 Ma与具体工况选择

| 参数 | 类型/可选值 | 默认值 | 作用与示例 |
|---|---|---|---|
| `--mach` | 一个或多个数值：0.6、1.4、4、8、12 | 未给出时选全部Ma | `--mach 0.6 4`；命令行用空格分隔，不用逗号。不能与 `--all-mach` 同用。 |
| `--all-mach` | 开关，无附加值 | 不指定Ma时等效于全部 | 明确选择全部5个Ma；正常计算结束后自动提取这些Ma。 |
| `--case` | 一个完整工况ID | 所选Ma的全部工况 | 可重复：`--case ID1 --case ID2`；ID以 `cases_manifest.json` / 工况表为准，例如 `MA37B_Fluent_0_Ma0p6_REF`。 |
| `--start` | 正整数，全局工况序号 | 1 | 从指定序号开始，包含该项。 |
| `--end` | 正整数，全局工况序号 | 清单末项，本包400 | 到指定序号结束，包含该项；须满足 `1 <= start <= end <= 清单总数`。 |

`--start/--end` 使用工况表和manifest的**全局序号**，选Ma后不会重新编号。`--mach`、`--case`、`--start/--end` 取交集；交集为空或ID不属于所选Ma时停止并报错。

**筛选与提取范围不同：**上述交集限制本次实际计算、检查或检查点恢复的工况；提取始终按所选Ma汇总其全部工况。`--extract-only` 不受 `--case/--start/--end` 进一步缩小范围，尚未计算项仍写出状态和空值。正常计算只跑部分工况时，结束汇总同样保留所选Ma的其它工况状态。

### 4.2 核数、GUI、曲线与终端监控

| 参数 | 类型/可选值 | 默认值 | 作用与限制 |
|---|---|---|---|
| `-n` / `--nproc` | 正整数，核数 | 8 | 每个Fluent工况的并行核数，例如 `-n 32` 或 `--nproc 32`；按服务器分配和许可设置。工况之间仍串行，核数不是同时运行的工况数。 |
| `--gui` | `on` / `off` | `on` | `on` 显示Fluent界面，要求有效 `DISPLAY`；`off` 通过Fluent的 `-g` 无界面计算。 |
| `--plot-coefficients` | `on` / `off` | `off` | 六分量系数曲线开关；只在 `--gui on` 时生效。关闭绘图不关闭六分量文件输出或收敛监控。 |
| `--plot-every` | 正整数，迭代步 | 20 | 六分量图刷新间隔，例如 `--plot-every 50`；不改变每步监控文件输出。 |
| `--monitor-coefficients` | `top3` / `all` / `off` | `top3` | 终端显示窗口峰峰值最大的三项、全部六项，或关闭该显示；独立于GUI和绘图，不改变监控文件或停止条件。 |
| `--monitor-every` | 正整数，迭代步 | 50 | 终端峰峰值输出间隔；`1` 表示每个有完整监控记录的迭代步都显示，不改变 `--check-every` 或Fluent推进方式。 |

### 4.3 迭代、提前停止与超时

| 参数 | 类型/单位 | 默认值 | 作用与限制 |
|---|---|---:|---|
| `--fmg` | `on` / `off` | on | FMG初始化开关；off保留Hybrid初始化及Solution Steering，从网格重算时使用。求解流程标识与on分开记录，不自动替换已有结果。 |
| `--iterations` | 整数，迭代步 | 2000 | 单工况迭代上限；例如 `--iterations 4000`。 |
| `--min-iterations` | 整数，迭代步 | 1000 | 达到该步数后才允许按六分量稳定性条件提前停止。 |
| `--window` | 整数，连续迭代步 | 200 | 稳定性窗口必须包含连续、完整的六分量监控行。 |
| `--tol` | 正有限数，无量纲系数 | 2e-5 | 窗口内六个FRD系数各自的绝对峰峰值上限；不是相对误差、残差阈值或力/力矩的有量纲容差。 |
| `--check-every` | 正整数，迭代步 | 50 | 外部脚本检查提前停止条件的间隔；Fluent连续推进，不是每50步重新启动。 |
| `--idle-timeout` | 正整数，秒 | 900 | 运行过程中原生输出持续无更新的超时限值；不是单工况总时间上限。 |
| `--tui-version` | 字符串，格式如 `24.1` | `24.1` | journal的Fluent TUI兼容版本；不选择Fluent安装或可执行文件。 |

必须满足 `2 <= window <= min-iterations <= iterations`；核数、绘图间隔、终端监控间隔、检查间隔、超时均须为正整数，`tol` 须为正有限数。

默认停止规则：先至少计算1000步，再按50步检查间隔查看最近200个连续迭代步。将力/力矩监控归一化为 `CX/CY/CZ/Cl/Cm/Cn` 后，六个系数必须各自满足 `max-min <= 2e-5`，才请求提前保存停止；实际保存步还要复核监控和原生文件。否则继续至2000步并保存。Fluent残差另行记录，`--tol` 不修改journal里的残差目标。

### 4.4 检查、提取、恢复、重试与重算

不指定以下模式时，执行“计算所选工况，结束后自动提取”。

| 参数 | 默认值 | 是否启动Fluent | 实际行为/使用前提 |
|---|---|---|---|
| `--check` | 关闭 | 否 | 检查所选工况的相对网格路径、文件存在性和journal能否生成，打印计划后退出；不执行原生网格/求解检查，也不写出新的求解run.jou。 |
| `--extract-only` | 关闭 | 否 | 回读已有运行记录、原生文件和监控，按所选Ma生成系数、差分与状态汇总；不补算缺项。 |
| `--recover-checkpoint` | 关闭 | 否 | 核对并整理已结束算例写出的原生检查点，再汇总；不是从检查点续迭代。要求已有匹配工况/退出状态等证据，验收不通过保留失败原因。 |
| `--retry-failed` | 关闭 | 是，符合条件时 | 原有记录必须为匹配工况的 `FAILED/INTERRUPTED`，且没有原生检查点或已保存solution流场；归档原失败目录后从网格重算。不能强制重算已经保存的结果。 |
| `--rerun` | 关闭 | 是 | 必须用 `--case` 明确列出工况；已有结果须能核对其工况身份。将原目录归档后从网格重新计算，不是原流场续算。 |
| `-h` / `--help` | 未触发 | 否 | 显示当前服务器脚本实际支持的参数后退出。 |

互斥关系：

- `--mach` 与 `--all-mach` 不能同时使用。
- `--check`、`--extract-only`、`--recover-checkpoint`、`--rerun` 四者一次只能选一个。
- `--rerun` 与 `--retry-failed` 不能同时使用；`--rerun` 必须带至少一个 `--case`。
- `--retry-failed` 是正常计算时的重试开关；与仅检查/仅提取模式组合不会启动重试计算。

重复运行时，相同工况、相同已记录求解设置且保存验收通过的结果会复用。`iterations/min-iterations/window/tol/check-every/tui-version` 及求解流程标识属于记录设置；改变这些值不会自动覆盖已保存结果。若明确要重算，使用 `--rerun --case 工况ID`。失败/重算记录归档到对应Ma目录下 `results_analysis/solver_attempts`，保留原目录的历史内容。

### 4.5 在终端观察六分量收敛

`--tol` 是统一给定的停止阈值，不是每个系数各自实时变化的参数。实时显示的是 `CX/CY/CZ/Cl/Cm/Cn` 在当前连续监控窗口内的峰峰值 `max(C)-min(C)`，与停止检查使用同一归一化口径。

默认 `--monitor-coefficients top3 --monitor-every 50`：从第50步开始每50步显示一次，窗口完整后按六项峰峰值从大到小输出前三项。`all` 按CX、CY、CZ、Cl、Cm、Cn的固定顺序显示六项；`off` 关闭峰峰值显示，但常规进度、监控文件及自动停止仍保留。

每条迭代监控行保留“本次选定工况进度/总数”“工况表全局序号/总数”、工况ID、迭代步数、当前工况用时和本批累计用时。补充输出的末步行也保留这些字段；成批读取的迭代记录使用本次读取时的用时，不反推各步历史耗时。

例如下行数值仅为输出格式示意：

~~~text
[4/80][工况 4/400] MA37B_Fluent_0_Ma0p6_REF 800/2000 步 | 当前 00:00:20 | 累计 01:04:28 | 窗口峰峰值[top3] CX=3.200e-05 CY=2.400e-05 Cm=1.800e-05 | tol=2.000e-05 | 最大/tol=1.6 | 窗口超限 4/6 | 未到最小迭代 1000
~~~

这表示CX、CY的波动仍超过阈值，另外四项达标；当前还未到允许提前停止的1000步。`最大/tol` 使用全部六项的最大峰峰值除以阈值，`4/6` 是六项中达标数量。排序和判定使用未舍入值，显示值按科学记数法舍入。

窗口不足或监控迭代号不连续时显示“窗口不足/不连续（需200步）”，不使用不完整窗口计算峰峰值，也不把缺项当0。显示可早于 `--min-iterations`，但提前停止仍必须满足原有最小步数、窗口、阈值和 `--check-every` 检查时机。

`--monitor-every 1` 会补充输出每个新读取到的完整迭代记录；脚本约每秒轮询文件一次，多步可能成批出现在终端。原有约20秒的进度行也会附带最新窗口状态。显示参数仅影响终端输出，单独改变这两个参数不会使已验收结果需要重新计算。

## 5. 可直接使用的命令示例

以下32核、16核仅为参数写法，按服务器实际分配修改。

~~~bash
# Ma0.6和Ma4：32核、关闭GUI，计算后自动提取
bash ./run_fluent_batch.sh --mach 0.6 4 -n 32 --gui off

# 全部Ma：32核、关闭GUI，迭代上限4000步
bash ./run_fluent_batch.sh --all-mach -n 32 --gui off --iterations 4000

# Ma1.4：16核、开启GUI及六分量曲线，每20步刷新图
bash ./run_fluent_batch.sh --mach 1.4 -n 16 --gui on --plot-coefficients on --plot-every 20

# 每50步显示波动最大的三项（默认方式）
bash ./run_fluent_batch.sh --mach 0.6 4 -n 32 --gui off --monitor-coefficients top3 --monitor-every 50

# 每个迭代步显示全部六项窗口峰峰值
bash ./run_fluent_batch.sh --mach 0.6 -n 32 --gui off --monitor-coefficients all --monitor-every 1

# 关闭终端峰峰值显示，继续保留文件监控及自动停止
bash ./run_fluent_batch.sh --all-mach -n 32 --gui off --monitor-coefficients off

# Ma0.6：最少1500步、300步窗口、每50步检查，最大3000步
bash ./run_fluent_batch.sh --mach 0.6 -n 32 --gui off --iterations 3000 --min-iterations 1500 --window 300 --tol 2e-5 --check-every 50 --idle-timeout 900

# 检查所有输入路径和journal参数，不启动Fluent
bash ./run_fluent_batch.sh --all-mach --check

# 只计算全局序号1~25中的选定工况
bash ./run_fluent_batch.sh --all-mach --start 1 --end 25 -n 16 --gui off

# 选择两个具体工况；每个ID分别写一个--case
bash ./run_fluent_batch.sh --mach 0.6 --case MA37B_Fluent_0_Ma0p6_REF --case MA37B_Fluent_0_Ma0p6_BETA_p5 -n 16 --gui off

# 仅提取三个Ma已有结果；不调用Fluent，不补算
bash ./run_fluent_batch.sh --mach 1.4 8 12 --extract-only

# 汇总全部Ma的当前结果，保留未运行项状态
bash ./run_fluent_batch.sh --all-mach --extract-only

# 重试Ma0.6中没有已保存流场的失败项
bash ./run_fluent_batch.sh --mach 0.6 -n 16 --gui off --retry-failed

# 验收并整理指定工况已写出的检查点，不续算
bash ./run_fluent_batch.sh --mach 0.6 --case MA37B_Fluent_0_Ma0p6_REF --recover-checkpoint

# 明确重算一个工况：先归档原结果，再从网格重算
bash ./run_fluent_batch.sh --mach 0.6 --case MA37B_Fluent_0_Ma0p6_REF -n 16 --gui off --rerun
~~~

## 6. 环境变量及配置优先关系

| 环境变量 | 未设置时 | 用途与写法 |
|---|---|---|
| `PYTHON_BIN` | `python3` | shell入口执行的Python；例如 `export PYTHON_BIN=/opt/miniconda/envs/cfd/bin/python`。路径需指向可执行文件。 |
| `FLUENT_BIN` | 从 `PATH` 查找 `fluent` | 选择Fluent可执行文件；例如 `export FLUENT_BIN=/opt/ansys_inc/v241/fluent/bin/fluent`。实际服务器路径自行替换，不能在变量里附加核数等参数。 |
| `DISPLAY` | 没有默认值 | 仅GUI开启时要求有效图形显示环境；从现有桌面/X11会话继承，无图形环境使用 `--gui off`。 |

命令行显式值覆盖表列默认值。无参数菜单只构造Ma与运行模式参数，其余仍取Python默认值；带参数则全部直接转给Python。程序固定从**脚本所在目录**读取 `cases_manifest.json` 和 `fluent_case.jou.in`；不使用终端当前路径选择另一份manifest。工况角度、Ma/高度、大气参数、参考量、质量/CG与网格路径来自manifest。

Fluent以 `3ddp` 启动，`-n` 转为其 `-t核数`，`--gui off` 增加 `-g`。`--tui-version` 只影响journal兼容指令，选择安装版本需使用 `FLUENT_BIN` / `PATH`。

**当前命令行没有开放**攻角、侧滑角、舵偏、高度、质量/CG、Sref/Cref/Bref、Flow Type、CFL上限、湍流模型或空气模型的直接修改参数。Ma的选择是在已准备工况中筛选，不能创建新的Ma或重求配平。需要改物理工况或模型时，应核对源配置并重新生成一致的工况/输入，不能只修改命令行Ma标签。

## 7. 运行输出、状态与退出码

实际求解目录：`构型/几何状态/H...km_Ma.../扰动状态`。预生成journal在 `几何状态/prepared_journals`；实际启动时独立建立工况目录、生成 `run.jou` 并复制网格。不要提前手工创建求解目录。每工况保留 `fluent.log`、`fluent.trn`、`forces_moments.out`、`case_result.json`，正常保存后整理 `solution.cas` / `solution.dat`。

`results_analysis` 中的汇总文件带所选Ma组合标签，例如：

- `MA37B_Base_New_Fluent_5Mach_5states_Ma0p6_4_coefficients.csv`：所选Ma原始六分量、FRD系数、质量、BASIC力矩参考点与状态。
- `MA37B_Base_New_Fluent_5Mach_5states_Ma0p6_4_model_coefficients.csv`：按(构型,Ma,高度)分组的基准系数和每rad单边差分。
- `fluent_Ma0p6_4_summary.json`：该Ma组合的保存、失败、未运行等统计。

同一Ma组合再次提取更新其对应汇总，不同组合分别保存。`--all-mach --extract-only` 可重新汇总全部400个工况；缺项保留状态与空值，不填0。

`--extract-only` 的 `collect()` 在已有 `case_result.json` 同时提供 `settings.window` 和非空 `max_coefficient_range` 时，按保存迭代号及FRD无量纲化尺度重算 `forces_moments.out` 的连续窗口最大峰峰值，并以 `rel_tol=1e-6, abs_tol=1e-12` 核对JSON。窗口不足、不连续或峰峰值不一致时返回 `UNVERIFIED_EXISTING`，中文信息提示疑似手动重算后未同步更新case_result.json，拒绝将新六分量与旧状态/残差/CFL混拼；汇总保留失败原因和空值，不自动修补、重算或推断残差。仅提取模式仍可能返回0，须检查逐例状态。缺少window或max_coefficient_range的旧记录保持原有回读规则。

`MONITOR_CONVERGED` 表示保存时监控稳定性复核通过；`ITERATION_LIMIT_SAVED` 表示达到上限并通过保存检查，不能称为收敛。失败项保留现场，正常批处理会继续其它选定工况。

退出码0表示该入口本次执行未报错，不能单独证明所有工况收敛；仅提取模式即使有未运行项也可返回0，应同时查看汇总状态。输入参数用法错误通常为2，网格缺失、求解/验收失败等通常为1；用户中断整批计算为130。查看错误时保留终端首个错误及对应工况日志。

## 8. 物理模型与验证范围

journal写入并回读校验各工况Flow Type，保存验收还核对原生Steering类型标记、FMG与CFL记录。Ma4按Fluent Solution Steering分类建议使用hypersonic，原方法来源：[Fluent Solution Steering手册](https://ansyshelp.ansys.com/public/Views/Secured/corp/v251/en/flu_ug/flu_ug_sec_solution_steering.html)。

Ma4、Ma8、Ma12（`flow_type=hypersonic`）的journal在Solution Steering设置完成后、首次迭代及FMG执行前，固定加入 `/solve/set/high-speed-numerics/enable? yes` 开启HSN；Ma0.6和Ma1.4不加入该命令。HSN不是新增命令行参数，无参数菜单和带参数运行均按工况自动处理；HSN未指定expert模式；CFL、FMG及空气模型沿用现有设置，Ma12求解限值见下文。命令写法采用连续路径，`enable?`之前不留目录空格。来源：[Fluent High Speed Numerics说明](https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/flu_ug/flu_ug_hsn_numerics.html)。

服务器按批处理入口计算时，至少同步覆盖根目录的 `run_fluent_batch.py` 和 `fluent_case.jou.in`；实际 `run.jou` 由这两份文件重新生成。若直接运行预生成journal，则同步对应 `prepared_journals/*.jou`（本次更新240份高超声速journal）。已有保存结果不会因模板更新而自动重算；`--retry-failed`只适用于无已保存流场的失败项，已有流场须用 `--rerun --case 工况ID` 归档后重算。例如构型41的Ma12 REF，32核、无GUI、六分量窗口阈值1e-4：

```bash
bash ./run_fluent_batch.sh --mach 12 --case MA37B_Fluent_41_Ma12_REF -n 32 --gui off --tol 1e-4 --rerun
```

运行前可用 `bash ./run_fluent_batch.sh --mach 4 8 12 --check` 检查工况、网格及journal生成，该命令不启动Fluent。终端工况序号、当前/累计用时和六分量窗口输出沿用现有选项。HSN在Fluent中的默认模式及原生执行效果以服务器日志为准，本地只核对生成命令和覆盖范围。

### Ma12固定求解限值

Ma12全部80个工况在Steering和HSN设置完成后、首次FMG与正式迭代前，固定执行：

```text
/solve/set/limits 0.01 5e10 1 20000 1e5
```

| 命令位置 | 含义与类型/单位 | 本版Ma12固定值 |
|---|---|---:|
| 1 | 最小绝对压力，正实数，Pa | 0.01 |
| 2 | 最大绝对压力，正实数，Pa | 5e10 |
| 3 | 最小静温，正实数，K | 1 |
| 4 | 最大静温，正实数，K | 20000 |
| 5 | 最大湍流/层流黏度比，正实数，无量纲 | 1e5 |

这些值仅对Ma12自动生效，不是新增命令行参数；无参数菜单与命令行均使用同一设置。其他Ma的求解限值沿用现有输入。数值用于当前单相空气、密度基隐式、能量方程和SA模型。生成器在命令后保留空行，以接受模型可能追加的默认提示，然后回读五个RP限值；不一致时在迭代前报错，成功时打印 `MA37B_LIMITS_READY 0.01 5e10 1 20000 1e5`。本地--check只验证文件和journal生成，不执行Fluent或确认原生提示。

Ma12的 `case_result.json` 在settings中新增 `solution_limits_command`，记录实际采用的命令。缺少该记录的旧Ma12保存结果不会作为新版相同设置复用；使用 `--rerun --case`明确重算，原记录按既有规则归档。其他Ma的复用设置保持原样。服务器至少同步覆盖 `run_fluent_batch.py` 与 `fluent_case.jou.in`；只替换prepared_journals不能更新批处理实际生成的run.jou。

先检查Ma12输入，再以原日志使用的128核、GUI关闭、tol=1e-4重算构型27三例。未指定的迭代上限仍为2000、最小迭代1000、窗口200、检查间隔50：

```bash
bash ./run_fluent_batch.sh --mach 12 --tol 1e-4 --check
bash ./run_fluent_batch.sh --mach 12 \
  --case MA37B_Fluent_27_Ma12_REF \
  --case MA37B_Fluent_27_Ma12_ALPHA_p5 \
  --case MA37B_Fluent_27_Ma12_DA_p10 \
  -n 128 --gui off --tol 1e-4 --rerun
```

在工程根目录一次重算全部80个Ma12工况，可执行以下整段命令。--case由manifest生成；此命令也会重算上面的三例，可按试算或全批需要选择执行：

```bash
python3 - <<'PY'
import json
import subprocess

with open('cases_manifest.json', encoding='utf-8') as stream:
    cases = json.load(stream)['cases']
command = ['bash', './run_fluent_batch.sh', '--mach', '12',
           '-n', '128', '--gui', 'off', '--tol', '1e-4', '--rerun']
for case in cases:
    if case['mach'] == 12:
        command.extend(['--case', case['case_id']])
subprocess.run(command, check=True)
PY
```

本次只调整上述限值；CFL、FMG、空气模型及系数停止判据沿用现有设置。放宽限值后能否收敛和高温物性是否适用，需要服务器结果验证；20000 K是允许范围的上限，不是预计流场温度，也不代表物性模型已经覆盖该温度。

其余显式Steering阶段参数、CFL上限200、FMG设置、单次平滑、Spalart-Allmaras及ideal-gas/原比热/Sutherland空气沿用当前方法。网格由mm导入后统一缩放0.001一次，力矩参考点为本构型BASIC质心，输出FRD系数。Ma8/12气体模型和近壁网格适用性需结合实际温度/流场独立确认；Flow Type不是高焓物理模型的替代，也不代表已完成网格精度验证。Windows输入准备、Linux原生求解完成、监控收敛与气动工程精度分别判断。

## 9. 共享目录多节点入口

本目录新增run_fluent_cluster.sh / run_fluent_cluster.py，完整参数见[集群运行说明](集群运行说明.md)。新入口仅用命令行参数，无参数显示帮助，不提供交互菜单。

--mach选择Ma，--nodes选择实际SSH主机名，--nproc是每个节点每个Fluent工况的核数；--dry-run只显示分配，--launch manual输出各独立终端命令，--extract-only统一提取。默认GUI off；自动模式通过ssh -x并行启动各节点，一个节点一次计算一个工况，按筛选后工况数轮流均分。

底层run_fluent_batch.py新增--cluster-worker内部模式，需明确--case，持manifest共享锁及逐工况独占锁，结束不导出公共汇总。普通单机计算/提取/恢复仍使用全局独占锁。集群入口自动加该内部参数，手动各节点份额通过--worker-node选择。请同时更新集群脚本和run_fluent_batch.py后上传，共享目录需支持跨节点fcntl锁。

## 10. Fluent 21.1 FMG兼容与集群摘要输出

本次journal将旧版可能缺失的fmg-init/viscous?和fmg-init/final-fas-cycles改为存在性检查后设置，未提供时打印MA37B_FMG_OPTION_UNAVAILABLE并使用原生初始化设置。Flow Type、FMG、CFL和原保存/监控检查继续保留；服务器v211运行时使用--tui-version 21.1。

集群入口新增--output summary/stream，默认summary只显示工况结果摘要；完整输出按节点追加到results_analysis/cluster_logs/任务范围/节点.log，可在其它终端tail -f分别查看。既有FAILED/INTERRUPTED无流场目录用--retry-failed按规则归档重试。具体上传文件、参数和单工况/全批重试命令见集群运行说明.md。

## 负升降舵扩展状态

清单明确包含DE_m15时，使用De_m15网格并额外导出CX/CZ/Cm_delta_e_negative_per_rad；以REF到−15°的单边割线计算。原五状态完整性仍只检查REF/ALPHA_p5/BETA_p5/DE_p15/DA_p10；负舵偏缺项不改变原五状态定义。正负两侧导数分别保留，不互相覆盖。仅有DE_m15而无REF的组只导出原生六分量，须与同构型原参考点成对后再求导数。

关闭FMG的指定重算示例：

~~~bash
bash ./run_fluent_batch.sh --case MA37B_Fluent_0_Ma0p6_REF --rerun --fmg off -n 128 --iterations 3000 --tol 1e-4 --gui off
~~~
