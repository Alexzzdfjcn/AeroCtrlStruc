# Fluent共享目录集群运行说明

本入口只有命令行参数，不提供交互菜单。无参数时显示帮助并退出，不提交计算。共享目录中当前cases_manifest.json含400工况：16构型×5个Ma×5状态；底层48份外流场CAS由多个状态和Ma共用。节点分配按manifest中**筛选后的独立工况数**，不按CAS网格文件数或journal数量。

## 1. 前置条件与工作方式

- 将整个MA37B_Base_New_Fluent_5Mach_5states目录上传共享路径，各节点可以在同一绝对路径访问输入和结果。Python>=3.10、Bash、OpenSSH和Fluent须可用。共享文件系统需要支持跨节点fcntl文件锁。
- 自动SSH模式需要从启动节点到所选节点的现有免密认证，使用BatchMode=yes，连接超时15秒；不修改SSH配置或主机认证。需要输密码时用manual模式，在多个终端自行登录。
- 节点名称按--nodes原样传给SSH，例如node01/node02或node1/node2；不将node2自动改成node02。请全程采用同一组实际主机名，避免同一物理节点重复填写别名。参数中的短横线均为ASCII的-，例如ssh -x node2。
- 一个节点一次运行一个Fluent工况，节点内串行、节点间并行；--nproc为**每个工况在一个节点使用的核数**，不是总节点数。8节点、每节点32核时最多同时运行8工况，总计最多256核。它不把单个Fluent工况的MPI进程跨节点分布。
- 先按Ma、--case和全局序号范围筛选，再按清单顺序轮流分配给--nodes列表，数量差不超过1。400工况/8节点=每节点50；Ma0.6和4的160工况/4节点=每节点40。按工况数均分不保证实际耗时相同。
- 分配保持稳定，包含已经计算的选中工况；底层逐项核对并复用相同工况/设置、验收通过的已保存结果。不要在同一次分配的不同终端改变节点列表顺序、Ma或序号筛选。

## 2. 常用命令

在服务器共享目录执行，--nodes按服务器真实主机名修改，32核为写法示例：

~~~bash
# 先预览Ma0.6和4，4节点，各节点40工况；不SSH、不求解、不提取
bash ./run_fluent_cluster.sh --mach 0.6 4 --nodes node01 node02 node03 node04 --nproc 32 --dry-run

# 在一个终端自动SSH并行启动，全部节点结束后统一提取所选Ma
bash ./run_fluent_cluster.sh --mach 0.6 4 --nodes node01 node02 node03 node04 --nproc 32

# 全5个Ma，全部8节点，各节点50工况
bash ./run_fluent_cluster.sh --all-mach --nodes node01 node02 node03 node04 node05 node06 node07 node08 --nproc 32

# 只检查选中工况的本地共享输入及journal参数，不连接节点
bash ./run_fluent_cluster.sh --all-mach --nodes node01 node02 --check

# 仅提取当前已有结果，不SSH，不补算缺项；不必指定nodes
bash ./run_fluent_cluster.sh --mach 0.6 4 --extract-only
bash ./run_fluent_cluster.sh --all-mach --extract-only

# 只运行全局序号1~25与Ma筛选的交集；分配前进行此筛选
bash ./run_fluent_cluster.sh --all-mach --start 1 --end 25 --nodes node01 node02 --nproc 16

# 节点内重试没有已保存流场的失败项
bash ./run_fluent_cluster.sh --mach 0.6 --nodes node01 node02 --nproc 32 --retry-failed

# 明确重算指定工况，原目录按既有规则归档；不批量强制覆盖
bash ./run_fluent_cluster.sh --mach 0.6 --case MA37B_Fluent_0_Ma0p6_REF --nodes node01 --nproc 32 --rerun

# 调整迭代和监控；停止规则与原入口相同
bash ./run_fluent_cluster.sh --mach 8 12 --nodes node05 node06 node07 node08 --nproc 32 --iterations 3000 --min-iterations 1500 --window 300 --tol 2e-5 --monitor-coefficients all --monitor-every 50
~~~

## 3. 多个命令终端

独立Ma、独立节点组可以从不同终端同时启动，例如：

~~~bash
# 终端A
bash ./run_fluent_cluster.sh --mach 0.6 4 --nodes node01 node02 node03 node04 --nproc 32
# 终端B
bash ./run_fluent_cluster.sh --mach 1.4 8 12 --nodes node05 node06 node07 node08 --nproc 32
~~~

一个入口结束时，如果其它终端仍在计算，公共提取锁可能拒绝提取；节点计算结果保留，集群摘要会记录提取退出码。等所有计算终端结束后，再执行--all-mach --extract-only即可完整汇总。

也可只生成独立终端命令：

~~~bash
bash ./run_fluent_cluster.sh --mach 0.6 4 --nodes node01 node02 --nproc 32 --launch manual
~~~

输出每个终端的ssh登录命令和登录后执行的完整命令，不自动连接。例如在两个终端分别ssh -x node01、ssh -x node02，进入同一共享目录，再分别执行：

~~~bash
# 已登录node01的终端；与node02保持完全相同的Ma/节点顺序/核数和求解设置
bash ./run_fluent_cluster.sh --mach 0.6 4 --nodes node01 node02 --worker-node node01 --nproc 32
# 已登录node02的终端
bash ./run_fluent_cluster.sh --mach 0.6 4 --nodes node01 node02 --worker-node node02 --nproc 32
# 两者结束后，任选一个终端统一提取
bash ./run_fluent_cluster.sh --mach 0.6 4 --extract-only
~~~

--worker-node只计算该节点份额，不进一步SSH、不写公共汇总。不要把上面的命令原样在错误节点执行；该参数是分配标识，不会自动切换主机。manual、--dry-run只打印命令，不创建终端窗口。

## 4. 完整参数

新入口复用当前run_fluent_batch.py的参数解析与求解设置；集群默认GUI为off。命令行显式值覆盖默认值。除下表说明外，参数只能提供一次；--case可重复，--mach/--nodes是空格分隔多值。所有Ma、角度、参考量、质量/CG、Flow Type和网格来源保持manifest，不新增物理工况。

### 集群分配与环境

| 参数/别名 | 类型与默认值 | 用途、范围和组合 |
|---|---|---|
| `--nodes` | 多个字符串；默认无 | 计算/分配必填；例如node01 node02，或node01,node02。不得重复；不自动改主机名。仅检查、提取、恢复可省略。多节点顺序决定工况份额。 |
| `--launch` | ssh/manual；默认ssh | ssh自动并行启动远端进程，结束后提取一次；manual只输出各终端命令。 |
| `--output` | summary/stream；默认summary | 自动SSH模式的总终端输出方式：summary只显示工况结果摘要，stream实时输出全部节点内容；两者都按节点追加完整日志。manual/worker-node直接在各自终端显示，不受此汇总过滤控制。 |
| `--dry-run` | 开关，默认关闭 | 检查输入并打印分配和独立终端命令，不SSH、不求解、不提取、不写结果。 |
| `--worker-node` | 一个节点名；默认无 | 手动节点入口，只运行该节点份额；必须属于--nodes。与manual、dry-run、check、extract-only、recover-checkpoint互斥。 |
| `--remote-dir` | Linux绝对路径；默认脚本目录 | 自动SSH或生成命令使用的共享目录；默认与启动节点相同路径。只有服务器路径，不写Windows盘符。 |
| `--remote-python` | 可执行文件名或路径；默认当前控制器的sys.executable绝对路径 | SSH工作进程的Python；默认沿用启动本入口的解释器，避免依赖远端PATH。显式值优先，不能附带命令参数；本机控制器Python由PYTHON_BIN决定。 |
| `--fluent-bin` | 可执行文件路径；默认无 | 显式传给节点的FLUENT_BIN，优先于节点原环境；不附带-t等额外参数。未提供时各节点使用自身环境的FLUENT_BIN/PATH。 |
| `-h` / `--help` | 开关 | 显示帮助并退出；shell无参数时也显示帮助。新入口没有交互菜单。 |
| `--cluster-worker` | 底层内部参数 | 不直接在集群总入口设置。总入口会拒绝；由worker调用run_fluent_batch.py时自动加入，实现共享全局锁、逐工况锁和不导出公共汇总。 |

### 工况选择

| 参数 | 类型与默认值 | 用途与范围 |
|---|---|---|
| `--mach` | 多个浮点数；默认全部已准备Ma | 空格分隔选择，例如0.6 4；当前可选0.6、1.4、4、8、12。不接受未准备Ma。 |
| `--all-mach` | 开关 | 全部已准备Ma；与--mach互斥；两者均省略也为全部。 |
| `--case` | 一个ID，可重复；默认所选Ma全部 | 多个ID逐个写--case；必须属于所选Ma。--rerun必须明确指定此参数。 |
| `--start` | 整数，默认1 | manifest/工况表全局起始序号，含端点，必须>=1。不是节点内序号。 |
| `--end` | 整数，默认清单总数，当前400 | 全局结束序号，含端点，start<=end<=清单总数；分配前与Ma/ID筛选求交集。 |

仅提取按所选Ma完整汇总，--case/--start/--end不缩小系数提取范围，避免破坏五状态分组；检查点恢复操作按ID/序号筛选，再汇总所选Ma。此行为与原入口一致。

### 求解、终端与监控

| 参数/别名 | 类型/默认值 | 范围与含义 |
|---|---|---|
| `-n` / `--nproc` | 正整数，8 | 每个节点上的每个Fluent工况使用的核数；节点内一次只运行一个工况。 |
| `--gui` | off/on，默认off | off通过ssh -x无界面运行；on改为ssh -X，要求各节点X11、DISPLAY及服务器支持转发。 |
| `--plot-coefficients` | off/on，默认off | 六分量曲线开关，仅GUI on生效。 |
| `--plot-every` | 正整数，20步 | GUI曲线刷新间隔，不改变每步监控文件。 |
| `--monitor-coefficients` | top3/all/off，默认top3 | 终端显示窗口峰峰值：最大三项/全部六项/关闭。 |
| `--monitor-every` | 正整数，50步 | 终端峰峰值显示间隔；1可逐步显示，不改变停止检查时机。 |
| `--fmg` | on/off，默认on | 传递FMG初始化开关；off保留Hybrid初始化，求解流程单独标记，不自动覆盖已保存结果。 |
| `--iterations` | 整数，2000步 | 单工况迭代上限。 |
| `--min-iterations` | 整数，1000步 | 允许提前停止的最小迭代数。 |
| `--window` | 整数，200步 | 六分量稳定性连续窗口长度。 |
| `--tol` | 正有限数，2e-5 | 窗口内各FRD系数绝对峰峰值上限，无量纲；不是力/力矩有量纲容差或残差阈值。 |
| `--check-every` | 正整数，50步 | 外部提前停止判断间隔；Fluent连续迭代。 |
| `--idle-timeout` | 正整数，900秒 | 原生输出无更新超时，不是总计算时间上限。 |
| `--tui-version` | 字符串，24.1 | 兼容版本，格式两位数字.一位数字；不选择Fluent可执行文件。 |

需满足2<=window<=min-iterations<=iterations，所有间隔/核数/超时为正。模型、Steering其它参数、CFL、SA/空气模型与原run_fluent_batch.py及journal完全一致；集群分配不修改它们。

### 模式、恢复与重试

| 参数 | 默认与实际行为 |
|---|---|
| `--check` | 默认关闭。只检查本共享目录下所选输入、journal及分配，不SSH，不验证节点连通、许可或原生网格。可省略nodes。 |
| `--extract-only` | 默认关闭。不SSH，不启动Fluent，统一回读所选Ma已有结果；未运行项留空和保留状态，不补算。可省略nodes。 |
| `--recover-checkpoint` | 默认关闭。在当前共享目录按原规则核对/整理已写出的检查点并汇总；不SSH、不续迭代。可省略nodes。 |
| `--retry-failed` | 默认关闭。节点内沿用原规则，匹配FAILED/INTERRUPTED且没有已保存流场/检查点时归档失败目录再从网格重算。 |
| `--rerun` | 默认关闭。必须带--case；归档明确工况原目录再从网格重算，不是检查点续算。 |

check、extract-only、recover-checkpoint、rerun互斥；rerun与retry-failed互斥。dry-run/manual不能与extract-only或recover-checkpoint组合。没有模式开关时为实际计算。底层cluster-worker必须明确列出工况且不能与检查/提取/恢复组合；手动分配用worker-node。

## 5. 输出、并发与退出状态

原生求解输出仍在原来的“构型/几何状态/H...km_Ma.../扰动状态”，不复制网格包或创建jobs目录。自动模式给每个节点分配工况并同时启动SSH进程；默认总终端只显示启动、工况结果和节点退出摘要。完整进度/峰峰值/错误写入results_analysis/cluster_logs/任务范围/节点.log，按会话追加，不覆盖此前内容。--output stream可同时将全部详细内容实时显示到总终端。公共CSV按Ma分组输出，继续区分MONITOR_CONVERGED、ITERATION_LIMIT_SAVED、失败与未运行。

集群工作进程对manifest持共享锁，每个工况另持独占锁。重复启动同一工况的另一个终端会报告“占用”，本次不重复计算并返回失败/待处理状态。普通单机批处理、提取和恢复仍需要manifest独占锁，因此不会和工作进程混写。锁文件位于results_analysis/fluent_case_locks，进程结束自动释放锁；不要手工删除正在使用的锁文件，它们不是待计算清单。同一Ma和同一节点顺序的自动总入口也有互斥锁，防止重复提交。

各worker结束不写公共CSV或任务说明，只有自动总入口在等待节点退出后统一提取一次；manual需另执行extract-only。不同终端同时计算时若提取被其它任务占用，保留计算结果并明确提示稍后提取，不删除或覆盖旧汇总。集群只防止重复工况写入，不负责调度其它项目的CPU资源；不同终端应使用不重叠的节点或自行分配核数。

自动模式在results_analysis生成cluster_Ma..._节点列表_summary.json，包含本次筛选Ma、节点工况数、每工况核数、SSH/worker退出码和提取退出码；同一任务更新固定文件。工况CSV和fluent_Ma..._summary.json沿用原入口。文件说明.txt说明锁和摘要用途。

退出码：0为本次入口无错误；1为输入/SSH/worker/提取错误或工况占用；参数用法错误通常2；中断自动总入口为130。仅提取返回0并不表示每个工况已求解或收敛，要检查结果状态。自动总入口失败仍等待其已启动的其它节点并提取可用结果，不因某一节点报错删除其它节点结果。

Ctrl+C会断开本入口的SSH进程，远端无GUI任务可能继续运行；需在对应节点查看进程和原生记录。不要将关闭控制终端视为可靠取消。脚本不提供自动结束其它终端任务、强制删除锁或清理原生文件的操作。

## 6. 环境与固定配置

- PYTHON_BIN：run_fluent_cluster.sh本地Python，默认由本机PATH查找python3；SSH工作进程默认使用该控制器实际sys.executable绝对路径，--remote-python显式值优先。例如PYTHON_BIN=/home/dell/anaconda3/bin/python启动总入口时，远端默认沿用此路径；若节点安装路径不同，应显式指定共同可用的路径。
- FLUENT_BIN/PATH：选择节点Fluent程序；--fluent-bin优先，否则用节点bash -lc环境。各节点环境模块需事先配置，脚本不加载未指定的module。DISPLAY仅GUI on需要。
- 输入从脚本所在目录读取cases_manifest.json、fluent_case.jou.in和run_fluent_batch.py，不以终端当前目录选择其它任务。SSH默认cd到同一路径；remote-dir显式值覆盖。Windows源CAS路径仅作来源记录，实际只读取包内相对网格路径。
- 自动SSH固定BatchMode=yes、ConnectTimeout=15及bash -lc；手动模式只输出普通ssh -x/-X登录命令，便于自行认证。代码不会变更SSH密钥、认证或主机别名。
- 原数据物理模型、已确认的升力平衡参考攻角和质量/CG不因节点分配改变。集群实际运行、共享文件系统锁和Fluent许可仍需在服务器上验证；本地脚本验证不启动SSH或原生求解。

## 7. SSH报python3找不到时的处理

本次日志中，node03/node04/node05/node07/node08在SSH执行阶段均返回127，提示exec: python3: not found；随后NOT_RUN:320表示Fluent尚未启动。所提供的node03环境记录显示Anaconda位于/home/dell/anaconda3，Python为3.10.9，满足本入口Python>=3.10要求。原因是交互终端的conda环境没有自动成为SSH非交互bash -lc的PATH；不需要为这条报错重装Python或增加Python包。

新版默认传入控制器Python绝对路径；旧版脚本也可通过已有--remote-python显式指定。先在启动节点核对各节点的实际路径：

~~~bash
for node in node03 node04 node05 node07 node08; do
  ssh -x "$node" /home/dell/anaconda3/bin/python --version
done
~~~

确认各节点该路径可用后，在共享目录按本次参数重试：

~~~bash
PYTHON_BIN=/home/dell/anaconda3/bin/python bash ./run_fluent_cluster.sh --mach 1.4 4 8 12 --nodes node03 node04 node05 node07 node08 --nproc 85 --iterations 3000 --min-iterations 800 --tol 1e-4 --gui off --remote-python /home/dell/anaconda3/bin/python
~~~

这里PYTHON_BIN固定启动节点解释器，--remote-python固定SSH节点解释器；其余工况和停止参数保持用户本次设置。新版worker启动行会打印Python=实际解释器路径。若只预览分配及将使用的命令，加--dry-run；该预览不连接节点，不能验证远端路径是否存在。环境记录只直接证明node03的安装位置，其余节点以上述实际检查为准。

## 8. Fluent 21.1兼容与清晰输出

本次终端日志显示Fluent可执行文件为/opt/ansys_inc/v211/fluent/bin/fluent，52条失败记录的共同原因是Error Object: fmg-init/viscous?。这次已经进入Fluent初始化，和上一轮SSH找不到python3的127错误不同。

新版journal将fmg-init/viscous?、fmg-init/final-fas-cycles作为可选FMG控制：先用rp-var-object检查，存在时设置并回读；不存在时打印MA37B_FMG_OPTION_UNAVAILABLE并沿用旧版原生初始化设置。不创建无效的同名变量，不关闭FMG，不放宽Flow Type、CFL、保存和监控检查。FMG默认无黏初始化的背景见[Ansys FMG说明](https://innovationspace.ansys.com/courses/courses/topics-in-ansys-fluent-solution-initialization/lessons/initialization-of-compressible-flow-analysis/?template=academic)。

上传更新后的run_fluent_cluster.py、run_fluent_batch.py、fluent_case.jou.in和集群运行说明.md；网格与manifest保持本轮已生成文件。实际启动由runner读取fluent_case.jou.in重新生成run.jou；不能复用失败目录里的旧run.jou直接启动。源码和本包静态prepared_journals同步更新兼容块，正式运行仍以当前模板为准。

服务器21.1请明确指定--tui-version 21.1；该参数只是TUI兼容版本，不是选择Fluent程序。失败目录保留，使用--retry-failed按既有检查归档、从网格重试无已保存流场的失败项；已有有效流场不会被此开关强制覆盖。若原CTRL+C后仍有工作进程，先在相应节点核对它们的实际状态，锁占用时不要重复提交或删除锁。

先在node03验证一个实际工况，使用原用户85核/3000步/800最小步/1e-4阈值：

~~~bash
PYTHON_BIN=/home/dell/anaconda3/bin/python bash ./run_fluent_cluster.sh --mach 1.4 --case MA37B_Fluent_0_Ma1p4_REF --nodes node03 --nproc 85 --iterations 3000 --min-iterations 800 --tol 1e-4 --gui off --remote-python /home/dell/anaconda3/bin/python --fluent-bin /opt/ansys_inc/v211/fluent/bin/fluent --tui-version 21.1 --retry-failed --output summary
~~~

当前320工况的完整重试命令为：

~~~bash
PYTHON_BIN=/home/dell/anaconda3/bin/python bash ./run_fluent_cluster.sh --mach 1.4 4 8 12 --nodes node03 node04 node05 node07 node08 --nproc 85 --iterations 3000 --min-iterations 800 --tol 1e-4 --gui off --remote-python /home/dell/anaconda3/bin/python --fluent-bin /opt/ansys_inc/v211/fluent/bin/fluent --tui-version 21.1 --retry-failed --output summary
~~~

该任务的自动SSH完整日志分别位于：

~~~text
results_analysis/cluster_logs/Ma1p4_4_8_12_node03_node04_node05_node07_node08/node03.log
results_analysis/cluster_logs/Ma1p4_4_8_12_node03_node04_node05_node07_node08/node04.log
results_analysis/cluster_logs/Ma1p4_4_8_12_node03_node04_node05_node07_node08/node05.log
results_analysis/cluster_logs/Ma1p4_4_8_12_node03_node04_node05_node07_node08/node07.log
results_analysis/cluster_logs/Ma1p4_4_8_12_node03_node04_node05_node07_node08/node08.log
~~~

总入口会打印实际完整路径。在其它终端进入共享目录后分别跟踪，例如：

~~~bash
# 终端A：node03的详细进度/窗口峰峰值/错误
 tail -f results_analysis/cluster_logs/Ma1p4_4_8_12_node03_node04_node05_node07_node08/node03.log
# 终端B：node04
 tail -f results_analysis/cluster_logs/Ma1p4_4_8_12_node03_node04_node05_node07_node08/node04.log
~~~

tail终端只读日志，关闭它不提交、重试或结束计算。也可用已有--launch manual产生逐节点独立计算终端命令；没有交互菜单，不自动创建GUI终端窗口。日志目录按Ma及节点列表固定命名，重新运行在对应节点日志追加新的会话分隔行；原生每工况fluent.log/trn和case_result.json仍保留。集群摘要增加output_mode、node_logs和log_errors字段。
