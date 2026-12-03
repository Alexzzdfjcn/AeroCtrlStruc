# batch_max37b_cbaero.py 使用说明

## 作用与三种模式

递归处理同名.cbaero/.msh文件对，检查输入、初始化STP及标签、按项目串行调用CBAERO并检查原生输出。当前默认根目录统一包含编号0～60，共305个项目。

| 命令模式 | 行为 |
|---|---|
| 不带执行选项 | 只读检查，不写配置或状态，不启动软件 |
| --prepare-only | 只初始化配置，不求解 |
| --run | 初始化后串行求解 |
| --resume | 附加选项；重新检查并复用本批完成记录中已通过的结果 |

--prepare-only与--run互斥。已有结果的当前项目应带--resume；它不会覆盖失败现场或跳过验收。

## CMD准备

以下命令在Windows命令提示符CMD中使用：

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DOE_DATA=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation"
set "DOE_ROOT=%DOE_DATA%\MAX37B_DOE_BGparam"
set "DOE_STP=%DOE_DATA%\CBAERO\Batch_test\test_1\test_1.stp"
~~~

## 具体使用

先只读检查整个批次：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "%DOE_ROOT%" --setup-template "%DOE_STP%" --resume
~~~

只初始化：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "%DOE_ROOT%" --setup-template "%DOE_STP%" --resume --prepare-only
~~~

确认需要运行后，初始化、复用已完成项目并串行求解其余项目：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "%DOE_ROOT%" --setup-template "%DOE_STP%" --resume --solver-mode auto --run
~~~

也可以直接调用现有根目录启动文件：

~~~cmd
"%DOE_ROOT%\run_cbaero_batch.bat"
~~~

该BAT是运行入口，包含--run。只检查时使用前面的Python命令。

单独检查编号0的五个项目：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "%DOE_ROOT%\MAX37B_DOE_BGparam_0" --setup-template "%DOE_STP%" --resume
~~~

编号0有自己的五项目完成记录，因此可单独续算。若直接指向某个H/Ma目录而该目录没有自己的完成记录，已有结果不会因加--resume就被自动采用。

## 其它项目及GUI备用

其它项目已经有完整同名STP/标签时，可不指定外部模板：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "E:\OtherProject\CBAERO"
~~~

该路径应替换为实际目录。新项目只有主控/MSH、拓扑不同且没有可用STP时，可在解锁的Windows桌面上用GUI保存初始配置：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "E:\OtherProject\CBAERO" --init-mode gui --prepare-only
~~~

GUI模式会启动CBSETUP、定位本次进程窗口、发送Ctrl+S、等待保存稳定并关闭窗口；需要pyautogui和pywin32。主控文件保存前后核对并恢复原字节，避免GUI格式化精度改变工况。超时或保存不完整时停止，不进入求解。

## 全部参数

| 参数 | 默认值与含义 |
|---|---|
| --root 目录 | 默认MAX37B_DOE_BGparam；递归扫描项目 |
| --exclude-dir 子目录 | 可重复；相对路径基于root；只允许root内的子目录。默认不排除，编号0已纳入 |
| --setup-template 文件.stp | 可选；省略时使用各项目自己的STP |
| --init-mode text或gui | 默认text；复制文本设置或用CBSETUP保存 |
| --prepare-only | 初始化配置，不求解 |
| --run | 初始化并求解 |
| --resume | 复核并复用有正常完成记录的结果 |
| --cbaero 程序路径 | 覆盖CBAERO程序查找结果 |
| --cbsetup 程序路径 | 覆盖CBSETUP程序查找结果 |
| --gui-timeout 秒 | 默认60，必须为正的有限值 |
| --solver-timeout 秒 | 默认3600，单项目总预算；可设7200 |
| --solver-mode auto或cases或direct | 默认auto；所有Mach及工况数量均优先direct，仅已识别退出析构异常单次改用cases；显式选择不自动改路 |
| -h / --help | 显示帮助 |

## 配置来源、软件及文件

- 文本模板同目录必须有同名MSH和完整TaggedRegions。节点数、三角形连接顺序和面元属性须一致；坐标可不同。
- 保留各项目自己的工况、参考量、共同力矩参考点、scale及流动设置；模板提供实际面元方法和分组。
- 附件包括STP及可用OPT、ADB2TRAJ、FLEX、CBTPS和标签。完整单BodyGroup的面元标签为1～14562，这是原生面元编号，不改为外形编号0。
- 当前支持native三角面MSH、FileType=fast及Control Surfaces=0。动压列表用bar，长度/面积用m/m2。
- 软件优先从PATH查找，后备目录 D:\cbaero\CBAERO\cbaero605-cygwin。仅给子进程补齐CBAERO_TABLES、CB_LIC_FILE、CB_BIN_DIR，不修改系统环境。
- Windows使用独立隐藏控制台采集日志。项目级仍串行；cases方式在项目内部使用原生-mp 2分发。
- 单工况项目也遵循上述auto规则；显式指定cases或direct时照此执行，不再强制改为direct。
- 对已核实的本机Windows x64 CBAERO 6.0.5，direct自动调用[cbaero_native_compat.py](cbaero_native_compat_README.md)，在搜索指针表分配后按实际维度清零，修复未初始化空槽导致的退出析构崩溃。安装文件、气动设置和原生验收不变；其它程序版本不套用该地址。
- 2026-11-16修正auto策略：不再把Ma≥1的多工况项目优先送入cases。原生-mp子进程不受当前兼容层保护，MA37B_DOE_Base实际记录中出现大量cases退出后再用direct重复计算；现在各Ma直接优先使用受保护的direct。direct/cases控制进程组织，不修改主控中的气动方法、工况或参考量。

## 旧批次仍在运行时

正在运行的Python主进程已加载旧代码，修改脚本不会让它自动切换策略。已有BAT使用`--solver-mode auto`，下次重新启动即采用新的direct优先策略，无须修改BAT，也无须重算已通过的项目。

不要在旧批处理运行时再启动同一目录的求解。续算仍使用原BAT或下列CMD命令：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "%DOE_DATA%\MA37B_DOE_Base" --resume --solver-mode auto --run
~~~

切换应在当前项目完成并保存记录后进行。若在项目求解中按Ctrl+C，当前项目可能留下未验收的日志和结果，脚本会保留现场并拒绝覆盖；不要删除或手改完成记录来跳过检查。失败归档中的stackdump保留为历史证据，不参与已通过项目的当前现场检查。

## 完成判据与失败处理

- 要求正常退出码、原生结束标记、当前现场无stackdump、24张必要系数表完整有限且工况匹配、ADB非空；cases还核对原生子工况及合并数据。
- 必要表为CFx/CFy/CFz/CMx/CMy/CMz/CLw/CDw的Pres/Visc/Totl。提取CS另由提取脚本检查CSw.Totl.dat。
- 只对已识别的本机6.0.5 TRI_LOCATE退出析构异常，在结果完整等条件同时满足后归档新文件，再改路重试一次；单工况同样适用。未知崩溃、超时或缺结果不会这样重试。出现结束标记或完整系数表但进程崩溃，仍不能直接算作成功。
- 原失败现场保存在各项目results_analysis，成功结果和历史归档分开。目录监听导致WinError 5时有限重试，必要时逐项归档并支持失败回滚，不强关资源管理器或改ACL。
- 状态JSON、文件说明及任务说明采用临时写入后替换；替换遇到Windows错误5/32/33时，每0.25秒重试，最多10秒，并输出等待路径。持续失败仍停止，不删除原目标文件或忽略状态写入失败。临时文件回读检查和清理保持启用。
- cases不生成集中.stg及普通气动计算未使用的AddedMass.dat；不把系数/ADB检查通过扩展为所有可视化附属格式或气动工程精度通过。
- 首个初始化、求解或输出检查失败即停止。正常结束返回0，异常返回1。

## 状态位置与常见问题

- 逐项目日志：项目名.solver.log；状态：root\results_analysis\analysis_summary.json，stage为CBAERO初始化与求解。
- 实际采用搜索表初始化兼容时，日志含`[native_compat]`，完成记录中的`native_compat`为`search_pointer_initialization_v605`。
- root\analysis_summary.json是Sculptor记录，本脚本不覆盖它。
- --resume仍会拒绝失败记录、没有对应记录的已有结果，以及晚于日志的主控/MSH/STP/COR输入；不要通过改时间或修改JSON冒充复用通过。
- 存在DataBaseCases通常表示原生分发现场未完成，先保留现场排查。
- 同内容配置可复用，不同配置、截断标签或部分GUI配置会报告冲突路径。

输入准备见 [prepare_max37b_cbaero_README.md](prepare_max37b_cbaero_README.md)；读取结果见 [extract_cbaero_coefficients_README.md](extract_cbaero_coefficients_README.md)。
