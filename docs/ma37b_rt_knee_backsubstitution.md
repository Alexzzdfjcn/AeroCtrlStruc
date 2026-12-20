# 新版12区推荐固定基准独立回代

本入口对 `Adopted_RT_Knee` 完成独立结构与气动回代，比较117项 UK 预测和原生模型，并在五个冻结轨迹点锁定既有控制增益完成15 s三通道回放。阶段 A 使用原生 CBAERO 输入固定 Stage-1 融合模型，阶段 B 使用本候选30例 Fluent，比较锁定控制器与同规则重整定结果，通过后生成采用交接。

固定几何为 $x_g^*=(-529.2413116911972,11.28417323822065,-299.6594620526876)\ \mathrm{mm}$，构型编号 `61`，名称 `MA37B_RT_Base_Knee`。结构厚度 $x_s^0=[7,7,7,5]\ \mathrm{mm}$，共同非结构质量4000 kg，BASIC安装点为 $[8.55,0,0]\ \mathrm{m}$。五工况为 $\mathrm{Ma}=[0.6,1.4,4,8,12]$，高度为 $H=[5,13,29,44,52]\ \mathrm{km}$，载荷因子为 $n_z=[1,1,1,0.89,0.75]$。三输入为 $[\delta_e,\delta_a,\delta_r]$，统一 $T\equiv0$，速度和动压在各轨迹点冻结。

## 命令行与环境

从 `E:/Project/PanxDissertation/AeroCtrlStruc` 运行：

```powershell
& D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_knee_backsubstitution.py check
& D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_rt_knee_backsubstitution.py all-local --run
```

| 参数 | 类型与范围 | 默认值 | 作用与组合 |
|---|---|---|---|
| `stage` | 必填单值字符串，取值见下表，无别名 | 无 | 选择一个阶段；不可重复或同时给多个阶段 |
| `--run` | 布尔开关，无别名 | 关闭 | 执行所选阶段；省略时只核对候选文件并打印阶段和固定目录，不创建文件、不启动程序或连接服务器 |
| `--workers` | 整数，1至8，无别名 | 4 | 本机 CBAERO/FastPanel 独立项目并发数，仅相应阶段或复合阶段使用；每项目仍由原生流水线执行 |
| `--timeout` | 有限正浮点数，单位s，无别名 | 3600 | 单个 CBAERO/FastPanel 项目的超时；Sculptor 与 Pointwise 的单次超时固定600 s |
| `-h`, `--help` | 布尔开关 | 关闭 | 显示解析器帮助并退出 |

无参数运行显示用法并以2退出，不提供交互菜单。所有阶段省略 `--run` 均为干跑；`check` 即使带 `--run` 也保持只读。正常完成退出码0，参数错误2，阶段错误为非零并保留现场及异常信息。固定输入来源和输出目录由脚本位置解析，不受启动时工作目录影响；示例使用仓库根目录便于复制执行。

| 阶段 | 操作 | 前置条件 |
|---|---|---|
| `geometry` | Sculptor生成 `Zero`, `De_m15`, `De_p15`, `Da_p10`, `Dr_p15` 五套表面；检查7407节点、14810三角面及原生日志 | Sculptor 3.8与有效许可证；新版12区源工程及CBAERO模板 |
| `mass` | 原零号结构经三次控制体精确映射，身份核验及裸结构质量、质心、惯量积分 | `geometry` 完成；原 `MA37B_RT_DOE_Base_61_0/structure/structure.bdf` 与7775配置可读 |
| `cbaero` | 五工况Zero原生求解、总质量升力平衡攻角提取、20项舵偏原生求解 | 几何与质量完成；CBAERO可用 |
| `fastpanel` | 亚声速同参考攻角、侧滑零位与正5度项目 | Zero结果及参考攻角完成 |
| `coefficients` | 核对26个原生项目，提取五组、每组21项建模系数及完整原字段表 | 25项CBAERO与1项FastPanel完成 |
| `stage-a` | 顺序执行几何、质量、CBAERO、FastPanel、系数、MATLAB阶段 A | 上述环境齐备；既有优选模型和控制器可读 |
| `fluent-package` | Pointwise四网格、30例清单及Journal、三队列和便携Linux脚本，运行本地 `--all-mach --check` | 几何、质量、参考攻角完成；Pointwise及许可证可用 |
| `all-local` | `stage-a` 后执行 `fluent-package` | 同上 |
| `server-upload` | 环境探测、空目录保护、上传、核对文件数与四网格SHA-256、远端 `--check` | 本地Fluent包完整；单次子进程密码环境变量；known_hosts已登记服务器 |
| `server-launch` | 启动带CPU和预留核数保护的nohup watchdog | 本地 `server_upload.json` 已记录上传通过；远端包完整 |
| `server-status` | 读取watchdog/worker状态、Fluent进程树与原生日志尾部，更新本地和远端任务说明 | 已上传并启动watchdog；单次子进程密码环境变量 |
| `server-extract` | 远端原生 `--extract-only` 并回传CSV/JSON；验证30例与五组模型 | 30例均已保存；允许已保存迭代上限结果；单次子进程密码环境变量 |
| `stage-b` | 实算结构与原生Fluent、锁定控制器及同规则重整定；通过后冻结 | `server-extract` 导入核对通过 |
| `check` | 核对推荐点、固定硬件和控制器工况集合，打印输出位置 | 原候选JSON可读 |

脚本固定读取 `project_config_rudder_twist_7775.json`；源结构与新版12区工程只读使用。安装依赖包括 NumPy、SciPy、pyNastran、现有流水线依赖；远端阶段另需 Paramiko。本机结构环境为 `D:/anaconda3/envs/pyNastran/python.exe`，已安装 Paramiko 的 SSH 环境为 `D:/anaconda3/python.exe`。MATLAB 通过 `PATH` 中的 `matlab` 命令启动，需要 Control System Toolbox 以及既有 UK、固定融合辅助函数。MEX缓存按 `rt_mex` 既有规则写入系统临时目录。

Sculptor使用现有 `OPTIMALSOL_LICENSE` 环境设置；未继承时按原函数从Windows用户、机器配置依次读取。Pointwise沿用 `pointwise_env()` 的已安装许可证环境。此入口不更改许可证配置。Fluent运行时由watchdog在worker环境设置 `FLUENT_BIN` 及其父目录 `PATH`，固定可执行路径为 `/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent`。

## 原生计算与模型口径

结构采用原始 $6\times2\times2$ 三次控制体与BDF身份映射，检查GRID、EID、PID、材料、属性、MPC及刚性连接完全对应。积分输出为BASIC裸质心、材料自重和裸结构质心惯量；MATLAB按原 `rt_fusion` 约定将惯量转换至FRD张量，再用 `rt_mass` 完成4000 kg集中质量的三维Steiner合成。

参考攻角由Zero原生升力曲线在覆盖范围内确定：

$$
qS_{\mathrm{ref}}C_L(\alpha_{\mathrm{ref}})=n_z(m_{\mathrm{bare}}+4000)g
$$

气动力矩参考点保留实算裸结构质心。Delta四种舵偏均使用同一参考攻角；FastPanel只提供 $\mathrm{Ma}=0.6$ 的 $C_{Y\beta}$、$C_{l\beta}$、$C_{n\beta}$。提取CSV保留原 `rt_base_61_cbaero_model_coefficients.csv` 的全部字段与顺序，五工况建模所需21项共105项。

阶段 A逐项调用已冻结的Stage-1校正模型，以当前原生低保真系数和几何作输入；比较前将截距移到UK训练数据的共同参考攻角。12项质量、参考尺度与惯量比较和105项气动比较共同输出117行表。侧向裸质心另记实算值与原插值预测。

回放使用候选JSON中的 $K_{3\times8}$，不重新求解LQR；裕度直接针对此增益和当前线性化模型计算。统一步长0.002 s、时长15 s，俯仰与滚转试验使用原 `rt_command` 输入。输出到达时间、超调、8 s保持误差、15 s归零误差、侧滑、三回路裕度、纯俯仰解耦及饱和标志。阶段 B另以原权重为warm start调用 `rt_control_search`，保持原边界、种子、坐标细化预算和判据。

## Fluent包与远端启动

四网格为 `Zero`, `De_p15`, `Da_p10`, `Dr_p15`，均采用Pointwise 10 mm T-Rex、12壁面、500000/100000 mm远场。原网格核验检查最小体积为正、壁面分区完整及三角面与源面一致，顶点匹配容差为 $10^{-4}\ \mathrm{mm}$。六状态为 `REF`, `ALPHA_p5`, `BETA_p5`, `DE_p15`, `DA_p10`, `DR_p15`，五Ma共30例，与既有480例使用同一Journal模板和便携runner。

远端固定为 `panx@10.181.116.53:3389`，目录 `/home/panx/Documents/MA37B_RT_Base_Knee_Fluent_5Mach_6states`。上传前目标必须不存在或为空；已有任何文件即报错停止。三worker各64核、各10例，每worker各Ma两例。watchdog依据 `/proc/stat` 采样和归一化负载计算空闲核数，首路还要求CPU和负载均小于50%；每次启动至少保留16核。

```text
nohup /usr/bin/python3 -u watch_and_launch_fluent.py --node 3389 --threshold 50.0 --interval 20 --sample-sec 10 --stagger-sec 90 --reserve-cores 16 --consecutive 2
```

watchdog时间参数单位s；启动前须连续两次满足门限，worker之间至少间隔90 s。状态为 `WATCHING`、`PARTIAL_WATCHING` 或 `LAUNCHED`，需结合Fluent子进程及原生日志判定实际启动。Fluent固定 `min_iterations=800`, `iterations=3000`, `window=200`, `tol=1e-4`, `check_every=50`, `tui_version=24.1`, `gui=off`；worker按原规则对未收敛或发散工况关闭FMG重试一次。

密码仅由单次子进程环境变量 `MA37B_SSH_PASSWORD` 提供；入口读取后立即从进程环境移除，既有watchdog同样去除此变量。不得放入命令行参数、脚本、配置、日志或远端文件。SSH连接采用已有known_hosts与 `RejectPolicy`。下列示例在进程内以隐藏输入读取口令，逐次调用独立子进程；执行后移除父进程内的临时变量：

```powershell
$taskSecret = Read-Host 'SSH口令' -AsSecureString
$taskPtr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($taskSecret)
try {
    $taskStart = [Diagnostics.ProcessStartInfo]::new()
    $taskStart.FileName = 'D:/anaconda3/python.exe'
    $taskStart.UseShellExecute = $false
    $taskStart.WorkingDirectory = 'E:/Project/PanxDissertation/AeroCtrlStruc'
    $taskStart.Arguments = '-B -X utf8 DOE_Calcu_process/run_ma37b_rt_knee_backsubstitution.py server-upload --run'
    $taskStart.EnvironmentVariables['MA37B_SSH_PASSWORD'] = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($taskPtr)
    $taskProcess = [Diagnostics.Process]::Start($taskStart)
    $taskProcess.WaitForExit()
    $taskExit = $taskProcess.ExitCode
} finally {
    if ($taskStart) { $taskStart.EnvironmentVariables.Remove('MA37B_SSH_PASSWORD') }
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($taskPtr)
    Remove-Variable taskSecret,taskPtr,taskStart -ErrorAction SilentlyContinue
}
$taskExit
```

按顺序将上例 `server-upload` 改为 `server-launch` 和 `server-status` 各运行一次；启动约60至90 s后检查状态即可交付本轮。远端算完后，先运行 `server-extract --run`，再在结构Python环境运行 `stage-b --run`。本轮不等待30例全部结束。

## 输出、复用与恢复

三个固定目录为：

| 目录 | 内容 |
|---|---|
| `ModelDesign/Aerodynamic_calculation/MA37B_RT_Base_Knee_Validation/` | `Zero`下实算结构与5项Zero项目，`Delta`下20项舵偏项目，`FastPanel`下侧滑项目，`CBAERO_template`及隔离Sculptor工作副本；综合提取写入 `results_analysis` |
| `ModelDesign/Aerodynamic_calculation/MA37B_RT_Base_Knee_Fluent_5Mach_6states/` | 4网格、30Journal、两个清单与便携Linux脚本；网格质量、工况表、后续远端提取结果放在 `results_analysis` |
| `AeroCtrlStruc/output/MA37B_RT_Base_knee_backsubstitution/` | `results_analysis`内阶段报告、117项误差表、逐工况静态和闭环表、轨迹、MAT、摘要，以及环境、上传和启动确认记录 |

阶段 A核心文件为 `stage_a_backsubstitution_report.md`, `stage_a_117_comparison.csv`, `stage_a_static.csv`, `stage_a_closed_loop.csv`, `stage_a_trajectories.csv`, `stage_a_summary.json`。阶段 B使用相同前缀规则并在重整定五工况均通过时写出 `x_b_star_rt.json`。`analysis_summary.json`保留阶段最终结果；各根目录的 `任务说明.txt` 与各分析目录的 `文件说明.txt`解释来源、用途和当前状态。

已有输入内容一致时原流水线复用输入，已有原生完成记录须重新通过原生输入、输出和日志核验。未知或未验收求解现场停止，不自动清理。当前候选的明确许可证连接失败日志可归档为 `.license_failure.log` 后重试；已有同名归档时需先核对。Pointwise目标已存在时重新核对网格。远端非空目标不接受重复上传；上传成功后恢复监控使用 `server-status`，重启watchdog前核实进程和锁状态。

可独立重跑MATLAB评价：

```matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rt_base_opt');
rt_backsubstitution_eval('stage_a');
% 30例回传并通过导入校验后：
rt_backsubstitution_eval('stage_b');
```

MATLAB函数只接受必填的 `stage_a` 或 `stage_b` 单字符串，无额外可调参数。优化来源、固定硬件、五工况、回放输入和控制搜索规则均按既有配置读取。源码、原优选模型及历史目录不被该入口改写。

## 离线验证

```powershell
& D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 tests/run_tests.py --fast -k ma37b_rt_knee_backsubstitution -v
```

单测使用临时目录和mock，检查默认干跑、参数范围、五套舵偏控制组、隔离作用域恢复、30例与三队列、远端空目录保护、凭据环境移除和阶段 B导入失败夹具。MATLAB执行 `verify_rt_base_fixed_opt`，并对 `matlab/rt_base_opt/*.m` 全量运行 `checkcode`。文档与阶段报告复用 `run_ma37b_rt_base_fixed_opt.lint_vnote` 检查定界符及数学符号。
