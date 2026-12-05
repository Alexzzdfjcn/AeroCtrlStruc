# 无动力双通道 BTT 分段诊断使用说明

更新日期：2026-12-05。入口为 `DOE_Calcu_process/run_base_unpowered_piecewise_xns_xc_diagnosis.py`，独立输出到 `output/MA37B_Base_unpowered_piecewise_xns_xc_diagnosis/`，唯一子目录为 `results_analysis/`。输入、已有代码、前轮有推力结果与采用记录只读。

## 完整命令行参数

无必填参数、无交互菜单。无参数执行 dry-run：建立RAM来源快照、核验输入、写本任务准备说明与 `analysis_summary.json`，不调用MATLAB、不创建运行请求、不由历史结果推断完成。

| 参数及别名 | 类型、作用 | 默认值、范围与关系 |
|---|---|---|
| `-h`、`--help` | 显示帮助并退出 | 不建立输出或快照；退出码0 |
| `--run` | 布尔开关，调用一次本地MATLAB完成全诊断，再配对、画图、写报告 | 默认false；与 `--postprocess-only` 互斥；需要MATLAB及Control System Toolbox |
| `--postprocess-only` | 布尔开关，仅核对已有完整CSV/JSON/轨迹，重建配对表、三图和报告 | 默认false；与 `--run` 互斥；零MATLAB调用，缺项失败而不补算 |
| `--matlab` | `Path`，MATLAB可执行文件路径；无其他别名 | 默认 `D:/Program Files/MATLAB/R2026b/bin/matlab.exe`；含空格需加引号；相对路径以Python启动工作目录解析，不搜索PATH；仅 `--run` 使用 |
| `--matlab-timeout-s` | `float`，本次正式MATLAB子进程超时，单位s | 默认14400，必须有限且>0；仅 `--run` 等待时使用，但所有模式均验证数值有效性 |

每个参数接受一个值或一个开关，不接受多值列表；同一值参数重复时以最后一个为准，布尔开关重复仍为true。不支持指定单工况、核数、界面、搜索轮数、停止准则或失败自动重试；不能把源码或只读JSON中的固定设置当作CLI选项。

## 固定模型与配置来源

所有输入／输出以入口脚本推导的项目根目录为基准，与启动目录无关。无本任务专用环境变量覆盖、无配置自动发现。标准 `PYTHONDONTWRITEBYTECODE=1` 可用于避免单测产生缓存；正式入口也关闭导入缓存写入。MATLAB自身的安装、许可及系统环境仍须可用。

只读输入为：

- `output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv`：正／负割线六分量，Ma0.6负侧无样本时沿用正斜率并标外推。
- `output/MA37B_Morph_9pt_Screening/results_analysis/geometry_9pt_mass_inertia.csv`：3A裸结构质量、质心与完整惯量。
- `project_config_rigid_r1_closed_loop.json`：读取物理尺度、舵机、限位、指令时序、时间步长与时长。已有推力字段保持原样，不接入新模型。
- `output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json`：核验冻结外形与原站位7.350m；同目录 `knee_backsubstitution_results.mat` 仅提供各Ma大气参数。
- `output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat`：只读原 `reference` L/D归一化分母，保持两轮K_A可追溯。
- `output/MA37B_Base_piecewise_xns_xc_diagnosis/results_analysis/xc_selected_comparison.csv`：32条历史有推力1g对照，不运行其入口。

没有输入优先级冲突：上述来源各司其职，CLI仅覆盖MATLAB路径与等待超时。气动、质量、参考工况不接受环境或命令行替换。复用既有 `piecewise_diagnosis_parameters`、`piecewise_elevator_model`、`piecewise_xns_windows`、`base_load_trim` 及Python只读辅助函数。

固定口径如下：

- `T≡0`、`V=P.speed0`、`q̄=ρV²/2`，`n_z=rows.n_z(1)=[1,1,1,0.89,0.75]`；只跟踪 `[Δα,Δφ]`，抑制β，双输入 `[δe,δa]`。β重力项按给定冻结点公式实施；与完整重力投影的高阶差项在报告中说明。
- 六刚性状态 `[α,β,p,q,r,φ]`；五未知量分段配平内部无量纲残差<1e−12、完整RHS<1e−8；对称载荷解仅作交叉核对。
- 八状态LQI加双二阶舵机成为12状态。尺度α=2°、β=0.05rad、p/q/r=10°/s、φ=5°、积分[2°,5°]×2s，输入各5°。`xc=[attitude,integral,input]`；中心差分步长1e−5与减半核对<1e−6；可控性秩8、两步CARE精化后相对残差<1e−7。
- 舵机20Hz、ζ=0.70，升降舵±20°、副翼±10°、舵速60°/s，积分钳位；每RK4子步投影。物理±30°仅作图上参考，不放宽实际20°限位。GM/PM沿用前轮allmargin绝对幅值约定，仅双气动通道分别≥6dB／45°，最大闭环极点实部<0。
- `dt=0.002s`、时长15s、7501步；攻角+2°／滚转+5°各一条试验，1～1.5s余弦上升、1.5～8s保持、8～8.5s回零。R1另要求无饱和、有限、|α|<85°、|β|<45°、|φ|<85°。
- 裸结构31535.26710577486kg、非结构质量4000kg@[x_ns,0,0]BASIC，三维Steiner合成；外形固定。
- `x_ns=6.839:0.25:13.339`含7.350m，可行点附近0.05m加密。静态阈值|δe|≤20°、SM≥[−0.15,0.02,0.02,0.02,0]、L/D比≥0.95、Cnβ,dynamic>1e−10、Ma≤1.4时LCDP>1e−10、CD>0、配平收敛。优先无舵偏外推的硬约束最大K_A点，无覆盖子集则选硬约束最大点，无可行点保留最小违约诊断点。
- 两硬件baseline/candidate；M00_ref五Ma、M01_center Ma0.6/8/12，共16工况。每工况45粗搜 `{0.25,1,4}×{0.0625,0.25,1}×{1,4,16,64,256}` 加20次有界对数局部精搜，范围 `[0.0625,0.015625,0.25]`～`[16,4,1024]`，共1040次权重评价。默认[1,1,1]与优选各一条记录，共32条、16个完整轨迹CSV。

## 可直接运行的命令

在项目根目录的PowerShell执行。按本轮授权，正式MATLAB诊断只运行一次；以下替代参数示例不意味着需要逐条重复计算。

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
# 仅检查／准备
D:\anaconda3\envs\pyNastran\python.exe DOE_Calcu_process/run_base_unpowered_piecewise_xns_xc_diagnosis.py
# 实际诊断，正式调用MATLAB一次
D:\anaconda3\envs\pyNastran\python.exe DOE_Calcu_process/run_base_unpowered_piecewise_xns_xc_diagnosis.py --run
# 仅复验／重画／重写报告，不补算
D:\anaconda3\envs\pyNastran\python.exe DOE_Calcu_process/run_base_unpowered_piecewise_xns_xc_diagnosis.py --postprocess-only
# 替代运行示例：本地MATLAB路径和超时
D:\anaconda3\envs\pyNastran\python.exe DOE_Calcu_process/run_base_unpowered_piecewise_xns_xc_diagnosis.py --run --matlab 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe' --matlab-timeout-s 7200
# 帮助
D:\anaconda3\envs\pyNastran\python.exe DOE_Calcu_process/run_base_unpowered_piecewise_xns_xc_diagnosis.py --help
```

首次运行前可执行自测（MATLAB自测与正式诊断分开计数）：

```powershell
& 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe' -batch "addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof');verify_unpowered_piecewise_xns_xc_diagnosis('E:/Project/PanxDissertation/AeroCtrlStruc','E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_Base_unpowered_piecewise_xns_xc_diagnosis/results_analysis');"
D:\anaconda3\envs\pyNastran\python.exe -m unittest tests/test_base_unpowered_piecewise_xns_xc_diagnosis.py tests/test_base_piecewise_xns_xc_diagnosis.py -v
```

自测输出目录需已通过dry-run准备。MATLAB验证函数对全部新增.m（含本轮测试与验证函数）执行checkcode，随后runtests运行新增测试、`test_piecewise_xns_xc_diagnosis.m` 和 `test_rigid_r1_closed_loop.m`。Python测试mock所有子进程，不借测试调用真实求解器。

## 状态、复用与保护

成功准备为 `PREPARED_NOT_RUN`；正式数据完整后为 `COMPLETED_WITH_MODEL_COVERAGE_LIMITATIONS`，不等于工程采用。错误为 `FAILED`，简短原因进入JSON；CLI成功退出0、执行异常退出1、参数解析错误退出2。

所有模式启动时在RAM记录原五历史任务、前轮分段诊断、ModelDesign的文件元数据，并对全部输入、三份文档、PROJECT_STATE.md、organize.md及源码内容作保护；结束时比较，差异立即失败。快照在三份文档修订完成后建立，不保存哈希台账或冻结清单。程序不清理来源或历史目录。

`--run` 不断点续算，重新执行将更新本任务固定输出文件；本轮仅授权一次正式执行。无自动重试、无自动归档或时间戳子目录；MATLAB调用失败时保留本任务已有产物，不能由部分CSV判为成功。若完整MATLAB数据已生成而图表处理失败，修复本轮新Python入口后可用 `--postprocess-only` 恢复，不增加MATLAB调用。

`--postprocess-only` 要求MATLAB摘要、扫描表、窗口表、1040次评价、32条记录、64组系数及16个完整轨迹CSV全部存在且通过核验；不会恢复缺失轨迹、补权重或补CFD。32条历史配对还核对实际x_ns，站位不同则拒绝当成同硬件比较。动态差包含控制架构变化，报告不将J_Ck差全部归因于移除推力。

主要结果在 `results_analysis/`：无动力科学报告、`powered_vs_unpowered_comparison.csv`、扫描／搜索／轨迹CSV、三张300DPI PNG、`analysis_summary.json`、`verification_checks.json`和必要MATLAB日志／请求。根部 `任务说明.txt` 与 `results_analysis/文件说明.txt` 给出来源、状态、用途、字段和单位。
