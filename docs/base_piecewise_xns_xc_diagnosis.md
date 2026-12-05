# 固定外形零 CFD 分段舵效、x_ns 与 x_c,k 独立诊断

本任务只读已验收 Fluent 正负舵偏模型和 3A 共享硬件，不修改采用点。Python 入口为 `DOE_Calcu_process/run_base_piecewise_xns_xc_diagnosis.py`，MATLAB 入口为 `matlab/rigid6dof/run_base_piecewise_xns_xc_diagnosis.m`。输出固定在 `output/MA37B_Base_piecewise_xns_xc_diagnosis/`，没有交互菜单。

## 环境与输入

Python 使用 `D:/anaconda3/envs/pyNastran/python.exe`，需要标准库、NumPy、Matplotlib。正式计算需要 MATLAB 与 Control System Toolbox（`lqr`、`lyap`、`ss`、`allmargin`、`ctrb`）；不需要 Optimization Toolbox、Parallel Computing Toolbox，也不调用 Simulink。实测版本见结果摘要，不能由配置路径推定实际版本。

只读输入如下，路径均相对于项目根目录，脚本从自身位置定位项目，不依赖启动时的当前目录。

| 输入 | 实际用途 |
|---|---|
| `output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv` | 既有正/负割线六分量与参考量，取 M00 五 Ma、M01 三 Ma |
| `output/MA37B_Morph_9pt_Screening/results_analysis/geometry_9pt_mass_inertia.csv` | 3A 裸结构分布质量、质心与完整惯量；不采用旧集中近似惯量 |
| `output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json` | 只读校验采用状态、固定外形参数、31535.26710577486 kg 裸质量、4000 kg 非结构质量与 7.350 m 原布置 |
| 同目录 `knee_backsubstitution_results.mat` | 沿用各 Ma 的 rho、声速和速度；不继承旧硬件惯量 |
| `output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/kriging_4d_opt_results.mat` | 仅取原五 Ma L/D 归一化参考 `reference`，不重新训练代理或优化外形 |
| `project_config_rigid_r1_closed_loop.json` | 全部 R1 仿真、权重缩放、裕度和数值容差 |

运行前后在内存中比较五个受保护历史 output 目录和整个 `E:/Project/PanxDissertation/ModelDesign/` 的文件路径、大小和纳秒修改时间；直接输入及 `AGENTS.md`、`PROJECT_STATE.md`、`organize.md` 另比较文件内容摘要。比较记录只保留总数与 PASS/FAIL，不写哈希台账。Python 建议带 `-B`，避免产生输入目录下的 Python 缓存。

## 完整命令行参数

所有参数均为可选的单值开关或单值选项，无必填项、无多值参数。布尔开关重复仍为true，路径/数值选项重复时最后一次生效。没有短别名的参数表中明确为“无”。

| 参数及别名 | 类型/单位 | 默认值 | 作用、范围与前置条件 |
|---|---|---|---|
| `-h`、`--help` | 布尔帮助开关 | 关闭 | 打印帮助并退出 0；不做来源扫描、不启动 MATLAB |
| `--run`（无别名） | 布尔开关 | false | 执行全部 MATLAB 分段配平、扫描和权重寻优，随后绘图、写报告；需要可执行 MATLAB、工具箱和全部输入；与 `--postprocess-only` 互斥 |
| `--postprocess-only`（无别名） | 布尔开关 | false | 仅读取本任务完整 CSV/JSON 与轨迹，重建两图、对照表和报告；缺项失败，不补算、不启动 MATLAB；与 `--run` 互斥 |
| `--matlab`（无别名） | 单个文件路径 | `D:/Program Files/MATLAB/R2026b/bin/matlab.exe` | 正式计算使用的 MATLAB 可执行文件；路径含空格需引号。仅 `--run` 时检查并使用。用户给相对路径时按启动目录解析，建议绝对路径 |
| `--matlab-timeout-s`（无别名） | 有限正浮点数/s | 14400 | 仅 `--run` 的 MATLAB 批处理超时；所有模式均校验必须 >0。超时退出失败，不自动重算或续跑 |

无参数时只校验来源、前后内存保护并生成/更新 `任务说明.txt`、`results_analysis/文件说明.txt`、`analysis_summary.json`，状态为 `PREPARED_NOT_RUN`、退出码 0，不生成运行请求、不启动 MATLAB。已有计算数据不会被 dry-run 删除，但本次摘要状态会改为准备态。没有环境变量覆盖、额外任务配置或参数优先链：CLI 控制模式/可执行路径/超时，R1 JSON 控制既有仿真设置，其余以下口径在新模块内固定。

## 固定内部模型与预算

1. 固定 x_g*，裸结构质量 31535.26710577486 kg，共同非结构质量 4000 kg 安装在 BASIC `[x_ns,0,0] m`；全三维 Steiner 合成惯量，六分量力矩转移至当前总质心。M01 使用自己的 3A 变构质心和分布惯量。
2. 正侧 δe≥0 使用 0→+15° 割线，负侧使用 0→−15° 割线，共用零舵偏截距，严格连续。Ma0.6 无负侧数据，沿用正斜率；使用负侧时标记 `NO_NEGATIVE_SECANT_EXTRAPOLATED`。样本区间内仍为割线模型预测，不代表实际配平点有独立 CFD 验证。
3. 载荷配平沿用输入 n_z（M00 Ma0.6/1.4/4 为1，Ma8 为0.89、Ma12 为0.75）；另解严格1g完整6DOF平衡。线性化在严格配平点所在侧求导，δe=0 时取正侧；非线性 RK4 每个子步均根据当前舵偏切换。
4. 主扫描 x_ns=6.839:0.25:13.339 m，另显式包含7.350 m与两端点；粗扫可行区前后0.25 m内按0.05 m加密。无粗扫可行点时围绕违约最小点加密。按1e-9 m识别同一站位，去除浮点运算形成的重复记录；原始站位评价次数另存`raw_scan_point_evaluations`。窗口记录通过采样端点和最近外侧失败点，不声明解析连续域。
5. 五 Ma `[0.6,1.4,4,8,12]` 的静态硬约束为 |δe_load|≤20°、SM≥`[-0.15,0.02,0.02,0.02,0]`、LD_ratio≥0.95、Cn_beta_dynamic>1e-10、Ma≤1.4 时LCDP>1e-10、CD>0、严格1g推力>0；不增加严格1g舵偏≤20°作为扫描门槛。另标两类配平是否均落入已有 `[−15°,15°]` 样本，Ma0.6 负侧不计入覆盖。±30°只作参考。
6. K_A为五 Ma LD_ratio等权平均。先选无舵偏外推子窗口的最大K_A点，另记全部±20°窗口最大K_A点；没有可行点则取总违约最小点，标记 `NO_5MACH_FEASIBLE_XNS`。无可行解时仍保留名义K_A诊断值，不解释为可采用最优解。
7. 两组硬件为原 x_ns=7.350 m和诊断候选；M00全5Ma、M01仅Ma0.6/8/12，共16工况。默认 xc=`[1,1,1]`直接复用45档粗搜中的该点。粗搜为 `{0.25,1,4} × {0.0625,0.25,1} × {1,4,16,64,256}`，覆盖原6档。
8. 最佳可行前2点或违约最小前2点启动对数坐标精搜；边界 `[0.0625,16] × [0.015625,4] × [0.25,1024]`，初始对数步长ln2，失败时对应步长减半，按姿态/积分/输入循环，5轮×每轮4个候选=20个候选、40条仿真/工况。每个候选各跑俯仰/滚转，默认与优选另重放4条轨迹输出。优先满足全部R1约束，再最小化J_Ck；无可行权重时如实保留违约最小结果。预算内坐标搜索不证明全局最优。
9. R1固定继承20 Hz、ζ=0.70、dt=0.002 s、15 s、2°/5°指令，指令时刻 `[1,1.5,8,8.5] s`；升降舵/副翼±20°/±10°、速率60°/s、GM≥6 dB、PM≥45°、sigma_max<0、no_saturation和bounded。J_Ck为两条指令归一化时间RMS均值；不把±2%整定时间作为本轮新增硬门槛。完整默认缩放见只读R1 JSON；CLI不开放这些参数。

以上不是新增 CLI 配置项。无核数、图形界面、工况筛选、迭代数、续跑、失败自动重试或单点重算开关。

## 可直接执行的命令

在项目根目录的 PowerShell 中执行：

```powershell
# 仅检查/准备：0 次 MATLAB 调用
& 'D:/anaconda3/envs/pyNastran/python.exe' -B -u -X utf8 DOE_Calcu_process/run_base_piecewise_xns_xc_diagnosis.py

# 全部正式计算并出图/报告
& 'D:/anaconda3/envs/pyNastran/python.exe' -B -u -X utf8 DOE_Calcu_process/run_base_piecewise_xns_xc_diagnosis.py --run

# 指定 MATLAB 和超时
& 'D:/anaconda3/envs/pyNastran/python.exe' -B -u -X utf8 DOE_Calcu_process/run_base_piecewise_xns_xc_diagnosis.py --run --matlab 'D:/Program Files/MATLAB/R2026b/bin/matlab.exe' --matlab-timeout-s 7200

# 只提取/重建图表与报告：不补算
& 'D:/anaconda3/envs/pyNastran/python.exe' -B -u -X utf8 DOE_Calcu_process/run_base_piecewise_xns_xc_diagnosis.py --postprocess-only

# Python单测：禁止任何 subprocess 软件调用
& 'D:/anaconda3/envs/pyNastran/python.exe' -B -X utf8 -m unittest tests/test_base_piecewise_xns_xc_diagnosis.py -v
```

MATLAB 自测：

```matlab
addpath('matlab/rigid6dof');
r = runtests({'tests/matlab/test_piecewise_xns_xc_diagnosis.m', ...
              'tests/matlab/test_rigid_r1_closed_loop.m'});
assert(all([r.Passed]));
```

正式计算重复执行会重算本轮全部诊断，并在同一固定目录更新对应产物；没有自动时间戳、归档或历史清理。若中断，已完成工况CSV可能保留，但缺项的后处理会失败；用户可重新执行完整 `--run`，程序不会将旧CSV自动当作本次成功。`--postprocess-only`只复用完整的本诊断数据，不复用旧任务控制结果。

## 输出与状态

父目录根部只有 `任务说明.txt`，必要数据与报告都在 `results_analysis/`：

| 文件 | 内容/单位 |
|---|---|
| `analysis_summary.json` | 完成/失败状态、候选、预算、来源保护、软件调用、图表检查 |
| `xns_scan_cases.csv` | x_ns、Ma、两类配平、L/D、SM、Cnβ动态、LCDP、覆盖、质量/质心/六项惯量；SI、舵偏deg |
| `xns_scan_aggregate.csv` | 五Ma K_A、总违约、静态可行与无舵偏外推标志 |
| `xns_feasible_windows.csv` | 两类窗口的通过采样端点及最近外侧失败点/m；空表表示未检出 |
| `xc_search_evaluations.csv` | 每工况65档全部权重、J_Ck、极点实部/s、GM/dB、PM/deg、饱和、有界及跨零标记 |
| `xc_selected_comparison.csv` | 16工况×默认/优选共32行，与静态结果合并 |
| `trajectory_{hardware}_{case}_Ma{Mach}.csv` | 每文件默认/优选四条7501点轨迹；时间s、速度m/s、角度rad、角速度rad/s、积分rad·s |
| `m01_paired_comparison.csv` | 同硬件同Ma同控制模式的M01−M00差异与覆盖 |
| `piecewise_model_coefficients.csv` | 两硬件、八工况、裸/总质心、正/负侧完整6×5系数；C1～C6为CX/CY/CZ/Cl/Cm/Cn，term1～5为alpha_ref处截距、alpha、elevator、beta、aileron，导数/rad |
| `verification_checks.json` | 本轮MATLAB/Python单测及checkcode核查汇总 |
| `fig_xns_sensitivity_envelope.png` | 300 DPI舵偏、SM、K_A及采样窗口 |
| `fig_xc_retuning_comparison.png` | 300 DPI默认/优选峰值舵偏、J_Ck、裕度和可行状态 |
| `piecewise_xns_xc_diagnosis_report.md` | 方法、结果、解释、覆盖与Ma4补算判断 |
| `diagnosis_request.json`、`matlab_diagnosis.log`、`matlab_diagnosis_summary.json` | MATLAB实际请求、进度与数值摘要 |
| `文件说明.txt` | 实际产物用途与单位 |

退出码：0为准备成功或诊断/后处理完成；1为输入、计算、数据完整性、绘图或来源保护失败；2为命令行语法错误（含互斥冲突）。没有满足全部约束的点不等于程序错误，须读取诊断标志和逐工况表。`COMPLETED_WITH_MODEL_COVERAGE_LIMITATIONS`仅代表本任务流程完整，不能据此推定全部工况可行或获得新的CFD验收。

Ma4局部8例Fluent补算的判断、x_w^R*是否可采用及M01收益，依据本轮模型覆盖、静态约束和R1结果分别报告。本入口不准备或启动补算，不写入 `x_b_star.json`，不验证连续变构或过渡。
