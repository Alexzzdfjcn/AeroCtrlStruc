# 方案 B：无动力变构解锁零 CFD 预筛

入口为 `DOE_Calcu_process/run_morph_unpowered_unlock_prescreen.py`。独立输出固定为 `output/MA37B_Morph_unpowered_unlock_prescreen/`，不会改动历史任务、配置或采用点。仅使用本机 Python 与一次正式 MATLAB；Sculptor、Pointwise、Fluent、CBAERO、MSC Nastran 和 SSH 调用均为零。

## 参数与无参数行为

| 参数及别名 | 类型／单位 | 默认 | 作用、范围与组合 |
|---|---|---|---|
| `-h`、`--help` | 布尔开关 | 关闭 | 显示帮助并以 0 退出，不读输入或启动 MATLAB；两者等价 |
| `--run` | 布尔开关 | 关闭 | 完整只读原生提取、一次本机 MATLAB、后处理和报告；与 `--postprocess-only` 互斥 |
| `--postprocess-only` | 布尔开关 | 关闭 | 核验完整计算产物及轨迹，只重建三图、报告和运行摘要；缺项报错，不补算、不启动 MATLAB |

没有必填参数，无交互菜单。无参数只校验前置输入和输出状态，记录 `PREPARED_NOT_RUN`、MATLAB=0；不提取原生单边数据、不补全计算。开关不接受值或多值，不支持重复指定；同一开关重复虽被 argparse 合并，不能增加调用次数。仅有上述三个设置；没有站位、工况、核数、重试、重算或图形界面的 CLI 选项。

相对入口路径以当前终端工作目录解析；源码中的项目路径根据脚本自身位置确定，结果路径与终端位置无关。MATLAB 固定为 `D:/Program Files/MATLAB/R2026b/bin/matlab.exe`，以 `-batch` 无交互执行，超时固定 14400 s；路径、超时均非 CLI 可调。没有任务专用环境变量；不从环境变量覆盖工况、输出、求解设置。建议 Python 使用 `D:/anaconda3/envs/pyNastran/python.exe -B -X utf8`；脚本也设置 `sys.dont_write_bytecode=True`，避免写入历史源码目录的字节码。

## 前置输入与固定口径

- `output/MA37B_Morph_9pt_Screening/results_analysis/`：3A几何／质量惯量、50行3B原生局部模型及完整公共参考量中央增量；ModelDesign 内对应原生 CBAERO 载荷／日志只读提取。调用提取函数不启动 CBAERO。
- `output/MA37B_Morph_Fluent_Validation/results_analysis/fluent_rigid_model_inputs.csv`：M00 五 Ma 正负 Fluent 锚点及 M01 Ma0.6/8/12、M08 Ma1.4 独立标定。
- `output/MA37B_Base_unpowered_piecewise_xns_xc_diagnosis/results_analysis/`：全部36站位×5Ma静态回归及 M00 在7.350／8.839 m的默认／优选R1回归。
- Knee MAT 提供实际冻结点大气、速度；4D优化 MAT 提供归一化 L/D 分母；`x_b_star.json`只核验冻结外形／质量；`project_config_rigid_r1_closed_loop.json`只读提供舵机、限位、时序、尺度与约束。任务固定值优先由新入口规定，不能通过历史配置的推力字段启用推力。

T≡0、n_z=[1,1,1,0.89,0.75]；Ma=[0.6,1.4,4,8,12]；3A分布／内禀裸结构惯量加4000 kg @ BASIC [x_ns,0,0] m，三维Steiner及FRD力矩转移。十构型全部参与，未筛除失败构型。x_ns=[6.839,13.339] m、0.25 m基础步长，额外并入7.350、8.839与Step1B全部站位；M00和十点PM可行边界附近以0.05 m加密。

主轨 `single_sided_delta`：M00 Fluent 各侧＋同侧变构CBAERO增量；对照轨 `central_delta`：M00 Fluent 各侧＋原3B中央增量。完整6×5矩阵保留守恒转换产生的交叉项。原生局部模型沿用3B分量约定，升降舵原始导数取CX/CZ/Cm；其他零点／导数取3B已核验模型。Ma0.6无负侧Fluent，负锚点沿用正侧并标记 `NO_NEGATIVE_SECANT_EXTRAPOLATED`。M08 Ma1.4始终披露跨声速SM／Cn_beta_dynamic独立标定失配。

静态沿用Step1B：五方程、|δe|≤20°、L/D归一化≥0.95、SM_min=[−0.15,0.02,0.02,0.02,0]、Cn_beta_dynamic>1e-10、Ma≤1.4要求LCDP>1e-10、CD>0。舵偏无外推另要求|δe|≤15°且所用负侧Fluent可用。攻角覆盖另报。K_A为五Ma等权平均归一化L/D，静态失败时留空。

三代表硬件为7.350 m、8.839 m及PM十点最大K_A站位，优先五Ma舵偏无外推子集，否则20°可行子集；并列选最靠近7.350 m。若无可行站位明确报告最小违约诊断点。站位重复时增选Ma4舵余量最宽的不同站位。Ma4／Ma1.4专项目标及优选站位五Ma PM与M00按简报去重；M00两历史站位全五Ma另作R1精确回归。

控制复用 `unpowered_piecewise_xc_search`：45粗搜＋20局部权重、八状态LQI＋两二阶舵机的十二状态、双输入[δe,δa]，跟踪[Δα,Δφ]；dt=0.002 s、15 s、20 Hz／0.70、舵位20°／10°、速率60°/s、GM≥6 dB、PM≥45°。默认与优选各保存两条7501点完整轨迹。不输出推力裕度。控制预算、输入和约束不随方案改变。

## 常用命令与自测顺序

在项目根目录的PowerShell执行：

```powershell
& D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_morph_unpowered_unlock_prescreen.py -h
& D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_morph_unpowered_unlock_prescreen.py
& D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_morph_unpowered_unlock_prescreen.py --run
& D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_morph_unpowered_unlock_prescreen.py --postprocess-only
```

自测前用Python的 `build_anchors(OUTPUT/'results_analysis')` 只读生成本任务锚定测试夹具；它只提取已有原生结果、不调用MATLAB或求解器。MATLAB新增测试需要该200行夹具。正式 `--run` 再次核查提取，不复用测试作为正式求解证据。自测启动次数单列，不计正式MATLAB调用。

```powershell
& D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 -m unittest tests/test_morph_unpowered_unlock_prescreen.py tests/test_base_unpowered_piecewise_xns_xc_diagnosis.py -v
```

MATLAB中先对三个新增函数和新增测试执行 `checkcode(file,'-id')`，要求0告警，再执行：

```matlab
addpath('matlab/rigid6dof');
r = runtests({'tests/matlab/test_morph_unpowered_unlock_prescreen.m', ...
    'tests/matlab/test_unpowered_piecewise_xns_xc_diagnosis.m'});
assert(all([r.Passed]));
```

Python单测只使用合成／只读输入和临时目录，禁止真实subprocess。自测不能触发外部求解器。

## 输出、状态和恢复

根部仅有 `任务说明.txt`、`prescreen_request.json` 与唯一 `results_analysis/`。后者包含10份核心CSV、`matlab_prescreen_summary.json`、`analysis_summary.json`、`verification_checks.json`、锚定检查与独立Fluent模型输入、完整轨迹、必要日志、三张300DPI英文mathtext图、`morph_unpowered_unlock_prescreen_report.md` 和UTF-8 `文件说明.txt`。CSV的m、kg、kg·m²、deg及每rad导数见文件说明。析因CSV中高−低效应=2b，保留八项完整重构；中央敏感性差定义为主轨−对照轨。

`recommended_next_fluent_matrix.csv`仅建议，状态一律 `RECOMMENDATION_ONLY_NOT_RUN`。M00及至少在一个代表硬件上静态＋R1通过、且未被已有独立Fluent静态检查否决的变构目标列为核心成对验证，其余为可选模型诊断或已有Fluent失配对照；`minimum_required_cases`只累加核心行。两攻角×至少三舵偏＋两横侧向检查点的规模未扣除可严格复用的已有样本，实际新增数须后续核对。各构型对代表硬件取实际工作包络并集，`hardware_stations_covered_m`列出站位，公共参考量载荷可转移到各硬件质心；本入口不创建或执行外部算例。

正常退出码0；输入／数据／数值／来源保护／布局失败为1；未知参数或互斥参数为2。静态不可行、R1未通过和覆盖不足不等于程序失败，均保留数值与原因，完成状态为 `COMPLETED_WITH_MODEL_COVERAGE_LIMITATIONS`。无参数为 `PREPARED_NOT_RUN`，异常为 `FAILED`。

同目录写入对应产物，不建时间戳、快照、jobs或models目录，不清理来源。每模式在RAM比较全部历史output与ModelDesign文件库存及源码／文档／关键输入内容，要求changed_files=0；只保留计数。已有正式MATLAB调用达到1后再次 `--run` 拒绝，不自动重试／续算；完整产物可用 `--postprocess-only` 重建图报告。正式调用失败且结果不全时保留现场并报告，不能用后处理补算；新增求解或重算必须另行授权。

同硬件变构收益只在相同x_ns、结构参数、质量预算及共同控制预算下比较；跨站位差异称为质量—变构联合设计差异。离散样本通过不证明连续变构域、过渡、全弹道、结构弹性或ASE可行。
