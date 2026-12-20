# MA37B 12 区方向舵／翼尖扭转离线核验

`verify_ma37b_rudder_twist.py` 生成壳翼盒基准与 SOL103 输入，检查结构几何、RBE3 依赖及部件运动秩、闭合蒙皮包容和 11 个升力面部件的 CAERO1／SPLINE1／CORD2R。指定角点目录后，继续核验原生表面复现、材料映射、参考单元质量守恒及角点 CAERO 投影。脚本只使用 Python 库进行读写和数值检查。

## 环境与输入

使用项目 Python 环境 `D:\anaconda3\envs\pyNastran\python.exe`，需要已有的 NumPy、SciPy、pyNastran、Shapely 和 VTK。没有新增依赖。相对路径均以本项目根目录为基准；配置中的 `input_mesh` 也按此规则解析。本脚本没有专用环境变量。

默认基准配置由 `MA37B_DOE_Base_New/structure_config.json` 继承材料、结构布局、网格参数与全部既有 PID，新增 `region_14`／`region_15` 对应 `l_rudder`／`r_rudder`（PID 11／12，厚度 0.004 m，父部件为同侧固定尾翼）。基准质量采用结构材料自重，不启用原配置中留存的 79 t 附加质量工况；映射构型采用逐单元参考质量。两个 SOL103 输入均固定为自由边界、`EIGRL` 下限 −1 Hz、50 个模态及 `DISPLACEMENT(PLOT)=ALL`，以提取六个近零刚体模态和低阶弹性模态。`--prepare-sol144` 另在局部配置中准备固定攻角配平输入。

基准网格应对应源 `.vol` 的未施加组变形坐标。角点目录可含多层子目录；每个 `*.msh` 必须有相同目录、相同文件名主体的 `.def`。节点顺序、三角形拓扑和区域编号必须与基准一致。`--sculptor-dir` 在角点核验时必须含唯一 `.vol`。角点输出名采用相对路径并以 `__` 替换目录分隔符。

## 全部命令行参数

| 参数 | 类型、默认值 | 作用与条件 |
| --- | --- | --- |
| `-h`、`--help` | 无值 | 显示帮助并退出，不读取网格。 |
| `--config` | 单个文件路径；`project_config_rudder_twist_baseline.json` | 12 区结构配置，须能通过 `ProjectConfig.from_json` 和固定区域身份检查。 |
| `--sculptor-dir` | 单个目录路径；`E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/sculptor/MA37B_Base_New_RudderTwist` | 只读控制体来源；仅基准检查时不读取其中的 `.vol`。 |
| `--output-dir` | 单个目录路径；`output/MA37B_RudderTwist_Baseline_Validation` | 所有输出的父目录；基准固定写入其 `baseline_structure`。此参数优先于配置中的 `output_dir`。 |
| `--cases-dir` | 单个目录路径；默认省略 | 指定时递归核验全部 `.msh`／`.def` 对；空目录报错。省略时只核验基准，角点状态为 `NOT_REQUESTED`。 |
| `--prepare-sol144` | 布尔开关，无值；默认关闭 | 为包容检查通过的基准及角点准备 `sol144/`，使用 Ma=4／30 km／攻角10°固定状态，并执行完整离线交叉引用；与 `--extract-native` 互斥。 |
| `--extract-native CASE_DIR` | 单个算例目录路径；默认省略 | 只读提取 `CASE_DIR/main_sol103.*` 与 `CASE_DIR/sol144/main_sol144.*`，JSON 写标准输出；与 `--prepare-sol144` 互斥。此模式不读取配置、控制体或角点输入，也不创建输出目录；其他输入／输出目录参数不参与提取。 |

参数均非必填，没有多值或累加参数；重复指定路径参数时使用最后一次值，重复 `--prepare-sol144` 仍为开启。`--prepare-sol144` 与 `--extract-native` 同时出现时参数解析报错。无参数执行直接核验默认基准，没有交互菜单。输入格式固定为 `cbaero_msh`。网格、结构尺寸和包容容差来自配置；表面复现容差 $10^{-6}\ \mathrm{m}$、材料反解残差 $10^{-9}\ \mathrm{m}$、单元质量相对误差 $10^{-10}$、正雅可比判据固定在实现中，没有 CLI 开关。

Sculptor 3.8.3 对同一笼体的多个组，分别基于原始控制点计算位移并相加，即 $\mathbf{p}_{\mathrm{def}}=\mathbf{p}_0+\sum_g[T_g(\mathbf{p}_0)-\mathbf{p}_0]$；组顺序不改变变形结果，脚本采用相同口径。机身使用已有三次 `6×2×2` 场；翼尾舵支持 `2×2×2` 三线性及 `2×3×2` 展向二次笼体。两场组合为 $F=B+M-I$，并用原生角点节点独立核验。`FromFrozenMap` 对 $B$ 变换后的坐标再做逆映射复核，基准结构本身直接按 $F$ 映射。固定尾翼不需要旧 `L_tail_deg`／`R_tail_deg` 组。

`2×3×2` 的 CPT 顺序为弦向最快、展向次之、厚度最后；展向三层为翼尖、中间层、翼根。展向基函数为 $[(1-v)^2,2v(1-v),v^2]$，弦向和厚度保持线性。`.vol` 可用显式 `NUBDEG 1 2 1` 或 `DESIREDDEG 3 3 3`；后者逐方向按控制点数减一限制有效次数。两者同时存在时采用 `DESIREDDEG`；无次数声明时按控制点数推断。其他有效次数会在活动组上报错。平移组读取浮点权重，中间层的 `0.5` 权重保留；平移量由 mm 换算为 m。12 点笼体采用固定的位移累加顺序，使倒序 `.def` 也得到逐位一致的控制点。

## 常用命令

在项目根目录运行基准结构和 CAERO 检查：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' DOE_Calcu_process/verify_ma37b_rudder_twist.py
```

核验已由 Sculptor 导出的角点对，使用独立目录：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' DOE_Calcu_process/verify_ma37b_rudder_twist.py --cases-dir 'D:/MA37B_RudderTwist_Corners' --output-dir 'output/MA37B_RudderTwist_Corners_Validation'
```

指定复制到其他位置的配置、控制体和网格来源时，配置内 `input_mesh` 也须指向相应网格：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' DOE_Calcu_process/verify_ma37b_rudder_twist.py --config 'D:/MA37B_Verification/structure_config.json' --sculptor-dir 'D:/MA37B_Verification/sculptor_source' --cases-dir 'D:/MA37B_Verification/corners' --output-dir 'output/MA37B_RudderTwist_Offline'
```

准备基准和角点的 Linux SOL103／SOL144 输入：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' DOE_Calcu_process/verify_ma37b_rudder_twist.py --cases-dir 'D:/MA37B_RudderTwist_Corners' --output-dir 'output/MA37B_RudderTwist_Linux_Preparation' --prepare-sol144
```

返回原生结果后，只读提取一个算例；省略 `--output-dir`，重定向目标由调用者选择：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' DOE_Calcu_process/verify_ma37b_rudder_twist.py --extract-native 'D:/Returned/baseline_structure' > 'D:/Returned/baseline_native.json'
```

本入口负责离线准备和只读提取，不提供求解器启动、远程连接、工况筛选、核数或 GUI 参数。缺失输入时，修复来源后重跑同一命令；仅需运行无文件依赖的回归时：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' tests/run_tests.py --fast -k rudder_twist_12zone -v
```

## 输出、判定与重复执行

父目录根部写 `任务说明.txt`；父级 `results_analysis` 写 `analysis_summary.json`、`case_summary.csv` 和 `文件说明.txt`。`baseline_structure` 保留自包含的 `main_sol103.bdf` 和 `aero_model.bdf`；生成过程的临时 `material.bdf`、`connections.bdf` 在成功合并后移除。`deformed_cases/<角点名>` 写自包含的映射 `main_sol103.bdf`（参考单元 NSM 质量与内禀惯量）和 `aero_model.bdf`。两个模态输入均有 `PARAM,POST,-1`、`PARAM,GRDPNT,0`、完整执行／Case Control／Bulk 分段及 `ENDDATA`。各算例 `results_analysis` 记录包容与 CAERO 细表、属性角色及汇总。距离单位为 m，质量为 kg，惯量为 kg·m²；升力面部件数量固定为 11，CAERO1 条带数可大于 11。

## SOL144 输入与 Linux 搬运

通过的算例在 `sol144/` 下保留以下五个输入；`main_sol144.bdf` 仅引用同目录裸文件名，结构文件不含原模态执行段或 EIGRL、SPC、MPC、SUPORT：

| 文件 | 内容 |
| --- | --- |
| `structure.bdf` | GRID、壳／梁、属性、材料、RBE3；映射构型另保留 NSM／CONM2 和 `COUPMASS`。 |
| `structure_constraints_trim.bdf` | 从实际机身网格选择参考点，验证六阶刚体参考秩；两处 SUPORT 的 Z 平移配合四个 MPC／SPC1 关系，释放整体升沉、俯仰；含 `SUPDOF=35` 和 `GRDPNT=0`。 |
| `aero_model.bdf` | 11 个升力面部件及 SPLINE1、AELIST、SET1、铰轴坐标系，参考原点为当前结构质心。 |
| `aero_trim.bdf` | 固定 `ANGLEA`、`PITCH`、`URDD5`、`LRUDDER`、`RRUDDER`，仅 `ELEV` 与 `URDD3` 自由，`AEQR=1`。 |
| `main_sol144.bdf` | SOL144、SPC／MPC／TRIM 选择、ITER、`AESTOL=1e-8`、`AESMAXIT=100`、POST −1、位移／应力／力／AEROF／APRES；映射构型选择 NSM 19103。 |

固定飞行状态取 `Nastran.sol144_ma4.FLIGHT` 中的物理量：马赫数 4、密度 0.01801 kg/m³、速度 1207.2228 m/s、静压 1171.95 Pa、动压 13123.768934002761 Pa、攻角10°。本入口将高度标签明确记为 30 km；旧 `FLIGHT` 字典的历史高度标签不修改。TRIM 攻角按弧度写入，目标值为 $0.17453292519943295\ \mathrm{rad}$，其余四个固定量为零。当前设置使用原有 ITER 执行段覆盖，以便 MSC 按上述迭代次数和容差工作。

完整复制某个算例目录即可搬运 SOL103；复制其整个 `sol144/` 即可搬运 SOL144，两个主输入都可在各自目录内由服务器的 MSC Nastran 命令提交。脚本不使用配置中的 Windows 求解器路径，离线回读检查所有输入并执行完整交叉引用；服务器求解在准备完成后由调用者另行提交。

## 原生结果提取

`--extract-native` 或 Python 函数 `extract_native_case(case_dir)` 都只读。每个作业要求返回同名 `.f06`、`.op2`、`.f04`、`.log`；检查 F06 的 `END OF JOB`、FATAL 信息及数据完整性。SOL103 交叉核对 F06／OP2 模态编号与频率，使用物理振型识别六个刚体模态，至少要求 20 个弹性模态，另提取 BASIC 原点质量表。SOL144 核对返回的 TRIM 工况，提取刚性／弹性增量／弹性总气动系数、MONPNT1 载荷、原生自由配平变量、OP2 最大平移及质量。结果均由标准输出 JSON 返回，不写回算例文件。

JSON 的 `solutions.103`、`solutions.144` 分别给出提取状态；`NOT_RUN` 表示四类输出均缺失，`INCOMPLETE` 表示缺少部分输出，`FAIL` 保留解析或一致性失败原因。`solver_completion=CONFIRMED` 与模态数值检查分开记录；顶层 `PASS` 表示两种作业的数据提取及列出的检查通过。气动系数为无量纲；`monitor_loads` 的行顺序为三个力和三个力矩，单位依次为 N、N、N、N·m、N·m、N·m，两列分别为刚性、弹性总载荷，JSON 同时给出轴名、列名和单位。配平变量保留 F06 原生单位，位移为 m，质量为 kg；提取状态不代替静强度、网格收敛或全弹道评价。

包容检查对内部壳的顶点、边中点和中心及梁的五个中心线点采样。`full_containment_status` 保留全模型结果；翼尾舵失败计入核验失败，机身失败单列。角点中已失败机身采样若比基准进一步减少超过 $10^{-9}\ \mathrm{m}$，也计入失败；该尺度用于逐样本数值比较。CAERO 沿现有流向弦线投影方法拟合，CORD2R 局部 Y 轴沿三维铰轴。

正常核验或完整提取返回退出码 0，核验失败、原生结果缺失或提取失败为 1，参数语法错误为 2。准备摘要中的 `native_status=NOT_RUN` 与 `PREPARED_NOT_RUN` 表示输入准备及离线检查。配置/路径保护在写入前检查；其他准备失败原因写入父级摘要，单个角点失败后继续检查其余角点。

输出必须独立于全部输入来源。已有非本脚本输出的目录会拒绝写入；本脚本创建的目录依据根部任务说明识别。重复执行重新生成本次参与的基准及角点文件，不创建时间戳目录、不复用历史计算成功状态、不递归删除旧目录；未参与的既有目录保留。输入源始终只读。
