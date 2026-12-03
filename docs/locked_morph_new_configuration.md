# 新变形构型的结构映射、质量和SOL103验证

本说明适用于当前MAX37B同一套参考硬件：由Sculptor生成零舵偏外形，按参考0号VOL和目标DEF映射已有结构，保留逐材料单元质量，再评价构型锁定后的自由—自由模态。程序不计算变构过程。以下命令在PowerShell中执行。

## 1. 准备输入

每个新构型需要实际对应的一对文件：

- `MAX37B_DOE_BGparam_N.msh`：Sculptor导出的目标构型原生表面网格，单位m。节点连接、单元顺序及区域身份必须与参考0号一致。
- `MAX37B_DOE_BGparam_N.def`：产生该网格的实际Sculptor变形定义。`Elev_deg`、`L_aileron_deg`和`R_aileron_deg`均为0。左右部件参数应符合本次对称构型的定义。

保留配套CAS作为部件和区域标签的来源记录。映射入口直接读取MSH、VOL和DEF，不需要运行CAS、Sculptor、CBAERO或读取气动数据库。目标网格另行重网格、改变部件编号或使用不匹配的DEF时，当前映射检查会拒绝，不能只改文件名绕过。

这些共同输入来自已经完成的0/23任务，保持原样：

| 文件 | 用途 |
|---|---|
| `output/MA37_locked_morph_dual_config/reference_0/main_sol103.bdf` | 已验证的参考硬件、GRID/EID/PID、材料/截面、连接及50阶自由—自由设置 |
| `output/MA37_locked_morph_dual_config/reference_0/results_analysis/structural_property_roles.csv` | 内部梁板与属性角色，防止按错误PID解释构件 |
| `output/MA37_locked_morph_dual_config/results_analysis/reference_material_mass.npz` | 每个材料EID的参考质量及物理密度 |
| `output/MA37_locked_morph_dual_config/results_analysis/mass_representation_comparison.json` | 已通过的0号质量表示对照；SOL103后处理读取其PASS状态 |
| `project_config_locked_morph_reference_0.json` | 参考硬件物理参数及Nastran路径、内存、线程设置 |
| `ModelDesign/Aerodynamic_calculation/MAX37B_DOE_BGparam/MAX37B_DOE_BGparam_0/MAX37B_DOE_BGparam_0.msh` | 外形拓扑与区域的参考；完整路径位于配置JSON |
| 同一0号目录下的`MAX37B_DOE_BGparam_0.vol` | 实际Sculptor控制体和组的运动定义 |

VOL与DEF中的`HL`按当前控制体定义为毫米平移；`SF_deg`等名称按实际控制组轴、正向和顺序解析，不直接当作飞机气动轴系下的三个转角。

本机Python为`D:\anaconda3\envs\pyNastran\python.exe`，环境包含pyNastran、NumPy、SciPy、VTK和Matplotlib。求解器为参考配置中的MSC Nastran 2024.1，需可用许可证；当前设置为16GB、8线程、`mapio=no`、report/timing及独立scratch。求解器直接在目标算例目录生成原生文件。

## 2. 建立独立配置

从已有单构型配置复制，保留参考来源，只改算例名、目标MSH、目标DEF和输出目录。例子采用42号；使用时将`$sampleId`和输入目录改成自己的新构型。输出目录必须独立于参考0号，且不要指向任何需要保留的已有算例。

```powershell
Set-Location -LiteralPath 'E:\Project\PanxDissertation\AeroCtrlStruc'
$pythonExe = 'D:\anaconda3\envs\pyNastran\python.exe'
$sampleId = 42
$sampleName = "MAX37B_DOE_BGparam_$sampleId"
$inputFolder = "E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MAX37B_DOE_BGparam/$sampleName"
$configPath = Join-Path (Get-Location) "project_config_locked_morph_$sampleId.json"
if (Test-Path -LiteralPath $configPath) { throw "配置已存在，请先检查：$configPath" }
$cfg = Get-Content -LiteralPath '.\project_config_locked_morph_41.json' -Raw | ConvertFrom-Json
$cfg.case_name = $sampleName
$cfg.target_mesh = "$inputFolder/$sampleName.msh"
$cfg.target_definition = "$inputFolder/$sampleName.def"
$cfg.output_dir = "output/MA37_locked_morph_$sampleId"
if (Test-Path -LiteralPath $cfg.output_dir) { throw "输出目录已存在，请先检查：$($cfg.output_dir)" }
[IO.File]::WriteAllText($configPath, ($cfg | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
```

配置JSON放在项目根目录。配置中的相对路径以JSON所在目录为基准；换到其他位置保存时，需要相应调整所有相对路径。写为UTF-8无BOM，避免Windows PowerShell的默认编码改变JSON读取。

## 3. 先执行映射、质量与输入连接检查

```powershell
& $pythonExe -X utf8 -B -m Nastran.locked_morph_sample --config $configPath
if ($LASTEXITCODE -ne 0) { throw '映射或输入检查失败，请先查看analysis_summary.json及终端错误。' }
```

该入口仅准备和检查结构，不启动求解器。通过时目标目录下的`results_analysis/analysis_summary.json`应包含：

- `status = MAPPING_MASS_AND_INPUT_CONNECTION_PASS_NATIVE_NOT_RUN`；
- 外形拓扑及区域一致，实际外形映射最大误差不超过`1e-6 m`；
- 结构映射雅可比为正，材料/截面、编号与连接身份保持；
- `mass_check.status = PASS`，逐EID质量相对误差不超过`1e-10`，各PID质量与参考一致；
- 输入层部件约束仅保留六维整体运动，尾部板缝及加筋线检查通过；
- `containment.status = PASS`。壳中面和梁中心线采样采用`1 mm`外穿容差；这不等于完整梁截面的连续扫掠体干涉证明。

根目录的`main_sol103.bdf`是此次求解输入。`mapping_mass_report.md`解释映射与材料质量；`property_mass_comparison.csv`列出各PID质量，`generated_structure_check.json`和`containment_summary.json`记录连接及包络结果。完整检查通常比外形点映射更耗时，终端会打印当前阶段。

同一硬件的质量固定为`33949.757737069 kg`。质心和惯量随构型变化。求解输入中MAT1的`RHO=0`用于避免重复计重，逐单元`NSM=19103`承载参考材料质量，零平移质量CONM2补充截面内禀惯量。不能把“密度为零”理解为没有结构质量，后续载荷、静气弹及ASE程序必须继承这些质量项。

重新执行映射入口会更新该输出目录的BDF及映射阶段摘要。已有原生结果需重新检查时，应使用下面的SOL103入口；结构或输入变化后才重新准备映射并重新计算。

## 4. 提交SOL103

```powershell
& $pythonExe -X utf8 -B -m Nastran.locked_morph_sample_sol103 --config $configPath --run
if ($LASTEXITCODE -ne 0) { throw 'SOL103求解或结果核验失败，请查看当前摘要、F06与log。' }
```

当前独立入口为这两个Python模块。自由—自由SOL103直接继承已验证输入：50阶、MASS归一化、SHFSCL=8、搜索上下界留空，无固支、气动力、配平或热预应力。参考生成配置中的其他旧字段不覆盖已准备BDF；实际BDF、原生F06及本次摘要决定此次设置和结果。

`--run`允许在缺少可复用原生结果时启动Nastran。若本目录已有输入未变且重新验收正常、完整、时间关系有效的结果，程序复用原生结果并重做后处理。省略`--run`只后处理：

```powershell
& $pythonExe -X utf8 -B -m Nastran.locked_morph_sample_sol103 --config $configPath
```

缺失或过期结果会失败，后处理不会自行补算。程序检查BDF是否仍对应映射和包络检查的版本；不能手改BDF后直接继续提交。

## 5. 查看频率、振型和基底

| 文件 | 查看内容 |
|---|---|
| `results_analysis/analysis_summary.json` | 当前阶段、原生状态、质量/刚体/能量检查、5S/5A、形态复核及失败原因 |
| `results_analysis/sol103_report.md` | 本构型计算口径、前10阶频率、能量与结论 |
| `results_analysis/modal_frequencies.csv` | 原生50阶频率Hz、特征值、广义质量、刚体/弹性、对称相关、活动范围和局部候选等 |
| `results_analysis/modal_overview.png` | 前20阶弹性外蒙皮振型 |
| `results_analysis/internal_modal_first10.png` | 前10阶弹性内部梁板振型 |
| `results_analysis/modal_energy_by_property.csv` | 各弹性模态按PID的应变能及占比 |
| `results_analysis/native_mass_checks.csv` | 本构型参考积分与F06原生质量、质心和惯量比较 |
| `results_analysis/selected_elastic_basis.csv` | 按频率排序的5S/5A及其原生编号 |
| `results_analysis/modal_basis_5S5A.mat` | 筛选通过后导出的原生MASS基底，顺序S1…S5、A1…A5 |
| `main_sol103.bdf`、`main_sol103.op2` | 完整结构及50阶原生振型，用于后处理器交互显示/动画 |
| `main_sol103.f06`、`main_sol103.f04`、`main_sol103.log` | 原生质量、特征值、消息与正常结束依据 |

CSV可用Excel读取。原生前6阶按整体刚体运动拟合、六维运动秩与频谱间隔识别；保留近零正负特征值。原生M7通常为弹性第1阶，仍应以`classification`字段确认。S/A按BASIC坐标的左右镜像相关识别，平移相关≥0.9为S，≤−0.9为A。

MAT文件可用MATLAB读取：

```matlab
R = load('E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37_locked_morph_42/results_analysis/modal_basis_5S5A.mat');
disp([R.native_mode_ids(:), R.frequency_hz(:)]);
size(R.phi)       % nGRID × 6 × 10；6个分量依次为平移XYZ、转角XYZ
R.M_modal        % MASS归一化下为单位阵
diag(R.K_modal)  % 与原生特征值对应，约为(2*pi*f)^2
```

模态坐标系为BASIC：X向后、Y向右、Z向上。`xyz_m`和`node_gridtype`用于把振型关联到实际节点，`phi`不是静态载荷下的实际位移。图像统一将每阶最大显示平移放大到0.65m，显示比例见`mode_display_scales.json`。

本机已安装pyNastranGUI：在后处理器中打开本构型`main_sol103.bdf`，再载入同目录`main_sol103.op2`，选择Eigenvector和原生模态编号，分别查看位移、内部梁板和动画。检查局部模态时应同时看外蒙皮和内部梁肋，不只看频率表。菜单名称依后处理器版本而异。

## 6. 如何判断通过

SOL103正常结束与数值通过是两步。原生检查要求50阶完整、6个物理刚体、44个正弹性、广义质量为1、原生质量矩一致以及完整弹性应变能相对差小于`1e-3`。当前程序按位移活动范围、尾封闭组件和尾贯通板能量筛查局部候选，并输出5S/5A是否全部落在前10阶；数值筛查仍须与实际振型形态共同判断。

自动后处理通过后，新构型通常先标为`SOL103_NUMERICAL_PASS_PENDING_SHAPE_REVIEW`，表示形态仍待人工查看。应检查前20阶，重点看前10阶是否有尾封板独立鼓包、梁肋断接、异常自由漂动，以及5S/5A原生编号是否全部在前10阶。不要为了清除“待复核”而直接修改JSON为PASS。此次三个随机算例的最终人工复核和主要振型说明记录在各自报告及父目录综合报告中。

若出现`FAILED`、`SOL103_COMPLETED_WITH_BASIS_REQUIREMENT_NOT_MET`，或`all_selected_within_first_ten=false`，应按实际原因判断。出现局部振型或5S/5A超出前10阶时，保留结果，结合能量、部件和连接检查定位；不要删掉局部模态后把后续模态改称原前10阶，也不要通过无依据地改变材料/厚度满足目标。

本流程提供无预应力、构型锁定等效结构的模态数据。对真实接头/机构刚度、有限应变实现和试验相关性仍需相应依据；新构型静气弹、颤振和ASE需要对应本构型的气动耦合与下游矩阵，不能直接套用历史ASE结果。
