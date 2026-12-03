# 冻结底座三维变构九点筛查独立入口

脚本：`DOE_Calcu_process/run_ma37b_morph_9pt_screening.py`。阶段3A的 `precheck` 与 `geometry` 已通过，用户已确认Gemini独立数值与单测21/21验收。当前已明确授权阶段3B：`cbaero` 使用本机 Sculptor 3.8、CBAERO 6.0.5；`evaluate` 使用本机MATLAB。MSC Nastran、Pointwise、Fluent和SSH禁止启动。所有历史来源和旧`M02_m40_0_m30`排除证据只读。

## 参数全集

| 参数/别名 | 作用 | 类型、单位、默认值 | 选择与约束 |
|---|---|---|---|
| `--stage`，无别名 | 选择阶段 | 必填单个字符串，无默认值 | `precheck` 两个有效对角点；`geometry` 九点阶段3A；`cbaero` 九点本机气动；`evaluate` 双轨100工况MATLAB评价 |
| `--run`，无别名 | 允许当前阶段实际执行 | 布尔开关，默认 `False`，不接值 | precheck/geometry仅Sculptor；cbaero为Sculptor及CBAERO；evaluate仅MATLAB；与`--postprocess-only`互斥 |
| `--resume`，无别名 | 核验复用正常原生结果/评价检查点 | 布尔开关，默认 `False`，不接值 | 仅cbaero/evaluate；CBAERO须正常完成记录、相同输入/参考量及有效时间关系；MATLAB须完整输入表/配置一致；不覆盖失败现场 |
| `--postprocess-only`，无别名 | 原生结果只读提取与公共参考量表重建 | 布尔开关，默认 `False`，不接值 | 仅cbaero且与`--run`互斥；核验既有21项目/点并提取，缺项报错，不补算；仅写本任务分析产物 |
| `-h` / `--help` | 打印解析器帮助 | 布尔动作 | 打印后退出 0，不创建任务、不启动程序 |

无参数没有交互菜单：提示缺少必填 `--stage`，退出 2。`--stage` 重复时argparse采用最后一次值；布尔开关重复仍为真；不支持列表、多值、范围表达式或工况筛选。未知参数报错。省略`--run`且未指定`--postprocess-only`时仅核对当前阶段前置输入，终端返回`PREPARED_NOT_RUN`，不启动程序、不覆盖已有结果。evaluate要求先有`CBAERO_9PT_PASS`；cbaero要求`GEOMETRY_9PT_PASS`及冻结输入一致。

没有`--cases`、核数、界面、迭代、停止、失败自动重试、强制重算、输出路径或求解器路径参数。Sculptor与CBAERO原生调用始终串行；阶段3A纯本地结构检查固定最多3进程；阶段3B不重跑结构检查。MATLAB在本机独立`-batch`进程中按工况串行执行。不要传入其他工作流的参数；任何阶段均不执行结构求解。

## 固定输入、环境与路径

路径均在源码中固定，独立于调用者当前目录；没有新增配置文件或隐式配置覆盖。

- 冻结输入：项目 `output/MA37B_Base_knee_backsubstitution/results_analysis/x_b_star.json`。严格核对 `ADOPTED_DISCRETE_BASELINE`、机身参数 `[-521.6359493701269,16.90827800412832,-321.7924703273953] mm`、`31535.26710577486 kg`、`4000 kg @ BASIC [7.350,0,0] m`。
- Sculptor 来源：`E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/sculptor/MA37B_Base_New`，仅复制至本任务 `Sculptor_source`，不修改来源工程。
- 原始 0 号：`.../MA37B_DOE_Base_New/MA37B_DOE_Base_New_0` 的 MSH、结构 BDF 与 `structural_property_roles.csv`；`workflow_config.json` 优先查 0 号目录，实际现存文件位于其父目录。结构配置固定取 `MA37B_DOE_Base_New/structure_config.json`，并核对工作流引用关系与 ProjectConfig 的 `internal_structure_containment_tolerance=0.001 m`。
- 冻结基准 M00_ref：`.../MA37B_Base_Knee_Validation/Zero` 的 `MA37B_Base_Knee.msh`、`structure/structure.bdf` 与质量摘要。M00_ref 不重新变形，不复制历史原生结果。
- 名义范围读取 `.../MAX37B_sculptor_param.xlsx`，仍核对左右组分别为 `[-40,40] deg`、`[0,2500] mm`、`[-30,30] deg`。按本轮明确批准的选项A，另外登记有效筛查范围 `[-40,40] deg`、`[0,2500] mm`、`[-25,30] deg`，不修改原工作簿；不再自行收紧范围或更换转轴。
- Sculptor 可执行文件使用已有 `find_executable`：按 `SCULPTOR_EXE` 环境变量、PATH 中 `Sculptor.exe`、默认 `D:/Program Files/Optimal Solutions Software/Sculptor-3.8/Sculptor.exe` 查找。新脚本不传 BAT 模板路径，因而模板路径分支不参与；另要求解析后的路径属于 `Sculptor-3.8` 安装目录。
- 许可证沿用 `optimalsol_LICENSE` 进程环境，缺失时从现有 Windows 用户/系统环境配置读取；`RLM_EXTENDED_ERROR_MESSAGES` 缺省为 `1`。脚本不写许可证配置、不连接 SSH。
- Windows BAT 调用使用 `COMSPEC`，缺省 `C:/Windows/System32/cmd.exe`。复用已有 `run_bat`，超时固定 600 s；超时只结束本次启动的进程树。
- 推荐 Python 为 `D:/anaconda3/envs/pyNastran/python.exe`，需当前环境已有 NumPy、SciPy、pyNastran、openpyxl、VTK、Shapely 与 Matplotlib。CSV/JSON/报告采用 UTF-8（CSV 兼容 UTF-8 BOM）。

## 十点参数登记

M00_ref 是新增九点之外的只读零位参考。三个输入依次为 `m_wing_SF_deg`、`m_wing_HL`、`tail_deg`。

| 点 | 三个参数（deg, mm, deg） | 本轮状态 |
|---|---|---|
| M00_ref | 0, 0, 0 | 只读复用 |
| M01_center | 0, 1250, 2.5 | 阶段3A完整检查 |
| M02_m40_0_m25 | -40, 0, -25 | 有效极值预检及阶段3A完整检查 |
| M03_m40_0_p30 | -40, 0, 30 | 阶段3A完整检查 |
| M04_m40_2500_m25 | -40, 2500, -25 | 阶段3A完整检查 |
| M05_m40_2500_p30 | -40, 2500, 30 | 阶段3A完整检查 |
| M06_p40_0_m25 | 40, 0, -25 | 阶段3A完整检查 |
| M07_p40_0_p30 | 40, 0, 30 | 阶段3A完整检查 |
| M08_p40_2500_m25 | 40, 2500, -25 | 阶段3A完整检查 |
| M09_p40_2500_p30 | 40, 2500, 30 | 原生几何复用，修复逆映射后重新检查结构 |

旧 `M02_m40_0_m30` 不删除，作为 `EXCLUDED_INFEASIBLE_PRECHECK_EVIDENCE` 单独保存，绝不混入有效九点。其4个负有向面积三角形、尾根折角173.8°–175.7°及包络符号一致性失败构成收紧下界的直接几何依据。修复逆映射后指定尾翼点的SDF诊断值约−82.65 mm，而同点凹截面值约+83.31 mm，存在符号冲突，不能称为两种方法共同确认的真实出界；所有原始诊断值保留在摘要。旧逆映射产生的M09约−128 mm假出界已撤销为物理结论。

严格沿用 `ma37b_base_workflow.group_values`：先机身，再既有顺序的翼尾组，再零舵偏；`LElev` 同样显式为零。本工程 VOL 的 `m_wing_SF_deg` 实际绕 X 轴旋转，`m_wing_HL` 沿 X 轴平移，不能仅按名称另行解释物理运动。

## 计算与验收

每个角点从工作副本重新加载原 MDF。CAS 转为米制 MSH 的比例固定 `0.001`。节点数/三角形数/zone、连通性、闭合拓扑、法向、面积、内角、纵横比和四个铰链区域分别统计；有向面积以解析场传递的参考法向为基准，标量面积模长本身没有负号。

组合规律由实际 Sculptor 表面节点独立核实：`F(p)=B(p)+M(p)-p`，`J_F=J_B+J_M-I`；将已经过机身场的冻结结构映至目标时使用 `T=F∘B⁻¹`，`J_T=J_F J_B⁻¹`。逆映射以变形后机身控制体求材料坐标，消除外扩点被原包围盒当作恒等点的伪收敛。每点同时核对 `B(p0)` 与冻结 `q_M00`、`B⁻¹(q_M00)` 与0号原像，最大差分别严格 `<1e-11 m`。直接串接 B/M 仅作为误差对照。最大原生表面误差严格 `<1e-6 m`，全部表面节点与结构 GRID 的雅可比必须为正，有向面积非正三角形数必须为零。

参考逐材料单元质量直接从冻结 Knee BDF 提取，不使用原0号质量替代。锁定使用 NSM=19103、MAT1 RHO=0 与零平移质量 CONM2 内禀惯量；保持 GRID/EID/PID/RBE3、材料刚度、截面、连接和 MPC 身份，梁方向以极分解旋转。写卡回读要求逐单元相对质量误差 `≤1e-10`，相对参考总质量差为零。参考积分与冻结 JSON 的原始差值（约7.28e−12 kg）完整保存，按 `abs(diff) <= 1e-9 kg` 判为通过，不缩放或补差。M00_ref及九点惯量均按 `reference_material_mass.mass_moments` 的分布质量/内禀惯量口径计算，不混用原 pyNastran 质心集中近似惯量。

本任务独立写卡器采用与冻结来源一致的 `size=16, is_double=False` 格式，避免Double16科学计数法截短部分GRID坐标；在实际写出的几何上重新校正NSM和CONM2并再次读回检查。不受翼尾场作用的节点保留冻结坐标，保证机身残留逐样本比较的零增量来自实际输入一致，不以数值舍入或容差替代。

连接检查用 `generated_structure_validation.check_model`，组件约束秩应为18/18。包络仍调用未修改的 `locked_morph_containment.check_case`，先在本任务工作目录核对只读M00_ref，再核对各点；采样沿用其三角形顶点/边中点/重心和梁五点，1 mm容差不放宽，闭合面/凹截面符号冲突必须为零。

包络同时公开原完整检查与阶段3A分项准入。翼尾PID `13000009,13000010,13000014,13000015,13000018,13000019,13000022,13000027,13000028,13000029` 必须零超限，分别报告翼/尾最小余量。机身PID `13000006` 的30条、`13000007` 的10条固有残留逐样本与M00_ref比较，失败集合、数量及最小余量均须一致，增量为0；满足后标为 `INHERITED_BASELINE_FUSELAGE_ARTIFACT_UNTOUCHED_BY_MORPH`，保留原完整检查的FAIL，不据其阻断阶段3刚性筛查。基准6个失败材料GRID位于后机身相关站位约X=23.477 m，40条构件采样的X范围更宽，两者不是相同计数。检查不代表Nastran求解，也不证明刚度、模态、连续实体干涉或连续变构可行。

## 命令与结果

从项目目录运行已授权的预检：

```powershell
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage precheck --run
```

预检通过后执行全部九个有效点（已有正常原生几何核验复用，其余调用本机Sculptor）：

```powershell
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage geometry --run
```

仅核对输入（不启动 Sculptor，不修改本目录已有结果，终端显示 `PREPARED_NOT_RUN`）：

```powershell
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage precheck
```

查看各阶段前置输入和准备状态（不启动程序）：

```powershell
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage geometry
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage cbaero
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage evaluate
```

纯合成单元测试（不启动任何外部几何程序/求解器）：

```powershell
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 -m unittest tests/test_ma37b_morph_9pt_screening.py -v
```

固定外部目录：`E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Morph_9pt_Screening`。`Sculptor_source` 为来源工作副本；九个有效点各保存 CAS/DEF/BAT/log/MSH；嵌套 `structure/main_sol103.bdf` 是唯一锁定结构输入，名称不表示执行 SOL103。`structure/results_analysis` 保存连接、质量及包络检查。M00_ref源目录不落盘任何结果；其包络核对在本任务工作目录中进行。旧−30°目录完整保留为排除证据。

固定项目目录：`output/MA37B_Morph_9pt_Screening`。综合结果唯一位于其 `results_analysis`：预检的 `precheck_summary.json`、`precheck_report.md`、300 DPI `fig_precheck_extreme_corners.png`；全九点的 `geometry_9pt_summary.json`、`geometry_9pt_mass_inertia.csv`（M00_ref+九点，共10行）、`geometry_9pt_report.md`、300 DPI `fig_geometry_9pt_overview.png`；另有当前 `analysis_summary.json`、既有 `order_comparison.json`、必要的 `reference_element_masses.npz` 与 `文件说明.txt`。CSV完整记录裸/合成FRD惯量的六个独立分量与基准增量，`Ixy_tensor/Ixz_tensor/Iyz_tensor` 是张量非对角值，不能直接当作Nastran卡片惯性积。两个父目录均有本次 `任务说明.txt`。

退出码：通过/准备为0；预检、几何或阶段3B输入/原生检查阻断为1；参数错误为2；不可恢复的输入异常也以非零退出。`SCREENING_9PT_COMPLETED_WITH_LIMITATIONS`表示已完成100行评价，部分物理/控制约束可以未通过，须读取逐行状态。累计本阶段外部启动次数在摘要中；阶段3A原11次Sculptor保留在历史摘要，不计为本阶段新增调用。正常原生结果核验后只读复用，CAS/log不成对、DEF不符、来源副本不一致或失败CBAERO现场均保留并阻断，不盲目覆盖。无时间戳运行目录，不恢复任何取消任务。

## 阶段3B执行与断点续跑

```powershell
# 189个项目，内部先完整验证M01，再顺序推进其余8点
& D:\anaconda3\envs\pyNastran\python.exe -B -u -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage cbaero --run --resume
# 仅检查cbaero前置输入
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage cbaero
# 只读原生结果提取；缺项不补算
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage cbaero --postprocess-only
# 100个MATLAB工况，正常检查点按相同输入复用
& D:\anaconda3\envs\pyNastran\python.exe -B -u -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage evaluate --run --resume
# 仅检查evaluate前置输入
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_9pt_screening.py --stage evaluate
```

不提供单点/单马赫启动参数。189项目=9点×(Zero五Ma+三种偏舵各五Ma+Ma0.6 FastPanel)，每点110个原生工况，共990个；M00另21项目/110工况只读。Zero沿用3A各点根目录MSH，在`<case>/Zero/CBAERO`准备项目；三个新偏舵目录各保存一份原生CAS/MSH和五项目，`FastPanel`保存侧滑项目。`alpha_reference.json`写入各点目录，保存质量、质心、参考量、n_z和五个精确升力平衡攻角。该攻角不等于联立Cm=0配平。批次可中断后使用同一命令续跑；中断在原生程序运行中形成的无正常完成记录现场不会自动删除或重算，须先人工确认失败原因。本机原生程序的失败证据保留。

新增模块`ma37b_morph_cbaero.py`只复用检查过的低层函数，不调用会重写历史基准的高层工作流，也不调用历史Knee入口的fluent/server阶段。气动模板按`MA37B_DOE_Base_New/workflow_config.json`的`templates_by_mach`选择；飞行点来自其`flight_points`，严格核对FLIGHTS。普通STP来源为同配置`setup`；FastPanel固定`MA37B_DOE_Base_New/FastPanel_reference/reference.stp`，用原`mapped_wakes`将尾迹锚点贴合各点Zero表面。

所有27个偏舵网格检查节点/三角形/zone一致、闭合边/顶点流形、连通性、正标量面积和解析法向传递的正有向面积；单独保存四组铰链相邻面积、折角及相对Zero变化。Sculptor控制体仍按原工程使用，包括副翼与外翼在|Y|≈5m处的邻接/窄重叠，不修改边界、转轴或控制组。法向投影非正或解析映射失败即阻断，不能仅凭标量面积为正放行。

### 阶段3B软件与配置优先关系

- CBAERO程序：`batch_max37b_cbaero.program('cbaero')`先查PATH，再取`D:/cbaero/CBAERO/cbaero605-cygwin/bin/cbaero.exe`。新入口另以已有`cbaero_native_compat.supported`逐字节确认本机6.0.5；不允许其他版本。初始化固定文本模式，不启动CBSETUP图形程序。
- CBAERO环境：`CBAERO_TABLES`、`CB_LIC_FILE`、`CB_BIN_DIR`优先当前进程；缺失时查Windows用户/系统环境；仍缺时使用可执行文件父级安装中的`tables`、`license/cb_license.lic`及`bin`。PATH仅为子进程前置本机bin，不修改系统环境。许可证路径不写入报告内容。
- CBAERO固定`solver-mode=auto`、超时3600s/项目；当前auto首先direct并使用既有搜索指针表保护。仅原批处理识别出的析构异常允许单次cases复核，保留其现场和实际尝试计数；其它失败不自动重试。原生结束、完整Totl/Pres/Visc、工况、参考量及时间关系均须通过，不只检查文件存在。
- MATLAB程序：PATH中的`matlab`优先，否则`D:/Program Files/MATLAB/R2026b/bin/matlab.exe`；`-batch`执行`matlab/rigid6dof/run_morph_9pt_screening_eval.m`。不复位共享MATLAB搜索路径。
- Python入口自动生成固定`output/MA37B_Morph_9pt_Screening/evaluation_request.json`。字段为`native_csv`、`common_csv`、`geometry_csv`、`frozen_mat`、`old_mass_json`、`output_dir`（绝对路径）；`resume`（来自`--resume`布尔值）；`implementation_version=1`（固定检查点口径）。MATLAB函数可接收一个可选`requestFile`字符串路径，省略时用该固定请求文件；没有其它位置参数或交互菜单。
- R1配置读取项目`project_config_rigid_r1_closed_loop.json`；工况权重/原优化约束及L/D归一化参考只读来自`kriging_4d_opt_results.mat`的`cfg/reference`，气象量只读来自旧2B同工况记录。请求文件不能覆盖气动方法、硬件质量、构型范围或求解序列。

本任务实际使用的R1设置为：`condition_weights=[.2,.2,.2,.2,.2]`（记录沿用，K_A使用原优化MAT同一权重）、`actuator_frequency_hz=20 Hz`、`actuator_damping=.70`、`elevator_position_limit_deg=20°`、`elevator_physical_limit_deg=30°`、`aileron_position_limit_deg=10°`、`actuator_rate_limit_deg_s=60°/s`、`dt_s=.002 s`、`duration_s=15 s`、`pitch_command_deg=2°`、`roll_command_deg=5°`、`command_times_s=[1,1.5,8,8.5] s`；Bryson尺度为`velocity_scale_fraction=.05`、`attitude_scales_deg=[5,2]°`、`angular_rate_scales_deg_s=[10,10,10]°/s`、`integral_time_scale_s=2 s`、`control_scales_deg=[5,5]°`、`thrust_scale_fraction=.2`。每工况仅使用`rigid_r1_lqi_design`的默认`xc=[1,1,1]`，不遍历配置中的`tuning_grid`。

固定判据为`gain_margin_target_db=6 dB`、`phase_margin_target_deg=45°`、`criterion_tolerance=1e-10`、`physical_alpha_bounds_deg=[-89,89]°`、`control_limit_deg=30°`、`trim_residual_tolerance=1e-8`、`jacobian_comparison_tolerance=1e-6`、`pole_tolerance_per_s=1e-7 s^-1`。这些是实际读取的配置值，不是新增CLI参数；不为本轮通过而调参。三维完整平衡修正采用30步以内基础矩阵Newton迭代、中心差分1e-6尺度及最多12次步长折半，以1e-12无量纲残差停止，最终仍用原1e-8验收；不依赖未安装的`fsolve`或新增工具箱。

载荷/固定方案筛查另从原优化MAT读取`weights=[.2,.2,.2,.2,.2]`、`static_margin_min=[-.15,.02,.02,.02,0]`、`ld_ratio_min=.95`、`control_limit_deg=20°`与`criterion_tolerance=1e-10`。此20°是载荷配平约束，与上面的严格1g参考30°物理舵限和R1作动器20°限位分开记录；不能互相替代。

### 参考量、精确硬件与两轨边界

`cbaero_9pt_model_coefficients.csv`有50行、15系数，沿用阶段2A提取器；原生气动矩心为各点裸结构BASIC质心，导数每rad。M00的旧原生质心与3A积分质心的舍入差在守恒转换中保留，不重写M00输入。`Flow_Type`直接记录各Zero主控的`flotyp`数值，`LowSpeedMethod`记录实际STP值；`beta_method`区分FastPanel与其余原生侧滑差分。

公共表将每点完整6×5模型（基值、alpha、delta_e、beta、delta_a）按物理力/力矩守恒转至M00的S/C/B、矩心及攻角展开点，之后才作差并叠加M00冻结Fluent。15项常用系数之外的三维矩心诱导交叉项以`full_*`保存，`delta_full_*`保存相同定义的差量；没有将小量项截断。`delta_cg_x/y/z_m`为真实裸结构矩心减公共矩心，单位m。`alpha_ref_deg`为公共展开点。所有`CBAERO_common_*`、`dCBAERO_common_*`和锚定15系数均位于公共参考量。M00应分别满足原生75项工作簿误差<1e-12、Fluent锚定误差<1e-10。

评价时两轨均采用3A质量CSV的各点完整FRD张量和裸结构BASIC质心，通过`base_cg_shift_parameters`添加共享质量；与Python合成张量/质心最大绝对差<1e-8。敏感性轨先守恒转换至各点真实硬件矩心，完整矩阵进入刚体方程，不能直接把公共矩心当成各点质心。`base_fusion_trim`只含纵向参考时，必要的三维平衡修正求解小量侧滑、滚转姿态、副翼与其它配平量并检查完整六分量及定高残差。非正推力保留并跳过无物理意义的R1设计；其它数值失败逐工况记录，不终止100行批次。

旧2B硬件回放另用旧质量JSON的pyNastran集中近似惯量，质量位置也恢复旧`[x_ns,cg_y,cg_z]`，核对原冻结五工况的27项数值<1e-9。新3A采用分布/截面内禀惯量及`[x_ns,0,0]`；因此摘要分别列系数回放误差、旧硬件回放误差、裸结构惯量张量差及两种非结构质量坐标，不能将新硬件评价值差异误判为回放失败。

每条轨单独比较固定M00、九个固定变构点与可行离散包络。K_A越大越好，按原优化共同参考L/D归一化；`P_F_best_in_9pt`仅在新增九点的全五Ma可行固定方案中选，`P_M_discrete_9pt`在新增九点中逐Ma取可行且L/D最大。缺少任一Ma可行点时全域K_A留空，不在失败点中强选最优。两轨不交叉选择，不按不同矩心/参考量的系数直接相减；敏感性轨不代表变形构型高保真CFD验收，离散包络不证明连续过渡或连续域可行。

### 阶段3B输出、检查点与测试

全部综合产物在固定`results_analysis`：`cbaero_9pt_summary.json`、两份气动CSV、100行`screening_9pt_6dof_r1_cases.csv`、20行固定汇总、10行分Ma PM/PF对照、`screening_9pt_summary.json`、`analysis_summary.json`、两张300DPI图及`morph_9pt_screening_report.md`。CSV保留负值、NaN和Inf；NaN代表未计算/未定义，裕度Inf代表无有限交越，不能当作有限裕度值。JSON非有限量按其字段语义报告为null，不表示通过。

`screening_9pt_eval_checkpoint.mat`每完成一工况即保存本任务输入表、配置和该行结果；`--resume`只在输入完全一致时复用，包括已明确记录的不可行/数值异常结果，不重复正常仿真。修改输入后保留原检查点并报错，不自动删除恢复。`matlab_screening_evaluation.log`记录MATLAB实际执行；测试结果分别保存`python_unit_tests.log`与`matlab_unit_tests.csv`。双侧父目录`任务说明.txt`与分析目录`文件说明.txt`说明来源、用途、调用数及本次未参与目录。文件大小/修改时间保护核对只在内存中进行，不创建哈希台账。

本次收尾仍使用`--stage evaluate --run --resume`，检查点中的100行完整工况全部复用，不改`implementation_version=1`或物理输入。MATLAB日志输出`MORPH_RESUME 100/100`；摘要中的`checkpoint_reused_cases=100`、`computed_cases_this_invocation=0`分别记录复用与新计算。`analysis_summary.json`的最终`stage`为`evaluate`；`external_calls`保留完整阶段3B累计启动数，`this_invocation_external_calls`仅记录本次evaluate启动数，不将历史27次Sculptor/189次CBAERO误写为本轮调用。

JSON输出前由`morph_screening_json_summary.m`转换两处二维矩阵：`old_2B_hardware_replay.errors_by_Mach`改为5项结构体数组，每项含`Mach`和`metric_errors`向量，向量顺序与`metric_names`逐项对应；`stage3A_minus_stage2B_bare_inertia_FRD_kg_m2`改为`Ixx/Iyy/Izz/Ixy/Ixz/Iyz`六个独立张量标量，单位kg·m²。此变换仅用于JSON写出，不修改MAT检查点中的原始矩阵。新增MATLAB回归测试实际调用`writestruct/readstruct`，核对所有误差值、Mach、指标顺序及对称张量可无损重构。

两张300DPI图按轨分列，圆点/叉号区分可行与未通过，黑星表示新增九点中的可行离散最优；原生Ma0.6的非正推力在图顶文字与浅红区域明确标出，R1缺值保留为空，状态热图将其标为红色。单位负指数使用Matplotlib数学字体，避免中文字体缺失上标负号。完整测试同时覆盖矩心守恒、十点Steiner、旧2B回放、JSON写出/读回、异常后继续评价，以及最终evaluate阶段和累计调用数不丢失。

```powershell
& D:\anaconda3\envs\pyNastran\python.exe -B -X utf8 -m unittest tests/test_ma37b_morph_9pt_screening.py -v
```

```matlab
% 在项目根目录；纯本机MATLAB测试，不启动几何/气动/结构软件
addpath('matlab/rigid6dof');
r = runtests('tests/matlab/test_morph_9pt_screening.m');
assert(all([r.Passed]));
```
