# MA37B_RT 第四章静气弹设计与脚本使用说明

本流程将第三章 RT 刚性策略在静气弹模型下继承重评，按路线 A 联合选择共享结构与质量布置，再锁定硬件开展变构—控制三目标设计，最终以独立原生回代检验采用方案。固定输出根目录为 `E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_RT_Ch4_Static_Aeroelastic/`。本文中的 `ROOT` 指该目录，`RESULTS` 指其 `results_analysis/`；它们是文档缩写，不是环境变量或 CLI 参数。

## 模型、物理量与数据接口

固定机身外形 $x_g^*$ 来自 `chapter3_rt_adopted_morph_strategies.json` 的 `frozen_baseline.x_g_star_mm`，非结构质量参考站位来自 `hardware.x_ns_basic_m[0]`，当前为 8.55 m。基准结构与表面网格来自 `ModelDesign/Aerodynamic_calculation/MA37B_RT_Base_Knee_Validation/Zero/`，基准网格为 7,407 节点、14,810 三角形、区域编号 `4..15`。12 个表面区域包括机身与左右方向舵；忽略机身气动力后，气动模型保留 11 个升力面，三个控制通道为 `ELEV`、`AIL`、`RUDDER`。

RT 变构向量为 $x_m=(\Gamma_o,\theta_{\mathrm{tw}},H_L)$，依次表示外翼上反、翼尖扭转、外翼后掠。JSON 键与单位依次是 `m_wing_SF_deg`（deg）、`m_wing_TW_deg`（deg）、`m_wing_HL`（mm），范围为 $[-40,40]^\circ\times[-15,15]^\circ\times[0,2500]\ \mathrm{mm}$。左右外翼与副翼共同变构，V 形尾翼和方向舵几何固定。几何图用区域 `6,7,10,11` 绘制可变翼面基准虚线；右外翼和右尾翼统计分别使用区域 `11`、`12`。

四维厚度缩放 $x_s=(\lambda_{\mathrm{wi}},\lambda_{\mathrm{wo}},\lambda_{\mathrm{tail}},\lambda_{\mathrm{wr}})\in[0.5,1.5]^4$ 相对初始厚度 $[7,7,7,5]\ \mathrm{mm}$。对应 PID 分别是 `{6,10}`、`{4,8}`、`{5,9}`、`{13000009,13000010}`；这些结构 PID 与表面区域编号分别解释。物理厚度范围为前三组 3.5～10.5 mm、腹板／肋板 2.5～7.5 mm。共同非结构质量为 4000 kg，站位 $x_w=x_{\mathrm{ns}}\in[6,11.5]\ \mathrm{m}$。基准结构质量为 31,665.30723232659 kg，结构质量预算由 `ch4_config.py` 固定。

|工况|高度 (km)|$n_z$|$E$ (GPa)|$\sigma_{\mathrm{allow}}$ (MPa)|静态弹性气动力|
|---|---:|---:|---:|---:|---|
|$\mathrm{Ma}=0.6$|5|1.00|70|233.333333|DLM|
|$\mathrm{Ma}=1.4$|13|1.00|70|233.333333|ZONA51|
|$\mathrm{Ma}=4$|29|1.00|56|186.666667|ZONA51|
|$\mathrm{Ma}=8$|44|0.89|35|116.666667|三阶局部活塞理论|
|$\mathrm{Ma}=12$|52|0.75|35|116.666667|三阶局部活塞理论|

各工况按无动力冻结点 $T\equiv0$、$L=n_zmg$ 与三轴力矩平衡配平。刚性气动来自第三章 RT 多保真模型，结构气动算子由 Nastran 或局部活塞理论提供；质量、质心和 FRD 惯量通过当前硬件接口传递。模型使用 XZ 平面对称投影，保留纵向与横侧向对称关系。自由模态请求 36 阶，静态重构使用六阶刚体之后的 24 阶弹性模态；默认 CAERO 细分为 3，并与细分 4 的原生结果核对。DLM／ZONA51 采用近零约化频率 $k=10^{-5}$。

纯弹性翼尖扭转从翼尖前后缘相对平移中扣除根部参考运动，再沿未加载变构弦线的法向计算。传入 `left_tip_chord_xz_m` 和 `right_tip_chord_xz_m`，使几何预扭与加载弹性扭转分开。静态求解同时使用配平升降舵、副翼及方向舵角度。

V 形尾翼方向舵采用背风屏蔽后的刚性导数与 CAERO 弹性比值融合。偏航比值 $\eta_{\delta_r}^{\mathrm{CAERO}}$ 和滚转比值分别传入 `eta_dr_caero`、`eta_dr_roll_caero`；MATLAB 用它们对对应刚性方向舵导数作比例一致修正。五组 `dC_el_*` 均为六分量单位弧度导数，列序为攻角、侧滑角、升降舵、副翼、方向舵；原生增量已经参考输入的当前总质心。

Step 5 在七维 $(x_m,x_s)$ 域构建 100 样本 DOE：80 个训练样本与 20 个双盲留出样本，留出构型是 `M03`、`M31`、`M36`、`M60`。在物理柔度坐标中以训练集 LOOCV 选择 RBF，双盲样本用于独立评价；报告并列给出 $Q^2_{\mathrm{LOOCV}}$ 与留出 $R^2$。原生采样质量站位固定为 `X_NS_DOE_REF_M=8.55` m，查询时更新当前质量与参考点接口。

控制模型为三输入、14 状态非线性 BTT-LQI：六个姿态动力学状态、两个积分状态与三组二阶舵机状态。每工况使用 8 维正权重和 $3\times8$ 增益矩阵 `K_3_by_8`，控制候选先按 rank 筛选，再按 $J_C$ 排序。俯仰指令为 $+2^\circ$，滚转指令为 $+5^\circ$；前三工况复演 15 s，后两工况 20 s。图中的参考指令逐点使用 CSV 的 `command_fraction`。

路线 A 外层比较联合 $(x_s,x_w)$ 与仅结构 $x_s$ 硬件；锁定硬件后，固定方案跨工况共用 $x_m$，变构方案允许逐工况选择 $x_{m,k}$，共同优化 $K_A$、$J_S^S$、$J_C$。六路机理分解固定采用变构方案的构型和控制参数，比较刚性／弹性、结构与质量布置的作用。Step 8 在七组连续构型上独立重建几何、结构、模态、气动与机动载荷，再复演闭环。

## 运行环境、路径与优先关系

从工作树根目录运行 `python -m Nastran.<入口>`，无参数调用均无交互菜单。Python 为 `D:/anaconda3/envs/pyNastran/python.exe`，MATLAB 为 `D:/Program Files/MATLAB/R2026b/bin/matlab.exe`。Python 默认根路径由 `ch4_config.py` 的 `__file__` 决定；主仓库、ModelDesign 和 MATLAB 默认路径为源码中的绝对路径。几何绘图自定义相对路径、MATLAB 自定义相对路径均相对当前进程工作目录解析。

|环境变量／配置|默认与优先关系|适用范围|
|---|---|---|
|`--password`|非空显式值优先；省略为 `None`|有远程执行的 Python 模式|
|`MA37B_SSH_PASSWORD`、`CH4_SSH_PASSWORD`|`get_ssh_password()` 按前者、后者顺序读取；都未设置则报错|仅实际远程调用时需要|
|`MA37B_HOST_6002`|默认 `10.181.116.53`|`ch4_config.REMOTE_SERVER`，导入时读取|
|`MA37B_PORT_6002`|整数，默认 `6002`|同上|
|`MA37B_USER_6002`、`MA37B_SSH_USER`|前者优先，后者次之，默认 `panx`|同上|
|`optimalsol_LICENSE`|进程环境优先；缺失时查 Windows 用户、机器环境注册表|授权生成连续 Sculptor 几何时|
|`project_config_rudder_twist_7775.json`|固定 `BASE_STRUCTURE_CONFIG`|结构和气动网格生成设置，不是 CLI 选项|
|`ch4_config.py`|固定 RT 数据源、五工况、变量范围、材料、预算及求解设置|全部入口|

远程批处理固定使用 24 workers、每作业 1 线程、10 GB 内存；远程根目录 `/home/panx/Documents/MA37B_RT_Ch4_Static_Aeroelastic`，scratch 为 `/tmp/panx_ch4_rt_scratch`，单作业超时 1800 s。Step 3 及 Step 4/8 的 Stage-0 批超时为 3600 s；Step 4/8 的 SOL101 批为 1800 s。Step 5 的 Stage-0／SOL101 批分别为 10800／3600 s。本机 SSH 桥接使用 `D:/anaconda3/python.exe` 的 Paramiko。上述线程数、内存、求解容差、网格细分、模态数、工况集合及迭代预算均无 CLI 开关。

所有 Python 入口自带 `-h`／`--help`（显示参数并退出 0），下表列出其余全部参数。`store_true` flag 不接值，重复同一 flag 等效一次；路径、字符串、浮点和整数选项只接一个值，重复时取最后一次，不支持列表或逗号多值。除帮助别名外无其他别名。各模式选择与必需输入如下。

## Step 3：基准原生验证

入口 `Nastran.ch4_step3_baseline_verify`，输出 `ROOT/step3_baseline_verify/`。无参数准备固定工况 BDF 与 `step3_meta.json`；`--run` 准备后执行远程批次并写汇总。`--postprocess-only` 从既有 meta、OP2／OP4／F06 读取并打印结果，调用 `postprocess_all(write_outputs=False)`，不写汇总文件。

|参数／别名|类型／单位|默认|范围与作用|必填／组合／前置条件|
|---|---|---|---|---|
|`--run`／无|flag|`False`|准备后运行 SOL103、GAF、SOL144，生成验证汇总|与 `--postprocess-only` 互斥；需远程凭据|
|`--postprocess-only`／无|flag|`False`|读取既有结果并打印验证|与 `--run` 互斥；需完整既有原生结果|
|`--ref-xns`／无|float／m|`None`|准备时限制 $[6,11.5]$；省略按第三章 handoff、RT Knee JSON、8.55 m 顺序解析|可选；后处理模式以 meta 为准，此参数不生效|
|`--password`／无|str|`None`|非空字符串覆盖密码环境变量|可选，仅 `--run` 使用|

默认仍保留五站位模态敏感性检查，其中历史诊断站位可为 5.5 m；`--ref-xns` 调整的是网格／SOL144 核对参考站位。输出包括 `step3_verification_summary.json`、`step3_sol144_321_comparison.json` 和各原生算例，核对三舵效与翼尖变形。

## Step 4：第三章策略继承重评

入口 `Nastran.ch4_step4_ch3_inheritance`，输出 `ROOT/step4_ch3_inheritance/`。无参数以 `allow_run=False` 准备七组算例，需要既有正常完成的原生几何；`--run` 允许 Sculptor 后运行 Stage-0 和 Stage-1。Stage-0 包含 SOL103、GAF、低／超声速 SOL144，Stage-1 是五工况 2.5g SOL101。入口读取第三章 handoff 并合并 `strategy_per_mach_details.csv` 中精确配平角。

|参数／别名|类型／单位|默认|范围与作用|必填／组合／前置条件|
|---|---|---|---|---|
|`--run`／无|flag|`False`|完整运行；与 `--stage1-only` 同用时只运行 Stage-1|需远程凭据|
|`--stage1-only`／无|flag|`False`|跳过几何与 Stage-0，读取 `step4_meta.json`，提取静态算子并准备 SOL101|加 `--run` 才提交 SOL101；单独使用还需既有 SOL101 结果供提取|
|`--postprocess-only`／无|flag|`False`|读取 Stage-0 与 SOL101，本地提取并更新继承汇总|与 `--run`、`--stage1-only` 均互斥|
|`--password`／无|str|`None`|显式密码覆盖环境变量|可选，仅远程运行时使用|

结果为 `step4_inheritance_summary.json`。其应力分组格式为 `maneuver_2p5g_stress.by_group.<组>.p995_mpa` 与 `max_mpa`，组名为 `wi`、`wo`、`tail`、`wr`。

## Step 5：100 样本 DOE 与代理

入口 `Nastran.ch4_step5_doe_surrogate`，输出 `ROOT/step5_doe_7d/`。无参数先建立或复用 61 构型五分组质量表，再写 100 样本计划并准备 Stage-0；不调用远程求解器。输入为既有 RT DOE 几何／结构池，未提供交互样本或工况筛选。

|参数／别名|类型／单位|默认|范围与作用|必填／组合／前置条件|
|---|---|---|---|---|
|`--run`／无|flag|`False`|Stage-0、SOL101、提取、拟合、双盲评价和 MAT 导出|可与 `--stage1-only` 组合，需远程凭据|
|`--stage1-only`／无|flag|`False`|读取 `doe_sample_meta.json` 和既有 Stage-0，提取并准备 SOL101|加 `--run` 才提交；单独使用需既有 SOL101，随后仍拟合导出|
|`--postprocess-only`／无|flag|`False`|从 `doe100_extracted.json` 拟合／验证并导出|与 `--run`、`--stage1-only` 互斥；仍先建立或复用质量表|
|`--password`／无|str|`None`|显式密码覆盖环境变量|可选，仅远程运行时使用|

核心输出为 `ch4_morph61_5group_mass.json`、`ch4_doe100_plan.json`、`ch4_doe100_dataset.npz`、`doe100_extracted.json`、`ch4_static_surrogate.npz`、`ch4_static_surrogate.mat`、`ch4_surrogate_validation.json`。DOE 固定种子为 20261207，训练与双盲 ID 来自计划；226 维目标含三通道舵效及方向舵导数。仅检查计划可在 Python 调用 `build_doe100_plan()`，不传输出路径；保存计划需显式传 `output_path`。

## Step 6～7：MATLAB 双层硬件与协同设计

入口 `run_ch4_coopt(options)`；无参数等价于空结构体，直接采用 RT 默认路径和正式预算，无菜单、无命令行 flag 或别名。`options` 为标量结构体，字段均可省略、可组合，各字段只取一个值。

|字段|类型／单位|默认|合法值／作用／前置条件|
|---|---|---|---|
|`output_dir`|char／string 路径|`ROOT/step6_7_coopt`|目录；不存在则建立；相对路径按 MATLAB `pwd`|
|`smoke_mode`|logical|`false`|`true` 缩小评次，`false` 正式预算|
|`surr_file`|char／string 路径|`ROOT/step5_doe_7d/ch4_static_surrogate.mat`|包含 RT 226 维代理与质量接口的 MAT|
|`ch3_mat`|char／string 路径|主仓库 `output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis/chapter3_rt_coopt_results.mat`|必须含 `model`|
|`ch3_json`|char／string 路径|同目录 `chapter3_rt_adopted_morph_strategies.json`|固定外形、硬件与刚性代表策略|

正式硬件候选预算为联合 180、仅结构 100，内层池 60，固定／变构候选各 36；冒烟分别为 24、16、36、6、6。仅结构协同候选按 60% 缩减，最低正式 12、冒烟 4。权重搜索继承 RT rank／$J_C$ 与热启动逻辑，非用户可调 CLI 预算。完成后覆盖 `ch4_coopt_results.mat`（`-v7.3`）与 `ch4_coopt_summary.json`；无可行硬件时报 `Ch4:HardwareInfeasible`。正常返回结构体；使用 `matlab -batch` 时正常退出 0，未捕获错误非零，无自动恢复、归档或外部求解器调用。

## MATLAB 原生回代与代理一致性核对

入口 `ch4_verify_native_backsub(mode,jsonPath,outJsonPath,trajCsvPath)`。前三个位置参数必填，第四个可省略；无菜单、flag 或参数别名，各参数为单值，相对路径按 `pwd` 解析。

|位置参数|类型|默认／合法值|用途与前置条件|
|---|---|---|---|
|`mode`|char／string|必填；`check_surrogate` 或 `replay_native`|选择代理跨语言核对或原生闭环复演|
|`jsonPath`|char／string 路径|必填|可读 JSON，字段见下表|
|`outJsonPath`|char／string 路径|必填|覆盖核对 JSON；父目录须存在|
|`trajCsvPath`|char／string 路径|`''`|非空时 `replay_native` 导出轨迹；父目录须存在；空值仍进行时域评价但不导出轨迹；代理模式忽略|

|JSON 字段|类型／单位|必需性、默认与合法形状|
|---|---|---|
|`surr_file`|路径字符串|可选，覆盖 `ROOT/step5_doe_7d/ch4_static_surrogate.mat`|
|`ch3_mat`|路径字符串|可选，覆盖上节默认第三章 MAT；须含 `model`|
|`X_m`、`X_s`、`x_ns`、`Y_py`|数值数组|`check_surrogate` 必需；分别为 $N\times3$、$N\times4$、标量或 $N\times1$、$N\times226$；单位 deg/deg/mm、无量纲、m、目标原单位|
|`strategies.<名称>.per_mach`|记录数组|`replay_native` 必需，每记录一个工况，`Mach` 必须对应五工况之一|
|记录中的 `Mach`、`x_m`|标量、三元向量|必需；RT 顺序 deg、deg、mm|
|`weights` 或 `x_c`|8 元正有限向量|至少一个；`weights` 优先；原生 Step 8 写 `weights`|
|`x_ns_m`|标量／m|可选，默认第三章模型站位|
|`total_mass_kg`|标量／kg|必需；原生实际总质量|
|`cg_total_basic_m`|3 元向量／m|必需；BASIC 总质心|
|`I_total_frd`|$3\times3$ 数组／kg·m²|必需；FRD 总惯量|
|`dC_el_alpha`、`dC_el_beta`、`dC_el_de`、`dC_el_da`、`dC_el_dr`|每项 6 元向量／rad|必需；当前总质心的五组弹性导数|
|`eta_dr_caero`|标量、无量纲|可选，提供后启用方向舵偏航比值融合；缺失时使用旧加法分支；Step 8 必传|
|`eta_dr_roll_caero` 或 `eta_dr_roll`|标量、无量纲|可选，前者优先覆盖滚转比值；Step 8 写前者|
|`allow_native_edge_retune`|JSON boolean|顶层可选，默认 `false`；逐工况记录同名字段优先覆盖顶层值；只在 `replay_native` 生效。Step 8 生成输入时显式写 `true`|

`check_surrogate` 输出跨语言误差、最差目标与 `passed`。`replay_native` 输出 `strategies.<名称>.per_mach` 字典列表，含三舵效、三个幅相裕度、峰值舵偏、侧滑峰值、俯仰／滚转品质、`static_feasible`、`R1_feasible`、`J_Ck` 与成功设计的 `K_3_by_8`；策略层保存 `ch3_static_all_ok` 和 `R1_all_ok`。逐工况控制异常保存在 `control_failure`，由下游可行门禁读取。

原生边界整定先用输入权重在当前原生 `(P,tr)` 上完整复演。仅在显式启用、配平收敛且该次 R1 未通过时，才改变 LQI 权重；固定外形、共享硬件、变构状态、配平状态及 Nastran 矩阵均不改变。局部搜索以输入权重和第三章同工况基准权重为两个中心，在每个对数权重坐标上分别扰动正负 0.01、0.05、0.15、0.30 decade，使用 RT 对数边界 `[-2,-2,-2,0,-2,-2,-3,-2]` 至 `[3,4,2,4,4,2,3,3]`，裁剪并去重后最多评价 130 个候选。先检验完整增益／相位裕度，再用 MATLAB 后端仿真并检查全部 RT R1 判据。

选择顺序为：优先采用 R1 通过且 $\mathrm{PM}_{\min}\ge45.5^\circ$、$\mathrm{GM}_{\min}\ge6.5\ \mathrm{dB}$ 的候选，在该组中最小化 $J_{Ck}$；无此组时，采用其他 R1 通过候选中 $J_{Ck}$ 最小者。没有可行候选则保留原控制器与未通过记录。最终采用权重再用 MATLAB 后端复演，轨迹、`weights`、`K_3_by_8`、全部时域指标与三环裕度均来自这次采用控制器。该搜索不提供额外 CLI 预算或容差开关。

|每工况诊断字段|含义|
|---|---|
|`surrogate_weights`|首次复演的代理选定 8 维权重|
|`surrogate_weights_R1_feasible`|首次原生复演的 R1 结果|
|`surrogate_weights_PM_min_deg`、`surrogate_weights_GM_min_db`|首次原生复演最小相位／幅值裕度，单位 deg／dB|
|`surrogate_weights_J_Ck`|首次原生复演的控制目标|
|`native_controller_retuned`|是否采用通过 MATLAB 再复演的局部整定控制器；默认 `false`|
|`native_retune_evaluations`、`native_retune_failed_candidates`|局部候选尝试数及候选计算异常数；未搜索时为 0|
|`weights`、`K_3_by_8`、`R1_feasible`、`PM_min_deg`、`GM_min_db`、`J_Ck`|最终采用控制器的权重、增益、可行性与指标|

上述首次复演诊断与整定标识同步进入两份交接 JSON；交接 `weights` 读取 MATLAB 最终采用权重。报告按实际记录列出整定前后的相位裕度和控制目标，并给出逐策略、逐工况的闭环品质。旧的未含整定诊断的回代记录按直接复演读取。

轨迹 CSV 恰含以下 21 列：`time_s,alpha_rad,beta_rad,p_rad_s,q_rad_s,r_rad_s,phi_rad,elevator_rad,elevator_rate_rad_s,aileron_rad,aileron_rate_rad_s,rudder_rad,rudder_rate_rad_s,integral_alpha_rad_s,integral_phi_rad_s,command_fraction,trim_alpha_rad,trim_phi_rad,strategy,Mach,trial`。`trial` 为 `pitch` 或 `roll`；角度 rad、角速率 rad/s、积分 rad·s，时间 s。采样按约 0.01 s 抽取并保留末点。函数成功返回结果并覆盖 JSON／指定 CSV；读写或模式错误抛异常，`matlab -batch` 正常退出 0，未捕获错误非零。逐工况控制失败仍可写出诊断 JSON，其可行性由字段判断。

## Step 8：原生回代、六张指标图与报告

入口 `Nastran.ch4_step8_backsub_and_report`。无参数仅准备 Stage-0，`allow_run=False` 要求连续构型已有正常 Sculptor CAS／log；缺失时停止并报告，不自动生成几何。计算配置为 `M00_ref_S`、`PF_S_star`、`PM_S_star_Ma0p6`、`PM_S_star_Ma1p4`、`PM_S_star_Ma4p0`、`PM_S_star_Ma8p0`、`PM_S_star_Ma12p0`，硬件来自 `hardware_joint.knee`，权重来自各代理记录的 `weights`。

|参数／别名|类型／单位|默认|作用与范围|必填／互斥／前置条件|
|---|---|---|---|---|
|`--run`／无|flag|`False`|连续几何、Stage-0 远程 SOL103/GAF/SOL144、Stage-1 SOL101、MATLAB、图及报告|四个模式 flag 两两互斥；需上游数据和远程凭据|
|`--stage1-only`／无|flag|`False`|复用 Stage-0，远程 SOL101，然后提取、MATLAB、图及报告|本入口单独此 flag 即运行 Stage-1；不再加 `--run`；需 meta 和 Stage-0 原生结果|
|`--postprocess-only`／无|flag|`False`|跳过几何和所有远程执行；本地提取、MATLAB、图与报告|需 Stage-0 和 SOL101 结果；与 `--run` 同用返回参数错误|
|`--plots-only`／无|flag|`False`|读取既有 Step 8 JSON 和原生轨迹 CSV，更新图、交接、报告|不提取原生矩阵、不运行 MATLAB；需完整上游 JSON／NPZ|
|`--password`／无|str|`None`|远程调用以显式值或 `get_ssh_password()` 解析|可与任一模式传入，只有远程模式使用|

远程批名称为 `step8_rt_7775_backsub_stage0` 与 `step8_rt_7775_backsub_sol101`。回代数据写入 `ROOT/step8_backsubstitution/`，包括 `step8_meta.json`、`step8_native_backsub_inputs.json`、`step8_native_closedloop_verification.json`、`step8_backsubstitution_summary.json` 和各算例原生输入输出。

Step 8 应力分组格式固定为 `maneuver_2p5g_stress.by_group_p995_mpa.<组>`，每项为 MPa 标量。测试复用 Step 4 数据时显式从 `by_group.<组>.p995_mpa` 转换。`_collect_native_per_mach` 同时保留偏航 `eta_dr_caero` 和滚转 `eta_dr_roll`，MATLAB 输入写滚转别名 `eta_dr_roll_caero`。

六张指标 PNG 均为 300 DPI。原生网格齐全时主入口自动调用几何绘图器，最终得到八张图；缺失网格时几何图保留待生成项，`analysis_summary.json.figure_files_present` 记录实际文件情况。最终采用的 `native_all_feasible` 联合检查静态与 R1、应力比不超过 1、$J_S^S\le0.05$、$\lvert\Delta\theta_{\mathrm{tip,el}}\rvert\le2.5^\circ$ 及三舵效均不低于 0.60。

Step 8 原生复演输入显式启用 `allow_native_edge_retune=true`。因此 `--postprocess-only` 会对未通过 R1 的原生控制器按上节规则局部整定，随后更新采用权重、轨迹、图与报告；已经通过 R1 的工况保持原控制器。`--plots-only` 仅解释已有整定记录，不运行控制器搜索。单独调用 MATLAB 严格复演时省略该字段或设为 `false`。

## 原生几何绘图入口

入口 `Nastran.ch4_plot_geometry`，从基准与六个变构网格生成三维矩阵和三视图。加载时逐项检查节点编号、三角形编号、连接及区域编号与基准一致；不重建几何。

|参数／别名|类型／单位|默认|合法值与行为|必填／组合／前置条件|
|---|---|---|---|---|
|`--handoff-json`／无|Path|`RESULTS/ch4_to_ch5_rt_handoff.json`|可读 RT handoff；仅该默认路径缺失时回退同目录 `chapter4_adopted_static_strategies.json`|可选；显式其他缺失路径直接报错|
|`--backsub-dir`／无|Path|`ROOT/step8_backsubstitution`|含 `PF_S_star/sculptor_geom/PF_S_star.msh` 和五个 `PM_S_star_Ma*/sculptor_geom/<同名>.msh`|可选，六个网格必须齐全|
|`--baseline-msh`／无|Path|`ch4_config.BASE_KNEE_MSH`|RT 基准原生 MSH|可选，需与变构网格同拓扑|
|`--output-dir`／无|Path|`RESULTS`|输出目录，不存在则建立|可选，所有参数可组合|
|`--dpi`／无|int／DPI|`300`|正整数；函数 API 同样拒绝布尔值和非正整数|可选|

输出两张 PNG 和 `ch4_morph_geometry_summary.json`，幂等补充已有 `文件说明.txt`。三视图局部放大依次是右外翼后掠 XY、右翼尖扭转轮廓 XZ、右外翼上反 YZ，范围从当前全部加载网格计算。统计键为 `params_sf_tw_hl`，翼尖和固定尾尖位移单位 mm；布局检查返回 `PASSED` 及零画布越界、零文本重叠、零图例压轴，否则抛异常。

## Step 9：原生 CBAERO 与三节点 60 例 Fluent 气动回代

入口 `Nastran.ch4_step9_aero_backsub`，在独立隔离目录对第四章采用的 6 组连续构型（`PF_S_star` 5 个工况 + `PM_S_star_Ma0p6..Ma12p0` 各 1 个工况，共 10 组构型—工况对、60 例六状态 Fluent）开展原生气动回代，并与 Step 8 原生 Nastran 静气弹增量耦合复演。本地隔离根目录为 `ModelDesign/Aerodynamic_calculation/MA37B_RT_Ch4_Static_Backsub_Validation` 与 `MA37B_RT_Ch4_Static_Backsub_Fluent_60cases`，远端三节点统一部署于 `/home/panx/Documents/MA37B_RT_Ch4_Static_Backsub_Fluent_60cases`，工作树分析产物写入 `ROOT/step9_aero_backsub/results_analysis/`。无交互菜单；除 `-h`/`--help` 外无参数别名。

|参数／位置|类型／单位|默认|合法值与作用|必填／组合／前置条件|
|---|---|---|---|---|
|`stage`（位置参数）|str|必填|`check`、`stage-a`、`fluent-package`、`deploy`、`status`、`stage-b`、`all-stage-a`|单值必填；`check`/`status` 为只读检查|
|`--run`|flag|`False`|实际启动本地 Sculptor/CBAERO/FastPanel/Pointwise/MATLAB 或远端 SSH/Fluent/SOL101|省略时除 `status` 外均仅打印计划并退出 0|
|`--workers`|int|`4`|$1\le N\le 8$，本地 CBAERO/FastPanel 并发进程数|可选，仅 `stage-a` 与 `all-stage-a` 使用|
|`--skip-sol101`|flag|`False`|在 `stage-b` 复用既有 Step 9 `SOL 101` OP2 而不重新提交 `6002`|可选，仅 `stage-b` 使用|
|`--skip-matlab`|flag|`False`|写出 MATLAB 输入 JSON 并跳过批处理拉起；若输出 JSON 已存在则直接复用生成报告|可选，用于外部热 MATLAB 会话分步执行|

三节点均衡分片固定为 `3389`（2×64 核，36 例，预留 16 核）、`6001`（1×56 核，12 例，预留 8 核）、`6002`（1×44 核，12 例，预留 4 核），每节点上传 8 套 Pointwise 10 mm T-Rex 12 壁面网格。`deploy` 通过 `watch_and_launch_fluent.py` 的 `nohup` 门控启动后自动等待并核实全部 4 路 worker 进程、线程数与实际迭代步。Stage A 与 Stage B 均由 `matlab/ch4_static/ch4_step9_aero_backsub_eval.m` 同步报告锁定 Step 8 权重（`Native_inherited`）与冻结外形 RT 8 维 LQI 重整定（`Native_retuned`）结果；Stage B 另在原生 Fluent 配平角下重算模态静变形并提交 6 组 2.5g `SOL 101` 应力核验，全项通过后同步写入 `ch4_to_ch5_rt_handoff.json`。远端 SSH 复用 `MA37B_HOST/PORT/USER_{3389,6001,6002}` 与 `MA37B_SSH_PASSWORD` 环境变量。

## 可直接使用的命令

以下命令均从工作树根目录调用；按当前需要选择相应阶段。凭据通过当前进程环境设置，文档不保存密码。

```powershell
$py = 'D:\anaconda3\envs\pyNastran\python.exe'
$ml = 'D:\Program Files\MATLAB\R2026b\bin\matlab.exe'

# 仅查看参数；离线测试的全部产物进入 TemporaryDirectory（纯单测 / 全量）
& $py -B -m Nastran.ch4_step8_backsub_and_report --help
& $py -B tests/run_tests.py --fast -k ch4_static -v
& $py -B tests/run_tests.py --all -k ch4_static -v

# Step 3：准备、正式计算、只读核对现有结果
& $py -B -m Nastran.ch4_step3_baseline_verify --ref-xns 8.55
& $py -B -m Nastran.ch4_step3_baseline_verify --ref-xns 8.55 --run
& $py -B -m Nastran.ch4_step3_baseline_verify --postprocess-only

# Step 4：完整计算、只补 Stage-1、提取已有结果
& $py -B -m Nastran.ch4_step4_ch3_inheritance --run
& $py -B -m Nastran.ch4_step4_ch3_inheritance --stage1-only --run
& $py -B -m Nastran.ch4_step4_ch3_inheritance --postprocess-only

# Step 5：准备、正式 DOE、只补 SOL101、仅重拟合
& $py -B -m Nastran.ch4_step5_doe_surrogate
& $py -B -m Nastran.ch4_step5_doe_surrogate --run
& $py -B -m Nastran.ch4_step5_doe_surrogate --stage1-only --run
& $py -B -m Nastran.ch4_step5_doe_surrogate --postprocess-only

# Step 6～7：临时目录冒烟、正式优化
& $ml -batch "addpath('matlab/ch4_static'); run_ch4_coopt(struct('smoke_mode',true,'output_dir',fullfile(tempdir,'ch4_rt_smoke')));"
& $ml -batch "addpath('matlab/ch4_static'); run_ch4_coopt();"

# Step 8：完整运行、只补 SOL101、本地复演、仅重绘
& $py -B -m Nastran.ch4_step8_backsub_and_report --run
& $py -B -m Nastran.ch4_step8_backsub_and_report --stage1-only
& $py -B -m Nastran.ch4_step8_backsub_and_report --postprocess-only
& $py -B -m Nastran.ch4_step8_backsub_and_report --plots-only

# 几何图单独更新
& $py -B -m Nastran.ch4_plot_geometry --dpi 300

# MATLAB：从 Step 8 已有原生输入单独复演
& $ml -batch "addpath('matlab/ch4_static'); ch4_verify_native_backsub('replay_native','output/MA37B_RT_Ch4_Static_Aeroelastic/step8_backsubstitution/step8_native_backsub_inputs.json','output/MA37B_RT_Ch4_Static_Aeroelastic/step8_backsubstitution/step8_native_closedloop_verification.json','output/MA37B_RT_Ch4_Static_Aeroelastic/results_analysis/selected_trajectories_native.csv');"

# MATLAB：代理跨语言核对；parity_input.json 须按上表预先准备
& $ml -batch "addpath('matlab/ch4_static'); ch4_verify_native_backsub('check_surrogate','parity_input.json','parity_output.json');"
```

指定工况、核数、GUI、求解迭代／停止、自动重试与强制重算均未开放为上述 CLI 参数。完整五工况是固定分析集合；`--ref-xns` 只改变 Step 3 参考站位，不能代替工况选择。Step 4/5 的 `--stage1-only --run` 与 Step 8 的单独 `--stage1-only` 行为按各自解析器区分。

## 产物、复用和退出行为

|位置|产物与用途|
|---|---|
|`ROOT/step3_baseline_verify`|模态、网格、SOL144 三舵效及变形独立核对|
|`ROOT/step4_ch3_inheritance`|第三章继承策略的原生静气弹／机动应力结果|
|`ROOT/step5_doe_7d`|100 样本计划、提取数据、80/20 精度与 NPZ／MAT 代理|
|`ROOT/step6_7_coopt`|硬件前沿、锁定硬件三目标前沿与六路分解|
|`ROOT/step8_backsubstitution`|七组采用构型、原生回代与 MATLAB 复演|
|`RESULTS/ch4_to_ch5_rt_handoff.json`|标准 RT 交接：构型、共享硬件、8 维权重、增益及原生指标|
|`RESULTS/chapter4_adopted_static_strategies.json`|与标准 handoff 内容相同的兼容文件|
|`RESULTS/analysis_summary.json`|Step 3～8 指标、80/20 代理结果、三舵效误差及八图文件状态|
|`RESULTS/MA37B_RT_Ch4_Static_Aeroelastic_report.md`|VNote 分析报告，公式使用紧贴的 `$...$` 和 `$$...$$`|
|`RESULTS/selected_trajectories_native.csv`|三策略、五工况、pitch／roll 的 21 列原生轨迹|
|`RESULTS/ch4_morph_geometry_summary.json`|几何尺寸、RT 参数、翼尖／固定尾尖位移和布局 QA|
|`RESULTS/文件说明.txt`、`ROOT/任务说明.txt`|本次产物、实际文件状态、来源与各目录依赖|

八张论文图为：

1. `fig_ch4_verify_and_surrogate.png`：SOL144 校验与 80/20 代理精度，包含方向舵指标。
2. `fig_ch4_hardware_pareto_and_redistribution.png`：硬件前沿、厚度重分配与五工况热应力。
3. `fig_ch4_coopt_pareto_and_decomposition.png`：三目标投影与六路机制分解。
4. `fig_ch4_morph_schedule_and_margins.png`：RT 变构律、纯弹性变形、三舵效及三环裕度。
5. `fig_ch4_morph_geometry_3d_gallery.png`：原生三维网格对照。
6. `fig_ch4_morph_geometry_three_view_overlay.png`：等比例三视图与外翼局部放大。
7. `fig_ch4_native_backsub_closure.png`：应力与策略级回代闭合误差。
8. `fig_ch4_closedloop_time_responses.png`：5 行 × 5 列三输入 14 状态响应，按工况使用原生 15 s／20 s 时域。

重复调用更新固定算例文件，不创建时间戳快照。远程工作池读取 F06／log 正常结束信息、排除 fatal，并检查所需非空 OP2／OP4；压缩基底可替代原始 `native_basis.op4`，须通过维数、有限性和控制秩检查。合格作业复用为 `REUSED_PASS`；不合格作业重新运行前清理该作业已管理输出。远程检查不比较输入内容哈希，变更输入后的重新求解应先核实对应算例的复用条件。Sculptor 只复用参数一致且正常完成的 CAS／log；不一致 DEF 或不完整现有算例报错保留，未经确认不自动覆盖。

Python 入口正常完成或完成请求的准备操作退出 0；`argparse` 参数错误退出 2；未捕获的读写、数据、远程执行、MATLAB 或布局异常退出 1。几何 API 的非正 DPI 由 `ValueError` 报错。生成报告成功与 `native_all_feasible` 分别记录；数值门禁以交接字段和实际原生结果为准。各入口没有自动失败重试开关，修复对应原因后重新调用相同阶段。文档中的依赖与命令用于离散冻结点静气弹和姿态内环评价。
