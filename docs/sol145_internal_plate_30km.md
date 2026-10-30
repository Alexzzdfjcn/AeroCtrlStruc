# 最新内部板结构的30 km整机线性颤振

入口为`sol145_current_flutter`，配置`project_config_sol145_internal_plate_30km.json`。
输出固定为`output/MA37_internal_plate_30km_sol145`。

```powershell
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_sol145_internal_plate_30km.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_sol145_internal_plate_30km.json --run
```

第一条仅准备输入及说明，不调用任何求解器。第二条先执行Ma4单点，原生验收通过后才按Mach递增计算其余初扫点。重复运行只复用本输出内输入完全一致、输出时序有效并重新通过原生验收的结果。

本配置使用16 GB内存、8 SMP及`sdir=.`；临时数据库位于各算例自己的工作目录，由原生驱动清理。运行故障仍按原生结束及致命消息门槛处理，不能因为已打印END OF JOB就忽略后续致命消息。

本机在结束阶段曾出现SCRATCH访问拒绝，显式启用映射后仍在临界点复现，最终临界工况改用`sysfield=mapio=no,report=yes,timing=yes`的普通磁盘I/O路径后正常结束并通过完整原生检查，配置保留该设置；此前通过和失败算例的SCRATCH均有映射标记，具体根因尚未证实。该参数属于运行资源设置，物理模型、模态提取与PK参数保持原值，结果仍须完整通过原生验收。参数依据[MSC Nastran 2024.1安装与运行指南](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2024.1_Installation_and_Operations_Guide/raw/resource/enus/MSC_Nastran_2024.1_Installation_and_Operations_Guide.pdf)的Using File Mapping及SYS Parameter Keywords；该设置尚不能被解释为已查明并永久修复具体占用原因。

## 模型与工况

- 只读继承`output/MA37_internal_plate_revised_Ma4_AoA10`实际结构、最新SOL103及最终7296气动几何；通过来源摘要与实际INCLUDE确认路径。材料积分质量约23,489.480352 kg，结构、质量及连接不改变。
- 最新来源的物理九升力面由21张CAERO1面片构成，共7296个气动box；沿用PAERO1、AEFACT、SPLINE、SET及必要坐标，重建动态AERO／MKAERO／FLUTTER。不使用CBAERO压力、SOL144刚性数据库、配平舵偏或载荷。
- 自由—自由、未变形、无预应力、零结构阻尼，保留六阶刚体及44阶弹性模态。SOL145内部提取正常模态，沿用来源`SHFSCL=8.0`与MASS归一化；不把SHFSCL作为频率下限，不增加独立SOL103任务。
- 去掉仅供配平使用的MPC／SPC／SUPORT，保留结构自身RBE3等连接；操纵面沿用当前结构连接，不新增作动器、自由铰链或反馈。
- 固定30 km大气：ρ=0.01801 kg/m³、a=301.8057 m/s，逐点满足`V=Ma×a`、`q=ρV²/2`。Ma4参考速度1207.2228 m/s、动压13123.768934 Pa。该路径没有逐点进行1g配平，不表述为考虑实际配平或热效应的飞行边界。

## 配置与搜索

新增`flight_path_mode="constant_altitude"`。未设置该项的旧配置保持`fixed_mach`行为；本配置的`reference_mach`、`mach_start/end/step`、`density_kg_m3`、`speed_of_sound_m_s`共同定义成对状态。高度为本次给定大气条件的标识，不自动调用标准大气模型覆盖用户数值。

Ma2～6、步长0.25，共17个初扫状态，Ma4只计算一次。各Mach保存在独立`mach_*`目录，分别使用对应Mach的ZONA51非定常气动力和唯一匹配速度。仅在既定范围内进行分支匹配、近零状态及候选括区补点，不自动外扩。

PK采用TCUB、EPS=1e-5。约化频率表按最高保留频率、参考弦长和最低速度设置；实际根越界时最多补表重算两次，不做网格或收紧容差复核。F06的Mach打印舍入按原生最后一位精度核对，速度和密度继续独立验证。

采用共同MASS基底、原生50维复模态坐标及复MAC跟踪；个体匹配MAC≥0.8且相对次优差≥0.02。近重子空间身份不能替代唯一个体临界分支身份。纯实根的身份不确定单独记录，不用纯实根之间的交换触发振荡分支补点。

匹配补点最多32个，候选二分最多16轮。本任务按最新选择设置`relative_velocity_bracket=0.01`，最终速度括区相对宽度≤1%；未显式设置的配置仍默认0.5%。这里只修改速度搜索的停止宽度，PK的EPS仍为1e-5。原生增长率和g均须明确从负到正；估计点另算物理复振型，检查共同子空间重构。弹性参与率用于描述组成，不能作为统一排除条件；接近纯刚体且弹性响应小到无法分辨时保留为未解决。

刚体主导振荡即使含有可分辨的微弱弹性响应，也单独解释其过零；非零弹性分量本身不能证明经典结构弯扭颤振。原生过零、模态组成和物理重构保留在表格与摘要中。

## 状态与交付

原生正常结束、ZONA51调用、50阶模态、六维刚体空间、根及向量对应、100个有限根清单、公共基底、频率覆盖、质量／质心／惯量及g／增长率检查必须通过。惯量与来源SOL103采用相同原生GRDPNT口径，不把材料积分与求解器的分布惯量差异混作模型变化。

最低点已经存在正增长振荡时，首个临界速度留空；其他可信分支过零单列为候选。存在更早未解决区间时也不发布首个失稳边界。扫描没有过零时仅报告已检查范围；正增长实根或刚体／混合振荡仍单独报告，不宣称整机稳定。

原生BDF／F06／F04／log／OP2／必要OP4直接位于各Mach或细化目录。父级`results_analysis`集中提供中文`flutter_report.md`、完整根表、工况记录、候选括区、参与率及V-g／V-f、复平面根轨迹和候选局部图。参与率为模态质量坐标组成，不是单元应变能占比；GUI复振型为归一化显示，不是实际振幅。

有首个可信临界点时`final_case`为临界估计原生算例；否则为Ma4参考算例。`final_directory`随明确选择设置，不取列表末项。`numerical_status`与颤振判定分开；`mesh_status`、`modal_convergence_status`、`tolerance_status`均为`NOT_RUN`。所有结论限定为当前44阶弹性模态截断及本线性气动模型。

根目录`任务说明.txt`列出结构继承、气动输入、SOL103只读校核及各SOL145重算／复用关系。文件用途和单位见`results_analysis/文件说明.txt`。来源、原1g任务、修改前约33.87 t颤振及79 t历史入口保持原状。

本轮22个工况已完成，速度括区749.798536～754.514250 m/s（相对宽度0.62668%）满足最新1%目标。选定critical_2p493309210946的752.494932 m/s为插值估计工况，其另算原生g=0.00016061728，保留非零残余。该边界为刚体主导振荡，伴微弱弹性响应，经典结构颤振尚未确认；结论和GUI路径以综合报告为准。
