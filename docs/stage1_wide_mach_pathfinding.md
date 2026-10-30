# 阶段1宽速域离线探路：审计与已批准增量SOL145

当前状态：2026-10-23用户已取消整个“阶段1：0.6～12 Ma离线探路与核心ASE模态筛选”。当前配置 `gate1_approved=false`，无相关运行进程；已生成的结果、日志和失败记录保留。下述命令与实现说明仅作历史参考，未经用户另行授权不执行审计、重算、后处理或后续筛选／RFA。

入口为 `analysis_solution="stage1_wide_mach_pathfinding"`。用户此前于2026-10-22批准门禁1并执行增量SOL145、真实气动／控制矩阵流程；该执行授权现已撤销。未设置批准值时默认为false，在任何生成或求解前拒绝 `--run`。稳定性包线、四锚点及核心模态SET1、MS／Roger与状态空间未完成。

配置位于 `output/MA37_stage1_wide_mach_pathfinding/project_config_stage1_wide_mach_pathfinding.json`。其中 `output_dir="."`，四个来源目录相对于该配置文件解析；不得改为来源、历史目录或它们的父／子目录。新目录的名称固定，已有输出和用户未提交代码不清理。

## 运行与复现

在项目根目录使用：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' -X utf8 -B main.py --config 'output/MA37_stage1_wide_mach_pathfinding/project_config_stage1_wide_mach_pathfinding.json'
```

纯后处理加 `--postprocess-only`，重新读取同一批原生资料并重建派生表和报告，不重新生成原生输入。不调用Nastran、CBTPS或CBAERO，资料缺失时发布具体失败原因；不会补算。该选项与 `--run` 互斥。

批准配置加 `--run` 执行第二步；批准配置加 `--postprocess-only` 重新读取第二步结果，缺失原生文件时停止。无 `--run` 仍只进行第一步审计，门禁状态保留APPROVED，不表示又需要审批。第二步先Ma4的根扫描和控制矩阵导出，必要检查失败即停止；通过后串行推进其余Mach。实际完成状态以 `results_analysis/analysis_summary.json` 为准。

第一步历史审阅入口为父级 `step1_readonly_audit_report.md`。第二步以 `results_analysis/stage1_pathfinding_report.md` 为综合报告；表、图、摘要及 `文件说明.txt` 集中于 `results_analysis`，根目录 `任务说明.txt` 列明实际引用范围和最终对象。最小可信弹性／耦合边界优先，否则选择Ma4最接近中性的实际弹性振荡子工况，明确final_case及final_subcase，不按列表末项选择。不替换原10°静气弹或1g任务。

## 数据与指标口径

- 当前结构质量约23,489.480352 kg；角色记录应完整覆盖72,740个材料单元，包含62,829个CTRIA3及9,911个CBEAM。独立核查50阶MASS自由模态、六维刚体空间、质量和原生完成状态。
- 最新22个SOL145的实际OP4只有MHH、KHH、PHDH。PHDH是结构模态变换矩阵，不能当作Qhh。当前真实气动模态、Qee、Qre、Qer、Qhδ和动态控制力均标记NOT_AVAILABLE，CSV数值列留空，JSON使用null。
- 蒙皮指标按实际CTRIA3面积的1/3分配至节点，再计算原生SOL103平移的面积加权RMS。气动支撑节点RMS仅使用实际SPLINE所引用的蒙皮节点；它不是原生SPLINE投影后的气动模态。
- 机身占比为机身蒙皮平移平方范数占全部蒙皮的比例，不是机身质量或整机应变能占比。几何上局部化不能单独证明气动静默。
- 虚拟IMU为最新质心X±0.5 m范围的机身蒙皮面积平均运动；通过六维运动基的加权最小二乘提取BASIC +Y转角和+Z平移。记录全部支撑节点及弹性拟合残差，不增加FE节点、连接或约束。它是概念设计中的虚拟测量，不是已经定义的硬件安装点。
- 自然角频率乘俯仰斜率得到角速率观测指标，角频率平方乘法向平移并除g0得到法向过载观测指标。原始符号和未归一数值保留。
- 预排序等权平均“支撑平移RMS、角速率观测量、过载观测量”的最大值归一值，仅作第一步几何／传感器预筛。缺少真实控制力，所有保留标志仍为PENDING_STEP2，不生成最终SET1。
- 最新静气弹AESURF／AELIST含256个升降舵box；旧ASE的64个box和已不存在的GRID11040321仅作定义对照，不复用旧数值矩阵。

## 标准大气及拟新增任务

采用US Standard Atmosphere 1976的0～84.852 km位势高度层模型，常数g0=9.80665 m/s²、R=287.05287 J/(kg·K)、gamma=1.4。依据q=gamma p Mach²/2反求静压和高度，再计算T、rho、a和V。CSV同时输出位势高度和几何高度；旧30 km固定大气的原精确条件保留。

Mach为0.60、0.80、0.90、0.95、1.20、1.50、2、2.5、3、4、5、6、8、10、12。动压等级为5、10、20、40、60、80、100、113.636364、125、150 kPa。150 kPa已包含1.32倍裕度，q_D=113.636364 kPa。

每个Mach按海平面可达动压截断并补端点，基础共128个物理工况。低Mach不能达到q_D时明确报告不可达，不以虚构负高度或额外密度替代。拟新增15个Mach根扫描任务及15个控制／气动矩阵导出任务，共30项；每个根扫描子工况只有一个匹配的rho／Mach／V组合。具体目录和参数见 `proposed_native_tasks.csv` 与 `planned_flight_points.csv`。

该数目不包括匹配补点及候选细化：匹配点总计最多32个，每候选最多16轮，动压括区宽度目标≤1%，频率越界最多补表两次。无授权的求解、本次未运行的宽速域、四锚点及RFA均不得标记通过。

## 已批准第二步与后续边界

门禁1已批准。先Ma4原生根和矩阵导出检查，随后其余Mach；使用50阶MASS、SHFSCL=8.0、PK TCUB／EPS=1e-5，强制 `sysfield=mapio=no,report=yes,timing=yes`。已有22个原生算例只读保留，不重新提交。每Mach的pressure_scan与control_matrix_export分别保存原生文件，共30项基础任务／128个根扫描子工况；控制导出仅含一个无质量EPOINT舵偏坐标，导出后退出，不作为根扫描完成证据。

根扫描输出50×50原生结构GAF，控制导出51×51增广GAF；通过PHDH／EPHI恢复50维物理坐标和每弧度Qhδ，核对结构块未改变。D1JE／D2JE只作为下洗；GDKI／GPIK为安装版DMAP实际模态投影。OP4按真实Mach／k／counter索引，保留低k缓存键修正。只在成功导出的Mach生成对应generalized_matrices.npz，不能因旧PHDH存在而宣称GAF可用。

沿动压而非速度跟踪，因为等温层可出现同Mach、同速度但不同密度／动压。分支交换、近重子空间、近中性及实根单列；MAC≥0.8且相对次优差≥0.02才确认个体身份。细化动压括区≤1%，匹配补点总计≤32、每候选≤16轮、k越界补表≤2；不通过收紧EPS或扩大原生失败尺度获取通过。四锚点优先可信弹性／耦合边界，否则比较组内最高共同实际动压；基础共有点分别为20／40／100／150 kPa，不额外增加无预算工况。未解决或最低点失稳时不虚构首个边界。

原生完成与后处理验收分别核对。2026-10-22首轮Ma4正常结束后，因F06密度打印舍入、变密度实根关联及`WIDE GAF1`无空格标记解析三项缺陷中止，现已修复；不以调小刚度或放宽PK容差解决输出解析问题。按F06实际密度末位精度核对工况，补充实根按Mach／V／密度比共同关联，GAF仍严格检查唯一Mach／k索引。诊断与零求解复现脚本见独立输出results_analysis下flutter_failure_diagnosis.md及recheck_ma4_native.py；该单先导复验不覆盖正在运行的总摘要。运行中的任务不要另起--run或全阶段--postprocess-only。

本轮只锁定四锚点，不定型8～10阶弹性SET1，不运行MS／Roger。后续获授权后，MS仍尝试4／6／8／10／12个标量气动状态，1% RMS和5%正常幅值点门槛不变；当前44阶和核心子集在同一新数据上比较。历史秩22是另一结构与气动模型的必要训练条件，不是当前模型的实测容量。

开环Ap不包含旧执行机构，MS状态数为2(6+n_e)+r；舵偏及其导数通道明确列出。全阶原生根复现、截断误差、RFA拟合和实现闭合分别检查，失败时不发布已验证ASE模型。

本任务不增加独立SOL101／103／144、结构改动、单翼计算、CBTPS／CBAERO或网格／模态数量／容差复核。近声速点只作线性探路；高超声速点只作冷态薄升力面线性扩展，不能替代跨声速非线性或热气弹验证。

方法来源：[美国标准大气1976](https://ntrs.nasa.gov/citations/19770009539)、[MSC气动弹性指南](https://help-be.hexagonmi.com/bundle/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide.pdf)、[NASA TP-2776](https://ntrs.nasa.gov/citations/19880015239)。
