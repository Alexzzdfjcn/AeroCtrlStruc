# 12区固定构型气动数据与三节点Fluent包

本流程为 `MA37B_Base_New_RudderTwist` 准备第3.2节固定构型4D设计所需的61构型数据。结构采用 `[7,7,7,5]` mm 校准厚度，参考攻角使用全机总质量，气动力矩统一保留在各构型裸结构质心。

$$
q S_{\mathrm{ref}} C_L(\alpha_{\mathrm{ref}},0)
=n_z(m_{\mathrm{bare}}+4000)g
$$

`bare_mass_kg`、`nonstructural_mass_kg`、`total_mass_kg`分别表示裸结构、固定4000 kg非结构质量和两者之和。`cg_basic_m`为裸结构BASIC质心，单位m；质心惯量单位为kg·m²。参考攻角由相邻扫描点分段线性插值，要求唯一有界交点。后续质量布置变量$x_{\mathrm{ns}}$使用这些裸结构量完成Steiner合成与三维力矩转移。

## 固定输入与目录

工作目录为 `E:/Project/PanxDissertation/AeroCtrlStruc`。数据父目录为 `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation`。来源工程 `sculptor/MA37B_Base_New_RudderTwist`、历史10区数据、`project_config_rudder_twist_baseline.json`及原`output/`均只读。

|本轮目录或文件|内容|
|---|---|
|`MA37B_RT_DOE_Base_61`|61个Zero几何，61份结构，305个CBAERO项目，参考攻角及最终CSV|
|`MA37B_RT_DOE_Base_61_Delta`|244个实际舵偏几何、1220个CBAERO项目|
|`MA37B_RT_Base_FastPanel_Beta_Ma0p6`|61个FastPanel项目，每项目含侧滑0和$+5^\circ$|
|`MA37B_RT_Base_Fluent_5Mach_6states`|64套Pointwise外流场CAS、480份Journal、Linux脚本及节点清单|
|`MA37B_RT_Base_AeroCoefficients.xlsx`|305组完整静态系数/每rad导数及61构型结构质量表|
|`project_config_rudder_twist_7775.json`|仅修改基准配置中六个翼尾蒙皮分区和两项翼盒内部板厚|

原生气动文件位于各构型的`CBAERO/H...`，结构BDF位于各Zero构型`structure/structure.bdf`；汇总位于各父目录`results_analysis/`。重复运行核对已有输入与完成记录，复用通过当前输出检查的项目；输入冲突或未验收求解现场会报错并保留。

零号为$[0,0,0]$，其余60组沿用原三维LHS算法和`seed=42`。范围为$L_{\mathrm{head}}\in[-1000,1000]\ \mathrm{mm}$、$H_{\mathrm{body}}\in[0,500]\ \mathrm{mm}$、$W_{\mathrm{body}}\in[-500,500]\ \mathrm{mm}$。翼尾变构、扭转及舵偏在Zero中显式置零。第3.3节翼尖扭转域登记为$[-15,15]^\circ$，跳过9点筛查，直接进入61点LHS。

实际VOL中的方向舵组名为`L_rudder_deg`、`R_rudder_deg`，对应任务字段`Dr_L_deg`、`Dr_R_deg`。已有C07同向右偏算例与本轮`Dr_p15`均使用两组各$+15^\circ$。其余Delta为升降舵$-15^\circ$、$+15^\circ$，以及左副翼$+10^\circ$/右副翼$-10^\circ$。

|Ma|位势高度/km|$n_z$|攻角扫描/deg|侧滑扫描/deg|
|---|---:|---:|---|---|
|0.6|5|1.0|0,5,10,15,20|0,2,5|
|1.4|13|1.0|0,5,10,15,20|0,2,5|
|4|29|1.0|0,5,10,15,20,30,40|0,2,5|
|8|44|0.89|0,5,10,15,20,30,40|0,2,5|
|12|52|0.75|0,5,10,15,20,30,40|0,2,5|

大气采用仓库US1976实现。零号完整结构使用当前生成器，其他构型通过实际6×2×2三次机身控制体映射，保留GRID/EID/PID、属性、厚度及连接身份，在变形后几何上重积分材料质量。

## 本地流水线参数

主入口为`DOE_Calcu_process/ma37b_rt_base_aero_pipeline.py`，使用`D:/anaconda3/envs/pyNastran/python.exe`。无参数时显示必填阶段错误并以2退出，没有交互菜单。

|参数|类型、默认值与约束|行为|
|---|---|---|
|`stage`|必填单值：`geometry,mass,zero,reference,delta,fastpanel,coefficients,fluent,all,check`|选择下述阶段|
|`--run`|开关，默认关闭|允许当前阶段启动Sculptor、CBAERO或Pointwise；从不启动Fluent或SSH|
|`--cbaero-workers`|整数，默认8，范围1～16|独立原生CBAERO进程数，各进程使用独立项目目录及独立控制台捕获|
|`--structure-workers`|整数，默认4，范围1～16|零号生成完成后，其余60个结构映射/积分进程数|
|`--solver-timeout`|秒，默认3600，正的有限实数|每个CBAERO项目总超时；包含已识别析构异常的受控重试|

`geometry --run`生成61个Zero表面；省略`--run`只显示计划。`mass`执行纯Python结构生成、映射、BDF回读与质量积分。`zero`准备305个项目，加`--run`实际计算；`reference`核对当前原生结果并生成参考攻角。`delta --run`准备244个几何和1220个项目并计算；省略开关只显示计划。`fastpanel`准备61个项目，加开关才求解。`coefficients`读取三批结果、生成CSV与工作簿。`fluent`准备包，加开关才运行Pointwise并生成/检查480份Journal。`all --run`依次执行全部阶段并最终验收。`check`只读核对既有计算及工作簿，运行Fluent输入检查和部署dry-run，再更新本轮说明及验收JSON。

```powershell
$py = 'D:/anaconda3/envs/pyNastran/python.exe'
& $py -B -X utf8 DOE_Calcu_process/ma37b_rt_base_aero_pipeline.py all --run --cbaero-workers 8 --structure-workers 4
# 断点续接：阶段明确，已通过项目重新验收后复用。
& $py -B -X utf8 DOE_Calcu_process/ma37b_rt_base_aero_pipeline.py zero --run --cbaero-workers 8
& $py -B -X utf8 DOE_Calcu_process/ma37b_rt_base_aero_pipeline.py reference
& $py -B -X utf8 DOE_Calcu_process/ma37b_rt_base_aero_pipeline.py coefficients
& $py -B -X utf8 DOE_Calcu_process/ma37b_rt_base_aero_pipeline.py check
& $py -B -X utf8 tests/run_tests.py --all -k ma37b_rt_base_aero_pipeline -k rudder_twist_12zone -v
```

本机外部程序位置沿用实际安装：Sculptor通过现有`find_executable`查找；CBAERO默认`D:/cbaero/CBAERO/cbaero605-cygwin/bin/cbaero.exe`，实际以通用批处理查找结果为准；Pointwise使用`D:/Program Files/Cadence/FidelityPointwise2023.2.2/win64/bin/tclsh.exe`。Pointwise子进程先使用当前`CDS_LIC_FILE`，缺省时只读Windows用户/机器环境中的同名值。Python需具备仓库现有NumPy、SciPy、pyNastran及openpyxl；工作簿由本机缓存的`@oai/artifact-tool`导出，openpyxl仅用于回读。

Sculptor可执行文件优先级为`SCULPTOR_EXE`、PATH中的`Sculptor.exe`、固定安装路径`D:/Program Files/Optimal Solutions Software/Sculptor-3.8/Sculptor.exe`；本入口不提供单独的`--sculptor-exe`。许可证优先保留调用进程的`optimalsol_license`，缺省只读Windows环境。CBAERO可执行文件先查PATH，再使用上述默认路径；`CBAERO_TABLES`、`CB_LIC_FILE`、`CB_BIN_DIR`依次采用当前进程、Windows用户/机器环境、安装目录下`tables`、`license/cb_license.lic`及`bin`默认值，并检查目录/许可证存在。模型范围、工况、厚度、参考质量、Pointwise尺寸和T-Rex设置均为固定口径，不是CLI可调参数。

CBAERO先在零号五Ma上验证并发许可、正常退出和输出完整性，再扩展批次。沿用`cbaero_native_compat.py`保护及原生异常复核；每项目`.completion.json`保存工况轴、参考量、退出码和实际模式，父级`analysis_summary.json`汇总。程序异常以非零退出，不按旧原生文件存在判断成功。

FastPanel从只读7283节点参考STP取得尾迹，在本轮7407节点零号表面以125 mm搜索半径匹配锚点。超差的整条连通尾迹条带一并剔除，随后锚点严格贴合实际节点，并同步Kutta边编号及尾迹三角形条带编号；61构型按相同节点索引映射。详细移动量和剔除原因在`wake_remapping.json`。纵向系数来自Zero/Delta；Ma0.6的横航向侧滑项按既有机制使用FastPanel侧滑增量。

零号实测FastPanel纵向阻力为负，Trefftz量含非有限值；这些量不进入本轮融合，侧滑补充使用已核对的有限六分量增量和表面压力场。原生项目完整性与该用途分别记录于FastPanel的`analysis_summary.json`。

`ma37b_rt_fluent_package.py`是主入口调用的包生成模块，没有独立CLI。工作簿辅助脚本`ma37b_rt_coefficients_workbook.mjs`由主入口调用，依次接收三个必填位置参数：本机缓存Artifact Tool公开模块入口的绝对路径、包含`tables`数组的临时JSON绝对路径、最终XLSX绝对路径；没有交互菜单或额外选项。正常完成后主入口删除临时JSON，保留正式工作簿。辅助脚本生成的局部预览仅用于交付前视觉核验。

所有方向舵导数均按每rad输出，例如：

$$
C_{Y\delta_r}=\frac{C_Y(\delta_r=15^\circ)-C_Y(0)}{15\pi/180}
$$

CSV采用`CY_dr,Cl_dr,Cn_dr,CX_dr,CZ_dr,Cm_dr`。Fluent模型表同一物理量的列名增加`_per_rad`后缀。CBAERO的`*_delta_e`保留原有$\pm15^\circ$中心差分，并保留`*_delta_e_positive`、`*_delta_e_negative`及`*_delta_e_quadratic`；最后一项为每rad²二阶差分。Ma0.6侧滑采用FastPanel的0→5度增量，其余Ma延续0→2度差分。副翼与攻角导数延续既有符号及FRD变换。

## Fluent包与全部执行器参数

16构型为12拟合`0,26,40,19,23,27,41,52,55,56,58,60`和4独立验证`32,44,22,36`。每构型四套网格`Zero,De_p15,Da_p10,Dr_p15`，每Ma六状态`REF,ALPHA_p5,BETA_p5,DE_p15,DA_p10,DR_p15`。全部六个力/矩报告包含`elev,fuslage,l_aileron,l_m_wing,l_tail,l_wing,r_aileron,r_m_wing,r_tail,r_wing,l_rudder,r_rudder`。

Pointwise沿用500000/100000 mm纵向及两侧100000 mm远场，T-Rex首层10 mm。验收包括12壁面、压力远场、正最小体积及源三角面一致性；ASCII坐标匹配容差为$10^{-4}\ \mathrm{mm}$。CAS为mm，Fluent Journal导入后缩放0.001一次。每个`prepared_journals`中的Journal从上一级读取对应外场网格。

Linux脚本均兼容Python 3.8+，仅使用标准库。`run_fluent_batch.py`无参数时按默认设置运行清单全部工况，没有交互菜单；实际求解需要Linux及`FLUENT_BIN`或PATH中的Fluent。参数均为单值，除明确多值/重复项外不能重复：

|参数|默认、类型及范围|作用或组合限制|
|---|---|---|
|`--mach`|浮点数多值；缺省全部Ma|如`--mach 0.6 4`；与`--all-mach`互斥|
|`--all-mach`|开关|选清单全部Ma；也是省略筛选时行为|
|`-n`,`--nproc`|正整数，默认8|单例Fluent核数；节点worker按`node_split_manifest.json`中各路`nproc`执行（6002/3389为64，6001当前单路36）|
|`--gui`|`on/off`，默认`off`|界面模式；`on`需DISPLAY|
|`--plot-coefficients`|`on/off`，默认`off`|仅GUI为on时绘制六分量|
|`--plot-every`|正整数，默认20步|图形刷新间隔|
|`--monitor-coefficients`|`top3/all/off`，默认`top3`|终端监控显示范围|
|`--monitor-every`|正整数，默认50步|终端监控输出间隔|
|`--case`|字符串，可重复；缺省全部|精确工况ID；与序号、Ma筛选取交集|
|`--start`,`--end`|整数；默认1/清单末项|包含端点，按本节点清单序号|
|`--fmg`|`on/off`，默认`on`|关闭时保留Hybrid初始化|
|`--iterations`|整数，默认3000步|单次迭代上限|
|`--min-iterations`|整数，默认800步|允许提前停止的最小步数；续算时同求解口径下更高最小步数（如1000步）已保存结果可兼容复用|
|`--window`|整数，默认200步|需满足$2\le\mathrm{window}\le\mathrm{min\_iterations}\le\mathrm{iterations}$|
|`--tol`|正的有限浮点数，默认`1e-4`|六个无量纲系数在窗口内的绝对峰峰值阈值|
|`--check-every`|正整数，默认50步|收敛检查间隔|
|`--idle-timeout`|正整数，默认900秒|原生输出无更新超时|
|`--tui-version`|字符串，默认`24.1`|格式为两位数字、点、一位数字|
|`--check`|开关|核对六状态、网格及Journal渲染后退出|
|`--extract-only`|开关|从已保存结果提取原生力、FRD系数和导数|
|`--recover-checkpoint`|开关|核对并整理已写出检查点，再汇总|
|`--rerun`|开关|需明确`--case`；归档指定旧结果后重算|
|`--retry-failed`|开关|重试无已保存流场的FAILED/INTERRUPTED项；不能和`--rerun`合用|
|`--cluster-worker`|内部开关|须指定`--case`；共享清单锁及独立工况锁；与check/extract/recover不兼容|

`--check`、`--extract-only`、`--recover-checkpoint`和`--rerun`互斥。计算设置相同（或同物理/几何参数仅放宽`--min-iterations`且队列重分配仅改变`index`顺序）且已保存的结果可复用；失败现场不自动覆盖。重算归档位于相应工况父级`results_analysis/solver_attempts/`。退出0为当前操作成功，1为失败/待核对，2为参数错误，130为中断。`MONITOR_CONVERGED`和`ITERATION_LIMIT_SAVED`分别保留，后者不冒充收敛。

```bash
python3 run_fluent_batch.py --all-mach --check
python3 run_fluent_batch.py --mach 0.6 4 -n 64 --gui off
python3 run_fluent_batch.py --all-mach --extract-only
python3 run_fluent_batch.py --case MA37B_Fluent_0_Ma0p6_REF --rerun --fmg off -n 64
python3 run_fluent_batch.py --case MA37B_Fluent_0_Ma0p6_REF --retry-failed -n 64
```

## 三节点分配、监测与部署

`node_split_manifest.json`按整构型分配网格：

|节点/SSH端口|构型|网格/例数|worker与Fluent路径|
|---|---|---|---|
|6002|0,26,32 + 58(Ma 0.6/1.4) + 36(Ma 8)|20/108|1×64核；`/opt/ansys/ansys_inc/v241/fluent/bin/fluent`|
|6001|40,19,44 + 58(Ma 4/8/12) + 36(Ma 0.6/1.4)|20/120|1×36核，单路120例；`/ansys_inc/v241/fluent/bin/fluent`|
|3389|23,27,41,52,55,56,60,22 + 36(Ma 4/12)|36/252|3×64核，队列[80,87,85]；`/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent`|

远端目录统一为`/home/panx/Documents/MA37B_RT_Base_Fluent_5Mach_6states`。各节点均含拟合/验证构型，零号优先置于6002。节点内三个worker共享只读网格，工况队列无重复；清单读锁、worker锁、工况锁及汇总锁共同防止冲突。

`watch_and_launch_fluent.py`参数：必填`--node 3389|6001|6002`；`--threshold`默认50.0，范围$(0,100]$；`--interval`默认60秒；`--sample-sec`默认10秒；`--stagger-sec`默认90秒（多路节点每拉起一路64核worker后的负载稳定间隔，正实数）；`--reserve-cores`默认按节点预留空闲线程（`6002`为4、`6001`为8、`3389`为16，非负实数）；`--consecutive`默认2，为正整数。守护进程与worker均以显式`nohup`并忽略`SIGHUP`启动；持续采样`/proc/stat`真实CPU利用率与1分钟归一化负载，按`total_cores - max(cpu, load)/100 * total_cores`估算当前空闲核数。首路启动同时要求CPU与负载均低于`threshold`且估算空闲核数不少于`worker_nproc + reserve_cores`；多路节点后续各路逐路检核空闲核数不少于`worker_nproc + reserve_cores`并间隔`stagger_sec`拉起，确保始终保留空闲线程防卡死。监测与worker PID写入`results_analysis/watchdog_<node>.json`，既有`LAUNCHED`状态和排他文件锁防重复启动。

`run_ma37b_rt_node_worker.py`仅有必填`--node`和必填整数`--worker`。3389的worker可取0、1、2，6001与6002为0；每路核数读取自`node_split_manifest.json`的`nproc`。每路首轮以`--min-iterations 800 --retry-failed`运行全部分配工况（复用已达标保存结果并自动归档重算无流场中断/失败项），再将达到上限未收敛或发散的项目关闭FMG重算一次；最终状态、重试清单和剩余问题写入`worker_<node>_<worker>.json`。

主机入口`DOE_Calcu_process/deploy_ma37b_rt_base_fluent_3nodes.py`参数：

|参数|默认与多值规则|行为|
|---|---|---|
|`--root`|本轮Fluent包绝对路径；单值Path|本地包根目录，相对路径按当前工作目录解析|
|`--node`|可重复；缺省依次6002、6001、3389|不能重复选择同一节点|
|`--host NODE=HOST`|可重复；远端动作须覆盖每个所选节点|节点对应SSH地址，端口为节点数字|
|`--user`|默认`panx`|SSH用户名|
|`--dry-run`|开关|仅检查本地包和300/90/90清单；不连接网络、不读取密码|
|`--upload`|开关|上传分配构型的网格、Journal及脚本，写入重编号的本节点清单，自动远端执行`--all-mach --check`|
|`--arm-watchdog`|开关|nohup启动对应节点监测器|
|`--status`|开关|读取节点监测状态|
|`--extract`|开关|远端提取并回传CSV/JSON/TXT至本地`results_analysis/node_<node>/`；未传`--node`（全三节点提取）时自动触发`--merge`|
|`--merge`|开关|不连网离线合并`results_analysis/node_6002|6001|3389`的CSV，校验全量480例与载荷/系数尺度一致性，还原全局`index=1..480`并写出全量`..._coefficients.csv`（480行）与`..._model_coefficients.csv`（80行，含`strict_same_fmg_init`与`no_fmg_states`标识）|

除dry-run与独立`--merge`优先返回外，远端动作可组合，顺序为upload、arm-watchdog、status、extract。实际远端操作需Paramiko、操作者已核验并登记的SSH known_hosts及瞬态环境变量`MA37B_SSH_PASSWORD`；密码不作为CLI参数、不写文件、不传递至节点worker环境。主机地址尚未登记时，通过`--host`显式给定，无自动探测或登录。

```powershell
& $py -B -X utf8 DOE_Calcu_process/deploy_ma37b_rt_base_fluent_3nodes.py --dry-run
& $py -B -X utf8 DOE_Calcu_process/deploy_ma37b_rt_base_fluent_3nodes.py --merge
# SSH上传和启动由独立验收者执行；密码由调用者在当前进程环境中提供。
& $py -B -X utf8 DOE_Calcu_process/deploy_ma37b_rt_base_fluent_3nodes.py --node 6002 --host 6002=$env:MA37B_NODE_HOST --upload --arm-watchdog
& $py -B -X utf8 DOE_Calcu_process/deploy_ma37b_rt_base_fluent_3nodes.py --node 6002 --host 6002=$env:MA37B_NODE_HOST --status
& $py -B -X utf8 DOE_Calcu_process/deploy_ma37b_rt_base_fluent_3nodes.py --node 6002 --host 6002=$env:MA37B_NODE_HOST --extract
```

本次实际数量及数值校验以`MA37B_RT_DOE_Base_61/results_analysis/local_delivery_summary.json`为准；网格体积与壁面记录见Fluent包`results_analysis/mesh_summary.json`。
