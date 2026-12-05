# 冻结固定外形的翼尾变构 Fluent 验证

本任务沿用已采用的固定外形Lhead/Hbody/Wbody = −521.6359493701269/16.90827800412832/−321.7924703273953 mm。第三章前半的固定构型优化及Knee回代继续采用；本包验证第三章后半的变构气动增量，未改变结构、质量配置或论文采用点。

## 任务与顺序

共28例：底座Ma1.4_ALPHA_p5重新计算1例；第一批新增12例；第二批新增15例。默认单例128线程，算例之间串行；单例每轮上限3000步，最早1000步后每50步检查最近200步六个FRD系数，全部绝对峰峰值≤1e-4时请求原生保存退出，并复核保存窗口。残差独立记录，tol不是残差阈值。

| 批次 | 构型 | Ma/高度km | 状态 |
|---|---|---|---|
| 0 | M00_ref | 1.4/13 | ALPHA_p5；独立复核已有轻微收敛警告 |
| 1 | M01_center | 0.6/5 | REF/ALPHA_p5/BETA_p5/DE_p15/DA_p10 |
| 1 | M08_p40_2500_m25 | 1.4/13 | REF/ALPHA_p5/BETA_p5/DE_p15/DA_p10/DE_m15 |
| 1 | M00_ref | 1.4/13 | DE_m15 |
| 2 | M01_center | 8/44、12/52 | 每Ma五状态及DE_m15，共12例 |
| 2 | M00_ref | 4/29、8/44、12/52 | 各DE_m15，共3例 |

M00/M01/M08的实际Sculptor输入(m_wing_SF_deg,m_wing_HL_mm,tail_deg)分别为(0,0,0)、(0,1250,2.5)、(40,2500,−25)。原工程前两项实际分别绕X轴旋转、沿X轴平移。矩心、Sref/Cref/Bref及alpha_ref逐构型读取原生来源，不混用基准参数。质量字段为31,535.26710577486 kg裸结构；后续全机配平另加入4,000 kg于BASIC [7.35,0,0] m并按3A质量接口转移力矩。

REF取各构型CBAERO升力平衡alpha_ref，beta及舵偏均零；ALPHA_p5为该攻角加5°；BETA_p5为beta=+5°；DE_p15/DE_m15为升降舵±15°；DA_p10为左+10°、右−10°。其余输入回到REF。M00 Ma1.4 alpha_ref=3.063121083429576°；M01 Ma0.6/8/12依次为4.039640199582/19.8768996610587/20.4858864204459°；M08 Ma1.4为3.27037320820584°。这些展开点没有联立Cm=0，不作为已经验证的飞行配平。

## 模型与重算规则

源CAS为mm，导入Fluent只缩放0.001一次。沿用现有Pointwise远场和T-Rex设置、一次质量平滑、密度基隐式、能量方程、SA湍流、理想气体与Sutherland黏度；Ma4/8/12沿用高速度数值设置，Ma12沿用既有解限值。Ma8/12继续采用底座常比热理想气体，仅作同口径气动增量比较，高温气体适用性尚未验证。

首轮全部28例按批次0→1→2运行，FMG开启。全部首轮结束后，将ITERATION_LIMIT_SAVED/SAVED_MONITOR_INVALID及明确数值发散类FAILED筛出，关闭FMG、保留Hybrid初始化，从网格重新计算一次。网格、输入、许可、命令错误及身份未核实的已有结果不自动重算；FMG已经关闭的结果不再进入第二次自动重算。第一次记录归档到对应Ma目录的results_analysis/solver_attempts，历史Knee任务不覆盖。二轮仍未通过如实保留COMPLETED_WITH_LIMITATIONS。

完成保存与监控达标分开报告；差分导数是有限扰动割线。负方向导数另报，不覆盖正方向。M00负舵偏组缺REF时仅导出原生值，后续与已采用基准同参考点的REF成对核对。

## 本地准备入口及全部参数

入口：AeroCtrlStruc/DOE_Calcu_process/prepare_ma37b_morph_fluent_validation.py。无参数生成输入、CSV和运行程序，不启动Pointwise、Fluent或上传。没有交互菜单。

| 参数 | 类型/默认值 | 行为与限制 |
|---|---|---|
| --output-dir | 路径；默认ModelDesign/Aerodynamic_calculation/MA37B_Morph_Fluent_Validation | 独立包目录；相对路径相对当前工作目录；已有case_result.json时拒绝重新准备 |
| --run | 开关；默认关闭 | 生成或核查10份外流场网格，复用M00 Zero一份，新增9份；不启动Fluent |
| --tclsh | 路径；默认D:/Program Files/Cadence/FidelityPointwise2023.2.2/win64/bin/tclsh.exe | Pointwise可执行文件；仅--run使用，需有效许可 |
| -h/--help | 开关 | 显示说明并退出 |

参数不可重复、不接受多值；没有互斥项。固定构型、状态、工况和模型来自源码与已核实输入，未开放为CLI设置。Pointwise许可继承CDS_LIC_FILE，缺失时读取本机Windows用户/机器Cadence登记；不修改系统环境。输出目录不是运行历史的清理范围。重复准备只复核本包已有网格，失败保留日志，不删除来源或既有成果。

Windows准备示例（在AeroCtrlStruc执行）：

~~~powershell
& 'D:/anaconda3/envs/pyNastran/python.exe' -B -X utf8 DOE_Calcu_process/prepare_ma37b_morph_fluent_validation.py --run
~~~

## 服务器顺序入口及全部参数

入口run_validation_sequence.py，无参数按本任务全部顺序实际计算，没有交互菜单。

| 参数 | 类型/默认值 | 行为与限制 |
|---|---|---|
| -n/--nproc | 整数；128线程 | 单例线程数，范围1至128；仅一个算例同时运行 |
| --iterations | 整数；3000步 | 每轮每例上限，至少1000步 |
| --tol | 正有限数；1e-4 | 六个FRD系数各自的窗口绝对峰峰值阈值 |
| --check | 开关；关闭 | 检查全部清单、网格与journal生成，不启动Fluent |
| -h/--help | 开关 | 显示帮助 |

参数均为单值，不可重复，不接受多值，无互斥项。min-iterations=1000、window=200、check-every=50、gui=off、TUI=24.1及重算一次由本任务入口固定。依赖Linux、Python≥3.10、有效Fluent许可。FLUENT_BIN指定可执行文件，优先于PATH中的fluent；TMPDIR指定临时目录。序列入口使用当前Python；下层shell入口PYTHON_BIN优先，否则python3。脚本路径为包根目录，不依赖启动工作目录，但nohup命令应先cd到包根以固定日志和TMPDIR。

服务器根目录：/home/panx/Documents/MA37B_Morph_Fluent_Validation。

~~~bash
cd /home/panx/Documents/MA37B_Morph_Fluent_Validation
/usr/bin/python3 -B -X utf8 run_validation_sequence.py --check -n 128 --iterations 3000 --tol 1e-4
mkdir -p tmp
nohup env FLUENT_BIN=/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent TMPDIR=/home/panx/Documents/MA37B_Morph_Fluent_Validation/tmp /usr/bin/python3 -u -B -X utf8 run_validation_sequence.py -n 128 --iterations 3000 --tol 1e-4 < /dev/null > nohup_fluent_validation.log 2>&1 &
~~~

序列结束退出码0表示全部MONITOR_CONVERGED，1表示完成但仍有未达标项；输入/运行异常保留异常退出码及原因。单例下层批处理完整参数、--case多次筛选、--extract-only、--recover-checkpoint、--rerun与归档规则见同目录批处理参数说明.md；它的默认值仍为旧通用值，手动调用时须显式给出128线程/3000步/tol=1e-4/gui off。原生恢复只整理已写检查点，不等于续算。

仅提取示例：

~~~bash
bash ./run_fluent_batch.sh --all-mach --extract-only
~~~

指定未达标算例人工重算示例（先确认顺序入口已结束）：

~~~bash
bash ./run_fluent_batch.sh --case MA37B_Fluent_8_Ma1p4_DE_m15 --rerun --fmg off -n 128 --iterations 3000 --tol 1e-4 --gui off
~~~

## 输出与验证边界

cases_manifest.json和计算工况.csv给出28例、10网格及来源。M00_ref/M01_center/M08_p40_2500_m25下按几何状态/高度Ma/状态保存原生solution.cas/dat、fluent.log/trn、forces_moments.out、run.jou与case_result.json。results_analysis保存必要系数、模型割线、状态、Pointwise日志及analysis_summary.json；其sequence字段登记当前批次、重算名单及最终剩余问题。

.validation_sequence.lock与下层manifest/工况锁用于防止重复运行，不在运行期间删除。启动后检查nohup进程、实际Fluent -t128命令、原生迭代与监控文件更新；进程存在不能替代求解完成。Fluent原生数值检查不等于气动模型工程有效性或变构收益验收。

若部分状态以关闭FMG重算得到，原生六分量和两轮记录全部保留。现有导出器对不同solver_profile之间的导数采用保守留空，并将原五状态完整性单独登记；需要后续核查初始化差异后再用于统一模型，不能以已保存流场推定模型已全部验证。

## 已下载结果的独立后处理（2026-12-05）

入口AeroCtrlStruc/DOE_Calcu_process/evaluate_ma37b_morph_fluent_validation.py。原下载CSV、汇总和服务器原生结果保持；后处理输出使用AeroCtrlStruc/output/MA37B_Morph_Fluent_Validation/results_analysis。

无参数时核查28例原生监控、保存元数据、清单身份、归一化和CFL/初始化证据，并生成18行刚性模型输入、60项气动增量对照及21项正负舵效对照，不运行MATLAB或真实求解器。没有交互菜单。

| 参数 | 类型／默认值 | 行为及前提 |
|---|---|---|
| --results-dir | 路径；ModelDesign/Aerodynamic_calculation/MA37B_Morph_Fluent_Validation/results_analysis | 下载CSV所在目录；父级必须有cases_manifest.json及按原相对目录放置的case_result.json、forces_moments.out、fluent.trn。只读来源 |
| --output-dir | 路径；AeroCtrlStruc/output/MA37B_Morph_Fluent_Validation/results_analysis | 固定后处理输出；默认目录与原下载目录分开。相对路径相对启动工作目录 |
| --run | 开关；关闭 | 调用既有MATLAB配平及默认Bryson LQI评价；无新增调参搜索，不调用Fluent/Pointwise/Sculptor/Nastran |
| --matlab | 路径；D:/Program Files/MATLAB/R2026b/bin/matlab.exe | MATLAB可执行文件，只有--run时使用 |
| -h/--help | 开关 | 显示帮助并退出 |

参数单值、无需重复或多值，没有互斥项。气动状态、共同质量布置、工况、控制器和约束读取本任务清单、原九点质量/系数表、原优化MAT和project_config_rigid_r1_closed_loop.json；这些设置未作为本入口CLI开放。无额外环境变量覆盖；既有MATLAB或Python许可证/环境规则继续适用。

仅检查及生成回代输入：

~~~powershell
& 'D:/anaconda3/envs/pyNastran/python.exe' -B -X utf8 DOE_Calcu_process/evaluate_ma37b_morph_fluent_validation.py
~~~

调用已有刚性配平及默认R1回代：

~~~powershell
& 'D:/anaconda3/envs/pyNastran/python.exe' -B -X utf8 DOE_Calcu_process/evaluate_ma37b_morph_fluent_validation.py --run
~~~

退出码0表示本入口完成其指定步骤，不能据此推定全部工程约束通过；Python/MATLAB异常非0并保留日志。重复执行会更新本入口管理的后处理文件，不覆盖原下载表、原九点、Knee采用记录或其他任务；本入口没有Fluent重试/重算/原生检查点恢复参数。MATLAB输出fluent_rigid_r1_cases.csv逐项保留FEASIBLE/INFEASIBLE/NUMERICAL_FAILURE及原因，表中的feasible仅为沿用原筛查条件。

同一9个构型/工况分别用0→+15°及具备数据时0→−15°的升降舵割线评价，共18项。Ma0.6没有新负舵数据，两轨均保留其正向割线。负向轨是改变整套升降舵线性增益后的敏感性诊断，未建立过零切换的非线性气动模型，也未检验攻角/舵偏耦合。正向割线在负舵偏下的外推、负向割线自身数据区间、alpha_ref至alpha_ref+5°之外的攻角需求分别登记，不增设未确认的验收阈值。

M00 Ma1.4的新ALPHA_p5替换本轮回代输入中的旧攻角扰动结果；其余基准状态沿用已采用基准原生CSV，Ma0.6手动重算沿用既有监控核验。新旧初始化方案单独保留来源，本轮回代不覆盖旧Knee结果。基准与变构均按3A分布/内禀惯量、4t BASIC [7.35,0,0] m更新质量、质心和完整三维力矩转移。15系数结构沿用既有模型；原生六分量全部保留在来源表，不把数值非对称小量直接解释为已验证交叉导数。
