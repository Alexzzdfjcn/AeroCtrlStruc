# 最新带蒙皮结构Ma3固定速度变密度动压扫描

本任务使用`sol145_current_flutter`入口及`project_config_sol145_internal_plate_ma3_qscan.json`，固定输出到`output/MA37_internal_plate_Ma3_qscan_sol145`。继承内部板修订后的23,489.480352 kg整机、已验收SOL103和7296个ZONA51气动box。结构、连接、模态数量、气动几何及静气弹采用关系保持。

## 工况与计算目的

固定Ma=3、V=905.4171 m/s，通过rho=2q/V²改变等效流体密度，检查1～400 kPa内弹性相关分支的增长和过零趋势。该路径用于线性参数探路，不匹配真实大气；高度、温度、声速及大气静压记为不适用。AERO参考密度0.01801 kg/m³与工况等效密度分别记录。

自由—自由、未变形、无预应力、零结构阻尼；50阶MASS包括六阶刚体与44阶弹性，SHFSCL=8.0。PK／TCUB、EPS=1e-5保持。SOL145内部模态提取正常执行，旧SOL103仅作来源及公共模态空间校验，不视为求解器重启动。

基础q（kPa）为：1、5、10、20、40、60、80、100、150、200、250、300、325、350、400。每个SUBCASE仅含一组密度比、Ma及速度；同速不同密度不得合并。

## 执行与复现

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_sol145_internal_plate_ma3_qscan.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_sol145_internal_plate_ma3_qscan.json --run
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_sol145_internal_plate_ma3_qscan.json --postprocess-only
```

无`--run`只准备；纯后处理与`--run`互斥，不写原生输入，不因缺项补算。重复运行仅复用本任务内输入一致、原生正常完成且重新验收通过的结果。

先在`mach_3p00/pilot_q_400kpa`计算400 kPa先导，验收后计算`mach_3p00/pressure_scan`的其余14点。必要身份及增长支持补点共用8点预算，保存到实际`coarse_support_*`目录；不求解临界估计点，不开展1%括区细化，也不因频率靠拢提示自动补点。

每个弹性／刚弹耦合候选的采样支持目标为4个明确增长点。基础扫描已有更多点时全部保留；未出现增长或预算内不足4点时据实报告，数量本身不是通过门槛。刚体增长不触发该目标，也不提前终止基础扫描。

原生命令使用16 GB、8线程、专用`D:/SCRATCH/MA37_Ma3_qscan`及：

```text
sysfield=mapio=no,report=yes,timing=yes
sysfield=SCR*(BUFFIO=YES,RAW=YES)
```

先检查50 GiB可用空间及临时文件读写/重命名/删除，再从实际log/F04核实SDIR、DBS与缓冲RAW分配。原生FATAL、输出缺失或必要数值检查失败时停止，不以END OF JOB或退出码单独接受。

## 来源与结果解释

最新内部板修订任务提供实际结构、SOL103质量属性和7296气动映射；已完成Ma4任务仅提供k采样位置。Ma3非定常气动力和特征根均重新计算，不读取Ma4根或控制矩阵作为本任务结果。被取消宽Mach入口不参与。

按动压跟踪公共MASS基底中的根，保留复MAC、匹配唯一性及原生物理复振型检查。分别报告弹性过零、刚弹耦合、刚体振荡、实根与近中性状态。粗括区来自实际负/正端点；插值估计不视为该点已有原生结果，不宣称1%边界。未解决身份单列，不通过放松数值检查取得结论。

`results_analysis`提供全根表、44条分支检查、前10条活跃分支排序、粗括区、实际上端复振型MASS坐标份额、q-g分面图与前10条/全部44条q-g叠图、q-f曲线和中文报告。颜色区分分支；分面图红点仅表示g与增长率均超过原有正增长分辨阈值。固定速度不生成V-g/V-f图。

最终对象由`final_case/final_directory/final_subcase`明确选择：优先选最早已确认粗过零的实际正增长上端，否则选400 kPa先导。GUI须使用该对象原生BDF/OP2及实际SUBCASE/POINT，振型幅值为任意归一化幅值。

报告采用scientific-manuscript-editor。结论限于当前44阶弹性截断、冷态未变形线性翼面模型；机身无非定常气动网格。网格、模态数量、容差及精细边界复核均NOT_RUN。Ma3与原Ma4采用不同参数路径，不能把两任务的差异单独归因于Mach变化。

## 本轮完成结果（2026-10-26）

15个基础点与8个身份支持补点共23个动压工况已完成，四项原生SOL145任务均通过数值验收。每个工况保留50阶MASS基底和100极点，44条弹性源分支覆盖完整。此前中断的先导保留在`mach_3p00/pilot_q_400kpa_interrupted`，未用于本次结果。

分支20在250～262.5 kPa出现身份连续的弹性振荡过零；两端原生g为−4.514856e-5与+1.7822932e-5，增长率为−0.005219712与+0.0020600861 s⁻¹。线性插值得到q≈258.962 kPa，括区相对宽度约4.827%；未在插值点求解，也未开展1%细化。上端原生频率36.79225 Hz，主要MASS坐标份额为模态20约97.497%、18约1.168%、17约0.606%。

分支11在200～212.5 kPa出现负/正采样，之后共观察到5个明确增长点，但200～300 kPa的个体身份仍有未确认区间；分支13在150～162.5 kPa也存在匹配疑点。分支20的独立过零可以报告，整机首个颤振边界仍未确认。8点预算已用完，不再自动补算。分支20共有6个明确增长点，全部保留；图中绿色B11按动压连接展示趋势，叉号仍标示身份未确认的实际点，红点仅说明原生根的增长。

最终展示对象为`mach_3p00/coarse_support_02`的SUBCASE 4、原生POINT 20，对应q=262.5 kPa。读取该目录的`main_sol145.bdf`与`main_sol145.op2`；这是一项线性诊断结果，不替换结构或静气弹采用关系。

129项相关unittest及图表布局定向回归通过。实际`--postprocess-only`复现为COMPLETE／数值PASS、solver_calls=0；边界、最终对象及GUI字段与原生运行一致。38份Ma3原生/输入文件以及219份来源与Ma4文件在复现前后大小、修改时间不变。报告和四张图已核对，固定速度下仅交付q坐标曲线。
