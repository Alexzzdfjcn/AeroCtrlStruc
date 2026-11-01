# MATLAB ASE性能指标实现

程序位于`matlab/ase_performance`，回归测试位于`tests/matlab`。它读取已组装的连续时间ASE矩阵，不生成结构或气动力，不调用Nastran。用户列出的具体内容为四类分析，程序按这四类实现，并汇总为优化目标和约束接口。

## 直接运行当前算例

需要MATLAB与Control System Toolbox。本次实际验证环境为MATLAB R2026b；没有依赖Robust Control Toolbox。`hsvd`在该版本已不可用，Hankel奇异值通过Gramian平方根因子的SVD计算。

在项目根目录执行：

```matlab
addpath(fullfile(pwd,'matlab','ase_performance'));
summary = run_current_ase_performance;
results = runtests_ase_performance;
```

配置为`project_config_ase_performance_matlab.json`，固定输出到`output/MA37_current_15km_ase_performance_matlab/results_analysis`。它是MATLAB独立入口，不改变`main.py`或已有默认分析配置。重复运行仅更新本入口管理的结果文件，保留其他文件；失败时覆盖状态说明并使本次MAT结果失效。

默认读取`output/MA37_current_structure_Ma4_15km_1g_ase/results_analysis`的602状态SI秒制模型、原生极点验收表及I/O索引。只有一个15 km、Ma4模型，默认不加载控制器和阵风。来源MAT及原生文件保持只读。

## 模块接口

| 函数 | 输入与结果 |
|---|---|
| `ase_spectrum(model,options)` | 极点、阻尼比、谱横坐标、逐通道模态指标、稳定模型的Gramian/HSV |
| `ase_speed_scan(models,options)` | 同一状态基底的实际模型族，分支跟踪和稳定到不稳定括区候选 |
| `ase_feedback(model,K,measuredOutputs)` | 精确负反馈闭环矩阵及输入端/输出端回路，保留全部内部状态和直接项 |
| `ase_loop_metrics(model,K,measuredOutputs,options)` | GM、PM、内部稳定性、Ms及指定弹性频带的峰值/衰减需求 |
| `ase_dryden_vertical(V,Lw,sigmaW)` | 垂向连续Dryden滤波器及单位双边白噪声强度Q=1 |
| `ase_gust_metrics(model,gust,options)` | 增广Lyapunov协方差、输出/舵角/舵速RMS、限制和归一化H2 |
| `ase_evaluate(models,options,K,measuredOutputs,gust)` | 四模块综合结果、GLA、优化g向量及Available标记 |

最小模型字段为实数、有限、SI连续时间的`A,B,C,D,velocity`。扫描可增加`dynamicPressure`；多点必须有相同且非空的`basisID`，表明状态定义、顺序和归一化一致。`trackingIndices`指定共同物理状态行；当前模型使用50个模态位移和50个模态速度。

`referencePoles`与`referenceKinds`逐根对应，类型为`RIGID`、`ELASTIC`、`COUPLED`或`UNKNOWN`。`unmatchedAreAuxiliary=true`只有在参考表确实完整覆盖物理极点时使用。`PhysicalReference`记录已匹配的物理参考根，`UNKNOWN`保留未分类状态，不据此判断颤振或静发散。当前来源的100个物理极点中88个为弹性极点、10个为刚体相关极点，另2个实根未分类。

当前读取器按Python极点表的零起始`index`字段定位，不把CSV行号当作MATLAB下标；执行机构`state_index.csv`下标按其已有MATLAB一基定义读取。

### 速度/动压扫描

```matlab
data = load('实际模型族.mat','models'); % 每个点有自己的有效A/B/C/D及同一基底
o = struct('scanParameter',"velocity");
scan = ase_speed_scan(data.models,o);
% 固定速度、变密度的动压扫描：
o.scanParameter = "dynamicPressure";
qscan = ase_speed_scan(data.models,o);
```

选定参数必须严格递增；速度和动压均采用物理量。禁止只改`velocity`而重复同一A矩阵，或直接把单点A按速度/动压缩放。特征向量在共同坐标上的归一化重叠与特征值距离联合匹配；重根、交叉或低重叠使身份不明确时保留`UNRESOLVED`，不把该分支发布为可信边界。

`FLUTTER_CANDIDATE`和`DIVERGENCE_CANDIDATE`分别为已确认弹性/耦合振荡根和实根的负到正括区。刚体失稳另列；辅助根和未分类根不冒充结构边界。中间恰好为中性点时保留前一负增长点。候选采用线性插值，没有在插值工况新求矩阵，所以不是精确边界或全包线首个边界证明。初始已不稳定时不外推更早边界。

固定速度的q扫描输出`flutterDynamicPressure`/`divergenceDynamicPressure`，速度边界保留NaN。闭环提升20%的当前优化项仅在开/闭环速度括区均存在且身份已确认时启用。

### 模态尺度与可控/可观指标

`options.stateScale`、`inputScale`、`outputScale`分别为物理状态、输入和输出的正参考尺度。程序对x=Sx*xhat、u=Su*uhat、y=Sy*yhat实施一致变换，再令右向量2范数为1、左/右向量满足wᴴv=1。控制指标为||wᴴB||，观测指标为||Cv||，留数为(Cv)(wᴴB)。

单独控制/观测范数和Gramian奇异值依赖尺度，不能混合rad、m/s²等单位后直接用于跨布局排名。固定I/O尺度下留数对状态相似变换不变；同I/O尺度的Hankel奇异值也对状态相似变换不变。近重根的单根指标标记为基底敏感。

只有完整系统严格Hurwitz稳定时计算无限时域Gramian；不会悄悄删去刚体不稳定极点。当前模型保留3个正增长极点，因此该项为`NOT_DEFINED_UNSTABLE_OR_NEUTRAL`。

### 控制器和回路

配置`controller_file`指向相对项目根目录的MAT文件，必须包含连续时间控制器`K`及所测输出索引`measuredOutputs`。K的输入为测量输出、输出为对象指令，反馈符号约定为u=r−K*y。当前ASE已包含执行机构，不应再无意串接一次相同舵机。

```matlab
% 在已存在真实K和模型族时：
o = ase_options; o.elasticBandsRadS = bandsRadS;
r = ase_evaluate(models,o,K,measuredOutputs);
% 可选 o.loopBreak="output"；默认在舵机指令输入端断开回路。
```

闭环谱横坐标使用保留全部植物/控制器状态的Acl，即使I/O传递函数隐藏了不稳定极点也不能通过。SISO调用margin；MIMO保存allmargin逐回路结果，不能把它当作同时多回路的鲁棒裕度。Ms只有在完整内部稳定时作为H∞峰值，否则为Inf。

弹性频带使用`getPeakGain`的带内自适应峰值计算，避免稀疏Bode采样漏掉窄共振；带界必须位于`validFrequencyRadS`中。`CandidateAttenuationDB`是达到配置增益目标所需的候选衰减，不是已经设计完成的陷波器。6 dB、45°、Ms=2和弹性增益−6 dB均为配置目标，没有声明军标符合性。

闭环物理根不会沿用开环特征值标签。需要在模型中给出已确认的`closedReferencePoles`与`closedReferenceKinds`后，才发布闭环弹性阻尼/颤振身份；未提供时完整闭环稳定性仍可计算，弹性身份指标保持未确认。

### 阵风、RMS和限制

配置`gust_file`的MAT文件必须包含`Bw,Dw,gust`。Bw是实际阵风到全部ASE状态的通道，Dw是阵风到当前输出的直接项；不能用舵面命令B代替。`gust.Q`是所接白噪声的双边Ito强度矩阵，必须对称半正定。

```matlab
% V、Lw(m)、sigmaW(m/s)均由实际工况/紊流假设提供：
gust = ase_dryden_vertical(V,Lw,sigmaW);
model.Bw = Bw; model.Dw = Dw;
% 也可提供自定义连续滤波器gust.filter及一致Q，例如von Karman拟合滤波器。
response = ase_gust_metrics(model,gust);
```

Dryden滤波器的单位噪声输出稳态RMS严格归一化为sigmaW；接入滤波器后Q=1，不能再把sigmaW²重复乘入。程序自带垂向Dryden，不生成未经指定的von Karman参数或多轴相关阵风。

输出需要载荷时提供`gust.performanceC`和`performanceDw`；没有翼根弯矩/扭矩恢复矩阵时不能从加速度RMS称为翼根载荷减缓。`outputScale`为每个性能输出的物理参考尺度，提供后计算归一化H2；否则保留各输出RMS，避免把混合单位的平方和称为能量。

舵面状态索引使用`deflectionIndices`、`rateIndices`；当前读取器已提供601和602。给出`deflectionLimit`、`rateLimit`、`deflectionBias`和`rateBias`后，按(abs(bias)+3*RMS)/limit−1检查。默认配平偏置来自ASE参考舵角，速率偏置为稳态0。3σ是高斯统计指标，不保证有限时长内绝不越限。

提供`controlWeights`、`controlScales`后，输出加权舵角/舵速均方的`controlActivityProxy`；它不是执行机构实际功率。GLA使用100*(1−RMSclosed/RMSopen)，仅在相同物理扰动与输出下两者都有稳态协方差时有效。开环不稳定时不提供稳态RMS减缓百分比。

## 优化接口与结果文件

`r.optimization.g`按g≤0汇总：包线谱横坐标、最小弹性阻尼、GM、PM、Ms、弹性峰值、舵角3σ、舵速3σ、颤振速度提升。`sigmaRequired`是1/s的绝对阻尼要求；`zetaRequired`为无量纲。默认均0，可按实际设计要求设置正裕度。

Ms采用严格小于阈值的要求；恰等于阈值时，g置为正的机器精度值，避免按g≤0误判为通过。缺输入的约束值保留NaN，表中Available=false。优化调用者必须检查Available，不能把NaN改为0后接受可行解。目标字段为`controlActivityProxy`及`normalizedH2`；没有相关物理尺度时为NaN。

当前交付包括602极点及逐通道指标CSV、单点扫描/分支表、优化约束表、极点图、对象频响图、MAT结果对象、中文报告和JSON状态。可用控制器/阵风输入到位后，同一接口按实际状态额外输出闭环表、回路图和RMS表。源矩阵不重复复制到结果MAT。频响图在轻阻尼物理极点邻域加密，但性能峰值验收仍使用带内自适应算法。

当前数值检查通过不等于系统稳定。来源PSHELL弯曲刚度工程化、暂定IMU/执行机构、未变形线性模型、纵向而非完整6DOF参考点等适用范围继续有效；本轮未开展新求解、控制设计、气动外推或优化。

方法核对：[gram](https://www.mathworks.com/help/control/ref/statespacemodel.gram.html)、[allmargin](https://www.mathworks.com/help/control/ref/dynamicsystem.allmargin.html)、[norm](https://www.mathworks.com/help/control/ref/dynamicsystem.norm.html)、[getPeakGain](https://www.mathworks.com/help/control/ref/dynamicsystem.getpeakgain.html)、[Dryden](https://www.mathworks.com/help/aeroblks/drydenwindturbulencemodelcontinuous.html)。
