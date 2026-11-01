# MATLAB气动伺服弹性性能指标计算

本次读取已通过数值验收的15 km、Ma4单点ASE，计算性能指标，不启动Nastran，也不修改结构、质量或控制器。
来源：`E:\Project\PanxDissertation\AeroCtrlStruc\output\MA37_current_structure_Ma4_15km_1g_ase\results_analysis`。状态：`COMPLETED_WITH_SCOPE_LIMITATIONS`；MATLAB：`26.2.0.3386108 (R2026b)`。

## 1. 方法与口径

直接对连续时间A矩阵求特征值。阻尼比仅对振荡根计算；完整系统谱横坐标包含刚体、结构、气动力滞后及执行机构全部状态。
物理根身份来自来源原生极点验收表，按Python的零起始索引字段关联，再与本次特征值匹配。未匹配的辅助根不用于识别结构颤振或静发散。
速度扫描只接受用户提供的有效模型，要求共同状态基底。只有已确认的弹性/耦合分支稳定到不稳定过零，才输出插值括区候选；候选不作为已求解的精确边界。
左、右特征向量按wᴴv=1归一化，计算wᴴB、Cv及留数(Cv)(wᴴB)。单独的模态可控/可观范数依赖状态、输入及输出尺度；固定I/O尺度下留数对状态相似变换不变。近重根的单根指标标为基底敏感。
无限时域Gramian只对严格稳定的完整模型计算。Hankel奇异值由两个正半定Gramian的平方根因子乘积求SVD，不对不稳定根生成虚假的有限指标。
负反馈采用u=r−Ky，并保留植物及控制器的全部内部状态和直接传递项。SISO采用margin，MIMO采用allmargin逐回路裕度；后者不等于同时多回路鲁棒性证明。
只有完整闭环内部稳定时，才将灵敏度峰值称为H∞指标。MATLAB norm(sys,Inf)对不稳定系统也可能返回有限L∞频响峰值，不能单独据此宣布稳定。
阵风分析必须有真实Bw、Dw及白噪声强度Q；升降舵指令B不替代阵风通道。Dryden垂向滤波器按单位双边白噪声强度归一化，使输出稳态RMS等于指定紊流强度。
协方差计算检查稳定性、Lyapunov残差和正半定性。对白噪声有效激励方向的直接传递非零时，相应输出的连续方差发散；滤波后的有色阵风则按完整增广系统计算。
舵面约束检查|配平偏置|+3σ，不忽略非零配平舵偏。加权舵角/舵速指标只称控制活动代理，未识别力矩、电流或功率时不称真实能耗。

## 2. 当前模型结果

状态/输入/输出数量：602 / 1 / 4。
来源气动网格7296 box，有效拟合频带4.50567737e-06～109.440831 Hz；本次最大归一化特征方程残差8.03e-15。
谱横坐标σmax=0.04620792486 s⁻¹，绝对阻尼裕度=-0.04620792486 s⁻¹。
已识别100个物理极点，其中88个弹性/耦合极点；最小弹性振荡阻尼比ζmin=6.334395907e-07。
未分类物理实根数量：2；保留原有身份，未将其判作刚体模态或静发散。
完整模型稳定性：`UNSTABLE`；右半平面极点数：3。
物理根匹配：`PASS`；Gramian：`NOT_DEFINED_UNSTABLE_OR_NEUTRAL`。
物理工况：V=1180.27797 m/s，q=135652.245 Pa；结构材料质量=23373.6108 kg。
速度边界：`NOT_IDENTIFIED_SINGLE_POINT`；单一速度不支持颤振或静发散速度估计。
回路裕度：`NOT_RUN_CONTROLLER_MISSING`；阵风开环/闭环：`NOT_RUN_GUST_CHANNEL_MISSING / NOT_RUN_CONTROLLER_MISSING`。
当前只含升降舵指令及暂定IMU/执行机构输出，不能据此比较内外副翼、V尾或多个传感器的布局；也没有翼根弯矩/扭矩恢复矩阵。

## 3. 优化接口与适用范围

optimization_constraints.csv以g≤0为可行条件。缺少控制器、阵风通道、限制参数或速度括区的指标保留NaN及Available=false，不转成零或通过。
当前约束状态：`INFEASIBLE_EVALUATED_CONSTRAINTS`。6 dB、45°、Ms<2、弹性峰值−6 dB及颤振速度提升20%是本程序的可配置设计目标，未认定为任何军标符合性结论。
单点模型及频响保留来源气动力拟合频带，频带外的有理模型结果不能代替气动验证。来源PSHELL弯曲刚度工程化、暂定IMU/执行机构及非完整六自由度平衡等限制继续有效。
本轮没有设计或调参控制器，没有计算新的气动工况、颤振边界、优化方案或实际载荷减缓率。

实现依据：[MathWorks gram](https://www.mathworks.com/help/control/ref/statespacemodel.gram.html)、[allmargin](https://www.mathworks.com/help/control/ref/dynamicsystem.allmargin.html)、[norm](https://www.mathworks.com/help/control/ref/dynamicsystem.norm.html)、[Dryden连续模型](https://www.mathworks.com/help/aeroblks/drydenwindturbulencemodelcontinuous.html)。
