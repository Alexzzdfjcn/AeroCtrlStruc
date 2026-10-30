# Ma4／30 km近似1g配平及单点ASE

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_trim.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_trim.json --run
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_trim.json --postprocess-only
```

第一条仅准备输入；第二条仅在必要时求解SOL144，复用通过重新验收且输入一致的原生结果；第三条不生成输入或启动求解器。输出固定为 `output/MA37_internal_plate_Ma4_1g_trim_ase_state_space`。既有结构、模态、气动力、IMU映射和历史任务只读，不运行SOL103／145、CBTPS或CBAERO。

## 1g静气弹配平

采用当前23,489.48 kg带蒙皮整机和7296 box，Ma4、30 km、V=1207.2228 m/s、q=13123.768934 Pa。固定 `URDD3=-1`、`PITCH=0`、`URDD5=0`，自由求解 `ANGLEA`、`ELEV`；`PITCH`是原生无量纲俯仰角速率，不是姿态角。沿用机身面积平均参考约束、AESTOL=1e-8及载荷ε上限1e-5。

只在正常结束、完整有限、质量属性、载荷重构、法向／俯仰平衡及MPC残差通过后采用配平。升降舵±30°越限保留原生值，但不发布该工况的可用ASE模型。模型没有机身气动力和推力，结果只表示所建模型的法向1g及俯仰平衡；它不是完整六自由度配平。大于原10°小扰动提示值的实际攻角单列为适用性提示，不把提示值当作误差界。

## 状态空间

保留配平攻角、舵偏和原生变形作为静态偏置，动态量是相对这些值的增量。使用原未变形50阶MASS模态、7296 box的Ma4非定常矩阵及暂定机身IMU，结构阻尼为零；不包含配平变形或预应力对切线刚度和气动几何的影响。`Qhh`与`Qhδ`按单位动压归一化，舵偏为rad，物理广义气动力只乘一次q。

升降舵执行机构暂定为20 Hz、阻尼比0.7、增益1的二阶模型，标记 `VERIFICATION_ONLY`；线性输入为相对配平点的指令增量，剩余舵程按实际配平舵偏报告，不在A/B矩阵中隐藏饱和。暂定IMU输出俯仰角速率和BASIC Z向运动学加速度增量；加速度计比力另需姿态、重力和基准加速度，不将其直接视为完整实物传感器输出。

RFA频带覆盖实际保留模态和原生振荡根并留20%上限裕度；频率角色固定，三个最低频点和端点用于训练，留出与盲检不参与拟合，盲检不参与候选选择。Roger滞后项依次为6、8、10、12，参数优化只使用训练数据，记录有限迭代预算。按结构与控制分块检查训练、留出、盲检的1% RMS、正常幅值点5%和近零绝对误差。原生44点和导出91点的PK插值差异单列，不将其混为拟合误差。

只有配平、频域拟合、有效质量、状态空间回收和原生根对应全部通过才发布 `ase_state_space.npz` 并标记验证通过。否则 `ase_state_space_candidate.npz` 仅为诊断候选；近零重复刚体根不能用伪造的一对一关系判通过。该模型未包含完整飞行动力学、真实执行机构或闭环控制律。
