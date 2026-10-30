# MA37 配平参考 ASE 状态空间入口

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_state_space.json --solution ase_state_space
```

此入口只读取既有阶段1–6原生结果，拟合Roger模型并计算极点；即使附加`--run`也不会启动MSC。输出固定在`output/MA37_ase_state_space`，不会覆盖冻结阶段结果。

## 模型

- 50阶结构模态保持原生MASS归一化和OP4坐标顺序，包含六维刚体子空间及44阶弹性模态。
- 输入为相对SOL144配平状态的升降舵指令增量，单位rad。输出为局部pitch-rate、44阶弹性坐标、升降舵位置增量和速率。
- `p=s*CREF/(2V)`，气动力只乘一次动压。控制列二阶项通过执行机构方程消元，气动附加质量进入有效质量块。
- 滞后状态采用广义气动力形式，每项50维；总状态数`102+50*r`。保留所有附加极点，阵风矩阵仅为零列预留接口。
- RFA可配置二阶/一阶多项式、最多12项正滞后根、拟合权重。默认6/8/10/12项，固定24个原生频点；第4/8/12/16/20点留出验证。
- 原生PK算子、频域拟合和因果状态空间极点分别验收；不得用调整结构矩阵来强制消除PK与Roger方法差异。

## 交付与门禁

`ase_state_space.npz/.mat`包含A、B_u、C、D、B_g、RFA系数、滞后根、原生结构块、气动力样本、参考速度/弦长/动压及传感器映射。索引、单位、原始来源与ROM建议另附CSV。

总验收见`ase_state_space_validation_summary.csv`和`ase_state_space_report.md`。任何缺失证据、拟合或极点门禁失败均输出`ASE_STATE_SPACE_VALIDATED=FALSE`；此时导出文件只是诊断候选，不是已验证的控制设计被控对象。重新运行首先撤销旧TRUE。

执行机构参数来源为`VERIFICATION_ONLY`，控制参数成熟度为`CONTROL_PARAMETERS_PRELIMINARY`。配平参考为固定10°攻角、自由载荷因子，不是1g平飞；不重建配平变形网格、不加入预应力、额外重力或推力。结构阻尼保持零。

本入口不做MSC新求解、DOE、Mach扫描、颤振搜索、控制器优化或SOL146。ROM仅给建议，不实际降阶。
