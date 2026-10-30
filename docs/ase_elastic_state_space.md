# MA37 弹性子系统 ASE 验证

运行只读入口：

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_elastic_state_space.json --solution ase_elastic_state_space
```

该入口不运行 MSC，不重建结构、质量或气动网格。结果写入
`output/MA37_ase_state_space/elastic_only`，仅覆盖自身受管理文件。

从修正缓存键后真实重算的36点原生矩阵中，直接截取原第7～50阶主子矩阵及升降舵控制列。
原六刚体模态及其正实根只保留诊断，不进行凝聚，不把它们解释为飞行动力学状态。

频带由全部44阶正常模态及现有排除刚体的 SOL145 弹性根计算，预定20%裕量。
为避免端点外推，保留紧邻目标频带的真实上下保护样本。按实际k值保留原训练、原留出、盲检角色；
不重新划分测试集，不根据残差改变频带。每一点的取舍记录在 `elastic_rfa_frequency_band.csv`。
优化采用确定性初值，实测运行使用单线程BLAS；迭代终止信息及有限预算完整记录，不把预算耗尽称为最优解。

依次比较6、8、10、12项共享lag Roger模型，实部／虚部RMS≤1%，单频点≤5%，
近零块采用原绝对误差规则，basis条件数≤1e8。所有训练和独立测试通过后，固定lag进行全带重拟合。

仅通过拟合的候选进入44阶 RFA-PK 延拓、复MAC／近重根子空间审核；仅PK通过的候选建立
44位移、44速度、44r气动力滞后状态、2执行机构状态，总维数 `90+44r`。
最终A/B矩阵的Schur频域回收、指令频响及SOL145弹性极点交叉验证全部通过后，才导出已验证NPZ/MAT。

`ELASTIC_RFA_PK_VALIDATED` 与 `ELASTIC_ASE_STATE_SPACE_VALIDATED` 默认FALSE。
原始数据、证据、根、角色或测试门禁不足时保持FALSE，后续标记NOT_RUN。
原44阶SOL145采用24点TCUB。原24点算子复现和当前36点算子对照分别写入
`elastic_reference_24_pk_comparison.csv` 与 `elastic_native_pk_comparison.csv`；
插值变化与Roger误差分开记录，近零增长率的未决项不得自动改为PASS。
Roger失败时本入口不自动实施Minimum-State，不进行LQR、ROM、SOL146、DOE或额外求解。

PK与因果Roger模型的方程不同，因此拟合通过不能代替状态空间极点验收。
方法依据：[MSC气动弹性指南](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2022.3_Aeroelastic_Analysis_User_Guide.pdf)。
