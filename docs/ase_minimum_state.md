# MA37 44阶弹性 Minimum-State

## 运行

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_minimum_state.json --solution ase_elastic_minimum_state --run
```

不带 `--run` 时仅审核冻结输入并准备36点参考BDF，全部求解和拟合门禁保持 `NOT_RUN/FALSE`。带 `--run` 时执行一次新参考求解，然后按门禁拟合、PK闭合、状态空间闭合。

输出固定在 `output/MA37_ase_state_space/elastic_minimum_state`。子目录 `elastic_sol145_reference_36` 保存新的44阶原生 SOL145、36点 GAF、OP2和原生物理模态映射。旧24点算例仅用于拷贝已认可的结构/气动INCLUDE，不用于Minimum-State极点验收。

保持原36点k值、TCUB、Mach=0.6、q=8971.365 Pa、结构及质量。原50阶正常模态仍提取，`LMODES=0/LFREQ=0.001` 仅选原7～50阶。新参考不带执行机构TF，避免改变机体主参考；转换阶段保留已验证的单向执行机构。

## 形式与拟合

采用 NASA TP-2776 的 Minimum-State 形式：

\[
Q(p)=A_0+A_1p+A_2p^2+D(pI+\operatorname{diag}\beta)^{-1}Ep,
\quad p=s\,CREF/(2V).
\]

其中 D 为44×r、E为r×45，45列包含44个弹性运动及一个升降舵运动。r=4、6、8、10、12。每个分母对应一个标量气动状态，而非44个全秩力状态。完整模型包含88个弹性位移/速度、r个气动状态和2个执行机构状态。

交替线性最小二乘求E、D与多项式，外层优化正的分母根。采用实/虚分部归一化、EE/升降舵等权和可配置频率权重，列尺度平衡SVD审计线性问题。三组确定初值；每组最多100次根优化迭代、1500次目标计算。正根范围0.1k_min～10k_max，至少5%间隔。

仅对1.044217～14.334520的14个真实频点拟合，保留10训练、1原留出、3盲检角色。权重和根优化不访问留出/盲检GAF。频域门禁为分部RMS≤1%、正常幅值单点≤5%，近零规则不变。测试通过后才固定分母根重拟合全频带数据。

`minimum_state_rank_capacity.csv` 提供训练集输出秩的必要误差下界，不能将必要条件误作独立测试通过，也不能据此自动增加根数。

## 门禁与输出

1. 冻结证据与真实36点MSC参考通过。
2. 新物理模态子空间对齐，原生M/C/K及逐点GAF一致。
3. 独立频域验收通过，设置 `MS_FREQUENCY_MODEL_VALIDATED`。
4. 用同一36点TCUB参考完成44弹性分支PK闭合，设置 `ELASTIC_MS_PK_VALIDATED`。
5. 从最终A/B回收结构/控制频域算子和指令响应，误差≤1e-8；有效质量条件数≤1e8，组装残差≤1e-10。
6. 状态空间极点与原生44弹性根、理论执行机构根一致，无未知增长附加根。所有必需门禁通过才设置 `ELASTIC_ASE_STATE_SPACE_VALIDATED` 并导出NPZ/MAT。

近零增长率保留原符号，标记 `UNRESOLVED_NEAR_ZERO`，不作为稳定性结论。未通过频域拟合时，后续闭合文件明确为 `NOT_RUN`，不会导出命名为已验证模型的文件。

输入为执行机构指令增量 `Delta delta_e,c`（rad）；实际升降舵增量位置/速率是最后两个状态。控制加速度项通过原执行机构方程消元，不添加输入导数或人工刚度。不新增结构阻尼。执行机构参数仍为 `VERIFICATION_ONLY`。

原阶段1～6、原24/36点数据、Roger候选均只读，运行前后核对SHA256。新目录仅清理明确受管理文件；求解前删除本参考旧OP4，避免错误读取上次成功矩阵。不生成GUI BDF、时间戳、控制器、ROM、SOL146或DOE。

理论依据：[NASA TP-2776，3.3和4.3.3节](https://ntrs.nasa.gov/citations/19880015239)。本实现不是原MIST程序的复刻，数值结果必须通过本项目独立门禁。
