# MA37 Soft-Structure SOL145 程序验证

运行独立算例：

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_sol145_soft_verification.json --solution sol145_soft_verification --run
```

省略 `--run` 生成四档求解文件并核对模型摘要。正式 SOL103、SOL144、SOL145
配置不受此入口影响。固定输出根目录为 `output/MA37_flutter_soft_verification`，
各刚度使用 `sE_1_00`、`sE_0_70`、`sE_0_50`、`sE_0_30` 子目录；同档结果覆盖。

## 固定量与刚度试验

九个翼面 CAERO1/SPLINE1、约1824个 box、材料密度、泊松比、结构几何、
壳厚、梁截面、79 t质量及非结构质量分布保持不变。仅缩放材料E；
G未显式指定时由E和泊松比推导，显式指定时同步缩放G。
各档均先执行自由—自由SOL103，检查六个刚体模态；弹性频率与基准的
`sqrt(s_E)`比例误差不得超过1%。`soft_structure_invariants.csv`记录质量、
非材料结构内容、连接和气动模型的相同摘要。

只计算Mach=0.6，密度0.52517 kg/m³，参考动压8971.365 Pa。固定Mach及密度，
通过 `V=sqrt(2q/rho)` 改变动压，是程序验证参数化工况。
每档从0.5、1.0、1.5倍参考动压起步，依次扩展到2.0、2.5倍；最后一档
未触发时继续到3、4、5倍。下限已出现弹性失稳时补测0.25、0.125倍。
找到并复核第一个弹性边界即停止降低刚度。

## 过零证据

F06 POINT号只用来提示哪些速度需要输出复振型。实际括区将相邻动压的
物理复振型用复MAC匹配，可以识别POINT号交换。只接受频率高于1 Hz、
增长率负转正、g负转正、弹性模态投影贡献至少50%的分支。
复MAC小于0.8或SOL103投影残差大于10%时停止并报告跟踪失败。
模态参与度来自公共蒙皮平移的最小二乘拟合，表示模态系数贡献，
不是单元应变能占比；同时报告主要耦合模态。

局部细化以动压四等分进行，保持已确认分支，直到括区宽度不超过
`0.005*q_op`。q_f和f_f为括区内增长率线性插值；端点来自真实SOL145求解。
30、50阶基底使用同一k表复核q_f和f_f，变化不超过3%；必要时再试70阶。
加密k表和收紧PK容差后q_f变化不超过1%。

重点查看：

- 根目录诊断中的 `soft_flutter_verification.csv`：逐档状态及最终q_f、f_f、Mode_f。
- 每档 `critical_bracket_history.csv`：括区端点、两端增长率及g、复MAC、细化过程。
- 每档 `flutter_mode_tracking.csv`：端点的主要SOL103模态及参与度。
- 每档 `flutter_verification.csv`：模态基底、k表、PK容差复核。
- 每档 `flutter_warning_summary.csv`：完整求解警告。

`VERIFIED_ELASTIC_FLUTTER`才代表真实SOL145阳性路径通过。
`POSITIVE_PATH_NOT_TRIGGERED`表示在允许的软化及动压范围内未触发，不能宣称
阳性定位已通过；`UNSTABLE_BELOW_SEARCH_LOWER_BOUND`表示未找到稳定端。
该人为软化结构不用于飞行器设计边界，气动网格收敛状态仍为NOT_EVALUATED。

## 本次实际运行

四档均完成30阶SOL103及指定范围的SOL145，六个刚体模态正常，未触发弹性过零。

| s_E | 第一弹性频率 / Hz | 搜索动压上限 / Pa |
|---|---:|---:|
| 1.0 | 9.334716 | 22428.4125 |
| 0.7 | 7.809984 | 22428.4125 |
| 0.5 | 6.600641 | 22428.4125 |
| 0.3 | 5.112835 | 44856.8250 |

质量和固定模型摘要完全一致；弹性频率最大缩放相对误差约4.34e-8。
另在最后一档的两个动压端点输出并读取48个真实弹性复振型，最大模态投影
残差5.76e-7，记录于该档 `flutter_stable_vector_audit.csv`。
这验证了复振型输出、读取及投影接口；实际过零、临界动压细化及临界分支
模态基底复核仍未获阳性算例验证。各档状态均为POSITIVE_PATH_NOT_TRIGGERED，
q_f、f_f和Mode_f留空。158项单元测试通过，其中1项跳过。
