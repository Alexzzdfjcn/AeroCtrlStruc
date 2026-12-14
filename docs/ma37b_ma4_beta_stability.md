# 两个Ma4侧滑算例的独立Fluent重算

本包仅运行 `MA37B_Fluent_40_Ma4_BETA_p5` 和 `MA37B_Fluent_60_Ma4_BETA_p5`，复用父目录已核对的原始网格、物理工况、材料、边界、参考点与系数换算。固定在3389执行，每例88线程、GUI开启，六个系数曲线每20步刷新。原450例与480例汇总保留，Pointwise不参与本任务。

## 环境与目录

脚本在Linux Python 3.8及以上运行，放在父Fluent包的 `Ma4_BETA_stability_retry` 中。父目录必须保留 `run_fluent_batch.py`、`fluent_case.jou.in`、`watch_and_launch_fluent.py` 及两份Zero网格。Fluent固定为 `/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent`，版本24.1。相对路径以脚本位置为准，不受当前工作目录影响。

GUI使用 `DISPLAY` 指定的现有图形环境，本次为 `localhost:10.0`；`XAUTHORITY` 省略时由X11使用当前用户默认认证文件。本次复用panx现有SSH X11转发，需保持该转发会话连接。`PATH` 由启动器加入Fluent bin目录；浮动许可变量 `ANSYSLMD_LICENSE_FILE` 沿用3389既有环境。口令仅在Windows启动器内存中读取用户级环境变量，不进入本包文件或远端环境。

## 完整命令行参数

入口为 `run_ma37b_ma4_beta_stability.py`，没有交互菜单。省略全部参数时缺少必填项，argparse返回2；仅给出 `--case` 时检查输入及内存生成Journal，不创建运行目录、不启动Fluent。

| 参数 | 类型及默认值 | 作用与范围 |
|:---|:---|:---|
| `--case` | 必填单值字符串，无默认值 | 仅限上述两个完整case_id；不可多值，重复时最后一次生效 |
| `--profile` | 单值字符串，默认 `staged` | `staged` 为首轮；`conservative` 为备用的半二阶过渡和更低CFL；重复时最后一次生效 |
| `--run` | 布尔开关，默认关闭 | 实际执行该算例的零迭代检查及GUI求解；重复开启效果相同 |
| `-h`、`--help` | 开关 | 输出解析器帮助并返回0 |

三个选项没有互斥组。核数88、GUI开启、六系数绘图开启、绘图20步/次、终端六系数50步/次、总步数3000、监控窗口200、系数峰峰值容差 $10^{-4}$、残差门槛 $10^{-4}$、TUI24.1和900s无输出超时为本任务固定值，不是命令行选项。

## 数值阶段与验收

零迭代Fluent先读原网格并检查最小体积、最小正交质量，再执行一次 `improve-quality` 并复核。只有正交质量提高且最小体积不下降时采用修复后的SI网格；否则重读原始mm网格并重新缩放。停止使用原10次quality-based光滑。修复文件只有在采用时保留供后续重算复用。

两档方案均关闭FMG，Hybrid初始化20次，使用Least-Squares Cell-Based与WFGC。WFGC的 `yes no` 选择开启修正及省内存模式；fast/memory-saving是内存与速度选择，不作为额外精度收益的依据。

- `staged`：一阶150步/CFL0.5、150步/CFL1、200步/CFL2；随后流场和nut二阶2500步，Steering初始CFL1、上限12、更新40步。最早1300步验收，即预热后至少800步。
- `conservative`：相同500步一阶预热，再500步半二阶、2000步全二阶，Steering上限5。最早1800步验收。正式采用仍要求流场和nut最终均为二阶。

早停同时检查连续200步六系数窗口、六项缩放残差、物理限幅、真实Steering CFL和阶段完成。预热末200步无温度/压力限幅；二阶段无温度/压力限幅或Divergence事件，湍流黏性比受限单元不超过个位数。CFL每50步通过Fluent原生 `ti-get-courant-number` 查询并记录为 `MA37B_ACTUAL_CFL`，要求各定期采样步完整且读数不超上限；原生Steering升降CFL消息也参与越界检查。`MA37B_RP_CFL` 只记录RP诊断值。保留原生检查点、保存完成和日志一致性检查。到3000步仍未达标时如实记录保存与未通过原因。

本次首轮运行早于上述查询接口修正，开启Steering详细输出后仍未产生实际CFL记录；该轮保留其计算和日志，CFL历史标记为未确认。查询接口已用40号原网格在零迭代、单进程检查中验证，后续重试使用更新后的记录方式。

2026年12月12日用户决定不再重算，采用两例首轮第3000步数据；备用档本次未启动。两例原生运行均正常保存并退出，严格收敛验收记录仍保留。

## 使用示例

在3389已有X11转发的终端中：

```bash
cd /home/panx/Documents/MA37B_RT_Morph_DOE_Fluent_5Mach_6states/Ma4_BETA_stability_retry
python3 -B run_ma37b_ma4_beta_stability.py --case MA37B_Fluent_40_Ma4_BETA_p5
python3 -B run_ma37b_ma4_beta_stability.py --case MA37B_Fluent_40_Ma4_BETA_p5 --run
python3 -B run_ma37b_ma4_beta_stability.py --case MA37B_Fluent_60_Ma4_BETA_p5 --run
```

两个实际运行命令应在两个终端或由本次启动器并行运行。备用方案在首轮结果明确后，对需要重试的算例使用：

```bash
python3 -B run_ma37b_ma4_beta_stability.py --case MA37B_Fluent_40_Ma4_BETA_p5 --profile conservative --run
```

## 输出与复用

`mesh_check/case_id` 保存零迭代Journal、日志、检查结果及采用的修复网格；`staged/case_id` 和 `conservative/case_id` 保存对应算例原生文件、六分量监控、Journal、运行状态与结果。各算例 `results_analysis` 保存验收摘要，父级 `results_analysis` 保存两例状态、对照与报告。流场留在3389，后续只回传必要系数、状态和诊断结果。

同一算例与profile已有 `case_result.json` 时保留结果并返回其通过/未通过状态；没有强制覆盖选项。执行期间每个case_id有排他锁，重复启动不会再派发。检查成功或严格验收通过返回0，参数错误返回2，求解或验收未通过返回1；首轮失败后的备用档使用独立目录。本包结果在核验前不写入原DOE汇总。

本次明确采用决定保存在 `results_analysis/adopted_results.json`：`user_adopted=true`、固定的两个 `case_ids`，以及替换前的两条工况和两条模型记录。总包的 `fluent-merge --run` 在原合并后读取该文件，复核本包两例的正常退出、3000步保存、工况输入和六分量监控，再应用两条数据；该步骤仅处理表格。采用行保留 `ITERATION_LIMIT_SAVED`，更新三项侧滑导数；其他478条工况与78条模型记录保持原值。两组的数值配置混用，因此 `complete_six_states` 按原有“状态齐全且配置一致”口径置为false，`strict_same_fmg_init=false`、`no_fmg_states=BETA_p5`。实际CFL未知字段留空，原始节点提取文件作为历史来源保留。

离线自检在仓库根目录执行：

```powershell
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 -m unittest tests.test_ma37b_ma4_beta_stability -v
```
