# 第 4 章 `Init-S` 与 `Opt-S` 同源三维场与曲线复合绘图使用说明

对应脚本：[Nastran/ch4_plot_init_vs_opt_struct.py](../Nastran/ch4_plot_init_vs_opt_struct.py)。

本脚本面向 `MA37B_RT` 第 4 章 v2 冻结真源（`T177_2024T3`、`physical_v2`），在固定同一外翼前缘后掠角 $\Lambda_o$ 与非结构质量站位 $x_w$ 条件下，只读解析 `Init-S`（镜像对称初始基准结构 $x_{s0}$）与 `Opt-S`（第 4 章静气弹最优结构 $x_s^{S*}$）的原生 `.bdf`、`SOL 101 2.5g` `.op2`（并保留原生 `SOL 103` 模态 `.op2` 解析接口）以及 `step8_backsubstitution_summary.json`，经 `PyVista/VTK` 无头离屏渲染统一视角与统一色标三维场图，再与 `Matplotlib` 定量曲线拼装输出两张中文大论文风格复合图（300 DPI PNG 与矢量 PDF）。

## 1. 入口方式与交互说明

- **仅支持命令行调用**，不提供无参数交互菜单；直接运行 `python -m Nastran.ch4_plot_init_vs_opt_struct` 时全部参数取默认值，面向第 4 章 v2 纯 $x_s$ 单因子最大动压对照组（`FAC_elast_xs0_xnsstar_Ma1p4` vs. `PM_S_star_Ma1p4`，$\mathrm{Ma} = 1.4$、$\Lambda_o = 65.13^\circ$、$x_w = 6.6136\ \mathrm{m}$）。
- 本脚本严格为**只读后处理入口**，不调用 MSC Nastran、Sculptor 或 Fluent。
- **相对路径基准**：命令行传入的相对路径以当前进程工作目录为基准，无环境变量覆盖；默认路径绑定至仓库 `output/MA37B_RT_Ch4_Static_Aeroelastic_v2/`。

## 2. 完整命令行参数表

所有参数均为可选、单值参数，无短别名；重复传入同一参数按 `argparse` 默认规则取最后一次值，参数间无互斥冲突，均可自由组合。

| 参数名 | 类型 / 单位 | 默认值 | 可选值或范围 | 作用说明与前置条件 |
| :--- | :--- | :--- | :--- | :--- |
| `--init-dir` | `Path` | `output/MA37B_RT_Ch4_Static_Aeroelastic_v2/step8_backsubstitution/FAC_elast_xs0_xnsstar_Ma1p4` | 已有算例目录 | `Init-S`（$x_{s0}$）算例目录；须包含 `structure.bdf` 与 `sol101_2p5g/main_sol101.op2`，且目录名须存在于 `--step8-summary` 的 `native_configs` 中 |
| `--opt-dir` | `Path` | `output/MA37B_RT_Ch4_Static_Aeroelastic_v2/step8_backsubstitution/PM_S_star_Ma1p4` | 已有算例目录 | `Opt-S`（$x_s^{S*}$）算例目录；须与 `--init-dir` 严格同网格拓扑与同外形坐标（误差 $\le 10^{-6}\ \mathrm{m}$） |
| `--step8-summary` | `Path` | `output/MA37B_RT_Ch4_Static_Aeroelastic_v2/step8_backsubstitution/step8_backsubstitution_summary.json` | 已有 JSON 文件 | 第 4 章 Step 8 原生回代汇总文件，用于读取同源 $x_m$、裸质量与模态静气弹三舵效（$\eta_{\delta_e},\ \eta_{\delta_a},\ \eta_{\delta_r}^{\mathrm{CAERO}}$） |
| `--output-dir` | `Path` | `output/MA37B_RT_Ch4_Static_Aeroelastic_v2/results_analysis` | 任意可写目录 | 图件（PNG/PDF）与定量汇总 JSON 输出目录；若目录内存在 `文件说明.txt` 则幂等追加条目 |
| `--mach` | `float`（无量纲） | `1.4` | `{0.6, 1.4, 4.0, 8.0, 12.0}` | 目标代表马赫数；自动按 `FLIGHT_CONDITIONS_V2`（`T177_2024T3`）匹配热折减模量比 $r_E$ 与许用应力 $\sigma_{\mathrm{allow}}$ |
| `--subcase` | `int` | `None`（取首个子工况） | OP2 内已有子工况编号 | 指定 `SOL 101` `.op2` 中要读取的位移与 `CTRIA3` 应力子工况；对多马赫合并 OP2（如 `M00_ref_S`）需指定对应马赫子工况编号 |
| `--disp-scale` | `float`（倍率） | `20.0` | $> 0$ | 图件 2 三维变形叠合图中相对翼根弹性位移的统一几何放大比例尺 |
| `--vm-vmax` | `float`（$\mathrm{MPa}$） | `120.0` | $> 0$ | 图件 1 `Init-S` 与 `Opt-S` 共享 Von Mises 应力云图的色标上限（超出部分按深红溢出色标渲染） |
| `--n-span-bins` | `int` | `24` | $\ge 8$ | 图件 2 共享外蒙皮右翼展向剖面 $w(y)$ 与 $\Delta\theta_{\mathrm{ae}}(y)$ 的分箱数（在折角 $Y_{\mathrm{root}} = 4.8004\ \mathrm{m}$ 处强制对齐边界） |
| `--dpi` | `int` | `300` | 正整数 | PNG 导出分辨率（PDF 同步输出且矢量曲线不受 DPI 限制） |
| `--skip-modal-hook` | `flag`（布尔） | `False` | 传入即启用 | 跳过原生 `sol103/main_sol103.op2` 模态留口解析，缩短读取耗时 |

## 3. 源码内固定口径（非命令行可调）

- **结构分区与 PID 映射**：四组可调 `PSHELL`（内翼蒙皮 `PID 6, 10`、外翼蒙皮 `PID 4, 8`、V 尾蒙皮 `PID 5, 9`、主翼梁肋腹板 `PID 13000009, 13000010`）与固定承力骨架（机身/升降舵 `PID 1, 2`、副翼 `PID 3, 7`、V 尾方向舵 `PID 11, 12`、V 尾内梁肋 `PID 13000018, 13000019, 13000022`、舵面内梁肋 `PID 13000014, 13000015`）固定对齐 `MA37B_RT` 12 分区对称模型。
- **三维相机视角与半透明层叠**：图件 1 采用整机外蒙皮半透明（$\Delta t$ 场 `opacity = 0.36`，应力场 `opacity = 0.26`）透视不透明内部主梁肋（`opacity = 0.98`–`1.0`），机身淡灰弱化（`opacity = 0.09`–`0.11`），三幅场图共享固定后上等轴测相机位姿、像素裁剪框及 VTK 投影锚点；图件 2 采用全机等轴测 + 右外翼尖后视局部放大双视角。
- **展向弹性扭转提取口径**：在每个窄展向条带上对共享外蒙皮弹性位移执行二维平面最小二乘拟合，分离后掠翼展向弯曲斜率与流向弦线扭转斜率，扣除翼根刚体平动与几何预扭 $\theta_{\mathrm{tw}}$ 后求得未加载弦线法向纯弹性转角 $\Delta\theta_{\mathrm{ae}}(y)$（负值表示前缘下俯洗流）。
- **大论文排版样式**：中文宋体 + 英文/数字 Times New Roman + 标准数学排版，沿用第 3、4 章中文大论文统一配色，并内置 `layout_qa_composite_figure` 校验画布越界、可见文本重叠与图例跨轴压占。

## 4. 常用运行组合

默认生成第 4 章 $\mathrm{Ma} = 1.4$ 纯 $x_s$ 单因子对照两张复合图（含 `SOL 103` 模态留口）：

```powershell
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m Nastran.ch4_plot_init_vs_opt_struct
```

切换至 $\mathrm{Ma} = 4.0$（$177^\circ\mathrm{C}$ 热软化，$E = 59.5\ \mathrm{GPa}$）纯 $x_s$ 单因子对照并输出至自定义目录：

```powershell
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m Nastran.ch4_plot_init_vs_opt_struct `
  --init-dir output/MA37B_RT_Ch4_Static_Aeroelastic_v2/step8_backsubstitution/FAC_elast_xs0_xnsstar_Ma4p0 `
  --opt-dir output/MA37B_RT_Ch4_Static_Aeroelastic_v2/step8_backsubstitution/PM_S_star_Ma4p0 `
  --mach 4.0 --disp-scale 18 --vm-vmax 120 --output-dir output/MA37B_RT_Ch4_Static_Aeroelastic_v2/results_analysis
```

跳过 `SOL 103` 模态读取以快速微调色标或放大比例尺：

```powershell
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m Nastran.ch4_plot_init_vs_opt_struct --skip-modal-hook --disp-scale 25 --vm-vmax 150
```

## 5. 输出产物、覆写行为与退出码

- **输出产物**（默认写入 `output/MA37B_RT_Ch4_Static_Aeroelastic_v2/results_analysis/`）：
  - `fig_ch4_v2_init_vs_opt_stiffness_stress.png` / `.pdf`（图件 1）
  - `fig_ch4_v2_init_vs_opt_aeroelastic_deflection.png` / `.pdf`（图件 2）
  - `ch4_v2_init_vs_opt_struct_summary.json`（完整同源壁厚、分构件 `p99.5` 应力、展向 $w(y)/\Delta\theta_{\mathrm{ae}}(y)$、左右镜像校核、同源舵效、`SOL 103` 模态留口与布局 QA 摘要）
  - 若目标目录已有 `文件说明.txt`，幂等追加上述产物说明，重复运行直接覆盖同名图件与 JSON，不创建时间戳副本。
- **退出码**：`0` 表示全部校验与导出成功；`2` 表示命令行参数错误；非零异常码表示输入文件缺失、拓扑/几何不一致或布局 QA 未通过。
