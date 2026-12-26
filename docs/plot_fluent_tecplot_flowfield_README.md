# Fluent 三维流场 Tecplot 批处理出图脚本说明

入口脚本为 `DOE_Calcu_process/plot_fluent_tecplot_flowfield.py`，基于本机 `Tecplot 360 EX 2020 R1` 无头批处理模式（`-b -p`）读取 Fluent 成对体流场文件（`3.cas`/`3.dat` 或 `solution.cas`/`solution.dat`），自动生成三维前上斜视纯云图（物面压力系数 $C_p$ + 对称面 $y=0$ 与 3 个远侧半翼 $y \ge 0$ 轴向横截面当地马赫数 $\mathrm{Ma}$）、对应可交互编辑的 `.lay` 布局文件以及 1×N 横排对比组图。

压力系数与当地马赫数计算口径为：

$$
C_p = \frac{p - p_\infty}{\bar{q}_\infty}, \qquad \bar{q}_\infty = \frac{1}{2}\gamma p_\infty \mathrm{Ma}_\infty^2, \qquad \mathrm{Ma} = \frac{\sqrt{u^2 + v^2 + w^2}}{\sqrt{\gamma R T}}
$$

其中默认 $\gamma = 1.4$、$R = 287.058\ \mathrm{J/(kg\cdot K)}$，来流静压 $p_\infty$、静温 $T_\infty$ 与马赫数 $\mathrm{Ma}_\infty$ 默认从工况目录内的 Fluent `.jou` 自动读取。

## 环境与入口

使用仓库 Python 环境 `D:/anaconda3/envs/pyNastran/python.exe`（依赖 `numpy`、`Pillow` 及标准库）与本机 Tecplot 360。脚本仅提供命令行接口，不提供无参数交互菜单；省略全部参数时默认处理 `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/FLUENT/conditions` 下全部含 Fluent 成对流场的工况，并输出至 `output/MA37_Ma0p6_tecplot_flowfield`。相对路径以调用进程当前工作目录解析。

`tec360.exe` 查找优先级依次为 `--tecplot-exe`、环境变量 `PATH` 中的 `tec360.exe`/`tec360`、固定默认路径 `D:/Program Files/Tecplot/Tecplot 360 EX 2020 R1/bin/tec360.exe`；未设置其他环境变量或外部配置文件。双色标配色算法、自适应分位阈值（物面 $C_p$ 取 $0.8\% \sim 99.0\%$、近场切片 $\mathrm{Ma}$ 下限固定 $0.00$ 与上限 $99.8\%$ 取整）、纯白底与 `Times New Roman` 学术符号图例样式固定于源码内，不作为 CLI 参数开放。

## 完整命令行参数

所有参数均为可选参数；除 `--case` 外均为单值或开关，重复传入单值参数时取最后一次。

| 参数名 | 类型 / 单位 | 默认值 | 可选值 / 范围 | 作用、可重复性与组合关系 |
|---|---|---|---|---|
| `-h`, `--help` | 开关 | 关闭 | — | 显示帮助并退出 0。 |
| `--conditions-dir PATH` | 路径 | `../ModelDesign/Aerodynamic_calculation/FLUENT/conditions` | 存在的目录 | Fluent 工况父目录，自动发现含成对 `3.cas/3.dat` 或 `solution.cas/solution.dat`（含 `.h5`）的子目录。 |
| `--case NAME` | 字符串（可重复） | 省略（全部工况） | 工况子目录名 | 仅处理指定工况；可多次传入以按名称筛选多个工况。 |
| `--output-dir PATH` | 路径 | `output/MA37_Ma0p6_tecplot_flowfield` | 任意可写路径 | 固定父级输出目录，重复运行时更新同名产物，不建时间戳子目录。 |
| `--tecplot-exe PATH` | 路径 | 自动查找 | 存在的可执行文件 | 显式指定 `tec360.exe`；`--dry-run` 与 `--compose-only` 模式下可省略。 |
| `--surface-zones SPEC` | 字符串 | `2-6,8-11` | Tecplot 分区表达式 | 飞行器物面壁面分区列表（如 12 分区构型可改为对应壁面分区号）。 |
| `--volume-zone INT` | 整数 | `1` | $\ge 1$ | 三维体流场域分区序号。 |
| `--x-slices X1 X2 X3` | 3 个浮点数（无量纲） | `0.5067 0.6733 0.9400` | $(0, 1)$ | 3 个远侧半翼轴向横截面沿全机长度的归一化站位，默认对应翼中、翼后、尾翼。 |
| `--psi FLOAT` | 浮点数（deg） | `61.0` | $[0, 180]$ | Tecplot 三维相机 `PSIAngle`。 |
| `--theta FLOAT` | 浮点数（deg） | `38.0` | $[-180, 180]$ | Tecplot 三维相机 `ThetaAngle`。 |
| `--alpha-view FLOAT` | 浮点数（deg） | `-3.0` | $[-180, 180]$ | Tecplot 三维相机 `AlphaAngle` 翻滚角。 |
| `--view-width-factor FLOAT` | 浮点数（无量纲） | `1.32` | $> 0$ | 视图宽度与全机长度之比，值越小主体放大越多。 |
| `--sym-translucency INT` | 整数（%） | `28` | $[0, 99]$ | 对称面 $y=0$ 切片透明度百分比。 |
| `--axial-translucency INT` | 整数（%） | `16` | $[0, 99]$ | 3 个远侧半翼（$y \ge 0$）轴向横截面透明度百分比。 |
| `--slice-origin-mode STR` | 枚举字符串 | `center_full` | `center_full`, `corner`, `center_half` | `SliceConstraint` 裁剪盒编码方式；`Tecplot 360 EX 2020 R1` 实测采用 `center_full`（盒中心 + 全尺寸）。 |
| `--width INT` | 整数（px） | `2400` | 正整数 | 单工况导出 PNG 宽度（按 3:2 画幅对应 `2400x1600`）。 |
| `--dpi INT` | 整数（DPI） | `300` | 正整数 | 写入单图与对比组图 PNG 元数据的分辨率。 |
| `--colormap NAME` | 字符串 | `Small Rainbow` | Tecplot 内置色表名 | 物面 $C_p$ 与切片 $\mathrm{Ma}$ 共用的彩虹色表名称。 |
| `--mach FLOAT` | 浮点数 | `None`（自动读 `.jou`） | $> 0$ | 显式覆盖来流马赫数 $\mathrm{Ma}_\infty$。 |
| `--pressure FLOAT` | 浮点数（Pa） | `None`（自动读 `.jou`） | $> 0$ | 显式覆盖来流绝对静压 $p_\infty$。 |
| `--temperature FLOAT` | 浮点数（K） | `None`（自动读 `.jou`） | $> 0$ | 显式覆盖来流静温 $T_\infty$。 |
| `--no-triptych` | 开关 | 关闭 | — | 跳过 1×N 横排对比组图合成；仅生成单工况 PNG 与 `.lay`。 |
| `--compose-only` | 开关 | 关闭 | — | 优先于 Tecplot 渲染执行；仅读取 `results_analysis/` 已有单工况 PNG 重新合成对比组图，不启动 Tecplot。 |
| `--dry-run` | 开关 | 关闭 | — | 仅校验输入并生成 `.lay`、`.mcr`、摘要与说明，不启动 Tecplot，不写 PNG。 |

## 常用命令组合

```powershell
$py = 'D:/anaconda3/envs/pyNastran/python.exe'

# 1. 全量生成 3 个工况高清图、可编辑 .lay 与 1x3 对比组图
& $py -B -X utf8 DOE_Calcu_process/plot_fluent_tecplot_flowfield.py

# 2. 仅核验输入与宏/布局生成（不启动 Tecplot）
& $py -B -X utf8 DOE_Calcu_process/plot_fluent_tecplot_flowfield.py --dry-run

# 3. 仅渲染单个工况并微调视角或透明度
& $py -B -X utf8 DOE_Calcu_process/plot_fluent_tecplot_flowfield.py --case case_003_Ma0.6_AoA15 --psi 58 --axial-translucency 12 --no-triptych

# 4. 仅重拼 1x3 对比组图
& $py -B -X utf8 DOE_Calcu_process/plot_fluent_tecplot_flowfield.py --compose-only

# 5. 运行离线单元测试（不启动 Tecplot）
& $py -B -X utf8 tests/run_tests.py --fast -k plot_fluent_tecplot_flowfield -v
```

## 输出目录、复用与退出码

- 父级根目录（默认 `output/MA37_Ma0p6_tecplot_flowfield/`）：生成 `任务说明.txt`，并按工况保留固定子目录 `<case_name>/`（内含可直接双击在 Tecplot 360 中打开的 `<case_name>.lay`、渲染宏 `<case_name>_render.mcr` 与 Tecplot 日志 `batch.log`）。
- 综合产物目录（`results_analysis/`）：统一保存各工况 300 DPI 白底 PNG（`<case_name>.png`）、1×3 对比组图 `fig_ma0p6_aoa0_5_15_comparison.png`、数值与色标记录 `analysis_summary.json` 及 `文件说明.txt`。
- 重复运行同一工况时原地覆盖同名 `.lay`/`.mcr`/`.png`，自动清理临时的 ASCII 切片探针数据；若某工况渲染失败则保留其 `batch.log` 与标准错误日志并抛出非零退出。退出码 `0` 表示完成，`2` 表示命令行参数错误，其余非零表示输入缺失或 Tecplot 执行异常。
