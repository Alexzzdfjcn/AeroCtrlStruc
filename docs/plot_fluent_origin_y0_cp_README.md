# 对称面 $y=0$ 物面 $C_p$ 曲线提取与 Origin 自动化绘图说明

入口脚本为 `DOE_Calcu_process/plot_fluent_origin_y0_cp.py`，读取 Fluent 导出的物面三角网格静压数据（默认机身分区 `fuslage`），执行单元面积加权节点静压重构并与展向平面 $y = y_0$（默认 $y_0 = 0$）做精确几何求交，剔除尾端垂直尾封板后在鼻尖几何最前缘点（$x/L = 0$）拆分为上表面（`Upper`）和下表面（`Lower`）两条单连通分支，写出长/宽格式 CSV 数据表，并通过 COM 接口（`Origin.ApplicationSI`）自动驱动本机 `OriginPro 2021` 生成可交互编辑的 `.opju` 工程与 600 DPI 英文期刊风格曲线图。

无量纲轴向站位与压力系数定义为：

$$
\frac{x}{L} = \frac{x - x_{\mathrm{nose}}}{x_{\mathrm{tail}} - x_{\mathrm{nose}}} \in [0, 1], \qquad C_p = \frac{p - p_\infty}{\bar{q}_\infty}, \qquad \bar{q}_\infty = \frac{1}{2}\gamma p_\infty \mathrm{Ma}_\infty^2
$$

其中默认 $\gamma = 1.4$，纵轴按空气动力学惯例采用反向标度（负值 $C_p$ 在上、正值在下），绘图完成后通过 `finally` 保护执行 `doc -s` 与 `app.Exit()` 自动关闭后台 `Origin64.exe` 进程。

## 环境与入口

使用仓库 Python 环境 `D:/anaconda3/envs/pyNastran/python.exe`（依赖 `numpy`、`Pillow`、`pywin32` 及标准库）与本机已注册 COM 服务的 `OriginPro 2021`（`D:/Program Files/OriginLab/Origin2021/Origin64.exe`）。脚本仅提供命令行接口，无交互菜单；省略全部参数时自动处理 `../ModelDesign/Aerodynamic_calculation/FLUENT/conditions` 下全部含表面 `.dat` 的工况，并输出至 `output/MA37_Ma0p6_origin_y0_cp`。相对路径以调用进程当前工作目录为基准，不读取额外环境变量或外部配置文件。

尾封板相对容差（`base_tol_rel = 1e-4`）、全 `Times New Roman` 字体、四周闭合框线与内向刻度、$C_p = 0$ 灰色参考点线、三攻角配色（深蓝 `#005AB5`、青绿 `#009669`、深红 `#D52626`）及上表面实线/下表面虚线映射固定于源码中，不作为命令行参数开放。

## 完整命令行参数

所有参数均为可选参数；除 `--case` 外均为单值或开关，重复传入单值参数时取最后一次。

| 参数名 | 类型 / 单位 | 默认值 | 可选值 / 范围 | 作用、可重复性与组合关系 |
|---|---|---|---|---|
| `-h`, `--help` | 开关 | 关闭 | — | 显示命令行帮助并退出 0。 |
| `--conditions-dir PATH` | 路径 | `../ModelDesign/Aerodynamic_calculation/FLUENT/conditions` | 存在的目录 | 工况父目录，自动发现含 `<case_name>.dat` 表面压力文件的子目录。 |
| `--case NAME` | 字符串（可重复） | 省略（全部工况） | 工况子目录名 | 仅处理指定工况；可重复指定多个工况进行对比。 |
| `--output-dir PATH` | 路径 | `output/MA37_Ma0p6_origin_y0_cp` | 任意可写路径 | 固定父级输出目录，重复运行时覆盖同名 `.opju`、`.csv` 与 `.png`。 |
| `--zone NAME` | 字符串 | `fuslage` | 物面 `ZONE T` 名称 | 待与展向平面求交的三角网格物面分区名称（不区分大小写）。 |
| `--y-plane FLOAT` | 浮点数（与网格同单位） | `0.0` | 覆盖分区展向范围 | 展向截交平面位置 $y = y_0$，默认 $0.0$ 为全机纵向对称面。 |
| `--dpi INT` | 整数（DPI） | `600` | 正整数 | 写入导出 PNG 元数据的分辨率。 |
| `--width INT` | 整数（px） | `3600` | 正整数 | 导出 PNG 的像素宽度。 |
| `--mach FLOAT` | 浮点数 | `None`（自动读 `.jou`） | $> 0$ | 显式覆盖来流马赫数 $\mathrm{Ma}_\infty$。 |
| `--pressure FLOAT` | 浮点数（Pa） | `None`（自动读 `.jou`） | $> 0$ | 显式覆盖来流绝对静压 $p_\infty$。 |
| `--temperature FLOAT` | 浮点数（K） | `None`（自动读 `.jou`） | $> 0$ | 显式覆盖来流静温 $T_\infty$。 |
| `--extract-only` | 开关 | 关闭 | — | 仅执行几何求交并导出 CSV 数据表、摘要与说明文件，不启动 Origin COM。 |

## 常用命令组合

```powershell
$py = 'D:/anaconda3/envs/pyNastran/python.exe'

# 1. 提取三工况 y=0 Cp 数据并调用 Origin 生成 .opju 工程与 4 张 600 DPI PNG
& $py -B -X utf8 DOE_Calcu_process/plot_fluent_origin_y0_cp.py

# 2. 仅提取 CSV 数据表与统计摘要（不启动 Origin）
& $py -B -X utf8 DOE_Calcu_process/plot_fluent_origin_y0_cp.py --extract-only

# 3. 仅对指定两个工况绘图
& $py -B -X utf8 DOE_Calcu_process/plot_fluent_origin_y0_cp.py --case case_001_Ma0.6_AoA0 --case case_003_Ma0.6_AoA15

# 4. 运行离线单元测试（不启动 Origin）
& $py -B -X utf8 tests/run_tests.py --fast -k plot_fluent_origin_y0_cp -v
```

## 输出目录、复用与退出码

- 父级输出目录（默认 `output/MA37_Ma0p6_origin_y0_cp/`）：保存 `ma0p6_y0_cp_curves.opju`（内含 `Y0_Cp` 数据表、`GraphAll` 三攻角叠加对比图及 `GraphAoA1`～`GraphAoA3` 单工况图）与 `任务说明.txt`。
- 结果分析子目录（`results_analysis/`）：保存 `fig_y0_cp_comparison_all_aoa.png`、3 张 `<case_name>_y0_cp.png`（均为 600 DPI 白底 PNG）、`y0_cp_profiles_tidy.csv`、`y0_cp_profiles_wide.csv`、`analysis_summary.json` 与 `文件说明.txt`。
- 重复运行原地更新同名产物，并在向 Origin 写入工作表后通过 `GetWorksheet` 首尾回读校验行列一致性。退出码 `0` 表示完成，`2` 表示命令行参数错误，其余非零表示输入缺失或 Origin 执行失败。
