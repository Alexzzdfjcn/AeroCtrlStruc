# prepare_ma37b_fluent_meshes.py 使用说明

脚本读取五状态工作簿的「构型清单」，从每个构型的 Zero、De_p15、Da_p10 源 CAS 生成三份外流场 CAS。REF、ALPHA_p5 和 BETA_p5 共用 Zero。16 个构型对应 48 份网格，服务于 80 个 Fluent 工况。

工作簿默认位于 `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_Fluent_Ma0p6_5states/MA37B_Base_Fluent_Ma0p6_5states_conditions.xlsx`。输出网格与工作簿同属一个任务目录，例如 `MA37B_DOE_Base_0/Zero/MA37B_DOE_Base_0_external.cas`。

依赖 Python 3.10 或以上、NumPy、openpyxl，以及有有效许可的 Fidelity Pointwise 2023.2.2。Windows 批处理使用安装目录中的 `tclsh.exe`。已设有 `CDS_LIC_FILE` 时直接继承，缺失时读取本机已登记的 Cadence 环境变量。参考 [Pointwise Windows 批处理文档](https://www.cadence.com/doc/user-manual/getting-started/command-line-options.html)。

在 CMD 中检查路径和处理计划：

```cmd
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 prepare_ma37b_fluent_meshes.py
```

生成或复核 0 号的三份网格：

```cmd
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 prepare_ma37b_fluent_meshes.py --id 0 --run
```

生成或复核全部网格：

```cmd
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 prepare_ma37b_fluent_meshes.py --run
```

其他目录的同结构工作簿可用 `--workbook "完整路径.xlsx"` 指定。Pointwise 安装位置不同时，用 `--tclsh "安装目录\win64\bin\tclsh.exe"` 指定。

网格设置取自用户的 `PW/MA37B.glf`。相对于外形包围盒中心，远场 X 方向为 −100 m 至 +500 m，Y、Z 方向均为 −100 m 至 +100 m。壁面 T-Rex 间距参数 10 mm，最大 100 层，Full Layers=1。导出仅选外流场块，六个远场面合为 `out`（Pressure Far Field），机体保留 10 个同名 Wall 分区。

脚本在临时目录写出 CAS，以 Pointwise 原生最小单元体积和导出标记检查生成状态，并回读核对流体区、远场尺寸、棱柱单元及各壁面的三角面和坐标。通过后写入目标目录。重复运行会复核已存在的网格并复用通过者。失败项及原生日志在 `results_analysis`，网格脚本的退出码 1 表示有失败项。

CAS 坐标为毫米。导入 Fluent 后对 X/Y/Z 各缩放 0.001 一次。外流场 CAS 包含网格及边界类型。设置 Fluent 的 `out` 时，操作压力取 0 Pa，表压取工况表的 `p_abs`，温度和马赫数取所选行，流向三分量分别用 `Vx_BASIC/V`、`Vy_BASIC/V` 和 `Vz_BASIC/V`。本脚本的运行对象是 Pointwise。
