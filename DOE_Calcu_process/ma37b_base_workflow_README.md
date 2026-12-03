## 当前新基准流程（2026-11-24）

新基准改用sculptor/MA37B_Base_New，沿用61点Lhead/Hbody/Wbody DOE，并逐构型生成内部结构、重算结构材料质量与BASIC质心。当前入口为DATA/run_Base_DOE_Prepare.bat，原生求解入口为DATA/MA37B_DOE_Base_New/run_cbaero_batch.bat。高度与n_z、后续舵偏/Fast Panel和提取步骤见prepare_ma37b_new_baseline_README.md。以下内容保留为原统一质量流程的历史说明，不用于覆盖新基准输入。

# ma37b_base_workflow.py 使用说明

本入口用于机头长度、机身高度、机身宽度的基准构型 DOE。它独立管理 `MA37B_DOE_Base`，复用现有 Sculptor、CAS→MSH、US1976、主翼参考量、CBAERO 配置和原生结果读取函数，不改写已有 `MAX37B_DOE_BGparam` 及其舵偏结果。

## 1. 参数和工况

| 项目 | 本批设置 |
|---|---|
| Sculptor 来源 | `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\sculptor\MA37B_Base` |
| Lhead | −1000～1000，Sculptor 原生毫米位移增量 |
| Hbody | 0～500，Sculptor 原生毫米位移增量 |
| Wbody | −500～500，Sculptor 原生毫米位移增量 |
| 样本 | 60 个 LHS 样本，序号 1～60；另加三个参数均为 0 的参考外形 0 |
| 可重复性 | 默认 `seed=42`；每维 60 层各取一点；编号 0 独立于 LHS |
| 暂用统一质量 | 33949.75773706909 kg |
| 暂用统一 BASIC 质心 | (16.378175338875263, 0.00003662496666125486, 0.3702059075705487) m |
| 飞行点 | 位势高度 10/15/30/40/50 km 分别配 Ma 0.6/1.4/4/8/12 |
| 零舵偏角度 | 沿用 `MAX37B工况信息.xlsx`，每外形 93 工况、5 项目 |
| 后续舵偏 | 升降舵 −15°/+15°，差动副翼左 +10°、右 −10° |

`Wbody` 已在 Sculptor 内定义左右两侧动作，一个参数即可驱动两侧。所有算例均重新加载当前原始工程，先执行 Lhead/Hbody/Wbody，再执行翼/尾变构组，最后执行实际舵偏；未参与的组显式设为 0，包括源 DEF 中的 `LElev=500` 示例。0 号也重新运行全零 DEF，不复制旧变构批次的基准网格。

## 2. 运行环境

- Windows；Python：`D:\anaconda3\envs\pyNastran\python.exe`。
- Sculptor 3.8 及有效许可证。可用环境变量 `SCULPTOR_EXE` 指定安装路径；默认沿用现有模块定位本机安装。
- 依赖当前目录的其它流程脚本、项目网格/US1976/投影函数、numpy、openpyxl、shapely 及现有 Artifact Tool 导出运行库。
- CBAERO 6.0.5 和既有原生兼容模块由 `batch_max37b_cbaero.py` 管理。准备阶段不启动 CBAERO、CBSETUP、Nastran 或 MATLAB。

以下命令全部用于 **Windows CMD**。

```cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "BASE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "BASE_DATA=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation"
set "BASE_ROOT=%BASE_DATA%\MA37B_DOE_Base"
```

## 3. 零舵偏：准备、求解、提取

准备入口：

```cmd
"%BASE_PY%" -B -X utf8 "ma37b_base_workflow.py" prepare
```

该命令实际运行 61 次 Sculptor、原地保存 CAS/MSH，计算各外形主翼投影参考量，生成并初始化 **305 个 CBAERO 项目、5673 条工况**。默认产物：

| 路径 | 用途 |
|---|---|
| `DATA\MA37B_DOE_Base.xlsx` | DOE，6 列，61 条数据；另有采样说明页 |
| `DATA\MA37B_DOE_Base_conditions.xlsx` | 零舵偏工况，17 列，5673 条数据 |
| `MA37B_DOE_Base\Sculptor_source` | 本批工作副本，原 Sculptor 工程保持原位 |
| `MA37B_DOE_Base\MA37B_DOE_Base_i` | 同名 DEF/BAT/CAS/LOG/MSH；其下 `CBAERO\H...` 存放 5 个独立项目 |
| `MA37B_DOE_Base\workflow_config.json` | 参数范围、种子、质量、质心、来源与输出位置 |
| `MA37B_DOE_Base\results_analysis\workflow_summary.json` | 准备覆盖和 `PREPARED_NOT_RUN` 状态 |
| `MA37B_DOE_Base\results_analysis\analysis_summary.json` | CBAERO 初始化及后续求解记录 |

准备后，直接双击根目录的 `run_cbaero_batch.bat` 开始串行求解；它使用 `--resume --solver-mode auto --run`，各Ma均优先使用direct及本机搜索表兼容层，已验收结果复用，首个失败停止。正在运行的旧Python主进程需重启后才会采用新的auto策略；不要同时启动两个批处理。也可在 CMD 中运行：

```cmd
call "%BASE_ROOT%\run_cbaero_batch.bat" --no-pause
```

全部求解并通过原生检查后，双击 `run_extract_coef.bat`，或运行：

```cmd
call "%BASE_ROOT%\run_extract_coef.bat" --no-pause
```

输出为 `MA37B_DOE_Base\results_analysis\MA37B_DOE_Base_coefficients.xlsx`。数据页为原 17 列后接 `alpha_trim, CL, CD, CS, CFx, CFy, CFz, CMx, CMy, CMz, 外形序号, 结果项目, 提取状态, 提示`，共 31 列。另有提取说明页。

新入口按完整批次提取；遇到未完成项目时停止，不导出伪完整表，不读取 `DataBaseCases` 或失败归档充当正式结果。`alpha_trim` 按各外形、各高度/Ma 的 β=0、零舵偏 CL 曲线求 `L=mg` 的唯一交点，分段线性插值且不外推；各 β 行填同一值。没有唯一交点时留空并注明原因。此值表示 1g 升力平衡，尚未联立俯仰力矩和升降舵配平。

## 4. 舵偏：计算结束后准备

初次准备会创建 `MA37B_DOE_Base_Delta` 和 BAT，但状态为 `WAITING_ZERO_DEFLECTION_RESULTS`，尚无舵偏几何、工况或 CBAERO 项目。

零舵偏求解及提取结束后，双击该目录或零舵偏目录的 `run_prepare_delta.bat`。CMD 等价命令：

```cmd
call "%BASE_ROOT%\run_prepare_delta.bat" --no-pause
```

脚本核对 DOE、DEF、网格和已提取工况，并按当前统一质量从 CL 曲线复算 `alpha_trim`，核对提取表中的值。存在缺失、错配或无唯一交点时，在写入舵偏项目之前停止。

检查通过后准备 183 个舵偏几何、915 个单工况项目和 915 行工况。每个原外形、每个 Ma、每种舵偏均取自身 `alpha_trim`、β=0，参考量沿用该外形零舵偏网格的 Sref/Cref/Bref。工况表为 `DATA\MA37B_DOE_Base_Delta_conditions.xlsx`。

```cmd
call "%BASE_DATA%\MA37B_DOE_Base_Delta\run_cbaero_batch.bat" --no-pause
call "%BASE_DATA%\MA37B_DOE_Base_Delta\run_extract_coef.bat" --no-pause
```

提取输出为 `MA37B_DOE_Base_Delta\results_analysis\MA37B_DOE_Base_Delta_coefficients.xlsx`。舵偏表中的 `alpha_trim` 沿用零舵偏升力平衡点，不表示舵偏后再次配平。

## 5. 在选定的优化基准上重新做变构 DOE

本脚本不定义优化目标、不运行优化器，也不自动选择“最优基准”。选定本轮基准 DOE 的序号后，再将对应的三个机身参数固定，采样原有三个翼/尾变构参数。

```cmd
set /p "OPT_CASE=请输入已选定的基准DOE序号（0到60）："
"%BASE_PY%" -B -X utf8 "ma37b_base_workflow.py" prepare-morph --root "%BASE_ROOT%" --baseline-case %OPT_CASE% --morph-root "%BASE_DATA%\MA37B_DOE_Morph"
```

变构范围来自 `MAX37B_sculptor_param.xlsx`。每个算例从当前原工程重新加载，依次施加已选基准机身参数、左右对称的变构参数、零舵偏。新 DOE 和工况保留 **三个基准参数＋三个变构参数**，工况表为 20 列，避免丢失基准来源。这里的 0 号指“已选定基准＋零变构”，机身三个参数不再必然为 0。

默认独立输出 `MA37B_DOE_Morph`；其中同样生成求解、提取及后续舵偏 BAT，操作顺序相同。该入口已完成逻辑验证，本次不执行未来变构批次。

## 6. 单位、参考量、方法和重复运行

- CAS 的毫米坐标转为 MSH 的米，CBAERO `scale=1`；保持壁面区号和网格拓扑，拓扑不匹配时停止。
- Sref/Cref/Bref 采用每个零舵偏外形主翼区 6/7/9/10/11/13 的 XY 投影；参考面积、长度随外形变化。
- 大气采用项目 US1976，H 为位势高度。动压先以 kPa 写表，再除以 100 转为 CBAERO 的 bar。
- 本批 CBAERO 力矩参考点直接设为统一 BASIC 质心；后续建模不要再次把这些力矩当成关于原点的量迁移。当前统一质量/质心仅用于气动准备和升力平衡，不表示各样本真实质量特性已经计算。
- 五个 Ma 各自继承现有对应 Ma 主控的方法设置，STP/面元标签继承已核对同拓扑的 `test_1`。本次几何与输入准备不等于气动方法或工程精度验证；既有 Ma0.6 Low AR 侧滑响应、负阻力等方法限制仍需另行复核。
- 相同配置、文件和内容可复用；不同配置或不同输入遇到同名文件即报冲突，不覆盖原始工程、Excel、历史求解或已有不同结果。提取命令默认仍拒绝覆盖不同内容；加 `--replace-managed` 时，仅更新有匹配 `extraction_summary.json` 记录的本流程提取表，保留原表格式，新表完整回读且原表未被其它程序改动后原子替换。`run_extract_coef.bat` 和父级 `run_Base_AeroCoef.bat` 的两步提取均启用此参数，重算后可直接重新提取。
- 后续舵偏和变构准备会对照零舵偏保留的 Sculptor 工作副本检查原工程；原网格/变形定义改变时停止，避免把新工程与旧零舵偏气动数据混用。
- `--root` 可指定独立批次根目录；`--samples`、`--seed`、`--mass-kg`、`--cg x y z` 和 `--timeout` 用于准备入口。同一目录不混用不同采样种子/质量/质心。输出与原始 Sculptor 工程、基准批次不能互相包含。
- 临时网格、Excel 构建输入和验证文件使用自动清理的临时目录；Python 加 `-B`，不新增缓存。必要工作副本与正式项目输入不属于临时测试文件。
