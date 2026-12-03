# extract_max37b_delta_coefficients.py 使用说明

读取已经求解完成的舵偏项目，逐工况提取 CL、CD、CS、CFx、CFy、CFz、CMx、CMy、CMz 的原生 Totl 系数。只读取结果，不调用 Sculptor、CBSETUP 或 CBAERO。

## 本批次输入与输出

- 结果根目录：`E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam_Delta`。
- 舵偏工况表：同级 `MAX37B计算工况_Delta.xlsx`；原始 DOE：`MAX37B_DOE_BGparam.xlsx`。
- 还读取零舵偏的工况表、系数表、原外形 DEF/MSH，以复核外形和升力平衡攻角的关联。
- 当前覆盖编号 0～60，三种舵偏 De_m15、De_p15、Da_p10，每种 5 个高度/Ma 项目，共 915 个单工况项目。
- 默认输出：`MAX37B_DOE_BGparam_Delta\results_analysis\MAX37B_DOE_BGparam_Delta_coefficients.xlsx`。
- `Sheet1` 保留原 17 列，追加 alpha_trim、九项系数、外形序号、结果项目、提取状态、提示，共 31 列。另有“提取说明”和“项目状态”。
- `alpha_trim` 按当前根目录 `results_analysis\delta_preparation.json` 中的质量，从零舵偏原 CL 曲线重新求 β=0、L=mg 的参考攻角，等于本行 Alpha；没有对舵偏后的外形重新求配平。当前准备质量为33949.75773706909 kg。
- 升降舵为 ±15°；正副翼为左 +10°、右 −10°。系数保留原符号；CG按准备记录核对，当前为BASIC质心 `(16.378175338875263, 0.00003662496666125486, 0.3702059075705487)` m。只有没有准备记录的历史批次才兼容旧质量23373.610793 kg、原点力矩参考点。

## Windows CMD 使用

已提供批次根目录的 BAT。运行它即可只提取舵偏数据：

```cmd
cd /d "E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam_Delta"
call run_extract_coef.bat
```

或直接运行 Python：

```cmd
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process\extract_max37b_delta_coefficients.py"
```

显式指定输出位置；其它参数可用 `--help` 查看：

```cmd
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process\extract_max37b_delta_coefficients.py" -o "E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam_Delta\results_analysis\Delta_review_coefficients.xlsx"
```

## 校验与重复执行

- 用 DOE 三参数及舵偏组合关联项目，核对左右变形组、DEF 和 MSH；按 Mach、动压、攻角、侧滑角匹配 DAT，不依赖输出行顺序。
- 复用原提取器的原生验收：需要批次正常完成记录，核对输入/输出、日志结束标志、当前 stackdump、ADB 和各分量表；历史失败归档不参与提取。
- 缺失或无效项目保留计划行，但系数留空，并记录失败原因。不会补零或读取失败归档替代。
- 输出一致时复用；已有输出不同则停止，需用 `-o` 指定新输出。不会覆盖原始输入或求解记录。
- `delta_extraction_summary.json` 单独记录提取状态，原 `analysis_summary.json` 求解记录保持不变。任务说明与文件说明仅更新本阶段文字。
- 退出码 0：全部已提取；1：已导出但存在无效/未完成数据；2：输入、配置或导出失败。下一步综合表要求全部输入有效。

依赖本目录已有模块、openpyxl（只读校验）与本机 Codex bundled Node / `@oai/artifact-tool`（导出）。缺少导出运行库时明确报错；不自动安装。所有 JSON、JS、Excel 暂存与导出旁车均自动清理；使用 `-B` 避免产生 Python 缓存。

下一步使用 [build_max37b_aero_coefficients_README.md](build_max37b_aero_coefficients_README.md)。本模块的 `write_book()` 也供该综合入口使用，无需单独调用。
