# prepare_ma37b_base_cbaero.py 使用说明

## 作用与适用场景

单独准备编号0基准模型的五组CBAERO输入，并生成基准子目录内的run_base_cbaero_batch.bat。读取原始CAS、飞行点和模板，不需要先读取完整DOE/17列工况总表。

完整61外形流程也包含编号0；本入口保留用于只准备或核对基准。脚本本身不启动Sculptor、CBSETUP或CBAERO；生成的BAT是求解入口。

## 默认输入与输出

数据目录为 E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation。

- 基准目录：MAX37B_DOE_BGparam\MAX37B_DOE_BGparam_0，须已存在且含同名.cas。
- 工况信息：MAX37B工况信息.xlsx，要求五组不同Ma的高度/Ma配对。
- 主控模板：CBAERO\template\template.cbaero。
- 配置模板：CBAERO\Batch_test\test_1\test_1.stp；同目录须有同名MSH和完整标签。
- 输出：基准目录的同名MSH，以及CBAERO下五个子项目的同名.cbaero/.msh和启动BAT。

| 子目录 | 位势高度km | Ma | 工况数 |
|---|---:|---:|---:|
| H10km_Ma0p6 | 10 | 0.6 | 15 |
| H15km_Ma1p4 | 15 | 1.4 | 15 |
| H30km_Ma4 | 30 | 4 | 21 |
| H40km_Ma8 | 40 | 8 | 21 |
| H50km_Ma12 | 50 | 12 | 21 |

共93个工况。高度、攻角和侧滑角列表来自工况信息表，不在脚本内另设一套数值。

## CMD使用

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DOE_DATA=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation"
set "DOE_BASE=%DOE_DATA%\MAX37B_DOE_BGparam\MAX37B_DOE_BGparam_0"
~~~

只准备或核对基准输入：

~~~cmd
"%DOE_PY%" -B -X utf8 "prepare_ma37b_base_cbaero.py"
~~~

显式指定基准目录：

~~~cmd
"%DOE_PY%" -B -X utf8 "prepare_ma37b_base_cbaero.py" --base-dir "%DOE_BASE%"
~~~

先只读检查基准求解输入：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "%DOE_BASE%" --setup-template "%DOE_DATA%\CBAERO\Batch_test\test_1\test_1.stp" --resume
~~~

需要单独计算基准时调用生成的BAT：

~~~cmd
"%DOE_BASE%\run_base_cbaero_batch.bat"
~~~

该BAT包含--run，实际调用batch_max37b_cbaero.py。它只扫描基准目录，使用该目录自己的完成记录；父级统一BAT则扫描0～60。

## 参数

| 参数 | 默认值与含义 |
|---|---|
| --base-dir 目录 | 默认编号0目录；CAS主文件名必须与此目录名一致 |
| --conditions 路径 | 默认MAX37B工况信息.xlsx，注意不是展开后的计算工况表 |
| --template 路径 | 默认主控.cbaero模板 |
| --setup-template 路径 | 默认test_1.stp，附带同拓扑MSH和标签 |
| -h / --help | 显示帮助 |

## 重复运行、结果判断及限制

- 调用cas2msh.convert_one在自动清理的临时目录内按0.001毫米转米重新转换，再与正式MSH核对。相同则保留正式文件及其时间，缺失才补建；不同内容停止，不自动覆盖。
- 从基准MSH主翼分区6、7、9、10、11、13计算参考量；CG为共同原点；零舵偏；CBAERO scale=1。
- 检查网格拓扑与设置模板一致，再沿用主流程分组/渲染函数准备输入。
- 正式主控/MSH一致时复用，已有配置、日志和结果保留。不同内容、不完整输入或人工修改过的启动BAT会报冲突。
- 成功日志为5项目、93工况，退出码0；异常返回1。输入准备状态不代表新求解已经完成。
- 不修改原DOE、总工况表和原始Sculptor来源工程。首次建立完整流程时仍应使用统一DOE入口。

本脚本依赖同目录cas2msh、generate_max37b_conditions、prepare_max37b_cbaero、batch_max37b_cbaero和max37b_common，不能只复制本文件单独运行。

求解细节见 [batch_max37b_cbaero_README.md](batch_max37b_cbaero_README.md)，统一准备见 [prepare_max37b_cbaero_README.md](prepare_max37b_cbaero_README.md)。
