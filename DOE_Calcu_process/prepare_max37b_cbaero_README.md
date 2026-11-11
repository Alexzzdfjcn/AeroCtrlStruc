# prepare_max37b_cbaero.py 使用说明

## 作用

读取17列工况总表，为每个外形的每组高度/Ma准备同名.cbaero和.msh。当前统一处理编号0～60，共305个项目、5673个工况。

本脚本只准备两个输入文件，不生成启动BAT、不初始化STP/标签，也不启动CBSETUP或CBAERO。初始化与求解使用batch_max37b_cbaero.py。

## 输入与输出

- 输入DOE：DATA\MAX37B_DOE_BGparam.xlsx。
- 输入工况：DATA\MAX37B计算工况.xlsx；要求17列、全局序号从0连续，三参数唯一关联外形。
- 输入网格：各外形目录内同名MSH；同时核对上游CAS/DEF及零舵偏。
- 主控模板：DATA\CBAERO\template\template.cbaero，要求FileType=fast、scale=1、Control Surfaces=0。
- 输出：ROOT\外形名\CBAERO\H高度km_Ma马赫数\外形名_项目标签.cbaero及.msh。

按外形、高度、Ma、对应动压和参考量分组，保留每组完整攻角/侧滑角组合。动压kPa除以100转为bar；MSH已经是米，scale保持1，不产生额外的Ma/动压交叉组合。

## CMD使用

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DOE_DATA=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation"
set "DOE_ROOT=%DOE_DATA%\MAX37B_DOE_BGparam"
~~~

准备默认61个外形的输入：

~~~cmd
"%DOE_PY%" -B -X utf8 "prepare_max37b_cbaero.py"
~~~

显式指定输入工况表和模板：

~~~cmd
"%DOE_PY%" -B -X utf8 "prepare_max37b_cbaero.py" --root "%DOE_ROOT%" --doe "%DOE_DATA%\MAX37B_DOE_BGparam.xlsx" --workbook "%DOE_DATA%\MAX37B计算工况.xlsx" --template "%DOE_DATA%\CBAERO\template\template.cbaero"
~~~

只想单独准备编号0时，使用 [prepare_ma37b_base_cbaero.py说明](prepare_ma37b_base_cbaero_README.md)，而不要把这里的 --root 改成编号0子目录。

## 参数

| 参数 | 默认值与含义 |
|---|---|
| --root 目录 | 默认DOE批次根目录；外形目录按其目录名加序号构造 |
| --doe 路径 | 默认MAX37B_DOE_BGparam.xlsx |
| --workbook 路径 | 默认MAX37B计算工况.xlsx；这里的参数名为workbook |
| --template 路径 | 默认CBAERO\template\template.cbaero |
| -h / --help | 仅显示帮助 |

## 重复运行及结果判断

- 先检查全部目标冲突，再写新输入。
- 同名主控与MSH均存在且内容一致时复用，目录中的现有配置、日志和结果保留。
- 不同内容、缺少同名输入、工况与大气/参考量不一致、组合不完整时停止，不覆盖。
- 默认成功日志显示305个项目、5673个工况，退出码0；异常返回1。
- PREPARED_INPUTS表示输入准备完成，不表示初始化或求解已完成。

依赖同目录max37b_common.py、项目大气函数，以及DATA\CBAERO\x37b_cbaero.py中的group_cases/render。下一阶段见 [batch_max37b_cbaero_README.md](batch_max37b_cbaero_README.md)。
