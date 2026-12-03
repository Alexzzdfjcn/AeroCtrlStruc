# extract_cbaero_coefficients.py 使用说明

## 作用

结合17列计算工况表、DOE和完成记录，从正式CBAERO项目读取九项Totl气动系数，并计算alpha_trim。默认处理编号0～60；仅读取结果，不启动求解器。

Sheet1保留原17列，随后依次为alpha_trim、CL、CD、CS、CFx、CFy、CFz、CMx、CMy、CMz，再附外形序号、结果项目、提取状态、提示，共31列。

## 来源与输出命名

- CL/CD/CS分别来自CLw.Totl.dat、CDw.Totl.dat、CSw.Totl.dat；原六分量来自对应CFx/CFy/CFz/CMx/CMy/CMz.Totl.dat。
- 九项均为原生无量纲总系数，保持符号和参考量；不转换成有量纲力/力矩。
- 默认全量输出：ROOT\results_analysis\MAX37B_DOE_BGparam_coefficients.xlsx。
- --first 10输出：ROOT\results_analysis\MAX37B_DOE_BGparam_前10外形_coefficients.xlsx，对应编号0～9。
- -o/--output优先，可指定其它xlsx。重复运行仅更新本脚本标识的同名文件；其它已有工作簿、源工况表和DOE不能被覆盖。

历史上没有_coefficients后缀的提取文件仍可保留；新的默认命名以上述规则为准。

## CMD使用

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DOE_DATA=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation"
set "DOE_ROOT=%DOE_DATA%\MAX37B_DOE_BGparam"
~~~

提取全部61个外形：

~~~cmd
"%DOE_PY%" -B -X utf8 "extract_cbaero_coefficients.py"
~~~

仅提取基准0，或前10个外形；按所需范围选一条：

~~~cmd
"%DOE_PY%" -B -X utf8 "extract_cbaero_coefficients.py" --first 1
"%DOE_PY%" -B -X utf8 "extract_cbaero_coefficients.py" --first 10
~~~

指定输出文件：

~~~cmd
"%DOE_PY%" -B -X utf8 "extract_cbaero_coefficients.py" --first 10 -o "%DOE_ROOT%\results_analysis\MAX37B_validation_coefficients.xlsx"
~~~

显式指定输入：

~~~cmd
"%DOE_PY%" -B -X utf8 "extract_cbaero_coefficients.py" --root "%DOE_ROOT%" --conditions "%DOE_DATA%\MAX37B计算工况.xlsx" --doe "%DOE_DATA%\MAX37B_DOE_BGparam.xlsx"
~~~

## 参数

| 参数 | 默认值与含义 |
|---|---|
| --root 目录 | 默认DOE批次根目录；不是单个H/Ma项目目录 |
| --conditions 路径 | 默认17列MAX37B计算工况.xlsx |
| --doe 路径 | 默认MAX37B_DOE_BGparam.xlsx |
| --first N | 从编号0起按数字排序取前N个外形；1～外形总数，默认全部 |
| -o / --output 路径 | 输出xlsx；可自动创建父目录 |
| -h / --help | 显示帮助 |

## alpha_trim口径

质量固定23373.610793 kg，g0=9.80665 m/s2。每个外形、每组高度/Ma及对应动压，使用自己的Sref计算：

~~~text
CL_required = mass * g0 / (q_kPa * 1000 * Sref)
~~~

只用β=0的CL–攻角曲线，在相邻攻角间分段线性插值求唯一交点。alpha_trim单位为度，同组全部攻角和侧滑角行填写同一值；各行CL仍是该行原生工况下的系数。

缺β=0、攻角点不足、所需升力未包住、多个交点或满足升力的平坦区间时，alpha_trim留空并写提示，不外推。九项系数有效时会保留系数。它是1g升力平衡攻角，没有联立力矩或求解舵偏。

## 关联、检查及状态

- DOE三参数唯一关联外形，并与DEF核对；按Ma、动压bar、攻角、侧滑角匹配DAT，不按文件行号拼接。
- 检查项目MSH与外形MSH逐字节一致，工况、参考量、输入时间及完成记录一致；不读取失败归档或DataBaseCases中的中间结果。
- 需要root\results_analysis\analysis_summary.json内的正常CBAERO记录，并重新检查原生输出。另检查CSw.Totl完整性及提取期间文件稳定性。
- 未完成、缺文件、NaN/Inf、重复工况、网格或参考量不一致时保留计划行，九项系数及alpha_trim留空并说明原因，不补零、不用Pres/Visc替代Totl。
- 保存后重读检查，再替换输出。提取汇总页列出来源、固定质量、alpha_trim覆盖及逐项目状态。
- 退出码0：九项系数全部提取；1：工作簿已保存但含未完成/无效项目；2：输入或保存失败。alpha_trim空值另外统计，退出码0不代表所有升力平衡点均可确定。
- 输出被Excel占用时，关闭对应工作簿再运行。已有结果的运行/输出检查通过不等于气动工程精度已验证。

依赖openpyxl及同目录的common、工况读取和批处理模块，并通过批处理模块复用DATA\CBAERO\extract_cbaero_coefficients.py的read_dat。不要将同名外部解析脚本误删或替换。

本入口保留历史零舵偏提取的固定质量口径。`calculate_alpha_trim(cases, values, mass_kg=...)` 已支持显式传入质量，供舵偏准备入口按当前质量重算；不会自动修改本入口的既有工作簿。当前33,949.75773706909 kg舵偏准备见对应README。

求解入口见 [batch_max37b_cbaero_README.md](batch_max37b_cbaero_README.md)，工况表见 [generate_max37b_conditions_README.md](generate_max37b_conditions_README.md)。
