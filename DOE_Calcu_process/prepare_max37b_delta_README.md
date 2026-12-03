# prepare_max37b_delta.py 使用说明

根据原始 DOE、零舵偏工况和已提取的 CL 曲线，按指定质量重新计算升力平衡攻角，准备三种舵偏外形与 CBAERO 输入。几何不存在时运行 Sculptor，已存在且核对通过时复用；只检查时使用 `--check`。本脚本不启动 CBSETUP 或 CBAERO 求解。

## 生成范围与约定

原 DOE 编号 0～60，共 61 个外形。每个外形分别生成下列三种几何，三参数保持原 DOE 值。

| 子目录 | Delta_e (deg) | Delta_a (deg) | Sculptor 变形组 |
|---|---:|---:|---|
| `De_m15` | -15 | 0 | `Elev_deg=-15`，左右副翼均为 0 |
| `De_p15` | 15 | 0 | `Elev_deg=15`，左右副翼均为 0 |
| `Da_p10` | 0 | 10 | `Elev_deg=0`，`L_aileron_deg=10`，`R_aileron_deg=-10` |

左右副翼的 Sculptor 转轴均为 +Y，本批采用用户确认的左正右负差动定义。三种工况分别独立生成，不同时叠加升降舵与副翼偏转。

每个舵偏外形在五组高度/Ma 配对下各生成一个工况：Alpha 取同一原外形、同一高度/Ma 的 `alpha_trim`，Beta 固定为 0°。当前完整批次为 183 个舵偏外形、915 行工况、915 个单工况项目。

当前默认质量为 **33,949.75773706909 kg**，g=9.80665 m/s²。每个原外形、每组高度/Ma，以 β=0 的原始 CL–攻角曲线求 `q(Pa)*Sref*CL=mass*g` 的唯一交点；分段线性插值、不外推。源提取表的旧 `alpha_trim` 不沿用，也不改写源提取表。此处是零舵偏时的1g升力平衡攻角；舵偏后不重新配平，也不表示俯仰力矩已平衡。

参考面积、弦长和展长沿用对应零舵偏外形。当前统一 BASIC 质心为 `(16.378175338875263, 0.00003662496666125486, 0.3702059075705487)` m，写入新工况表 CG 列及 CBAERO 的 X_cg/Y_cg/Z_cg，故新求解力矩直接关于此点。质心不参与本次仅 L=mg 的攻角求根；没有联立俯仰力矩平衡。源零舵偏系数仍关于原点，与新结果比较力矩时须迁移到同一参考点。高度为位势高度；rho、声速和动压沿用并校验 US1976 原工况，kPa/100 转为 bar；MSH 坐标为米、scale=1。

质量与质心不改变这183个刚性舵偏几何，CAS/DEF/LOG/MSH核对一致后可复用；实际更新的是攻角、力矩参考点和915个项目输入。

旧 ±2°／2° 批次保存在同级 `MAX37B_DOE_BGparam_Delta_De2_Da2`；旧工况表为 `MAX37B计算工况_Delta_De2_Da2.xlsx`。当前默认根目录和工况表对应升降舵±15°、差动副翼+10°，不复用旧舵偏的求解结果。

## 输入与输出

默认数据目录：`E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation`。

| 输入 | 用途 |
|---|---|
| `MAX37B_DOE_BGparam.xlsx` | 编号及三个变构参数，包含编号0基准 |
| `MAX37B_DOE_BGparam` | 原零舵偏 CAS/MSH/DEF；各 Ma 项目的主控设置 |
| `MAX37B计算工况.xlsx` | 17列原始工况、参考量及大气状态 |
| `MAX37B_DOE_BGparam\results_analysis\MAX37B_DOE_BGparam_coefficients.xlsx` | alpha_trim、CL、外形编号及提取状态 |
| `MAX37B_sculptor_param.xlsx` | 变形组名称与范围 |
| `sculptor\MA37B_Base` | 每个算例重新加载的原始 Sculptor 工程 |
| `CBAERO\Batch_test\test_1\test_1.stp` 及同名 MSH、配套文本/标签 | 同拓扑面元设置；不复制测试案例的计算结果 |

默认工况表为 `MAX37B计算工况_Delta.xlsx`，仍为 17 列；序号从0连续，`Alpha (deg)` 填源 `alpha_trim`。三参数、Delta_e 和 Delta_a 联合区分几何。

输出目录示例：

~~~text
MAX37B_DOE_BGparam_Delta\
  Sculptor_source\                         共用原始工程一份
  MAX37B_DOE_BGparam_0\
    De_m15\
      MAX37B_DOE_BGparam_0_De_m15.bat
      MAX37B_DOE_BGparam_0_De_m15.cas
      MAX37B_DOE_BGparam_0_De_m15.def
      MAX37B_DOE_BGparam_0_De_m15.log
      MAX37B_DOE_BGparam_0_De_m15.msh
      CBAERO\H10km_Ma0p6\
        MAX37B_DOE_BGparam_0_De_m15_H10km_Ma0p6.cbaero
        MAX37B_DOE_BGparam_0_De_m15_H10km_Ma0p6.msh
        同名 STP/OPT 及其它文本配置、TaggedRegions
    De_p15\...
    Da_p10\...
  MAX37B_DOE_BGparam_1\...
  ...
  MAX37B_DOE_BGparam_60\...
  run_cbaero_batch.bat
  任务说明.txt
  results_analysis\analysis_summary.json
  results_analysis\文件说明.txt
~~~

每个项目只有一个 Ma、一个动压、一个攻角及0侧滑，不额外展开交叉组合。几何中已实际偏转舵面，主控中的 `Control Surfaces=0` 沿用原定义，不再次施加舵偏。

## Windows CMD 用法

打开 CMD，先设置本窗口变量：

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DELTA_ROOT=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam_Delta"
set "SETUP_STP=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\CBAERO\Batch_test\test_1\test_1.stp"
~~~

先检查来源、配平攻角及既有 DEF/BAT/工况表冲突，不写文件、不启动程序：

~~~cmd
"%DOE_PY%" -B -X utf8 prepare_max37b_delta.py --check
~~~

实际生成几何、工况、CBAERO 主控/MSH、文本配置和启动 BAT：

~~~cmd
"%DOE_PY%" -B -X utf8 prepare_max37b_delta.py
~~~

此命令调用本机已安装的 Sculptor，需要有效许可证。可以在当前 CMD 中指定有效的许可证服务器地址，再运行上面命令，例如将下列 `port@server` 替换为实际地址：

~~~cmd
set "optimalsol_LICENSE=port@server"
~~~

准备完成后，手动启动求解：

~~~cmd
call "%DELTA_ROOT%\run_cbaero_batch.bat"
~~~

启动 BAT 使用既有 `batch_max37b_cbaero.py`，串行处理本 Delta 根目录，按原 `auto` 规则选择运行方式，并通过 `--resume` 重新验收已完成项目。首个失败即停；失败现场不会自动覆盖。

求解前，也可以单独检查已经生成的全部项目：

~~~cmd
"%DOE_PY%" -B -X utf8 batch_max37b_cbaero.py --root "%DELTA_ROOT%" --setup-template "%SETUP_STP%" --resume
~~~

## 命令行参数

| 参数 | 默认及含义 |
|---|---|
| `-h` / `--help` | 显示帮助 |
| `--check` | 只读来源及预先可核对的冲突，不生成几何、不写输出 |
| `--root` | `MAX37B_DOE_BGparam_Delta`，必须与来源根目录分开且不能互相包含 |
| `--source-root` | `MAX37B_DOE_BGparam`，零舵偏来源根目录 |
| `--doe` | `MAX37B_DOE_BGparam.xlsx` |
| `--conditions` | `MAX37B计算工况.xlsx`，此处是17列总表 |
| `--coefficients` | 全外形提取表，需包含全部原工况和有效 alpha_trim |
| `--output` | `MAX37B计算工况_Delta.xlsx`，父目录必须存在 |
| `--setup-template` | 现有 `test_1.stp`，需保留同名MSH及其配套设置文件 |
| `--mass-kg` | 默认33949.75773706909 kg；按此质量重新求1g升力平衡攻角 |
| `--cg X Y Z` | 默认上述BASIC质心，单位m；直接作为新项目力矩参考点 |
| `--sculptor-exe` | 可显式指定 Sculptor.exe，默认沿用已有程序定位逻辑 |
| `--timeout` | 单个 Sculptor 算例超时秒数，默认600 |

工作簿导出使用当前电脑 Codex 附带的 Node/Artifact Tool；Python 负责现有项目数据读取、配平核对、几何及项目准备。Python 依赖沿用本目录环境；无需重新安装或修改项目包。临时构建器、JSON、转换校验网格及导出检查副本自动清理。

## 重复运行与异常处理

- 相同 DEF/BAT、CAS、MSH、工况表及项目输入复用；重复转换在临时目录完成，正式 MSH 不会因复核而更新时间。
- `results_analysis\delta_preparation.json` 记录实际质量、质心、攻角定义和准备状态。后续舵偏提取器按该记录重算核对，避免错误使用旧质量的alpha_trim。
- 2026-11-13质量更新前的±15°/+10°已完成批次保存在同级 `MAX37B_DOE_BGparam_Delta_mass23373p610793kg`，旧工况表也移入该历史目录。当前根目录只包含新质量的915个项目；历史结果不会被当前BAT扫描。
- 不同的已有输入停止并明确指出路径，不修改零舵偏项目、原始 Excel、原始 Sculptor 工程或历史结果。
- 提取状态异常、alpha_trim 缺失/不一致、原 CL 无唯一升力平衡点、外形或工况错配均停止。
- Sculptor 返回错误、许可证不可用、超时、缺少原生完成日志或 CAS 节点数不符均停止，不进入下游准备。
- 已有 CAS 必须有配套 DEF 和原生完成日志；已有失败日志但无 CAS 时保留现场并停止。排查后只能清理确认属于本次失败的输出，再重试；不要删除来源工程或旧计算结果。
- MSH 必须与设置模板的节点/三角形数量、连接顺序、属性完全一致，并确认目标舵面有非零位移。
- 项目目录中已有不同输入或无完成记录的求解结果时，由既有准备/批处理器停止提示，不自动覆盖。

退出码0表示准备完成（或只读检查通过），1表示准备失败。只有手动运行求解 BAT 后，各项目经原生结束、日志、工况组合和有限数据检查，才会出现 `OUTPUT_CHECKS_PASSED`；准备状态 `PREPARED_NOT_RUN` 不表示求解已完成。
