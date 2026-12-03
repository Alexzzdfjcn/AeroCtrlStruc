# build_max37b_aero_coefficients.py 使用说明

结合零舵偏与舵偏提取表，按当前舵偏批次的质量和BASIC质心，输出刚性六自由度定常线性模型所需的15个参数、参考点、静态/舵效差分及源查表。不启动求解器或飞行仿真。

## 基准构型DOE专用入口

`MA37B_DOE_Base` / `MA37B_DOE_Base_Delta` 使用 `Lhead、Hbody、Wbody` 三个参数，质量/质心和文件关联读取本批workflow_config.json。不要用默认原变构BAT处理本批数据；直接运行新入口：

~~~cmd
call "E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\run_Base_AeroCoef.bat" --no-pause
~~~

该BAT依次校验并提取两批原生结果，再以 `--base-workflow` 汇总，输出 `MA37B_Base_AeroCoefficients.xlsx`，状态写入 `results_analysis\ma37b_base_aero_summary.json`。原 `run_AeroCoef.bat`、`MAX37B_AeroCoefficients.xlsx` 及其汇总说明保留原用途。两种模式沿用相同的系数/导数计算函数，参数列、来源配置、工作簿标识和状态说明分开；基准模式拒绝将原变构工作簿作为输出。

## Windows CMD 用法

一键入口可双击，也可从任意CMD工作目录运行：

~~~cmd
call "E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\run_AeroCoef.bat"
~~~

自动执行时加 --no-pause，完成后不等待按键。BAT调用本脚本并使用 --replace-managed，保留旧表后更新。

直接运行Python，默认不覆盖已有不同内容；显式允许更新本工具输出时加 --replace-managed：

~~~cmd
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process\build_max37b_aero_coefficients.py" --replace-managed
~~~

可用 --zero、--delta、--doe、--zero-root、--zero-conditions、--delta-conditions 指定输入，-o指定其它xlsx输出。--help显示全部参数。

## 输入与口径

默认数据目录：E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation。

- MAX37B_DOE_BGparam\results_analysis\MAX37B_DOE_BGparam_coefficients.xlsx：5673行零舵偏原生系数，源力矩关于原点，源alpha_trim仍为旧质量的历史值。
- MAX37B_DOE_BGparam_Delta\results_analysis\MAX37B_DOE_BGparam_Delta_coefficients.xlsx：915行新舵偏提取数据，需全部“已提取”。
- 舵偏根目录的results_analysis\delta_preparation.json：读取实际质量、BASIC质心；当前为33949.75773706909 kg和(16.378175338875263, 0.00003662496666125486, 0.3702059075705487) m。
- 原始DOE、零舵偏/舵偏工况表以及零舵偏外形DEF/MSH，用于核对外形和工况。

按准备记录质量从原CL曲线重算β=0、零舵偏、L=mg的唯一攻角，不沿用旧alpha_trim、不外推。将零舵偏力矩及导数迁移到新质心；舵偏力矩已关于该点，不重复迁移。各源Excel和原生结果均不修改。

## 输出接口

默认输出：数据目录的MAX37B_AeroCoefficients.xlsx。

| 工作表 | 用途 |
|---|---|
| 模型系数 | 61外形×5高度/Ma，共305行；外形参数、当前攻角/质量/质心/参考量及15项模型参数，另有适用状态和质量提示 |
| 参考点系数 | 305行；风轴/FRD九系数、SI工况、力及关于当前质心的力矩、升力平衡残差，保留原始横侧向偏置 |
| 静态导数 | 2745行；每rad攻角斜率、插值区间、β=0→2°单侧差分，力矩已迁移到当前质心 |
| 舵效差分 | 2745行；零/升降舵±15°/副翼+10°系数、每rad一阶差分及每rad²升降舵二阶项 |
| 零舵偏查表 | 5673行；原31列保持来源含义，追加关于当前质心的FRD六系数、目标参考点及提示 |
| 舵偏查表 | 915行；同上，新舵偏力矩不重复迁移 |
| 数据说明 | 单位、公式、来源与当前数据限制 |

模型参数列为：

~~~text
CX0, CX_alpha, CX_delta_e
CZ0, CZ_alpha, CZ_delta_e
Cm0, Cm_alpha, Cm_delta_e
CY_beta, CY_delta_a
Cl_beta, Cl_delta_a
Cn_beta, Cn_delta_a
~~~

按下列局部表达式使用，角度均为rad，下标0为当前alpha_trim、零舵偏处的值：

~~~text
CX = CX0 + CX_alpha*(alpha-alpha_trim) + CX_delta_e*delta_e
CZ = CZ0 + CZ_alpha*(alpha-alpha_trim) + CZ_delta_e*delta_e
Cm = Cm0 + Cm_alpha*(alpha-alpha_trim) + Cm_delta_e*delta_e
CY = CY_beta*beta + CY_delta_a*delta_a
Cl = Cl_beta*beta + Cl_delta_a*delta_a
Cn = Cn_beta*beta + Cn_delta_a*delta_a
~~~

横侧向按用户左右对称假设，先减去零输入偏置，再采用奇对称增量。原始偏置保留在参考点/差分页，不改写原生系数。该假设无需补负向副翼/侧滑样本，但一个正向舵偏点不验证整个区间的线性精度。

## 轴系和力矩参考点

网格基本系A：X向尾、Y向右、Z向上；机体系B为前/右/下FRD：

~~~text
S = diag(-1,1,-1)
[CX,CY,CZ] = [-CFx,CFy,-CFz]
[Cl,Cm,Cn] = [-CMx,CMy,-CMz]          # 尚未迁移时
r_B = S*(r_source,A-r_target,A)
C_M,target = C_M,source + diag(Bref,Cref,Bref)^(-1)*cross(r_B,C_F,B)
F_B = q_Pa*Sref*[CX,CY,CZ]
M_CG,B = q_Pa*Sref*diag(Bref,Cref,Bref)*[Cl,Cm,Cn]
~~~

同式用于各导数；先统一力矩参考点，再计算舵效增量。当前汇总FRD力矩已关于指定质心，不得再次进行原点到质心的迁移。原31列CG仍代表源数据参考点；追加的Xref_A/Yref_A/Zref_A是汇总FRD力矩目标参考点。

现有matlab/rigid6dof读取器要求原点力矩并有断言/迁移逻辑，本任务未修改它。后续接入新表时必须核对该接口，不能重复迁移或绕过断言。

## 检查与重复运行

- 核对表头、源工况序号、DOE三参数/DEF、参考量、完整攻角/侧滑组合、三种舵偏、新质量重算攻角及质心，缺失或混用时停止。
- 当前Ma=0.6原生CFy/CMx/CMz在不同β下相同，模型页三个β参数留空并标记待复核；静态导数页保留原差分。不能将方法无响应当作可信物理零值。
- 负CD保留并提示；±15°升降舵是宽区间差分，+10°副翼是单侧差分。输出不代表工程精度或完整力矩配平通过。
- 用户模型不含方向舵/动导数，本表不将其列为缺项。
- 输出一致时复用且不改Excel时间。--replace-managed仅更新“数据说明”含本工具标识的工作簿；先临时导出和全量回读，再将旧表保存到results_analysis\MAX37B_AeroCoefficients_previous.xlsx，随后原子替换。历史位置已存在不同内容时停止，不覆盖。
- Excel占用输出时需关闭后再运行；原始输入受保护。临时构建器/JSON/XLSX/旁车自动清理，Python使用-B。
- results_analysis\max37b_aero_summary.json记录实际质量/质心、覆盖与限制；文件说明和任务说明只更新本阶段，CBAERO完成记录不变。
- 返回码0表示导出/复用成功，2表示失败；0不代表Ma=0.6侧滑问题已解决。

依赖现有模块、只读openpyxl及本机bundled Node/Artifact Tool导出环境，不安装或修改项目依赖。
