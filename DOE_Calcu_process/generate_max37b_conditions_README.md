# generate_max37b_conditions.py 使用说明

## 作用

把外形、飞行点、攻角及侧滑角组合展开为17列工况总表。当前编号0～60共61个外形，每外形93工况，总计5673行；全局工况序号0～5672。

不启动Sculptor或CBAERO。参数表、DEF和MSH先核对一致，再标注工况。

## 输入、输出与物理口径

默认数据目录：E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation。

| 输入 | 要求 |
|---|---|
| MAX37B_DOE_BGparam.xlsx | 编号0基准三参数全0；其余外形参数唯一、零舵偏 |
| MAX37B_DOE_BGparam各外形目录 | 同名CAS/MSH/DEF齐全；MSH不早于CAS；DEF参数与DOE一致 |
| MAX37B工况信息.xlsx | H(Km)、Ma、alpha(deg)、beta(deg)；角度列表用逗号分隔 |
| MAX37B气动力计算工况模板.xlsx | 原15列表头及格式模板 |

输出 MAX37B计算工况.xlsx。把模板x1替换为三个变构参数，声速列为a (m/s)，共17列。

- H为位势高度，H×1000直接送入项目US1976函数。
- V=Ma×a，q(kPa)=rho×V²/2000。
- 每个外形单独从主翼分区6、7、9、10、11、13的XY投影计算Sref、Cref、Bref，单位m2/m/m。
- CG=(0,0,0)仅为统一力矩参考点，不是真实质量质心；当前工况是零舵偏。

依赖openpyxl、numpy、scipy、shapely、max37b_common.py及项目Nastran/project_io中的现有函数。

## CMD使用

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DOE_DATA=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation"
~~~

生成或更新默认工况表：

~~~cmd
"%DOE_PY%" -B -X utf8 "generate_max37b_conditions.py"
~~~

另存到指定文件，便于核对：

~~~cmd
"%DOE_PY%" -B -X utf8 "generate_max37b_conditions.py" --output "%DOE_DATA%\MAX37B计算工况_重建.xlsx"
~~~

显式指定输入：

~~~cmd
"%DOE_PY%" -B -X utf8 "generate_max37b_conditions.py" --root "%DOE_DATA%\MAX37B_DOE_BGparam" --doe "%DOE_DATA%\MAX37B_DOE_BGparam.xlsx" --conditions "%DOE_DATA%\MAX37B工况信息.xlsx" --template "%DOE_DATA%\MAX37B气动力计算工况模板.xlsx" --output "%DOE_DATA%\MAX37B计算工况.xlsx"
~~~

## 参数

| 参数 | 含义 |
|---|---|
| --root 目录 | 外形根目录；目录名用于构造各外形的文件主名 |
| --doe 路径 | DOE参数表 |
| --conditions 路径 | 五组飞行点信息表，不是展开后的工况总表 |
| --template 路径 | 原15列工况模板 |
| --output 路径 | 输出xlsx；父目录须存在，不得覆盖DOE、飞行点表或模板 |
| -h / --help | 仅显示帮助 |

## 成功判断与常见问题

- 默认输出5673条数据、17列，序号0～5672；日志逐外形报告参考量与数量。
- 默认输出会更新已有派生工况表；输入表及网格只读。
- 缺MSH、MSH早于CAS、DOE与DEF不一致、缺主翼分区、非法飞行点或模板表头错误时停止，退出码1；成功返回0。
- 同一高度/Ma重复行被拒绝；角度列表排序去重后形成完整组合。
- 工况生成成功只是输入准备，尚未表示气动力求解完成。

下一阶段见 [prepare_max37b_cbaero_README.md](prepare_max37b_cbaero_README.md)；已有求解结果需要提取时，见 [extract_cbaero_coefficients_README.md](extract_cbaero_coefficients_README.md)。
