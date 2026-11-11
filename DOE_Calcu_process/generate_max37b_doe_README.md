# generate_max37b_doe.py 使用说明

## 作用与运行位置

生成三变量拉丁超立方 DOE 参数表。编号0是三个变构参数全为0的基准；默认另外生成编号1～60的变构样本，共61行。左右两侧使用相同参数，升降舵与副翼取0。

本脚本只读写Excel，不调用Sculptor或CBAERO。已有模型及结果齐全时，不必为提取系数重新生成DOE。

## 输入与输出

默认数据目录为 E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation。

| 文件 | 用途 |
|---|---|
| MAX37B_sculptor_param.xlsx | 读取左右变形组的min/max；左右范围须一致，舵偏范围须包含0 |
| MAX37B_DOE_template.xlsx | 6列表头及格式模板 |
| MAX37B_DOE_BGparam.xlsx | 派生输出；再次运行会更新此文件 |

输出列依次为：序号、m_wing_SF_deg、m_wing_HL、tail_deg、Elev_deg、aileron_deg。m_wing_HL保持参数表原始数值及单位，不转换为角度。编号0是附加基准，不参与60点的分层抽样。

## CMD使用

先在Windows命令提示符CMD中执行：

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
~~~

生成默认DOE：

~~~cmd
"%DOE_PY%" -B -X utf8 "generate_max37b_doe.py" --samples 60 --seed 42
~~~

生成另一份参数表，避免更新当前使用的DOE：

~~~cmd
"%DOE_PY%" -B -X utf8 "generate_max37b_doe.py" --samples 60 --seed 42 --output "E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam_new.xlsx"
~~~

查看参数：

~~~cmd
"%DOE_PY%" -B -X utf8 "generate_max37b_doe.py" --help
~~~

## 参数

| 参数 | 默认值与含义 |
|---|---|
| --samples 整数 | 60；不含编号0的变构样本数，允许1～1048574 |
| --seed 整数 | 42；固定输入、样本数及种子可复现抽样 |
| --param-file 路径 | 参数范围表 |
| --template 路径 | DOE模板 |
| --output 路径 | 输出xlsx；父目录必须存在，不得与范围表或模板相同 |

## 成功判断与常见问题

- 默认成功时输出61条数据，序号0～60；退出码0。输入或保存失败返回1。
- 缺文件、表头错误、左右范围不一致、重复参数、非法范围会明确报错。
- 输出被Excel占用时，关闭对应工作簿后再运行。
- 更改DOE中的已有参数后，旧DEF、网格和结果不再自动视为对应数据。新设计从下游几何阶段重新准备。

依赖openpyxl。下一阶段见 [batch_sculptor_doe_README.md](batch_sculptor_doe_README.md)；全流程见 [脚本关系与数据流](DOE_Calcu_process_脚本关系梳理.md)。
