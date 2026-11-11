# cas2msh.py 使用说明

## 作用

从Fluent ASCII CAS中提取壁面三角形，清除退化/重复面、整理法向，输出CBAERO原生MSH。保留Fluent壁面分区编号；不导出体单元或内部流体面。

默认坐标比例0.001，即CAS毫米转MSH米。默认递归查找批次根目录内的全部CAS，包括编号0；目前对应61个外形。

## 输入、输出与依赖

- 输入必须为Fluent ASCII CAS，不支持二进制CAS或HDF5 CAS。
- 默认根目录：E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam。
- 默认MSH与CAS同目录、同主文件名；显式 --output-dir 时输出到指定目录。
- 依赖numpy、同目录max37b_common.py，以及项目实际位置 ModelDesign\MorphingAircraftMesh\stl2msh.py 中的orient_faces。

重要：转换器会更新已有同名MSH。即使内容相同，重写后的输入时间也可能晚于已有求解日志，导致CBAERO拒绝复用旧结果。已有MSH及结果完整时，跳过本阶段；需要重建时选择明确的CAS范围。

## CMD使用

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DOE_ROOT=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam"
~~~

只转换基准0：

~~~cmd
"%DOE_PY%" -B -X utf8 "cas2msh.py" "%DOE_ROOT%\MAX37B_DOE_BGparam_0\MAX37B_DOE_BGparam_0.cas"
~~~

只转换编号1目录中的CAS：

~~~cmd
"%DOE_PY%" -B -X utf8 "cas2msh.py" "%DOE_ROOT%\MAX37B_DOE_BGparam_1"
~~~

在需要全量重建MSH时，递归转换默认根目录：

~~~cmd
"%DOE_PY%" -B -X utf8 "cas2msh.py"
~~~

将某一个CAS转换到另一个输出目录：

~~~cmd
"%DOE_PY%" -B -X utf8 "cas2msh.py" "%DOE_ROOT%\MAX37B_DOE_BGparam_0\MAX37B_DOE_BGparam_0.cas" --output-dir "E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\msh_export" --scale 0.001
~~~

## 参数

| 参数 | 默认值与含义 |
|---|---|
| inputs | 可省略；一个或多个CAS文件/递归目录，扩展名大小写不限 |
| -o / --output-dir 目录 | 默认各CAS原目录；指定后统一输出到该目录 |
| --scale 数值 | 默认0.001，必须为正的有限数值 |
| -h / --help | 仅显示帮助 |

多个来源含相同主文件名时，不能集中输出到一个目录，否则会冲突。

## 成功判断与限制

- 日志打印节点数、三角形数、坐标范围、分区及封闭性/法向统计，并检查MSH记录数、索引、有限坐标及分区。
- 非封闭或非流形时会打印警告，转换并不会因此自动停止。MSH写入成功不等于网格工程质量已通过。
- 先写临时文件并验证，完成后替换输出；异常清理临时文件。原CAS只读。
- 退出码0表示全部转换成功，1表示有单文件转换失败，2表示输入参数或输入发现失败；单文件失败后仍会尝试其它输入。

下一阶段见 [generate_max37b_conditions_README.md](generate_max37b_conditions_README.md)；只准备基准0可选 [prepare_ma37b_base_cbaero_README.md](prepare_ma37b_base_cbaero_README.md)，该入口会在临时目录核对转换结果并保留相同的正式MSH。
