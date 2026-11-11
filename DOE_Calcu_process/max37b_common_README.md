# max37b_common.py 使用说明

## 作用

这是共享模块，不是业务命令入口。它定义项目路径、表头和数值校验，核对DOE/DEF/网格，并按阶段更新任务说明。直接运行此文件不会生成DOE、网格或计算结果。

cas2msh、工况生成、CBAERO输入准备、批处理、系数提取和独立基准准备都依赖本模块，因此保留在同目录，不能当成无用脚本删除。

## 主要常量

| 名称 | 含义 |
|---|---|
| SCRIPT_DIR / PROJECT_DIR | 当前脚本目录及其上一级AeroCtrlStruc目录 |
| DATA_DIR | 兄弟项目ModelDesign\Aerodynamic_calculation目录 |
| DEFAULT_ROOT | DATA_DIR\MAX37B_DOE_BGparam |
| DEFAULT_DOE | DATA_DIR\MAX37B_DOE_BGparam.xlsx |
| MORPH_COLUMNS | m_wing_SF_deg、m_wing_HL、tail_deg |
| SOURCE_HEADERS | 原15列工况模板表头 |
| OUTPUT_HEADERS | 展开后17列标准工况表头 |

路径依赖项目目录布局，不宜将单个脚本复制到别处后期望仍能定位全部外部函数。

## 主要函数

| 函数 | 用途与约定 |
|---|---|
| number(value, label, positive=False) | 读取有限数值，拒绝布尔和NaN/Inf，可要求正数 |
| integer(value, label, allow_zero=False) | 默认正整数；显式allow_zero=True时允许编号0 |
| parameter_key(values) | 按12位有效数字组成三参数键，用于跨工作簿关联 |
| read_table(path, required) | 只读Sheet1，检查表头及有效数据，返回表头和记录字典列表 |
| read_shapes(doe_file, root) | 按DOE编号关联目录；必须包含零参数基准0；核对零舵偏、CAS/MSH/DEF、时间和DEF变形值 |
| reject_input_overwrite(output, sources) | 禁止输出覆盖原始输入或同一个文件 |
| record_stage(root, stage, lines) | 原子更新任务说明中的对应气动准备段，保留其它段；不写求解完成JSON |

## CMD下如何使用

通常只需运行调用它的业务脚本，无须单独操作。本节命令仅用于检查模块是否可导入，不生成文件。

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
"%DOE_PY%" -B -X utf8 -c "from max37b_common import DEFAULT_ROOT, DEFAULT_DOE; print(DEFAULT_ROOT); print(DEFAULT_DOE)"
~~~

只读查看DOE表头及记录数：

~~~cmd
"%DOE_PY%" -B -X utf8 -c "from max37b_common import read_table, DEFAULT_DOE; headers, rows = read_table(DEFAULT_DOE, ('序号',)); print(headers); print(len(rows))"
~~~

当前应显示默认项目路径和61条DOE记录。不要使用--help或--run操作本模块；它没有ArgumentParser或求解入口。

## 常见问题

- ModuleNotFoundError：先切到本目录，或检查完整项目布局和同目录共享文件是否齐全。
- 缺少编号0、三参数重复、DEF与DOE不一致：修复实际输入关联，不要放宽校验。
- MSH早于CAS：检查网格是否确由当前CAS生成，再决定是否重转。已有结果的输入时间关系由求解/提取模块进一步检查。
- 此模块只处理共同路径和校验，不负责大气计算、几何参考量、求解器调用或alpha_trim计算。

业务入口见 [工况生成](generate_max37b_conditions_README.md)、[输入准备](prepare_max37b_cbaero_README.md)、[批处理求解](batch_max37b_cbaero_README.md)及[系数提取](extract_cbaero_coefficients_README.md)。
