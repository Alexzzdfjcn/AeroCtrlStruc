# batch_sculptor_doe.py 使用说明

## 作用

读取DOE及变形组，生成各外形的DEF/BAT，调用Sculptor输出CAS并整理文件。每个变构算例重新加载基准，不累积上一算例的变形。

编号0直接复用原始基准CAS，不执行变形。编号1起才需要Sculptor生成新外形。

注意：直接运行本脚本即进入执行流程；只检查必须带 --dry-run。本次文档整理没有执行Sculptor。

## 输入、输出与依赖

默认数据目录为 E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation。

- 输入：MAX37B_DOE_BGparam.xlsx、MAX37B_sculptor_param.xlsx，以及原始来源工程 sculptor\MA37B_Base。
- 来源工程需有同名MDF、DEF、BAT、CAS、VOL等文件；MDF/DEF/BAT各恰好一个。来源目录只读，须位于DOE工作目录之外。
- 输出根目录由DOE文件名去掉扩展名得到，默认MAX37B_DOE_BGparam。
- 编号0目录保存共用基准工程及0号DEF/BAT/CAS/LOG；其它外形保存同名BAT/CAS/DEF/LOG，并保留已有同名MSH及CBAERO目录。
- 根部analysis_summary.json记录Sculptor完成状态；它与results_analysis下的CBAERO完成记录用途不同。

依赖Windows、openpyxl、Sculptor及已配置的许可证。默认后备程序为 D:\Program Files\Optimal Solutions Software\Sculptor-3.8\Sculptor.exe。

## CMD使用

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
~~~

先检查全部61个外形，不启动软件、不写批次文件：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_sculptor_doe.py" --dry-run
~~~

仅检查编号0和编号1：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_sculptor_doe.py" --cases 0 1 --dry-run
~~~

需要实际生成或核对复用几何时执行：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_sculptor_doe.py"
~~~

只处理指定外形，或显式指定软件路径：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_sculptor_doe.py" --cases 0
"%DOE_PY%" -B -X utf8 "batch_sculptor_doe.py" --cases 1 2 --sculptor-exe "D:\Program Files\Optimal Solutions Software\Sculptor-3.8\Sculptor.exe" --timeout 600
~~~

上述两个处理示例是不同任务，按实际需求选择，不必依次重复执行。

## 参数

| 参数 | 默认值与含义 |
|---|---|
| --doe 路径 | DOE工作簿；包含编号0，文件主名只允许英文字母、数字、点、下划线和连字符 |
| --groups 路径 | 变形组名称及范围表 |
| --base-dir 目录 | sculptor\MA37B_Base原始工程，不是工作目录中的编号0副本 |
| --sculptor-exe 路径 | 可选；也检查SCULPTOR_EXE、PATH和来源BAT中的实际安装路径 |
| --cases 序号列表 | 只处理列出的DOE编号；0表示基准，默认全部 |
| --timeout 秒 | 默认600，正的有限值；单个新算例超时限制 |
| --dry-run | 仅检查；软件路径仍须能够定位 |
| -h / --help | 仅显示帮助 |

## 结果判断与重复运行

- 新算例检查进程退出及CAS节点头/节点数；COMPLETED/REUSED不代表CFD网格质量已验收。
- 已完成目录需有对应完成记录，且DEF与基准输入一致，才能复用；已有目录没有记录、输入不同或CAS异常时停止，保留现场。
- 编号0允许采用零参数原始基准；其余变构样本仍按范围和左右对称性校验。
- 首个失败停止后续算例。正常结束退出码0，普通错误1，执行中断可能返回130。
- 不要通过删除历史结果或改完成记录来跳过输入不一致检查。

下一阶段见 [cas2msh_README.md](cas2msh_README.md)；参数表生成见 [generate_max37b_doe_README.md](generate_max37b_doe_README.md)。
