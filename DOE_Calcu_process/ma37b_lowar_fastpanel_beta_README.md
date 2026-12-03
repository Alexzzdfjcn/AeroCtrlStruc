# Ma0.6 Low AR基准与Fast Panel侧滑增量

本入口读取保留的旧基准数据库，按Low AR的β=0升力曲线和既有统一质量求各构型1g升力平衡参考攻角。在该攻角、原有动压/参考量/力矩参考点下，Fast Panel仅求β=0°和+5°；负侧滑按用户左右对称假设延拓。参考攻角没有联立俯仰力矩求舵偏。

固定任务目录为`E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MA37B_Base_FastPanel_Beta_Ma0p6`。原始来源`LowAR_baseline.xlsx`是首次执行前保存的旧工作簿，作为必要输入保留；其中只有Ma0.6低速分支称为Low AR，其它Ma沿用各自原方法。61个编号子目录存放各自原生输入、日志、ADB和系数。各算例使用原表面MSH，并将用户参考Fast Panel设置中的尾迹条带锚点移动到目标外形同拓扑表面节点，保持+X尾迹、原边/三角形及插值权重。

Windows CMD：

```cmd
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process\ma37b_lowar_fastpanel_beta.py" --run
```

`--run`仅在任务尚未准备时创建输入，先完成0号先导验收，再最多8个独立原生进程计算其余构型；已有完整且重新验收通过的结果复用。原生检查包括正常退出、结束标记、无stackdump、24类Pres/Visc/Totl系数完整有限，以及两工况ADB长度和表面压力检查。`--prepare-only`只准备，不求解或更新最终工作簿。默认不带上述两个参数时只后处理；也可用`--root`选择此流程的其它独立任务目录。

主输出仍为父目录`MA37B_Base_AeroCoefficients.xlsx`，保留原七个工作表。源表中的纵向、舵效、参考状态、其它Ma和原始查表数值保留。Ma0.6模型页只补充三个侧滑参数，FRD轴系下：

- `CY_beta=(CFy_5-CFy_0)/rad(5)`。
- `Cl_beta=-(CMx_5-CMx_0)/rad(5)`。
- `Cn_beta=-(CMz_5-CMz_0)/rad(5)`。

静态导数页在各自参考攻角叠加上述三个机体系增量，CFx/CFz/CMy保持Low AR，风轴CL/CD/CS由同一力矢量转换；攻角项保留。原始查表页保持来源证据，不代表已经生成全攻角混合查表。差分原值和每rad导数见`results_analysis/beta_derivatives.csv`，原生状态见`analysis_summary.json`。

原`run_Base_AeroCoef.bat`检测到本任务配置后走组合后处理分支，不启动求解器。导出使用Artifact Tool，保留原格式，完整回读后原子替换；内容一致时不重写，当前目标存在其它改动时停止。Low AR负阻力保留；Fast Panel沿用用户参考尾迹拓扑；本轮未进行负β、步长、网格或Fluent独立精度验证，5°单侧割线不等同于已验证的β=0微分极限。

本轮及所沿用的用户参考算例均出现Trefftz远场CL/CD为NaN；这两个诊断量未进入组合模型。所需表面积分六分量、24类系数表及ADB表面压力完整有限，原生正常退出；上述输出检查与独立工程精度验证分别记录。
