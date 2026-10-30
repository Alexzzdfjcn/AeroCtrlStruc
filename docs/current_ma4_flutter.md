# 当前原结构Ma=4线性颤振速度搜索

版本说明：本页及既有SOL145结果采用壳厚修订前约33.871 t结构。
新的壳厚修订结构见[shell_thickness_revision.md](shell_thickness_revision.md)，
本次未对新厚度模型重算颤振。密度0.01801 kg/m³对应本项目确认的30 km工况；速度仍为固定Mach参数扫描。

配置为`project_config_sol145_current_ma4.json`，独立入口为`sol145_current_flutter`，
固定输出到`output/MA37_current_Ma4_sol145`。它在通用结构生成与清理前分派，
不进入旧79 t／Ma=0.6颤振或自动刚度敏感性流程。

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_sol145_current_ma4.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_sol145_current_ma4.json --run
```

第一条只读取、核对来源并准备单点输入，状态为PREPARED_NOT_RUN；第二条才运行必要SOL145。
缺失或不一致的来源会停止，不补算SOL103、SOL144、CBTPS或CBAERO。

## 固定物理口径

采用当前1g参考修正版的实际未变形`structure.bdf`，保持蒙皮、RBE3连接、材料、厚度、截面和质量。
只继承材料结构，不继承SOL144的平均参考MPC、SPC及SUPORT，也不加入机械夹持。
质量约33870.5283 kg；六阶刚体及44阶弹性模态全部保留。既有真实SOL103来源用于质量和物理基底校核，
SOL145内部的模态提取仍正常执行，不把读取OP2当作MSC求解器重启动。

动态气动采用原7296个CAERO1 box及SPLINE，固定Ma=4、密度0.01801 kg/m³。
使用ZONA51非定常升力面气动力，忽略机身非定常气动力及厚度效应。
不引入1g配平的预变形、预应力或舵偏，不读取CBAERO定常压力和SOL144刚性数据库作为非定常算子。
结构阻尼为零，PK使用TCUB、EPS=1e-5。全部速度是固定Mach参数速度，不是同一大气状态下的加速航迹。

## 搜索与结果

先在参考动压13406.99941 Pa对应的参数速度1220.1800966 m/s进行原生单点检查。
通过后扫描300～2500 m/s，步长100 m/s，并保留参考点；无可信候选时依次扩展至4000及6000 m/s。
歧义分支增加中间点；候选按同一物理分支细化，速度括区相对宽度不超过0.5%。
约化频率表按实际模态、弦长及速度覆盖，MKAERO1使用严格正频率并修正原生缓存整数键的精度。
低频点覆盖近零运动；零频率实根另列，不将零值写入MKAERO1。
出界时只补充所需频率，不改变气动网格或PK容差。

原生F06增长率、g、频率、复模态坐标和OP2物理振型共同用于识别。
近重模态不凭原生编号强行延续；纯刚体相关实根、静态实根失稳及近零波动单独列出。
有弹性参与的刚弹耦合振荡候选保留，不只筛选几乎纯弹性的模态，也不以1%参与率作物理排除阈值。
临界OP2需要显示超出重构精度的弹性平移；坐标小到不能归因的过零保留为未解决，不当作稳定证据。
到6000 m/s仍未检出可信过零时，只报告已检查区间；不会外推一个临界速度。

原生文件直接位于`pilot`、`speed_scan`、`extension_4000`、`extension_6000`及实际需要的
`matching_v_*`／`refine_v_*`／`neutral_v_*`／`critical_v_*`目录。
结构与动态气动各在父级保留一份INCLUDE。再次运行更新相同算例文件，其他历史子目录标为本次未参与。
相同输入保留原输入时间；只有原生正常结束、所有结果与OP4时间关系有效，且重新读取后通过本次全部检查，
才记录为复用。失败或不一致的原生数据不会因文件存在而通过。

综合阅读顺序为`results_analysis/analysis_summary.json`、`flutter_report.md`、V-g／V-f及根轨迹图。
`flutter_roots.csv`保留原生根和分支身份，`flutter_critical.csv`列候选速度、动压、频率及括区，
`velocity_refinement.csv`给出细化过程，`critical_modal_participation.csv`给出原生模态参与率。
存在已发布候选时，GUI加载摘要`final_directory`中的`main_sol145.bdf`及`main_sol145.op2`，选择原生复特征向量。
振型是归一化位移，不是实际振幅；没有通过验收的候选时不发布临界速度或临界振型路径。

没有候选时，`final_case`／`final_directory`仅指搜索汇总末段，该段只输出模态坐标，不请求GRID物理复振型。
参考单点的`pilot/main_sol145.bdf`与`pilot/main_sol145.op2`可用于GUI检查已核对的物理复振型，不能称为临界振型。
报告同时保留全部振荡正增长及下限已有增长的分支；弹性参与小不等于可忽略，也不以无过零推断速度下界。

本次模态数量、网格与容差复核均为NOT_RUN。7296静配平网格证据不自动代表非定常颤振网格已收敛。
结果明确限定于当前44阶弹性模态截断和线性升力面气动模型；不替换既有1g最终采用任务。

2026-10-18本轮完成四个原生SOL145任务、59个不同速度点，覆盖300～6000 m/s；原生数值状态PASS。
未检出可发布的振荡颤振过零，但存在从搜索下限起正增长的低频刚体主导振荡及正实根。
44条弹性主导分支没有出现正增长；这不能扩展为完整模型稳定或颤振速度大于6000 m/s。
具体数值及物理振型核查以本轮`flutter_report.md`和`analysis_summary.json`为准。
