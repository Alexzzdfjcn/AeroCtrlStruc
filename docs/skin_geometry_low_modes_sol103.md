# 机身几何修正与前15阶蒙皮鼓包

入口：`skin_geometry_low_modes_sol103`；配置：`project_config_skin_geometry_low_modes_sol103.json`。读取三维缘条连接修订版，保护原Tecplot蒙皮，修正内部机身几何和局部连接，独立进行SOL103。

在项目根目录用项目Python执行：

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_skin_geometry_low_modes_sol103.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_skin_geometry_low_modes_sol103.json --run
```

第一条仅准备，第二条才允许SOL103。固定输出`output/MA37_skin_geometry_low_modes_sol103`。相同输入的正常完整原生结果会重新验收后复用；结构或连接变化必须取得相应新结果。内存16 GB、8线程、mapio=no/report/timing，自由—自由50阶MASS、SHFSCL=8 Hz，V1/V2为空，不施加SPC、载荷、气动或预应力。

机身框闭环取原平均X，截面由实际蒙皮三角形求交得到；24个周向站及纵梁中间站沿实际轮廓布置，保留max(0.04R,0.025 m)轴线内缩。翼身开口内的轴线由相邻真实截面插值，没有蒙皮时不建直接皮连接。6个实心隔框按新框轮廓局部重铺，材料及板厚保持。共线或近共线的内部RBE3只在当地真实梁支持节点补足必要转角，不使用蒙皮钻孔转角。蒙皮RBE3仍为单三角形3点、Ci=123、REFC=123456。

普通确认板区弯曲比例100，尾封板5000；膜厚、密度、膜与横剪属性不变。新增板区只依据候选峰值所属部件和前15阶目标窗口定位；参考窗口不足时明确记录。副翼和机身混合鼓包另用边界刚体运动扣除及表面Laplace调和延拓检查，12个确认板区的相对内部法向鼓包以本任务10%为形态诊断目标，再复核三维振型；不把该指标当作屈曲或求解误差判据。

`geometry_repaired`是D比例不变的几何对照，`local_bending`是初始100倍处理，`local_bending_refined`为本轮最终模态模型。`cap2500_diagnostic`、`before_aileron_bulge_fix`、`before_body_bulge_fix`为未采用诊断。每例各有一份结构BDF和主输入，原生文件直接位于该例目录。表、图、报告和有效状态在父级`results_analysis`，以`analysis_summary.json`为准。

本轮不运行SOL101/144/145、优化或控制。原结构、简化版本和已有静气弹/颤振/ASE结果保持；工程化PSHELL不能用于直接验证真实蒙皮的局部应力和稳定性。
