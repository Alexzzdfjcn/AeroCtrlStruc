# Ma4／30 km 单点 ASE 极点复核

本任务检查当前带蒙皮23,489.48 kg结构、50阶MASS模态与7296气动box下，法向1g／俯仰平衡附近的线性ASE状态空间。静配平、原生模态、Ma4非定常气动力、舵面列、暂定IMU和既有状态空间候选均从各自来源只读核验。气动矩阵按单位动压记录，组装时动压只乘一次；舵偏及其增量以rad表示。

配置为 `project_config_ase_ma4_1g_pole_repair.json`，固定输出为 `output/MA37_internal_plate_Ma4_1g_ase_root_repair`。使用项目 Python：

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_pole_repair.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_pole_repair.json --postprocess-only
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_pole_repair.json --run
```

默认仅核查来源并准备可选的原生输入；纯后处理复核既有结果，零求解器调用。`--run` 在原生根仍未确认且已有KXHH导出能力可核实的情况下，最多运行一次同工况SOL145；已有结果必须重新验收才能复用。失败和中断的原生文件保留，重复执行不会再次提交已尝试的SOL145。`--postprocess-only` 与 `--run` 互斥。

原生根包括FLUTTER汇总中的共轭振荡根和实根，以及同一物理工况的 `LESS CRITICAL REAL ROOTS`；后者保留重数，不假装其未输出的向量可直接读取。近零实根除检查增长率和类型外，还检查向量及重复根子空间；诊断分组尺度1e-3 s⁻¹不代表稳定性界限。原始44点和导出91点气动表、拟合误差、有效质量及状态空间频域回收分别记录。低频外推算子与状态空间的比较仅用于解释，不能单独证明其与原生实根等价。

报告和结果表位于 `results_analysis`；`analysis_summary.json` 是本任务状态依据。只有配平、来源、拟合、实现及完整原生极点对照均通过时才发布验证后的 `ase_state_space.npz`，否则仅保留 `ase_state_space_candidate.npz`。按用户要求，原10°攻角提示不作为本轮门槛。配平变形及预应力对切线模型的影响未计入；暂定IMU和执行机构不代表实物确认。已取消的宽Mach阶段不恢复，现有静气弹和颤振来源不切换。

本次单独SOL145已正常结束，KXHH／BXHH和46组物理复振型的核对通过。完整100极点对应54条代表根记录：46条振荡根和1条通过低频重构子空间检查的实根已匹配，7条近零实根记录仍未确认；四条汇总近零实根的高精度向量仅有两个独立方向。频域拟合和状态空间回收通过不等于原生极点对照通过，当前状态因此为 `ASE_UNRESOLVED`，只能使用候选文件作诊断。具体数值、来源与重复运行状态见本任务摘要和中文报告。
