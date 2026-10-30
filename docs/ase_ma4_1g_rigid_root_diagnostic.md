# Ma4／30 km ASE 近零刚体根诊断

入口为 `ase_ma4_1g_rigid_root_diagnostic`，配置为 `project_config_ase_ma4_1g_rigid_root_diagnostic.json`，输出到 `output/MA37_internal_plate_Ma4_1g_ase_rigid_root_diagnostic`。结构、模态、气动、1g配平及既有EPS=1e-5原生结果从现有任务只读复核；不更改结构，也不恢复已取消的宽Mach任务。

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_rigid_root_diagnostic.json
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_rigid_root_diagnostic.json --run
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_ase_ma4_1g_rigid_root_diagnostic.json --postprocess-only
```

无 `--run` 只准备输入；`--postprocess-only` 只读取已有结果，二者不会启动求解器。带 `--run` 最多执行一次SOL145，保持Ma4、30 km、50阶MASS模态和7296个box及原44点气动频率表；仅将PK EPS改为1e-7并开启DIAG 39。失败或中断的尝试保留记录，不自动重试；输入不一致和缺失输出不会复用。该对照是单次数值诊断，不是系统容差收敛验证。

`results_analysis` 包含原生完整极点、状态空间对应、低频算子、两次原生近零根的最近数值对照、刚体模态表与原生KHH符号对照、RFA频域及实现闭合检查、摘要和中文报告。最近数值对应不等于分支身份；未输出的原生振型不能用重构结果冒充。满足完整来源、拟合、闭合及原生极点对照检查时才发布 `ase_state_space.npz`；否则保留 `ase_state_space_candidate.npz` 和具体未解决项。开环正增长根按实际结果保留，不以其存在判定实现失败。

模型仍采用未变形、无预应力、零结构阻尼的单点线性气动弹性基准。暂定IMU及20 Hz执行机构参数用于验证；结果不构成完整飞行动力学或闭环控制验证。
