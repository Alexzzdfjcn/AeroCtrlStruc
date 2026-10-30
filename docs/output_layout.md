# 分析输出目录规范

本规范适用于所有现有分析入口和独立脚本。既有历史目录保持原状，后续运行采用固定目录。

```text
output_dir/
├── 固定工况目录/
│   ├── main_solXXX.bdf
│   ├── 必要的 INCLUDE 文件
│   ├── 原生 F06/F04/log/OP2/OP4
│   └── results_analysis/（该工况有单独分析结果时）
└── results_analysis/
    ├── 必要的汇总 CSV、数值矩阵、图和报告
    ├── analysis_summary.json
    └── 文件说明.txt
```

单工况原生文件直接写入 `output_dir`。多工况按基准／重建、速度、增益、网格或分析阶段区分。取消 `run_<timestamp>`、时间戳求解副本、`jobs`、`models` 和新的 `latest_run.json`。旧配置的 `snapshot` 兼容归一为 `in_place`。

CSV、图、报告和必要 NPZ 矩阵写入对应 `results_analysis`。BDF、必要 INCLUDE 及原生 OP2/OP4 保留在算例目录。后续入口读取优先使用新目录，兼容原根目录、`diagnostics` 及历史阶段表。

不保存哈希台账、冻结清单、逐项验收表或 `solver_message_audit.csv`。必要检查继续在程序内执行；后续入口依赖的简短门槛状态存入 `analysis_summary.json`。缺失或失败的门槛不能被当作通过。`文件说明.txt` 介绍本次实际输出的用途、字段、单位和对应算例。

同一入口重复运行只更新其管理的新文件，不删除旧时间戳目录或历史 `diagnostics` 文件。没有 `--run` 时准备输入或读取已有结果；纯读取评价入口不会因 `--run` 启动求解器。正常结束、有限性、物理工况和必要模态／配平完整性检查仍然有效。

本次改造不改变求解参数、截面、材料、质量或气动模型，也不重新运行 Nastran。项目实施流程及具体物理口径见根目录 `AGENTS.md`。
