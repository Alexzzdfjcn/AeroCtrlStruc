# MA37 RFA转换链验证

执行以下只读证据审计命令：

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_state_space.json --solution ase_rfa_validation
```

此入口不生成结构模型、不调用MSC。阶段1–6和原702状态候选模型保持只读，
启动与结束均进行SHA256核对。新结果只写入
`output/MA37_ase_state_space/rfa_conversion_diagnostics`，同名覆盖。

可选参数放入现有配置文件的 `ase_rfa_validation` 字典；不设置时采用如下默认值：

```json
{
  "ase_rfa_validation": {
    "lag_counts": [4, 6, 8, 10, 12],
    "block_weights": [1.0, 1.0],
    "mode_weights": [],
    "frequency_weighting": "log_interval",
    "real_weight": 1.0,
    "imaginary_weight": 1.0,
    "holdout_indices": [4, 8, 12, 16, 20],
    "rms_tolerance": 0.01,
    "point_tolerance": 0.05,
    "near_zero_ratio": 0.001,
    "near_zero_absolute_ratio": 0.00001,
    "zero_absolute_tolerance": 1e-12,
    "basis_condition_limit": 1e8,
    "optimizer_max_iterations": 100,
    "optimizer_max_evaluations": 1500
  }
}
```

模态权重为空表示原50阶坐标顺序下全部取1。两个物理块分别归一化，
使矩阵大小或整体尺度不主导共享lag参数目标；固定beta后，各元素的系数仍独立拟合。
lag优化只读取训练气动力数据；留出频点仅作独立验证，不反向调整权重或beta。
优化器使用单调的log(J)改善数值停止尺度，仍报告原始联合目标J，不改变块优先级。

仅使用原生24个约化频率点。A0/A1自由拟合，原硬低频约束只作为对照。
最低频点外推值不是实测零频矩阵；报告只记录外推敏感性，不伪造零频真值。

新状态空间实现必须先通过频域拟合和RFA-PK闭合。前置检查失败，后续阶段标记
NOT_RUN，不调用旧702状态结果替代新验收。
`RFA_FREQUENCY_MODEL_VALIDATED` 与 `ASE_STATE_SPACE_VALIDATED` 分开记录；
总验收还要求算子回收、执行机构及一级极点对照、二级差异解释和冻结证据一致。
已有小正刚体实根完整保留，不归零或重新解释为数值误差。

物理输入仍为升降舵增量指令，单位rad；广义力／运动端口仅用于审计，
不是新增物理控制输入。执行机构参数保持VERIFICATION_ONLY。
转换链验证不代表整机稳定，不构成颤振抑制或控制优化结论。
