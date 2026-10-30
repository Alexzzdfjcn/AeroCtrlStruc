# 原生 SOL145 速度搜索

该入口复制已验收的 79 t、1824 box 模型，使用 50 阶正常模态中的 44 阶弹性模态。正常模态实际选择编号和六阶刚体模态写入各算例的 `selected_modes.csv`。所有结论针对该弹性子系统。

```text
python main.py --config project_config_sol145_flutter_speed.json --solution sol145_flutter_speed --run
python main.py --config project_config_sol145_flutter_sensitivity.json --solution sol145_flutter_sensitivity --run
```

不带 `--run` 时准备独立输入；已有完整产物时核对哈希后读取结果。分派发生在通用模型生成和清理逻辑之前。此模块只调用必要的 SOL103、SOL145 和刚度校准 SOL101。

固定参考密度为 0.52517 kg/m³，声速为 308.0655 m/s。`FIXED_MACH_PK` 固定气动 Mach 0.6；`MATCHED_PATH_PKNL` 使用 Mach=V/a，并为每点建立具有单个密度、Mach、速度三元组的独立子算例。两类结果分开保存，飞行路径判断采用 PKNL。

每次实际求解保存在新的 `jobs/编号_用途` 目录，含输入哈希、原生 F06/F04/log/OP2/OP4、气动力缓存记录及验收表。重复执行仅复用哈希一致且验收通过的证据；未验收的原生结果必须完成全部检查后才能恢复使用。

颤振候选要求同一可信弹性振荡分支的 g 和增长率同时从负变正。复模态匹配使用共同 MASS 基底；近重子空间不发布个体临界模态。近零变化按原始打印精度、既有评价尺度及 EPS/k 验证变化记录为 `NEAR_NEUTRAL` 或 `UNRESOLVED_CROSSING`。这些容差不是经标定的求解误差界。

可信临界值须完成真实速度细化、收紧 EPS、加密 k 表和物理复振型复核。无可信过零时临界模态 CSV 仅含表头；验证失败不能写成 `NO_FLUTTER_CROSSING_DETECTED`。

PNKL 基准搜索验收通过且无可信过零时，自动执行独立翼盒 GJ 敏感性校准。目标比值不能替代 SOL101 测得的实际 GJ；左右翼目标误差均须不超过 1%，弯曲柔度变化须不超过 2%。未满足约束的构型标为 `GJ_TARGET_UNREACHABLE`，不进入颤振扫描。

基准产物位于 `output/MA37_flutter_speed`，敏感性位于 `output/MA37_flutter_sensitivity`。每个目录生成 V-g/V-f CSV、全部根轨迹、汇总 CSV、两张曲线图、临界模态 CSV 和验证报告。冻结输入的前后哈希分别记录在 `frozen_inputs_before.csv` 与 `frozen_inputs_after.csv`。
