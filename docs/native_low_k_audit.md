# MA37 原生低频 GAF 审计入口

本入口先审核冻结的36点数据，再在独立目录进行低频来源诊断。不会生成控制器、ROM或SOL146，也不进行DOE或Mach扫描。

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_native_low_k.json --solution ase_native_low_k_validation --run
```

不带 `--run` 时仅审核原数据并准备低频探测输入，不启动 MSC。

## 数据与求解顺序

1. 根据 BDF 的实际 k、F06 的 Mach/k/计数器和每个独立 OP4 文件建立对应关系。每文件必须只有一个 `QHH`，拒绝重复文件映射或重复矩阵头。
2. 审核完整复矩阵、实部、虚部、文件 SHA256 及相邻矩阵差，不能以范数相同代替逐元素相同。
3. 保留原36点，增加12个低频诊断点。包括原最小 k 的四分之一、二分之一，以及前五个相邻区间的两个几何内点。这些新增点只用于诊断，不参加RFA训练。
4. 在 PFAERO/FLUTTER 中打印数据库限定键、已有矩阵标志以及 AMG/AMP 是否执行。不得仅凭 `IKBAR` 数值推定缓存复用。
5. 实算证明缓存冲突后，在 `low_probe_uncached` 独立重算同一组低频探测点：两处数据库限定键使用 `NINT(1e8*k)`，实际传入 AMG/AMP 的 k 不变。逐点审核两模块均执行，以及 `Im(Q)/k` 是否还有孤立跳变。1%连续性筛选是诊断门槛，不是已证明的物理准定常规律。
6. 创建 `corrected_36`，保留原36个 k，仅细化缓存键。通过原生 INPUTT4 复用冻结 OP4 中的 MHH/BHH/KHH/PHDH，再由 MSC 重算 GAF；不以理论单位矩阵或拟合变换替代原生模态基。回读核对物理模态子空间、原生 M/C/K、D1JE/D2JE/EPHI。
7. 在冻结的27/5/4划分上诊断性重跑6、8、10、12项Roger候选。测试集不进入训练或lag优化。拟合结果不覆盖低频来源未决状态，也不自动获准进入状态空间。

## 输出

固定目录：`output/MA37_ase_state_space/native_low_k_diagnostics`。

- `native_low_k_audit.csv`：BDF/MSC/OP4索引、格式、范数、逐元素相等和差值。
- `native_cache_trace.csv`：低频探测的真实缓存命中信息。
- `native_low_k_continuity.csv`：独立重算后的虚部/k变化；疑似原生内核低频切换保持UNVERIFIED，不擅自认定其数值语义。
- `native_low_k_curves.png`：HH、控制列、弹性控制列及双向刚体—弹性交叉项低频范数。
- `low_k_probe_plan.csv`：原频点与诊断点、实际写卡值。
- `corrected_36`：修正后的真实原生矩阵和独立Roger结果。
- `evidence_manifest.csv`：阶段1–6及旧数据的运行前后哈希。
- `native_low_k_validation_summary.csv`、`native_low_k_report.md`：检查状态与分支决定。

## Minimum-State 门禁

缓存导致的重复矩阵不是物理准定常平台，不能以此宣布Roger模型族不适用或直接进入Karpel模型。若原生数据来源仍未澄清，Minimum-State标为 `NOT_RUN`。原数据保持只读，既有失败报告作为历史证据保留，不以本次诊断反写旧验收标志。

本入口的限定键修正只针对已核对的 MSC 2024.1 安装 DMAP。更换安装版本后必须重新审计相关语句和缓存行为，不能直接继承此结论。

原生安装 DMAP 与 [MSC DMAP Programmer's Guide](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2022.2_DMAP_Programmer_Guide/raw/resource/enus/MSC_Nastran_2022.2_DMAP_Programmer_Guide.pdf) 共同提供 INPUTT4 输入和 AMG 参数语义依据；安装目录不修改。原始36点中大于零的最低k不是原生Q(0)，不能将该点硬当作真实准定常极限。
