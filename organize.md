# AeroCtrlStruc 项目阶段、架构与文件整理

> 本文盘点保留历史路径。2026-10-13 起后续输出采用固定工况目录及 `results_analysis`，不迁移既有结果；实施规则见 `AGENTS.md`，目录与读取兼容说明见 `docs/output_layout.md`。当前无帽梁翼盒模态诊断流程见 `docs/sol103_shell_wingbox.md`。

盘点日期：2026-10-10。项目根目录：`E:\Project\PanxDissertation\AeroCtrlStruc`。

本文依据当前源码、配置及已有 MSC Nastran 原始结果/验收表编写。本次只整理文件和核对证据，没有运行新的 MSC 求解，也没有改变结构、质量、CAERO、SPLINE、阻尼或控制参数。

## 1. 项目现在进行到哪里

**已经完成的是 Nastran 单状态纵向 ASE 闭环链路验证；正在推进、尚未完成的是将原生频域气动力转换为可供实际控制设计使用且经 SOL145 交叉验证的状态空间被控对象。** 这两个目标不能混为一谈。

### 1.1 已实现与验证情况

| 任务/功能 | 当前结果 | 主要证据 |
|---|---|---|
| MA37 Fluent ASCII CAS 表面读取 | 已实现；只读取 wall 表面，不导入四面体或压力；保留旧 Tecplot 兼容路径 | `project_io/fluent_case_reader.py`；`tests/test_fluent_case_reader.py`；`output/MA37_analysis/diagnostics/surface_import_summary.csv` |
| 部件及共享表面节点预处理 | 已实现；`fuslage` 规范化为 `fuselage`；真实 `elev` 和左右 `aileron` 独立建模 | `mesh/mesh_preprocess.py`；当前 MA37 配置 |
| 机翼/副翼/尾翼/升降舵内部翼盒、机身框梁及纵向箱段 | 已实现；保留已认可的承力结构和梁壳连接 | `Nastran/internal_structure.py`、`fuselage_box.py`、`central_box.py`；结构/包络诊断 |
| 79 t 质量建模 | 已实现；壳/梁物理质量与分布 NSM 闭合 | `Nastran/mass_model.py`；`output/MA37_analysis/diagnostics/modal_mass_properties.csv` |
| SOL103 自由—自由模态 | 有成功记录；默认结构参考第一弹性频率约 9.3347 Hz | `output/MA37_analysis/diagnostics/analysis_pipeline_summary.csv`；模态 F06/OP2 |
| SOL144 CAERO 静气弹配平 | 求解、物理平衡及求解容差复核 PASS；气动网格收敛仍 FAIL | 同目录流程表与 `trim_solution_summary.csv` |
| SOL145 开环 PK 分析 | 已实现；固定 Mach 密度比路线、分支匹配、参与度分类、有限范围下界、模态截断检查 | `output/MA37_flutter/diagnostics/` |
| 官方颤振 benchmark 与自动搜索阳性路径 | 有通过记录；官方 K 原例与 PK 验证版本区分；自动搜索与密集扫速对照 | `output/MA37_flutter_benchmark/diagnostics/benchmark_comparison.csv`；`flutter_doe_admission.csv` |
| 完整 50 阶/同一 44 阶弹性基对照 | 四个已有 Mach 工况的对照记录 PASS；存在正刚体实根，不代表整机稳定 | `output/MA37_flutter/rigid_elastic_validation/diagnostics/flutter_rigid_elastic_summary.csv` |
| SOL145 三档气动网格比较 | 流程与结果已生成；medium/fine 响应验收 FAIL，medium 有弦向分辨率及尾流对齐警告 | `output/MA37_flutter/aero_mesh_convergence/diagnostics/flutter_mesh_response_summary.csv` |
| ASE 阶段 1–2 | 升降舵 64 个原有 box 正确复用；原生 D1JE/D2JE 和非零弹性控制力列验证 PASS | `output/MA37_ase/stage_acceptance.csv` |
| ASE 阶段 3 | 原生 TF 二阶执行机构隔离、联合极点对照 PASS | `output/MA37_ase/stage3/stage_acceptance.csv` |
| ASE 阶段 4–5 | 局部俯仰速率传感器、零增益回归及正负小增益连续迁移 PASS | `output/MA37_ase/stage4/`、`stage5/stage_acceptance.csv` |
| ASE 阶段 6 | 严格只读审计全部 PASS，`ASE_SINGLE_POINT_VALIDATED=TRUE` | `output/MA37_ase/stage6/ase_single_point_validation_summary.csv` |
| 配平参考、原生矩阵和阻尼审计 | 已实现；明确增量参考、原生矩阵顺序、零结构阻尼及验证型执行机构 | `output/MA37_ase_state_space/ase_trim_reference.csv`；`ase_damping_audit.csv` |
| 24→36 点真实 GAF 与低频数据链修正 | 真实求解和修正 36 点数据已生成；确认旧平台含原生数据库 qualifier 碰撞；最极低频连续性仍 UNVERIFIED | `output/MA37_ase_state_space/native_low_k_diagnostics/native_low_k_validation_summary.csv` |
| 新的 36 点/44 阶原生 SOL145 参考 | PASS；44 根、36 点、TCUB、同一物理状态；模态/GAF 对齐通过 | `output/MA37_ase_state_space/elastic_minimum_state/elastic_sol145_reference_36/reference_status.csv` |

### 1.2 当前工作状态与明确失败项

| 模型/检查 | 当前状态 | 含义 |
|---|---|---|
| 全 50 阶 Roger 状态空间候选 | `ASE_STATE_SPACE_VALIDATED=FALSE` | 已有 702 状态参考候选，但拟合、极点对照等门禁未通过，不能用于宣称控制设计模型有效 |
| Roger 转换链、36 点加密、加权/分块候选 | 拟合未通过；后续阶段按门禁停止 | 有代码、有候选，不等于频域模型验证完成 |
| 44 阶弹性 Roger | `ELASTIC_RFA_PK_VALIDATED=FALSE`；状态空间 FALSE | 独立拟合失败；PK、实现及状态空间极点验收未执行 |
| 44 阶 Minimum-State | `MS_FREQUENCY_MODEL_VALIDATED=FALSE` | 4/6/8/10/12 气动状态候选均未通过独立测试 |
| Minimum-State 后续闭合 | `ELASTIC_MS_PK_VALIDATED=FALSE`；`ELASTIC_ASE_STATE_SPACE_VALIDATED=FALSE` | PK 和状态空间闭合均为 `NOT_RUN`，不是求解完成后失败 |
| 极低频原生数据 | 部分 `UNVERIFIED` | 修正缓存复用不等于所有低频核行为已解释；该数据不自动进入弹性目标频带验收 |
| 静气弹/颤振网格独立性 | `FAIL` | 单状态 ASE 链路 PASS 不会覆盖或撤销这些失败结论 |

最新 Minimum-State 的弹性频带为 `k=1.044217～14.334520`，包含 10 个训练、1 个原留出、3 个盲检点。12 气动状态候选的留出 EE 实/虚部 RMS 约为 **31.43%/67.26%**，控制列约为 **18.18%/17.92%**，明显高于 1% 门槛。训练集共享 D 输出秩容量审计给出的必要秩为 22；这是必要而非充分条件，**不是授权突破本轮 12 根上限**，也不是证明所有 Minimum-State 形式都不可用。

### 1.3 后续顺序与未实现内容

1. 优先评估其他频域辨识方法或有证据支持的模型形式；在既有 36 点数据上完成弹性频域拟合、独立测试、PK 闭合及状态空间实现/极点闭合。
2. 弹性 ASE 模型验证并冻结后，单独建立真实纵向刚体飞行动力学，再与弹性模型耦合；不能用六个自由—自由结构零频模态直接替代 `ΔV、Δα、Δq、Δθ`。
3. 实际执行机构参数和结构阻尼标定仍未获得；20 Hz、0.7、增益 1 继续为 `VERIFICATION_ONLY`，控制参数成熟度为 `CONTROL_PARAMETERS_PRELIMINARY`。
4. 实际 ROM、LQR/LQG、最终控制器优化、最终阵风模型、SOL146 和正式优化 DOE 不属于当前已完成成果。已有批量、响应导出及 ROM 建议代码不等于这些任务已完成。
5. 本次文件整理不重新推进气动网格收敛、增加频点/根数、进行软化或 Mach 扫描。当前没有可用于宣称“提高/抑制/扩大颤振边界”的已验证结果。

## 2. 当前参考定义和使用边界

- 主线输入：`data/MA37/MA37_5.0.cas`；坐标为原 XYZ，mm→m，`coordinate_scale=0.001`。
- 区域：`fuselage`、`l/r_wing`、`l/r_m_wing`、`l/r_aileron`、`l/r_tail`、`elev`；仅九个翼面生成 CAERO1，机身不参与当前 DLM。
- ASE 验证状态：Mach=0.6，动压 **8971.365 Pa**，质量 79 t；50 阶质量归一化结构模态含六刚体模态，气动基准约 1824 boxes。
- 当前 SOL144 参考：攻角约 10°，升降舵约 −6.4577°，法向载荷因子约 0.2623278；不是 1g 定常平飞。
- 后续控制量为 `α=α0+Δα`、`δe=δe0+Δδe`。未变形零名义偏转 DLM 是线性增量近似，不代表飞行器实际绝对零舵偏，也未加入配平预应力刚度。
- 传感器为 `GRID 11040321` 的全局 Y 向局部俯仰角速度，包含局部弹性转动，不是纯刚体平均轴俯仰率。
- 小正刚体实根始终保留原值、参与度和分类；链路验证通过不代表系统稳定。近零弹性增长率保持 `UNRESOLVED_NEAR_ZERO`，不改写符号。
- 既有 Ma=0.9/0.95 DLM 数据是过渡区参考结果，不能作为最终跨声速安全边界。未通过网格响应验收的结果不能进入正式安全响应训练。

## 3. 架构及调用关系

```text
main.py + ProjectConfig
  ├─ 网格/结构路径
  │   surface_reader → Fluent CAS / Tecplot → prepare_surface_mesh
  │   → internal_structure + fuselage_box + central_box
  │   → mass_model + structural_model + beam_shell_connections
  │   → 共用结构 INCLUDE
  │       ├─ SOL103 → 模态/质量/局部运动诊断
  │       ├─ CAERO1 + SPLINE1 → SOL144 → 配平/力矩/收敛诊断
  │       └─ AERO/MKAERO/FLUTTER → SOL145 → 根跟踪/参与度/有限下界
  ├─ ASE 原生验证路径
  │   ELEV 审计 → D1JE/D2JE → TF 执行机构 → TF 速率传感器/反馈
  │   → 原生 SOL145 各阶段 → stage6 只读总验收
  └─ 状态空间转换路径
      已有 OP4/F06 + 配平参考 + 冻结清单
      → 原生 M/C/K/Q 数据链审计 → Roger/加权分块/Minimum-State
      → 独立频域拟合门禁 → PK 闭合 → 实现频响闭合 → 极点对照
      → 仅全部通过后导出已验证被控对象（目前尚未达到）
```

`main.py` 用历史参数名 `run_sol144` 传递统一 `--run` 请求；它也控制其他真实求解入口，不应从这个变量名推断只能运行 SOL144。ASE 报告与拟合入口提前分派，不经过表面网格重建。兼容外部压力路径与当前 CAERO 路径分开，不能默认所有模块都在 MA37 主线中启用。

## 4. 目录职责

| 目录 | 职责与保留原则 |
|---|---|
| 项目根目录 | CLI、配置、解释器约束及架构说明；不摆放新的求解历史 |
| `project_io/` | 网格格式读取、统一入口、BDF 字段写出 |
| `mesh/` | 表面/梁数据类型、共享节点、坐标/法向/单元质量处理 |
| `Nastran/` | 结构与气动建模、求解组织、物理诊断、ASE 及频域转换 |
| `Nastran/runner/` | MSC 进程运行、输出锁、固定文件名及旧结果防误读 |
| `tests/` | 有效单元、回归及只读原生证据集成测试；保留源码，删除缓存和临时输出 |
| `data/` | 用户输入 CAS/DAT 及历史兼容数据；全部保留，不视为缓存 |
| `docs/` | 各专题操作/验收方法及本次输出索引、删除清单 |
| `output/` | 各分析族原始结果、冻结证据、失败候选和诊断；不得按整个目录清空 |
| `.vscode/` | 本地解释器配置；保留 |
| `.git/` | 版本库内部数据；本次不整理、不改写、不提交 |

清理后不保留 `__pycache__/`、`.pytest_cache/` 及已完成单元测试的临时输出目录。后续测试可能重新生成临时目录，应按清单策略处理。

输入子目录中，`data/MA37/`保存当前CAS；`data/MA/`保存旧MA4.1攻角DAT；`data/HTFJ/`保存历史样本，`AOA/`是攻角状态集，`Struc/`是独立结构网格；`data/DD/`是历史样本。每个输入文件的用途见第9节。

## 5. 根目录与配置逐文件说明

### 5.1 入口、环境及原架构说明

| 文件 | 功能/主要入口 | 输入输出与当前用途 |
|---|---|---|
| `main.py` | `run_case_from_config` / CLI；按 solution 分派 | 配置→生成、真实求解或只读验证；当前统一入口 |
| `config.py` | `ProjectConfig`、JSON 解析、校验和路径解析 | 保存默认值、独立配置字典和兼容行为，不包含已验证状态本身 |
| `batch_process.py` | `run_batch` | 多配置预处理→批量摘要；不是已经完成的优化 DOE 或控制器设计 |
| `interpreter.py` | `ensure_project_interpreter` | 将脚本切换到指定 `D:\anaconda3\envs\pyNastran\python.exe` |
| `test.py` | 历史便捷启动别名 | 调用 `main.main`，并非临时单元测试；为兼容旧操作保留 |
| `.gitignore` | 忽略规则 | 输入/输出、Python/pytest 缓存及本地编辑器配置；忽略不代表可以删除 |
| `.vscode/settings.json` | VS Code 本地解释器选择 | 开发环境辅助，不改变求解模型 |
| `requirements-geometry.txt` | 几何依赖声明 | 支撑投影区域与相容剖分；不是完整环境锁定文件 |
| `CLAUDE.md` | 早期项目及语言指导 | 描述 Tecplot/外部压力时期；保留历史内容，并指向本文 |
| `PROJECT_FLOW.md` | 早期 BDF/外部压力操作说明 | 不再作为 MA37/ASE 当前架构唯一来源 |
| `config_notes.md` | 原配置字段说明 | 历史字段参考；当前字段以 `config.py` 和专用 JSON 为准 |
| `organize.md` | 当前阶段、架构、逐文件目录及保留策略 | 本次总入口；通过索引连接到原始证据 |

### 5.2 配置文件

所有配置保持原文件名与路径，不为整理而迁移。真实求解入口通常需要 `--run`；只读入口不会因为添加 `--run` 就变成 MSC 求解。

| 文件 | 配置用途/solution | 输出与是否运行 MSC |
|---|---|---|
| `project_config.json` | MA37 默认 `sol103_then_sol144` | `output/MA37_analysis`；`--run` 顺序求解，当前网格收敛总门禁仍可能失败 |
| `project_config_sol103.json` | 独立 `sol103` | `output/MA37_sol103`；`--run` 真实模态 |
| `project_config_sol144_caero.json` | 独立 `sol144`、固定 10° | `output/MA37_analysis`；`--run` 配平与配置启用的数值复核 |
| `project_config_sol145.json` | `sol103_then_sol145` | `output/MA37_flutter`；`--run` 开环颤振流程，不是单点报告命令 |
| `project_config_sol145_aero_mesh_convergence.json` | 三档网格对照 | `output/MA37_flutter/aero_mesh_convergence`；真实 SOL103/SOL145，当前未通过 |
| `project_config_sol145_benchmark.json` | 官方 K 原例和 PK 阳性验证 | `output/MA37_flutter_benchmark`；真实求解，绕过 MA37 网格读取 |
| `project_config_sol145_soft_verification.json` | 有限 E 缩放程序验证 | `output/MA37_flutter_soft_verification`；历史验证入口，本次不执行 |
| `project_config_ase_elevator.json` | `ase_elevator_coupling` | `output/MA37_ase`；阶段 1/2，`--run` 才做真实求解 |
| `project_config_ase_actuator.json` | `ase_elevator_actuator` | `output/MA37_ase/stage3`；阶段 3 原生 TF 验证 |
| `project_config_ase_feedback.json` | `ase_longitudinal_feedback` | 阶段 4/5；也是阶段 6 只读审计可复用的配置 |
| `project_config_ase_state_space.json` | `ase_state_space` | `output/MA37_ase_state_space`；仅读取已有矩阵、拟合、极点对照 |
| `project_config_ase_rfa_refinement.json` | `ase_rfa_refinement` | 同根目录的 `rfa_frequency_refinement`；`--run` 可真实生成 36 点 GAF |
| `project_config_ase_rfa_weighted.json` | `ase_rfa_weighted_validation` | `weighted_roger_diagnostics`；只读原生数据，有限加权/分块候选 |
| `project_config_ase_native_low_k.json` | `ase_native_low_k_validation` | `native_low_k_diagnostics`；`--run` 包含低频原生求解/缓存诊断 |
| `project_config_ase_elastic_state_space.json` | `ase_elastic_state_space` | `elastic_only`；只读提取 7–50 阶及 Roger 门禁 |
| `project_config_ase_minimum_state.json` | `ase_elastic_minimum_state` | `elastic_minimum_state`；`--run` 先生成新的 36 点参考，再执行有限拟合 |
| `project_config_htfj.json` | 历史 HTFJ 外部压力配平 | `output/HTFJ_AOA_free_trim`；保留兼容，不属于当前已验证 CAERO 主线 |
| `project_config_ma4_1_sol144.json` | 历史 MA4.1 DAT/坐标转换路径 | `output/MA4_1_coordinate_simplified`；保留，不自动重跑 |

### 5.3 常用入口示例

```powershell
# 只做现有单元/回归测试，不新增 MSC 求解
D:\anaconda3\envs\pyNastran\python.exe -B -m unittest discover -s tests

# 只读重审已有阶段1–5证据（会覆盖stage6报告，不用于本次清理）
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_feedback.json --solution ase_single_point_validation

# 当前Minimum-State入口；--run意味着真正重算36点参考，不是只读查看
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_minimum_state.json --solution ase_elastic_minimum_state --run
```

`ase_rfa_validation` 可复用状态空间配置并用 `--solution` 覆盖；`sol145_rigid_elastic_validation` 可复用 SOL145 配置并覆盖。不存在同名专用 JSON 不表示 CLI 没有该功能。以上求解示例仅解释接口，本次未运行。

## 6. 网格与输入输出模块逐文件说明

| 文件 | 功能/主要接口 | 依赖、输入→输出 |
|---|---|---|
| `project_io/__init__.py` | 输入输出包标记 | 不执行求解 |
| `project_io/surface_reader.py` | `read_surface_mesh` 统一格式分派、导入摘要 | 配置格式+文件→统一表面数据；Fluent/Tecplot |
| `project_io/fluent_case_reader.py` | Fluent Legacy ASCII Sections 10/13/45 与 wall 提取 | 全局节点、三角 face、名称→局部 Zone；不构造假压力 |
| `project_io/tecplot_reader.py` | 旧 Tecplot 多 Zone 解析 | DAT→网格/压力字段；历史兼容及测试仍使用 |
| `project_io/bdf_writer.py` | 通用 BDF 字段/续行/文件写出工具 | 卡片字段→small/large 文本；供建模模块使用 |
| `mesh/__init__.py` | 网格处理包标记 | 不执行求解 |
| `mesh/mesh_data.py` | 表面、梁、节点、部件、模型数据类型 | 读取/建模之间的公共契约 |
| `mesh/mesh_preprocess.py` | `prepare_surface_mesh`、兼容/Zone 校验 | 坐标缩放、节点合并、部件编号、三角表面→PreparedSurfaceMesh |
| `mesh/mesh_quality.py` | 单元几何质量及 aspect ratio | 节点几何→质量指标 |
| `mesh/normals.py` | 基础向量、面积/法向计算 | 供预处理和载荷几何使用 |

## 7. Nastran 模块逐文件说明

### 7.1 结构、质量、连接和诊断

| 文件 | 功能 | 输入→输出/当前用途 |
|---|---|---|
| `Nastran/__init__.py` | 建模/诊断包标记 | 无求解副作用 |
| `Nastran/structural_model.py` | 壳、材料、梁、质量及结构约束写出 | PreparedSurfaceMesh/内部模型→结构 INCLUDE；当前主线 |
| `Nastran/internal_structure.py` | 真实表面截面与各角色骨架/翼盒生成 | 区域+配置→内部 GRID/CBEAM/板件/蒙皮连接；按语义而非固定 PID |
| `Nastran/fuselage_box.py` | 纵向箱段、真实截面包络、相容板剖分及尾隔框删除方案 | 原贯穿箱段→前后延伸箱段；几何依赖 scipy/剖分库 |
| `Nastran/central_box.py` | 尾翼中央贯穿箱段细化与交线清理 | 内部模型→相容梁板交点和质量改良 |
| `Nastran/beam_shell_connections.py` | 稳定梁方向、局部插值力矩传递 | 梁壳交点→选定 RBE3 参考端 123456/独立端 123 及审计 |
| `Nastran/mass_model.py` | 质量贡献、分布 NSM 与集中质量解析 | 壳/梁/质量配置→闭合质量、质心及质量分布 |
| `Nastran/equivalent_beam.py` | 旧等效梁/分支模型生成 | 表面→简化梁模型；当前 shell_internal_skeleton 主线不重新引入旧中心梁 |
| `Nastran/modal_diagnostics.py` | 模态、质量、包络、局部化、能量与蒙皮鼓包诊断 | BDF/内部结构/OP2→诊断 CSV |
| `Nastran/elevator_diagnostics.py` | 升降舵自身上下表面相对运动 | elev 原始表面+振型→内部/蒙皮相对运动指标 |
| `Nastran/elevator_repair_study.py` | 原修复前基准审计与全局模态比较 | 原 deck/OP2→修复证据；保留，不在整理中启动 |
| `Nastran/fuselage_box_study.py` | 保留/删除尾隔框的 SOL103 对照 | 两个结构方案→MAC/频率/接口运动决策；真实求解入口 |
| `Nastran/displacement_diagnostics.py` | SOL144 位移摘要 | 静气弹 OP2→部件位移/转角诊断 |
| `Nastran/reference_check.py` | BDF ID、梁图、卡片引用自检 | 建模数据→引用错误/连接问题 CSV |
| `Nastran/validation.py` | 通用网格/压力/载荷验证汇总 | 预处理与载荷数据→诊断报告 |

### 7.2 气动几何、耦合、配平和求解

| 文件 | 功能 | 输入→输出/当前用途 |
|---|---|---|
| `Nastran/caero_geometry.py` | 三角投影并集、连续截面、贴合条带、中面及主翼参考量 | 真正 Zone 区域→流向 CAERO 几何；不以全局包围盒跨空区 |
| `Nastran/caero_model.py` | CAERO1、控制面、SPLINE/SET1、AEROS 数据与写卡 | 表面/内部结构→气动 INCLUDE、控制面及耦合摘要；旧 CAERO2 能力保留但 MA37 禁用 |
| `Nastran/caero_preview.py` | Zone/CAERO 顶视叠加预览 | 几何模型→诊断图片 |
| `Nastran/caero_convergence.py` | 固定几何/节点集的嵌套静气弹面板复核 | 各离散与求解结果→配平/导数收敛、容差验证 |
| `Nastran/spline_writer.py` | SPLINE6 历史路径及内部蒙皮 RBE 耦合写出 | 结构/气动 ID 与梁模型→连接 INCLUDE；不能统一改写两端分量 |
| `Nastran/case_control.py` | SOL101/103/144 主文件与工况控制 | 配置+INCLUDE→主 BDF；含旧 GUI 写出工具，不代表当前主线需要 GUI 副本 |
| `Nastran/analysis_sequence.py` | 顺序执行、OP2 校验、阶段阻断、管理诊断与旧 GUI 清理 | SOL103→SOL144/SOL145；失败不读取旧 OP2 |
| `Nastran/trim_support.py` | 最小自由飞行参考平移自由度选择 | 结构节点→支撑/稳定约束；不通过删除梁壳连接避冲突 |
| `Nastran/trim_diagnostics.py` | 力/力矩平衡、导数、迭代与矩阵警告分类 | F06/OP2→配平与数值可信度报告 |
| `Nastran/runner/__init__.py` | 求解器运行子包 | 包标记 |
| `Nastran/runner/runner.py` | `run_nastran`、RunResult、输出锁及固定名称清理 | BDF+MSC 安装→F06/OP2/LOG；进程与结果完整性控制 |
| `Nastran/pynastran_adapter.py` | pyNastran 版本/字段/特殊卡片适配 | 卡片对象→BDF 文本及读写接口 |
| `Nastran/card_comments.py` | 按字段格式生成卡片注释 | 卡片名/字段→对齐注释 |
| `Nastran/aero_rigid_mesh.py` | 历史外部压力气动网格/AEROS | DAT表面→AEGRID 等；当前 CAERO 主线旁路 |
| `Nastran/aero_trim.py` | 旧外部压力状态变量、TRIM/UXVEC/AEPRESS 写出 | 配置/压力状态→气动载荷 INCLUDE；兼容，不等于已验证外部压力 SOL144 |
| `Nastran/anglea_pressure.py` | 多攻角外部压力状态模型 | 各 DAT/映射→攻角压力基及载荷状态 |
| `Nastran/pressure_mapping.py` | 面压力到节点载荷/Cp 映射 | 有压力的旧表面数据→PressureMapping；CAS 无压力 |
| `Nastran/dmij_writer.py` | 外部压力/力矩阵写出 | 映射与单位模式→DMIJ/DMIK 等历史矩阵 |

### 7.3 开环颤振与根诊断

| 文件 | 功能 | 输入→输出/当前用途 |
|---|---|---|
| `Nastran/flutter.py` | FlutterSettings、AERO/MKAERO/FLFACT/FLUTTER、独立 SOL145 组织 | 共用结构+CAERO→开环 deck、扫点/搜索与摘要 |
| `Nastran/flutter_search.py` | 物理动压括区、细化、质量参与度、原生向量及分支匹配 | F06/OP2→根轨迹、真实 crossing 或受限下界 |
| `Nastran/flutter_diagnostics.py` | 原生 flutter 表、增长率/阻尼、图与临界诊断 | 求解输出→逐点数据及曲线；POINT 不等于结构模态阶次 |
| `Nastran/flutter_density.py` | 固定 Mach、速度、变密度比搜索与模态截断/准入 | 共同物理 q→各 subcase 与对照；不重复缩放动压 |
| `Nastran/flutter_benchmark.py` | 官方 V14501Q 与 PK 验证变体、密集 sweep | 安装目录参考输入副本→阳性搜索验证；不修改安装原文件 |
| `Nastran/flutter_verification.py` | 有限统一 E 软化验证与同分支括区审计 | 验证配置→SOL103/SOL145；不作为物理设计方案 |
| `Nastran/flutter_rigid_elastic.py` | 刚体纯度、完整/排除刚体基对照、小实根轨迹 | 原始 50/44 阶结果→分类状态和弹性下界证据 |
| `Nastran/caero_flutter_mesh.py` | coarse/medium/fine、尾流协调和 box 尺寸审计 | 固定父几何/SPLINE→三档离散；保留质量警告 |
| `Nastran/flutter_mesh_convergence.py` | 三档 matched elastic branch 对照组织 | 实际同 q 结果→频率/g/MAC及准入结论 |
| `Nastran/flutter_responses.py` | 四动压 gcrit、删失安全数据导出、设计汇总与 aero_method 接口 | 有验收的根→响应表；未实现方法不静默退回 DLM，未验证结果不进入正式训练 |

### 7.4 原生 ASE 与状态空间转换

| 文件 | 功能 | 输入→输出/当前用途 |
|---|---|---|
| `Nastran/ase_elevator.py` | 阶段1/2升降舵语义审计、动态下洗、矩阵导出与反向输入 | 冻结 SOL144/145→D1JE/D2JE、Q 控制列、阶段验收 |
| `Nastran/ase_actuator.py` | 阶段3原生 TF 执行机构与理论极点复核 | 阶段2→隔离/联合原生求解与极点报告 |
| `Nastran/ase_feedback.py` | 阶段4/5物理局部速率传感器、反馈方程和根跟踪 | 阶段3+GRID/Kq→真实闭环求解、原生/补表根与审计 |
| `Nastran/ase_validation.py` | 阶段6严格只读总审计 | 已有BDF/F06/OP4/OP2/清单→`ASE_SINGLE_POINT_VALIDATED`；不调用MSC |
| `Nastran/ase_state_space.py` | 全50阶配平参考、原生矩阵、可控观建议、Roger对象/极点门禁 | 原生阶段结果→候选NPZ/MAT、诊断；目前未通过 |
| `Nastran/roger_rfa.py` | Roger 实系数拟合、权重、频域求值及力滞后实现 | M/C/K与Q→系数/状态空间；数学内核，不自行宣称验证 |
| `Nastran/rfa_conversion.py` | 变量投影、有限lag优化、分块残差、PK算子、子空间与实现闭合 | 原生频域/根→转换链纯数值验证 |
| `Nastran/ase_rfa_validation.py` | Phase A–H 转换链审计组织 | 24点/已有候选→残差、PK/实现/极点门禁；不新增MSC |
| `Nastran/ase_rfa_refinement.py` | 预锁定训练/留出/盲检的真实36点加密 | 24点与残差→MKAERO计划、真实求解及36点索引/拟合 |
| `Nastran/weighted_roger.py` | 训练专属平滑权重、斜率目标、互斥分块、共享/独立lag | TRAIN 数据→加权拟合及组装；不访问测试集调参 |
| `Nastran/ase_rfa_weighted.py` | 36个预定加权/分块候选及条件E–H组织 | 36点冻结数据→候选、独立验收及失败报告 |
| `Nastran/native_low_k.py` | k写卡/输出/OP4映射、原生缓存追踪、低频真实诊断与修正36点 | 冻结原生基→局部DMAP诊断副本和新矩阵；不修改安装源码 |
| `Nastran/ase_elastic.py` | 原第7–50阶提取、目标频带、elastic-only Roger与闭合 | 原生50阶→44阶诊断/候选；保留刚体诊断但不入该对象 |
| `Nastran/elastic_ms_reference.py` | 新36点、44弹性、单物理状态原生SOL145参考 | 冻结结构/气动/模态→reference36原始结果与坐标审计 |
| `Nastran/minimum_state.py` | Karpel因子化MS、交替拟合、分母根优化、输出秩容量及实现 | `A0+A1p+A2p²+D(pI+diagβ)^−1Ep`；每根一个标量气动状态 |
| `Nastran/ase_minimum_state.py` | 参考36→有限MS候选→条件PK/状态空间门禁 | 当前推进主入口；拟合失败则后续NOT_RUN，不沿用旧TRUE |

## 8. 测试逐文件说明

本次保留全部测试源码。`tests/test_bdf_writer.py` 等虽包含旧路径，仍覆盖兼容及核心写卡行为；“测试文件较大/较旧”不是删除依据。

| 文件 | 覆盖内容 |
|---|---|
| `tests/__init__.py` | 测试包标记 |
| `tests/test_analysis_sequence.py` | 顺序执行、失败阻断、共享结构与完整几何 |
| `tests/test_ase_actuator.py` | TF系数、执行机构理论根、增益/矩阵位置 |
| `tests/test_ase_elastic.py` | 44阶提取、频带、独立集及弹性门禁 |
| `tests/test_ase_elevator.py` | AESURF/AELIST、铰链、j/e映射和下洗方向 |
| `tests/test_ase_feedback.py` | 速率TF、命令替换、传感器/反馈残差与根身份 |
| `tests/test_ase_rfa_refinement.py` | 36点写卡、预锁定盲检、矩阵索引与真实证据只读检查 |
| `tests/test_ase_state_space.py` | Roger已知模型、控制列、二阶项、实现及极点 |
| `tests/test_ase_validation.py` | 阶段6证据/警告/根完整性/总标志失败阻断 |
| `tests/test_bdf_writer.py` | 卡片格式、结构/梁/壳/连接/压力/质量及兼容写出 |
| `tests/test_beam_shell_connections.py` | 力矩连接两端分量、满秩和稳定梁方向 |
| `tests/test_caero_convergence.py` | 固定几何/SPLINE及嵌套面板收敛回归 |
| `tests/test_caero_model.py` | 升力面几何、控制面、机身禁用、耦合引用 |
| `tests/test_fixed_alpha_trim.py` | 10°固定攻角、自由载荷因子、单位和矩阵告警 |
| `tests/test_fluent_case_reader.py` | CAS wall数量/面数、缩放、拓扑与非法输入 |
| `tests/test_flutter.py` | SOL145配置、动态卡、MKAERO、单位与参数化 |
| `tests/test_flutter_mesh_convergence.py` | 三档网格、质量/尾流、匹配响应和汇总门禁 |
| `tests/test_flutter_rigid_elastic.py` | 非单位广义质量参与度、根分类与44阶映射/下界 |
| `tests/test_flutter_search.py` | 分支交换、括区、细化、实根/振荡根和删失数据 |
| `tests/test_flutter_soft_verification.py` | E缩放、质量不变、有限搜索及验证状态 |
| `tests/test_fuselage_box.py` | 真实截面、箱段包络、相容性和几何约束 |
| `tests/test_mesh_preprocess.py` | 坐标、共享节点、部件与表面预处理 |
| `tests/test_minimum_state.py` | 已知因子化MS、训练隔离、输出秩下界、实现/控制闭合及门禁 |
| `tests/test_modal_energy.py` | 逐模态二维单元ID/能量数组读取，防漏读假通过 |
| `tests/test_native_low_k.py` | 原生k映射、缓存qualifier、追踪与修正条件 |
| `tests/test_pressure_mapping.py` | 面压力/节点载荷/Cp与参考量兼容 |
| `tests/test_rfa_conversion.py` | 归一化、优化约束、留出、PK/频响与只读集成 |
| `tests/test_runner.py` | 输出锁、固定文件名、失败/旧结果误读防护；使用模拟求解进程 |
| `tests/test_tecplot_reader.py` | 旧DAT读取、压力位置和异常输入 |
| `tests/test_weighted_roger.py` | 平滑权重、盲检隔离、斜率、分块掩码和状态数 |

## 9. 文档与输入数据逐文件说明

### 9.1 专题文档

这些文档说明各入口的目标和验收方法，**文档存在不代表对应验收已PASS**。物理状态以输出验收表为准。

| 文件 | 功能 |
|---|---|
| `docs/MA37_longitudinal_box.md` | 纵向箱段延伸和尾隔框对照 |
| `docs/MA37_elevator_central_repair.md` | 升降舵畸变、力矩连接及中央箱段修复 |
| `docs/MA37_trim_workflow.md` | MA37顺序模态/静气弹配平操作 |
| `docs/MA37_F06_reading.md` | 配平变量、六列导数、力矩/平衡及单位阅读 |
| `docs/MA37_flutter_workflow.md` | 开环SOL145、动态气动、搜索和诊断 |
| `docs/MA37_soft_flutter_verification.md` | 有限验证型软化工况及边界 |
| `docs/ase_elevator_coupling.md` | 阶段1/2动态升降舵通道 |
| `docs/ase_actuator_verification.md` | 阶段3执行机构TF与极点 |
| `docs/ase_feedback_verification.md` | 阶段4/5局部速率与小增益反馈 |
| `docs/ase_single_point_validation.md` | 阶段6严格只读报告门禁 |
| `docs/ase_state_space.md` | 配平增量参考、全阶Roger及控制对象门禁 |
| `docs/ase_rfa_validation.md` | 转换链A–H及失败来源分层 |
| `docs/ase_rfa_refinement.md` | 真实36点加密与独立盲检 |
| `docs/ase_rfa_weighted.md` | 权重、斜率、A/B/C分块候选 |
| `docs/native_low_k_audit.md` | 低频原生平台、缓存与索引审计 |
| `docs/ase_elastic_state_space.md` | 弹性子系统、有效频带和Roger闭合 |
| `docs/ase_minimum_state.md` | 新36点参考、因子化MS、有限候选及停止条件 |
| `docs/project_output_inventory.csv` | 清理后每个保留输出的路径、用途、生成模块、证据类型和保留原因 |
| `docs/project_cleanup_manifest.csv` | 每个删除候选的大小、理由、阶段及实际执行状态；不是新的物理验收记录 |

### 9.2 输入数据

| 文件 | 用途/保留理由 |
|---|---|
| `data/MA37/MA37_5.0.cas` | 当前唯一主线结构表面来源；真实Pointwise/Fluent ASCII Case |
| `data/MA/case_001_Ma0.6_AoA0.dat` | 历史MA4.1零攻角DAT，旧配置和测试兼容 |
| `data/MA/case_002_Ma0.6_AoA5.dat` | 历史MA4.1五度外部压力数据 |
| `data/MA/case_003_Ma0.6_AoA10.dat` | 历史MA4.1十度外部压力数据 |
| `data/HTFJ/0.dat` | 历史HTFJ原始DAT样本，未作为MA37主线输入 |
| `data/HTFJ/1.dat` | 历史HTFJ原始DAT样本 |
| `data/HTFJ/6.dat` | 历史HTFJ原始DAT样本 |
| `data/HTFJ/HTFJ.dat` | 历史HTFJ表面样本 |
| `data/HTFJ/HTFJ_coarse.dat` | 历史HTFJ粗网格样本 |
| `data/HTFJ/Struc/HTFJ_coarse.dat` | 旧独立结构网格配置输入 |
| `data/HTFJ/AOA/0.dat` | 旧多攻角外部压力参考状态 |
| `data/HTFJ/AOA/5.dat` | 旧多攻角外部压力五度状态 |
| `data/HTFJ/AOA/10.dat` | 旧多攻角外部压力十度状态 |
| `data/HTFJ/AOA/15.dat` | 旧多攻角外部压力十五度状态 |
| `data/DD/5.dat` | 历史DAT输入样本；用途不扩展推断，保留用户数据 |
| `data/empty144.bdf` | 历史SOL144最小输入样本；非当前物理模型 |

## 10. 输出目录、文件类型与证据关系

完整逐文件清单见 [project_output_inventory.csv](docs/project_output_inventory.csv)。索引描述的是文件用途和保留理由，不替代F06/OP4的物理验收。

| 输出目录 | 功能/当前保留策略 |
|---|---|
| `output/MA37_analysis/` | 默认SOL103/SOL144、静气弹/网格/容差诊断；保留完整最新结果及失败结论 |
| `output/MA37_sol103/` | 独立模态、尾隔框保留/删除及升降舵修复对照；全部保留 |
| `output/MA37_flutter/` | 开环正式结果；Mach/模态基/物理参数化对照、气动网格对照均保留，避免破坏ASE来源 |
| `output/MA37_flutter_benchmark/` | 官方原例及PK自动/密集阳性验证原始证据；保留 |
| `output/MA37_flutter_soft_verification/` | 已有限执行的历史验证型软化；不继续缩小刚度，本次保留现有独立试算证据 |
| `output/MA37_ase/` | 冻结阶段1–6，包含本次后续数据链前置；整目录保留原位 |
| `output/MA37_ase_state_space/` | 未验证全阶候选、转换链、加权/分块、低频数据和弹性/MS结果；保留失败结论及原始数据 |
| `.../native_low_k_diagnostics/corrected_36/` | 当前修正36点原生Q/M/C/K及来源；必须保留 |
| `.../elastic_minimum_state/elastic_sol145_reference_36/` | 当前44弹性主参考，不再用旧24点作为MS主参考；必须保留 |
| `output/MA4_1_*` | 历史MA4.1结果；保留当前未编号入口结果及诊断，清理无引用备份和已废弃试验原始副本 |
| `output/HTFJ_*` | 历史兼容结果；保留用户/版本库数据及入口结果，清理无引用GUI和临时文件 |

同类输出子目录采用以下统一解释；完整具体路径由输出索引列出，不为每个Mach、gain或重复文件另造架构。

| 子目录/路径模式 | 功能 |
|---|---|
| `diagnostics/` | 对应分析族的质量、几何、模态、根、配平、收敛及准入表 |
| `mach_0_*/` | 固定该Mach的实际动压/密度比求解；不是新结构模型 |
| `rigid_elastic_validation/.../full_basis/` | 原50阶完整结构子空间结果 |
| `rigid_elastic_validation/.../elastic_only/` | 同一50阶提取中仅选原7–50阶弹性坐标；后续旧参考仍为证据依赖 |
| `pk_tolerance_check/`、`parameterization_check/` | 固定模型下的PK容差及物理动压路线一致性复核 |
| `aero_mesh_convergence/.../coarse/medium/fine/` | 父几何/SPLINE一致的三档离散及实际根对照，不能仅凭目录名认定收敛 |
| `aero_mesh_convergence/paired_pk_validation/` | 对照用共同PK/模态设置的复核结果 |
| `MA37_sol103/keep_aft_bulkhead/`、`remove_aft_bulkhead/` | 隔框保留/删除结构对照；目录存在不代表默认采用删除方案 |
| `MA37_sol103/comparison/` | 升降舵/中央箱段修复基准及匹配模态比较 |
| `MA37_flutter_soft_verification/sE_*/` | 有限统一E缩放验证档位，不是正式设计模型 |
| `MA37_ase/stage1/sol144/`、`sol145/` | 单状态静态/开环基准复现 |
| `MA37_ase/stage2/`及正/负输入子目录 | 原控制下洗、单位输入反号和原结构气动力块不变审计 |
| `MA37_ase/stage3/isolated/`、`coupled/` | 原生TF自身极点与执行机构→气动力→机体联合极点 |
| `MA37_ase/stage4/` | 局部速率传感器无反馈验证 |
| `MA37_ase/stage5/zero/positive_half/positive_full/negative_half/negative_full/` | 五个已锁定小增益求解结果 |
| `MA37_ase/stage6/`、`native_audits/` | 独立总验收、对原生矩阵/根的只读重审及报告 |
| `MA37_ase_state_space/native_root_audit/` | 各gain原生根的转换模型参照审计，不是新闭环求解 |
| `rfa_conversion_diagnostics/` | Roger转换链A–H及原24点残差 |
| `rfa_frequency_refinement/coupled/` | 第一轮真实36点求解原始数据；需与修正36点区别 |
| `weighted_roger_diagnostics/` | 预定权重/分块候选、低频斜率和失败结论 |
| `native_low_k_diagnostics/low_probe/low_probe_uncached/` | 定点低频MSC核/缓存机制诊断副本，不是额外训练集 |
| `native_low_k_diagnostics/corrected_36/coupled/` | 固定原生模态基、缓存qualifier修正后的真实36点GAF来源 |
| `elastic_only/` | 44弹性Roger有效频带、拟合及条件闭合 |
| `elastic_minimum_state/`及`elastic_sol145_reference_36/` | 有限MS候选与当前统一36点44弹性原生参考 |
| 历史MA4.1校准/扩面积子目录 | 留存汇总CSV/图；未受依赖保护的原始大副本已按清单删除，不再承诺完整重审 |

### 10.1 文件家族功能

| 类型/路径模式 | 功能与注意事项 |
|---|---|
| `main_sol*.bdf`、`main_actuator.bdf`及INCLUDE | 正式求解输入；保留实际INCLUDE/ASSIGN依赖，不单独删被引用文件 |
| `structure_model*.bdf`、`surface_beam*coupling.bdf` | 结构/质量与梁壳连接；跨分析共享内容是冻结依据 |
| `caero*model.bdf`、`flutter_parameters.bdf`、`actuator_model.bdf` | 气动几何/离散/插值、动态气动、原生TF方程 |
| `*.f06` | 数值结果、原生根、配平/载荷、消息及矩阵诊断；是验收证据，不是仅供GUI的文件 |
| `*.f04`、`*.log` | 执行和模块/完成状态；必须与同次F06配套核对 |
| `*.op2` | 结构模态、复特征向量、位移/应力等原生结果；不可因容量大就删除 |
| `native_matrices.op4`、`elastic_native.op4` | 原生M/C/K/物理模态映射和相关矩阵；不能用理论单位矩阵替代 |
| `gaf_*.op4` | 各Mach/k的原生QHH；文件序号必须结合索引/F06计数，不自行假定 |
| `frozen_native_basis.op4` | 原生模态基输入/冻结导出，可能被INPUTT4引用；不是可随意删的重复矩阵 |
| `native_generalized_matrices.npz`、`elastic_native_matrices.npz` | 原生矩阵的有顺序提取副本，仍须追溯OP4及mode mapping |
| `*candidate*.npz`、未验证`ase_state_space.npz/.mat` | 拟合/状态空间候选；文件存在不表示门禁PASS |
| `*validation_summary.csv`、`stage_acceptance.csv` | 各阶段独立门禁和状态；FAIL/NOT_RUN/UNVERIFIED必须保留 |
| `evidence_manifest.csv`、`frozen_inputs.csv`、`reference_evidence.csv` | 原文件关联及SHA256；被列入后不能不更新证据逻辑就删除源文件 |
| `*mode_mapping*.csv`、`*gaf_index*.csv`、`*tf_audit*.csv` | 坐标顺序、频率/文件索引和TF系数审计 |
| `*roots*.csv`、`*branch*.csv`、`*comparison*.csv` | 原生/重构根来源、分类、匹配和误差；POINT非身份，实根g留空 |
| `*fit*.csv`、`*residual*.csv`、`*candidate_summary.csv` | 拟合与独立测试证据；训练PASS不能替代留出/盲检 |
| `*.vtk`、`*.png` | 几何、box、下洗及根轨迹可视化；诊断图不是新的求解几何 |
| `*.db`、`*.db.jou`、`*.xdb`、`patran_conf.ini` | GUI/后处理数据库与设置；保留无法可靠判定可替代性的用户产物 |
| `parsed_dataset.pkl`、`*.op2.h5` | 读取/后处理副本；正式或冻结目录内本次不清除 |

### 10.2 冻结与依赖保护

保护集合由以下来源合并并沿INCLUDE/ASSIGN递归闭合：验收清单引用、现有代码/JSON中的文件输入、完整正式MA37目录、原生矩阵与当前参考，以及版本库已经跟踪的输出样本。源码、配置、用户输入和有效测试不删除。

SHA256核对覆盖验收直接引用和源码/配置/输入；完整正式结果另核对存在性、大小及修改时间。本次不改写旧清单以掩盖缺失，不以重新生成替代冻结证据。目录只读意味着不仅保留主F06，也保留相关矩阵、根向量、索引和失败报告。

旧MA4.1校准/副翼扩展试验的汇总CSV/图保留，但无引用的试验原始大文件可删除；这些汇总代表历史数值记录，并不承诺仍能用原副本完整重审。需要重算时应运行对应兼容入口，而不是把缺失旧副本当作新结果。

## 11. 本次清理与验证记录

删除清单见 [project_cleanup_manifest.csv](docs/project_cleanup_manifest.csv)。每行包含路径、字节数、原修改时间、理由、清理阶段、是否初始文件、执行状态和错误。只有 `DELETED` 计入释放空间；占用或修改异常不能强制删除。

本次允许的清理类别：

- 可再生成Python/pytest缓存；包含1,179个已被Git跟踪的缓存文件，其中23个以`.pyc`结尾，其余为编号缓存备份。不回退现有源码修改。
- 完成后的测试临时输出和根目录旧运行stdout。
- 无依赖的早期外部压力调试副本、Nastran编号/时间戳备份。
- 无依赖的旧GUI专用BDF及读取/求解临时文件。
- 已被MA37取代的MA4.1校准原始副本、已取消副翼扩面积试验原始副本；汇总CSV/文档/图片保留。

### 11.1 实际清理统计

| 项目 | 实际结果 |
|---|---|
| 清理前 | 7,311个文件，约55.10 GiB |
| 删除原有文件 | 4,023个，5,643,673,051 bytes，约5.26 GiB |
| 清理后 | 3,291个文件，约49.85 GiB，含本次新增的3个交付文件 |
| 失败或跳过的删除 | 0 |
| Python/pytest缓存 | 2,945个 |
| 测试临时输出 | 126个 |
| 无引用编号/时间戳求解备份 | 493个/93个 |
| 其他已核实冗余 | 366个，具体类别与路径见删除清单 |
| 清理后保留输出索引 | 3,127个文件，逐项说明用途和保留理由 |

容量按`1 GiB = 1024^3 bytes`计。统计不包含`.git`和本次整理工具的临时目录；整理工具在交付前删除。清理后文档补充可能使字节数略变，因此总容量按两位小数报告。测试后再次扫描的新增清理候选为0。

正式MA37分析、颤振、ASE阶段1–6、原生GAF、36点参考及未通过的拟合证据保持原位。保留证据优先于最大化释放空间；没有按文件体积、未跟踪状态或名称中包含`test`而删除文件。

### 11.2 完整性与回归验证

| 检查 | 实际结果 |
|---|---|
| 不可变文件SHA256 | 1,123个全部一致 |
| 保护集合存在性、大小与修改时间 | 2,515个全部一致 |
| 作者文件说明覆盖 | 164个源码/配置/测试/文档等文件全部覆盖 |
| 输出索引 | 与保留输出文件集合一致，无遗漏或过时条目 |
| 本文档链接 | 检查通过，无失效本地链接 |
| 回归测试 | 345项，0失败、0错误、1项跳过，耗时85.251 s |
| 新MSC求解 | 0次；测试包装显式阻止原生求解器启动，未记录启动尝试 |

测试命令等价于`D:\anaconda3\envs\pyNastran\python.exe -B -m unittest discover -s tests`；执行时额外禁止写入字节码，并对原生MSC启动加保护。测试中负向样例的FAIL文本以及已有RFA失败状态不是本轮新增物理求解结果。

本轮未修改物理源码、分析配置或有效回归测试。除新增文档/索引/清单外，仅补充缓存忽略规则和早期文档导航提示；Git中显示的缓存删除属于本次授权清理，原有工作区修改保持不变。

不自动提交、不移动正式目录、不运行MSC、不修复RFA、不改变物理参数。本次文件整理不撤销任何已有FALSE、FAIL或UNVERIFIED状态。
