# MA4.1 SOL103 配置说明

> 本文保留 MA4.1 阶段字段及默认值说明。当前 MA37 默认配置、分布质量、梁壳连接和 ASE 验收状态请以 [organize.md](organize.md)、`config.py` 及专用 JSON 为准。

当前默认配置 [project_config.json](/E:/Project/PanxDissertation/AeroCtrlStruc/project_config.json) 用于 MA4.1 整机自由-自由模态分析。原 MA4.1 SOL144 配置保存在 [project_config_ma4_1_sol144.json](/E:/Project/PanxDissertation/AeroCtrlStruc/project_config_ma4_1_sol144.json)。

## 当前分析路径

- 输入：`data/MA/case_001_Ma0.6_AoA0.dat`。该文件包含与 MA4.1 相同的 9 个 Zone；SOL103 只使用几何，不使用压力载荷。
- 坐标：原始 `(x,y,z)` 转换为 `(x,z,y)`，计算坐标为 `x` 向后、`y` 向右、`z` 向上。
- 单元：外表面使用 `CTRIA3/PSHELL`；主翼内部采用 `PSHELL` 腹板/肋板与 `CBEAM/PBEAM` 缘条组成的翼盒；翼盒角点通过局部 `RBE2 123` 连接蒙皮，其他骨架仍使用 `RBE3 123`。
- 质量：`mass_model = shell`；壳和梁的材料密度参与质量矩阵，质量工况将机身剩余非结构质量的 80% 以框架节点 `CONM2` 计入，20% 保留为机身蒙皮 NSM。
- 求解：仅启用自由-自由 `SOL 103`，提取 30 阶，包括前六个刚体模态。

## 五站位机翼骨架与机身半硬壳骨架

`wing_skeleton_chains` 定义左右两条连续机翼链：

```json
"wing_skeleton_chains": [
  ["l_wing", "l_m_wing"],
  ["r_wing", "r_m_wing"]
]
```

每侧依次生成固定翼翼根、固定翼中部、固定翼/变形翼接口、变形翼中部和翼尖五个站位。接口只生成一次，共享同一组 GRID。翼尖站位向内收缩 2%，以保证局部 RBE2 能找到三个互不重复的上、下蒙皮节点。

`wing_box_spar_chord_fractions = [0.2, 0.65]` 表示前后翼梁位于局部弦长 20% 和 65%。每侧生成 30 个上/中/下内部节点、16 个翼梁腹板半面、10 个肋板半面、16 根上下翼梁缘条和 20 个局部 RBE2。

`wing_box_skin_connection_components = "123"` 表示 RBE2 只传递平移，避免照搬参考模型的 `123456` 而锁死壳面转动。同一蒙皮自由度只允许从属于一个翼盒 RBE2。

机身按当前 MA4.1 配置生成 16 道环向框、12 根连续纵向梁和 5 道 4 mm PSHELL 隔框。框架节点位于机身外蒙皮包络内，框—纵梁—隔框形成单一连通分量；框架节点通过 RBE3 与附近蒙皮节点传递运动和载荷。

## SOL103 关键参数

- `modal_structural_strategy = "shell_internal_skeleton"`：停用等效中心梁刚度，仅保留壳和真实内部骨架。
- `sol103_boundary_mode = "free_free"`：不写 SPC，模拟自由飞行整机。
- `sol103_extract_elastic_only = false`：保留六个刚体模态用于完整性检查。
- `sol103_num_modes = 30`：总共提取 30 阶。
- `param_post = -1`：生成可由 pyNastran 读取的 OP2。
- `ESE(PLOT)=ALL`：将模态单元应变能写入 OP2，用于区分外蒙皮、腹板、肋板和缘条的贡献。
- `nastran_command_args = ["memory=8gb"]`：避免 MSC Nastran 按整机物理内存自动申请约 32 GB 开放内存而在分页文件不足时启动失败。
- `sol101_enabled = false`、`sol144_enabled = false`：本阶段不生成静力或静气弹主控文件。

运行命令：

```powershell
D:\anaconda3\envs\pyNastran\python.exe main.py --config project_config.json
D:\anaconda3\envs\pyNastran\python.exe main.py --config project_config.json --run
```

## 需要优先标定的参数

当前模型使用 `reference_79t` 质量工况。壳厚承担结构刚度，`PSHELL NSM` 补足非结构质量，使总质量闭合到 79 t；二者不可再通过统一加厚蒙皮混合标定。

- 机身/固定翼/变形翼/舵面与尾翼等效厚度分别为 8/6/5/4 mm。
- `MAT1` 使用常温铝合金基线 `E=70 GPa`、`nu=0.33`、`rho=2700 kg/m3`。
- `pshell_bending_inertia_ratio=1.0`，恢复物理壳弯曲刚度；不再用 100 倍弯曲系数掩盖内部结构不足。
- 当前未虚构发动机、油箱和设备集中质量；获得真实数据后在质量工况的 `concentrated_mass_items` 中增加。

当前翼盒和机身骨架基准结果：总质量 `78999.99999999988 kg`，`CG_y` 约 `0.192 mm`；机身框架 CONM2 转移质量约 `36.457 t`，机身保留蒙皮 NSM 约 `9.114 t`，符合 80/20 质量路径。前六阶为刚体模态，第七阶第一弹性频率为 `0.6395 Hz`，低于 2 Hz 初筛线，但不属于机构模态。当前机翼和机身局部残差诊断分别约为 `1.039` 和 `1.003`，仍未通过 10% 工程筛选；这说明还需要继续标定翼盒/蒙皮刚度和局部连接，不能把低频结果解释为机身框数量不足。

2.5 mm 中面板对比使第一弹性频率变化约 `-0.67%`，前四个弹性模态最低 MAC 为 `0.99995`，且没有改善鼓包判据，因此默认继续采用无中面板翼盒。当前 `±20%` 灵敏度表明：全局 PSHELL 弯曲参数影响约 `-8.47%/+7.57%`；翼盒腹板约 `+0.07%/-0.07%`；翼盒肋板约 `+0.03%/-0.03%`；机身框、纵梁和隔框均约 `0.1%` 量级。后续应优先核查翼根载荷路径、翼盒高度、缘条轴向面积和外蒙皮/局部连接建模，而不是继续增加机身框数量。

下一阶段应依据真实目标重心、惯量或参考模态频率调整：

- `component_thickness_map`：各部件 PSHELL 等效厚度。
- `fuselage_skin_nsm_retained_fraction` 与 `fuselage_frame_mass_fraction`：机身 20/80 非结构质量路径。
- `internal_wing_spar_area/i1/i2`：翼梁截面面积和惯性矩。
- `internal_wing_rib_area/i1/i2`：翼肋截面面积和惯性矩。
- `wing_box_spar_web_thickness`、`wing_box_rib_thickness`：翼盒腹板和肋板厚度。
- `internal_fuselage_frame_*`、`internal_fuselage_longeron_*`：机身框梁和纵梁截面。
- `material_properties`：材料弹性模量、泊松比和密度。

不要同时恢复等效中心梁和内部骨架刚度，否则会重复计入结构刚度。

## 诊断文件

- `wing_skeleton_summary.csv`：五站位几何、前后梁节点和接口信息。
- `skeleton_connectivity.csv`：零长度梁、机翼链连通性和 RBE3 覆盖情况。
- `fuselage_structure_summary.csv`：16 道框、12 根纵梁、5 道隔框及框节点明细。
- `fuselage_frame_mass_distribution.csv`：192 个框架质量站点、CONM2 质量分配和闭合误差。
- `modal_mass_properties.csv`：壳、梁、翼盒、NSM、框架 CONM2 分项质量以及总质量、重心和惯量。
- `modal_summary.csv`：模态阶次、特征值、频率、周期、广义质量和刚体/弹性分类。
- `modal_component_displacement.csv`：每阶模态在各部件上的最大归一化平移和转动。
- `wing_skin_bulging_summary.csv`：机翼参与度、局部刚性截面残差及鼓包指数；验收只统计机翼位移达到整机最大位移 50% 的模态。
- `wing_box_strain_energy_summary.csv`：外蒙皮、翼梁腹板、肋板、缘条及其他梁的模态应变能占比。
- `wing_box_middeck_comparison.csv`：基础翼盒与 2.5 mm 中面板方案的频率、鼓包和 MAC 对比。
- `fuselage_skin_bulging_summary.csv`：按 RBE3 蒙皮支撑运动拟合的机身局部残差和鼓包指数。
- `modal_effective_mass.csv`：X/Y/Z 三方向模态有效质量及累计参与比例。
- `modal_sensitivity_summary.csv`：PSHELL、翼盒腹板/肋板、机身框/纵梁/隔框共八组刚度参数的 `±20%` 扰动结果。

自由-自由模型应只有六个接近零频率的刚体模态。若第七阶仍接近零，通常意味着部件断开或存在机构自由度，应先检查 `skeleton_connectivity.csv` 和接口处 RBE3。
