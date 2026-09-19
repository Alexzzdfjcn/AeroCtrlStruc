# MA4.1 SOL103 配置说明

当前默认配置 [project_config.json](/E:/Project/PanxDissertation/AeroCtrlStruc/project_config.json) 用于 MA4.1 整机自由-自由模态分析。原 MA4.1 SOL144 配置保存在 [project_config_ma4_1_sol144.json](/E:/Project/PanxDissertation/AeroCtrlStruc/project_config_ma4_1_sol144.json)。

## 当前分析路径

- 输入：`data/MA/case_001_Ma0.6_AoA0.dat`。该文件包含与 MA4.1 相同的 9 个 Zone；SOL103 只使用几何，不使用压力载荷。
- 坐标：原始 `(x,y,z)` 转换为 `(x,z,y)`，计算坐标为 `x` 向后、`y` 向右、`z` 向上。
- 单元：外表面使用 `CTRIA3/PSHELL`，内部骨架使用 `CBEAM/PBEAM`，局部连接使用 `RBE3 123`。
- 质量：`mass_model = shell`，壳和梁的材料密度参与质量矩阵，不生成 `CONM2`。
- 求解：仅启用自由-自由 `SOL 103`，提取 30 阶，包括前六个刚体模态。

## 五站位机翼骨架

`wing_skeleton_chains` 定义左右两条连续机翼链：

```json
"wing_skeleton_chains": [
  ["l_wing", "l_m_wing"],
  ["r_wing", "r_m_wing"]
]
```

每侧依次生成固定翼翼根、固定翼中部、固定翼/变形翼接口、变形翼中部和翼尖五个站位。接口只生成一次，共享同一组 GRID。

`wing_spar_chord_fractions = [0.2, 0.65]` 表示前后翼梁位于局部弦长 20% 和 65%。每侧生成 10 个主节点、8 根展向翼梁和 5 根翼肋。

`wing_shell_coupling_components = "123"` 表示 RBE3 只传递平移，避免对壳面额外施加刚性转动约束。

## SOL103 关键参数

- `modal_structural_strategy = "shell_internal_skeleton"`：停用等效中心梁刚度，仅保留壳和真实内部骨架。
- `sol103_boundary_mode = "free_free"`：不写 SPC，模拟自由飞行整机。
- `sol103_extract_elastic_only = false`：保留六个刚体模态用于完整性检查。
- `sol103_num_modes = 30`：总共提取 30 阶。
- `param_post = -1`：生成可由 pyNastran 读取的 OP2。
- `sol101_enabled = false`、`sol144_enabled = false`：本阶段不生成静力或静气弹主控文件。

运行命令：

```powershell
D:\anaconda3\envs\pyNastran\python.exe main.py --config project_config.json
D:\anaconda3\envs\pyNastran\python.exe main.py --config project_config.json --run
```

## 需要优先标定的参数

当前壳厚为初始工程估计，质量约 79.35 t，因此当前固有频率只能用于流程和模态形态验证。下一阶段应依据目标质量、重心、惯量或参考模态频率调整：

- `component_thickness_map`：各部件 PSHELL 厚度。
- `internal_wing_spar_area/i1/i2`：翼梁截面面积和惯性矩。
- `internal_wing_rib_area/i1/i2`：翼肋截面面积和惯性矩。
- `internal_fuselage_frame_*`、`internal_fuselage_longeron_*`：机身框梁和纵梁截面。
- `material_properties`：材料弹性模量、泊松比和密度。

不要同时恢复等效中心梁和内部骨架刚度，否则会重复计入结构刚度。

## 诊断文件

- `wing_skeleton_summary.csv`：五站位几何、前后梁节点和接口信息。
- `skeleton_connectivity.csv`：零长度梁、机翼链连通性和 RBE3 覆盖情况。
- `modal_mass_properties.csv`：壳、梁分项质量以及总质量、重心和惯量。
- `modal_summary.csv`：模态阶次、特征值、频率、周期、广义质量和刚体/弹性分类。
- `modal_component_displacement.csv`：每阶模态在各部件上的最大归一化平移和转动。

自由-自由模型应只有六个接近零频率的刚体模态。若第七阶仍接近零，通常意味着部件断开或存在机构自由度，应先检查 `skeleton_connectivity.csv` 和接口处 RBE3。
