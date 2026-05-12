# `project_config.json` 配置说明

## 说明

本文档只解释当前 [project_config.json](/E:/Project/PanxDissertation/AeroCtrlStruc/project_config.json) 中**已经出现**的配置项，定位为“当前项目可直接对照修改的说明书”。

- 若某个配置项在 JSON 中省略，则行为以 [config.py](/E:/Project/PanxDissertation/AeroCtrlStruc/config.py) 中的默认值为准。
- 本文优先解释“当前值在本项目里意味着什么”，而不是把所有潜在配置分支都展开成完整 API 手册。
- 文中提到的输出文件默认指 `main.py --config project_config.json` 生成的 `output/HTFJ_coarse/*.bdf` 与 `diagnostics/*.csv`。

## 1. 输入、输出与案例标识

### `input_dat`
当前值：`data/HTFJ/HTFJ_coarse.dat`

含义：输入的 Tecplot/Fluent 表面网格文件路径。

作用/影响到的输出：决定整个模型的源几何、源压力和 zone 划分；会影响所有后续 `structure_model.bdf`、`aero_rigid_mesh.bdf`、`aero_pressure_dmij.bdf`、`main_sol*.bdf` 的内容。

备注：这是相对路径，解析时相对于 `project_config.json` 所在目录。

### `output_dir`
当前值：`output/HTFJ_coarse`

含义：本案例所有输出文件的目录。

作用/影响到的输出：`main.py` 会把全部 BDF、CSV 和 `parsed_dataset.pkl` 写到这个目录下。

备注：目录不存在时会自动创建。

### `unit_system`
当前值：`SI`

含义：当前项目使用的单位制标签。

作用/影响到的输出：主要写入各个 BDF include 的注释头和说明文本，方便追踪模型单位。

备注：它不会自动做单位换算；真正的几何、厚度、密度、压力数值仍以你提供的配置和输入文件为准。

### `case_name`
当前值：`HTFJ_case`

含义：案例名。

作用/影响到的输出：用于主控 deck 的 `TITLE`，也会进入 `aero_pressure_dmij.bdf` 的说明注释。

备注：若留空，则会退回使用 `input_dat` 文件名主干。

## 2. 飞行状态、压力解释与压力映射

### `reference_point`
当前值：`[0.0, 0.0, 0.0]`

含义：配置层给出的参考点坐标。

作用/影响到的输出：在读取配置后先作为默认参考点参与若干流程；但当前 `beam_conm2 + cg_spc_suport` 路径下，`main.py` 会在等效梁生成后把它更新为“机身梁上最接近整机质心的参考点”。

备注：不要把它理解成最终一定写入 deck 的固定点；当前流程里它是“初始输入”，后续可能被自动更新。

### `p_inf`
当前值：`35601`

含义：自由流静压。

作用/影响到的输出：当前主要写入 `aero_pressure_dmij.bdf` 的说明注释，便于回溯工况。

备注：当前代码不会用它自动推导 `q_inf`。

### `rho_inf`
当前值：`0.52517`

含义：自由流密度。

作用/影响到的输出：当前主要写入 `aero_pressure_dmij.bdf` 的说明注释。

备注：当前代码不会自动用 `rho_inf` 和 `v_inf` 重算 `q_inf`；三者需要你自己保持一致。

### `v_inf`
当前值：`184.8393`

含义：自由流速度。

作用/影响到的输出：当前主要写入 `aero_pressure_dmij.bdf` 的说明注释。

备注：不要误以为它会自动驱动 `AEPRESS` 的 Mach 或 `q_inf`，当前实现里两者都是独立配置。

### `q_inf`
当前值：`8971.365`

含义：动压，是当前压力归一化和 `TRIM` 卡片里真正直接使用的值。

作用/影响到的输出：会写入 `TRIM` 的 `Q` 字段；当 `dmij_value_mode = "cp_per_q"` 时，还用于把压力换算成 `DMIJ` 的无量纲矩阵值。

备注：这是当前最关键的压力标量；不要把它和 `rho_inf/v_inf` 的文本记录混淆。

### `use_cp`
当前值：`false`

含义：输入 `.dat` 里的压力值是否按 `Cp` 解释。

作用/影响到的输出：若为 `true`，压力映射前会先按 `Cp * q_inf` 变成实际压力；若为 `false`，则把输入值直接当作实际压力。

备注：它影响“输入压力如何解释”；`dmij_value_mode` 影响“写入 DMIJ 的值用什么形式表示”，两者不是一回事。

### `pressure_sign`
当前值：`-1.0`

含义：压力换算成力时的符号约定。

作用/影响到的输出：在 `pressure_mapping.py` 中影响力和力矩方向，因此会影响 `load_summary.csv` 和 `aero_pressure_dmij.bdf` 注释里的载荷汇总。

备注：通常用它来统一“外压为正还是负”的工程约定。

### `mapping_method`
当前值：`area_weighted`

含义：压力从单元到节点的映射方法。

作用/影响到的输出：影响 `map_element_pressure_to_nodal()` 的计算结果，进而影响 `aero_pressure_dmij.bdf` 和 `diagnostics/nodal_pressure.csv`。

备注：当前代码只支持 `area_weighted`。

### `dmij_value_mode`
当前值：`cp_per_q`

含义：`aero_pressure_dmij.bdf` 里的 `DMIJ` 矩阵值写成哪种形式。

作用/影响到的输出：`cp_per_q` 时写 `pressure / q_inf`；`actual_pressure` 时直接写实际压力值。

备注：如果你要和 `AEPRESS/DMIJ` 的无量纲压力幅值逻辑配合，通常保持 `cp_per_q` 更一致。

### `dmij_row_component`
当前值：`3`

含义：写入 `DMIJ` 时每一行使用的分量号，即 `GCi` 中的第二个数字。

作用/影响到的输出：直接影响 `aero_pressure_dmij.bdf` 里 `DMIJ` 的行分量定义。

备注：当前只允许 `1/2/3/5/6`。这里的 `3` 是卡片分量号，不是“第三个字段”的意思。

### `extra_pressure_comments`
当前值：`["External aerodynamic trim cards are written to aero_trim.bdf and the DMIJ matrix is written to aero_pressure_dmij.bdf."]`

含义：写入 `aero_pressure_dmij.bdf` 头部注释的附加说明列表。

作用/影响到的输出：每一条字符串都会变成以 `$` 开头的注释行，帮助说明压力矩阵来源和使用方式。

备注：它只影响注释，不影响计算。

## 3. 网格缩放、质量模型与诊断输出

### `coordinate_scale`
当前值：`100.0`

含义：读入 Tecplot 坐标后统一乘上的缩放因子。

作用/影响到的输出：影响全部结构/气动节点坐标、`AEROS` 参考量估计、等效梁几何、质量估算、质心和参考点选取。

备注：当前项目就是靠它把原始约 `0.26` 长度的模型放大到真实约 `26 m` 量级。

### `mass_model`
当前值：`beam_conm2`

含义：结构质量由哪套模型承担。

作用/影响到的输出：当前值会生成等效梁、`CONM2` 集中质量、`surface_beam_rbe3.bdf` / `surface_beam_modal_coupling.bdf`，同时把壳体 `MAT1.RHO` 写成 `0.0`，避免与集中质量重复计入。

备注：不要把它理解成“是否生成壳单元”；当前壳单元仍保留，区别在于质量是由壳还是梁/CONM2 承担。

### `export_csv`
当前值：`true`

含义：是否导出诊断 CSV。

作用/影响到的输出：为 `true` 时会写 `element_quality.csv`、`nodal_pressure.csv`、`load_summary.csv`，如果存在等效梁还会写 `mass_summary.csv`。

备注：它不影响 BDF 生成。

### `print_mass_summary`
当前值：`true`

含义：是否在终端打印质量估算摘要。

作用/影响到的输出：控制 `main.py` 运行完成后的控制台输出，不影响 BDF。

备注：仅对终端摘要有影响，CSV 是否输出仍由 `export_csv` 控制。

## 4. 结构与气动编号、部件映射和材料

### `structural_grid_id_offset`
当前值：`1`

含义：结构表面壳体节点起始编号偏移。

作用/影响到的输出：影响 `structure_model.bdf` 里表面 `GRID` 的编号范围。

备注：需要与梁节点、气动节点编号空间错开。

### `aero_grid_id_offset`
当前值：`1000001`

含义：气动 `AEGRID` 节点起始编号偏移。

作用/影响到的输出：影响 `aero_rigid_mesh.bdf` 里 `AEGRID` 编号，以及 `DMIJ` 行列里引用的气动节点号。

备注：当前设置得很大，目的是和结构/梁节点完全分开。

### `structural_element_id_offset`
当前值：`1`

含义：结构表面单元起始编号偏移。

作用/影响到的输出：影响 `structure_model.bdf` 中 `CTRIA3/CQUAD4` 的 `EID`。

### `aero_element_id_offset`
当前值：`2000001`

含义：气动单元起始编号偏移。

作用/影响到的输出：影响 `aero_rigid_mesh.bdf` 中 `AETRIA3/AEQUAD4` 的 `EID`。

### `component_pid_map`
当前值：`{}`

含义：按原始 zone 名指定结构 `PSHELL PID` 的映射表。

作用/影响到的输出：在 `prepare_surface_mesh()` 里决定每个部件的结构属性号，进而影响 `structure_model.bdf` 中 `PSHELL` 与壳单元 `PID`。

备注：键是**原始 zone 名**，不是 `component_name_map` 重命名后的名字；当前为空，表示按程序自动连续分配。

### `component_cmpid_map`
当前值：`{}`

含义：按原始 zone 名指定气动部件 `CMPID` 的映射表。

作用/影响到的输出：影响 `aero_rigid_mesh.bdf` 中 `AETRIA3/AEQUAD4` 的第二字段 `CMPID`。

备注：当前为空，表示自动连续分配。

### `component_thickness_map`
当前值：`{}`

含义：按原始 zone 名覆盖壳体厚度的映射表。

作用/影响到的输出：影响 `PSHELL` 厚度、壳体质量估算和等效梁质量分配。

备注：当前为空，因此所有部件都退回使用 `default_thickness`。

### `component_name_map`
当前值：`{}`

含义：把原始 zone 名映射成内部统一部件名。

作用/影响到的输出：影响等效梁分组、对称配对、轴向定义、RBE3/RBE2 截面分组等逻辑。

备注：当前为空，表示保留原 zone 名。若后续你做重命名，需要同步检查 `beam_component_axis_map`、`beam_component_role_map`、`beam_symmetric_component_pairs` 是否也要改成新名字。

### `default_thickness`
当前值：`0.01`

含义：未在 `component_thickness_map` 中单独指定时的默认壳厚。

作用/影响到的输出：影响 `PSHELL` 厚度、质量估算和等效梁刚度/质量初始化。

备注：当前采用真实米制厚度，不会随 `coordinate_scale` 一起放大。

### `material_id`
当前值：`1`

含义：结构材料 `MAT1 MID`。

作用/影响到的输出：影响 `structure_model.bdf` 中 `MAT1` 和所有 `PSHELL/PBAR` 对材料的引用。

### `material_properties`
当前值：对象，见下列子项。

含义：结构材料的基本弹性和密度参数。

作用/影响到的输出：影响 `MAT1`、质量估算、等效梁属性和 `CONM2` 质量模型。

#### `material_properties.youngs_modulus`
当前值：`70000000000.0`

含义：杨氏模量 `E`。

作用/影响到的输出：写入 `MAT1.E`，影响结构与模态刚度。

#### `material_properties.poisson_ratio`
当前值：`0.33`

含义：泊松比 `NU`。

作用/影响到的输出：写入 `MAT1.NU`。

#### `material_properties.density`
当前值：`2700.0`

含义：材料密度。

作用/影响到的输出：参与壳体质量估算和等效梁/CONM2 质量分配。

备注：当前 `mass_model = beam_conm2` 时，`MAT1.RHO` 会被写成 `0.0`，但这里的密度仍会用于估算集中质量。

#### `material_properties.shear_modulus`
当前值：`null`

含义：剪切模量 `G`。

作用/影响到的输出：若给定则写入 `MAT1.G`；当前为空，交给 Nastran 按 `E` 和 `NU` 自行处理。

## 5. 网格质量、结构坐标系与基础网格卡片

### `min_area`
当前值：`1e-12`

含义：网格质量检查里允许的最小单元面积阈值。

作用/影响到的输出：影响 `diagnostics/element_quality.csv` 和质量检查摘要。

备注：它是诊断阈值，不会自动删除单元。

### `expected_normal_direction`
当前值：`outward`

含义：网格法向的期望方向。

作用/影响到的输出：影响 `validation.py` 中法向一致性检查结果。

备注：当前只支持 `outward` 或 `inward`。

### `structural_cp`
当前值：`0`

含义：结构 `GRID` 的坐标系 `CP`。

作用/影响到的输出：写入 `structure_model.bdf` 中壳体节点和梁节点的 `GRID.CP`。

### `structural_cd`
当前值：`0`

含义：结构 `GRID` 的位移/结果坐标系 `CD`。

作用/影响到的输出：写入 `structure_model.bdf` 中壳体节点和梁节点的 `GRID.CD`。

### `structural_ps`
当前值：`""`

含义：结构 `GRID` 的 `PS` 字段。

作用/影响到的输出：写入 `GRID.PS`；当前为空，表示不在节点卡上附带永久单点约束。

### `structural_seid`
当前值：`0`

含义：结构 `GRID` 的超单元 ID。

作用/影响到的输出：写入 `GRID.SEID`。

### `aerodynamic_cp`
当前值：`0`

含义：气动 `AEGRID` 的坐标系 `CP`。

作用/影响到的输出：写入 `aero_rigid_mesh.bdf` 中全部 `AEGRID`。

## 6. 等效梁、集中质量与对称设置

### `beam_element_type`
当前值：`CBAR`

含义：等效梁单元类型。

作用/影响到的输出：决定 `structure_model.bdf` 使用 `CBAR/PBAR` 还是 `CBEAM/PBEAM`。

备注：当前项目走 `CBAR` 路径。

### `beam_default_segments`
当前值：`6`

含义：机身主梁的基础分段数。

作用/影响到的输出：影响机身主梁初始站位数量，进而影响梁节点、梁单元、参考点插入位置。

备注：不要把它和 `beam_min_total_nodes` 混淆；后者控制整机骨架节点总目标。

### `beam_min_total_nodes`
当前值：`50`

含义：整机等效梁骨架的最少节点目标。

作用/影响到的输出：在 `branched_two_segment` 路径下，会驱动机翼/尾翼分支自动增加更多站位，保证总梁节点数不少于该值。

备注：当前它是“整机节点下限”，不是“每个部件节点数”。

### `beam_topology`
当前值：`branched_two_segment`

含义：等效梁拓扑生成模式。

作用/影响到的输出：决定等效梁是“贯通机身 + 分支翼面”的结构，还是其它实现分支。

备注：当前主逻辑就是按这个模式生成机身、左右机翼、左右平尾、垂尾的连通骨架。

### `beam_component_axis_map`
当前值：`{"body":"x","chuiwei":"z","jiyi_ight":"y","jiyi_left":"y","shuiwei_right":"y","shuiwei_left":"y"}`

含义：为每个部件指定主轴方向。

作用/影响到的输出：影响梁站位分箱、截面 ring 分组、质量沿轴向分配和表面到梁的耦合。

备注：这里的键使用的是**内部部件名**。当前定义为：机身沿 `x`，垂尾沿 `z`，机翼/平尾沿 `y`。

### `beam_component_role_map`
当前值：`{"body":"fuselage","chuiwei":"vertical_tail","jiyi_ight":"wing","jiyi_left":"wing","shuiwei_right":"horizontal_tail","shuiwei_left":"horizontal_tail"}`

含义：每个部件在等效梁逻辑里的角色。

作用/影响到的输出：影响机身识别、分支处理、SOL103 共享壳节点归属、约束选择等行为。

备注：当前 `body` 被识别为机身，其它部件按翼/平尾/垂尾处理。

### `beam_symmetric_component_pairs`
当前值：`[["jiyi_left","jiyi_ight"],["shuiwei_left","shuiwei_right"]]`

含义：需要强制关于 `XOZ` 平面对称处理的部件对。

作用/影响到的输出：影响左右机翼、左右平尾的梁节点坐标、质量分配和耦合截面分组。

备注：当前垂尾不在对称对中，因为它是单侧竖向分支。

### `beam_attach_tolerance`
当前值：`1e-6`

含义：分支梁连接和几何判断时的容差。

作用/影响到的输出：影响机身与各翼面/尾翼分支的附着判断稳定性。

### `beam_grid_id_offset`
当前值：`6000001`

含义：梁节点起始编号偏移。

作用/影响到的输出：影响 `structure_model.bdf` 里等效梁 `GRID` 编号，也影响参考 `GRID` 所在编号空间。

### `beam_element_id_offset`
当前值：`7000001`

含义：梁单元起始编号偏移。

作用/影响到的输出：影响 `CBAR/CBEAM` 的 `EID`。

### `beam_property_id_offset`
当前值：`8000001`

含义：梁属性起始编号偏移。

作用/影响到的输出：影响 `PBAR/PBEAM` 的 `PID`。

### `conm2_id_offset`
当前值：`9000001`

含义：集中质量 `CONM2` 起始编号偏移。

作用/影响到的输出：影响 `structure_model.bdf` 中 `CONM2` 的 `EID`。

### `rbe3_id_offset`
当前值：`10000001`

含义：内部耦合单元起始编号偏移。

作用/影响到的输出：影响 `surface_beam_rbe3.bdf` 中 `RBE3` 的 `EID`；当前 `surface_beam_modal_coupling.bdf` 里的 `RBE2` 也复用了这套偏移作为基准。

备注：名字虽然叫 `rbe3_id_offset`，但当前模态耦合文件里的 `RBE2` 也会用到它。

## 7. BDF 写出格式与主控开关

### `bdf_field_format`
当前值：`small`

含义：BDF 默认字段宽度格式。

作用/影响到的输出：影响所有 include 和主控 deck 的 small-field / large-field 写出方式，以及字段对齐注释的列宽。

备注：当前项目默认使用 `small`。

### `sol101_enabled`
当前值：`true`

含义：是否生成 `main_sol101.bdf`。

作用/影响到的输出：为 `false` 时不会生成正常 SOL101 deck，而是写一个“disabled”占位文件。

备注：它只影响主控 deck，不阻止结构、气动、spline 等 include 文件生成。

### `sol103_enabled`
当前值：`true`

含义：是否生成 `main_sol103.bdf`。

作用/影响到的输出：控制模态主控 deck 的生成。

### `sol144_enabled`
当前值：`true`

含义：是否生成 `main_sol144.bdf`。

作用/影响到的输出：控制静气弹/trim 主控 deck 的生成。

### `param_post`
当前值：`0`

含义：写入 `main_sol101.bdf`、`main_sol103.bdf`、`main_sol144.bdf` 的 `PARAM POST` 值。

作用/影响到的输出：影响三个主控 deck 在 `BEGIN BULK` 后写出的 `PARAM   POST`。

备注：它只影响主控 deck，不会写进 `structure_model.bdf` 或其它 include 文件。

## 8. SPLINE6、AERO 网格到结构壳网格耦合

### `spline_enabled`
当前值：`true`

含义：是否生成 `spline_coupling.bdf` 里的 `SPLINE6/AELIST/SET1`。

作用/影响到的输出：为 `false` 时，`spline_coupling.bdf` 只会写“disabled”注释，不再生成 `SPLINE6`。

备注：它只控制**气动网格到表面结构网格**的 `SPLINE6` 文件；不会关闭 `surface_beam_rbe3.bdf` 或 `surface_beam_modal_coupling.bdf` 这种结构内部耦合文件。

### `spline_usage`
当前值：`BOTH`

含义：`SPLINE6` 的用途标志。

作用/影响到的输出：写入 `SPLINE6.USAGE`。

### `spline_method`
当前值：`FPS6`

含义：`SPLINE6` 的力插值方法字段。

作用/影响到的输出：写入 `SPLINE6.METHOD`。

### `spline_methvs`
当前值：`VS6`

含义：`SPLINE6` 的附加方法字段。

作用/影响到的输出：写入 `SPLINE6.METHVS`。

### `spline_vstype`
当前值：`AERO`

含义：`SPLINE6` 的 `VSTYPE`。

作用/影响到的输出：决定耦合体表集合的解释方式，写入 `SPLINE6.VSTYPE`。

### `spline_cid`
当前值：`0`

含义：预留的 spline 坐标系参数。

作用/影响到的输出：**当前代码没有直接消费这个字段**，因此不会写进 `SPLINE6`。

备注：可以先视为保留字段。

### `spline_dz`
当前值：`0.0`

含义：`SPLINE6` 的 `DZ`。

作用/影响到的输出：写入 `SPLINE6` 第 7 字段。

### `spline_dzr`
当前值：`null`

含义：`SPLINE6` 的可选 `DZR`。

作用/影响到的输出：当前为空，因此默认不写。

### `spline_methcon`
当前值：`""`

含义：`SPLINE6` 的可选 `METHCON`。

作用/影响到的输出：当前为空，因此默认不写。

### `spline_ngrid`
当前值：`null`

含义：`SPLINE6` 的可选 `NGRID`。

作用/影响到的输出：当前为空，因此默认不写。

### `spline_eltol`
当前值：`null`

含义：`SPLINE6` 的可选 `ELTOL`。

作用/影响到的输出：当前为空，因此默认不写。

### `spline_ncycle`
当前值：`null`

含义：`SPLINE6` 的可选 `NCYCLE`。

作用/影响到的输出：当前为空，因此默认不写。

### `spline_augwei`
当前值：`null`

含义：`SPLINE6` 的可选 `AUGWEI`。

作用/影响到的输出：当前为空，因此默认不写。

### `spline_aelist_id_offset`
当前值：`3000001`

含义：每个部件气动节点 `AELIST` 的起始编号偏移。

作用/影响到的输出：影响 `spline_coupling.bdf` 中“气动节点集合” `AELIST` 的 `SID`。

### `spline_vsurface_aelist_id_offset`
当前值：`3500001`

含义：每个部件气动面单元 `AELIST` 的起始编号偏移。

作用/影响到的输出：影响 `spline_coupling.bdf` 中 `VSURFACE` 对应的 `AELIST` 编号。

### `spline_struct_set_id_offset`
当前值：`4000001`

含义：结构表面节点 `SET1` 的起始编号偏移。

作用/影响到的输出：影响 `spline_coupling.bdf` 中每个部件 `SET1` 的 `SID`。

### `spline_id_offset`
当前值：`5000001`

含义：`SPLINE6` 单元起始编号偏移。

作用/影响到的输出：影响 `spline_coupling.bdf` 中 `SPLINE6` 的 `EID`。

## 9. 气动刚网格与 `AEROS`

### `aepress_mach`
当前值：`0.6`

含义：写入 `AEPRESS` 和 `TRIM` 的 Mach 数。

作用/影响到的输出：影响 `aero_trim.bdf` 中 `AEPRESS` 与 `TRIM` 的 Mach 字段。

备注：不要把它和 `v_inf` 混淆；当前代码不会自动由速度换算 Mach。

### `aepress_symxz`
当前值：`ASYMM`

含义：`AEPRESS` 的 `SYMXZ`。

作用/影响到的输出：写入 `aero_trim.bdf` 中 `AEPRESS`。

### `aepress_symxy`
当前值：`ASYMM`

含义：`AEPRESS` 的 `SYMXY`。

作用/影响到的输出：写入 `aero_trim.bdf` 中 `AEPRESS`。

### `aepress_dmij_name`
当前值：`CFDPRS`

含义：`AEPRESS` 与 `DMIJ` 使用的主矩阵名。

作用/影响到的输出：一方面写到 `aero_trim.bdf` 的 `AEPRESS`，另一方面作为 `aero_pressure_dmij.bdf` 里 `DMIJ.NAME`。

备注：两边要保持一致，当前程序就是用同一个配置项保证这一点。

### `aepress_dmiji_name`
当前值：`""`

含义：`AEPRESS` 可选的第二矩阵名。

作用/影响到的输出：当前为空，因此 `AEPRESS` 不写 вторичную矩阵引用。

### `aeros_acsid`
当前值：`0`

含义：`AEROS.ACSID`。

作用/影响到的输出：写入 `aero_rigid_mesh.bdf` 的 `AEROS`。

### `aeros_rcsid`
当前值：`0`

含义：`AEROS.RCSID`。

作用/影响到的输出：写入 `aero_rigid_mesh.bdf` 的 `AEROS`。

### `aeros_cref`
当前值：`null`

含义：手动覆盖 `AEROS.CREF`。

作用/影响到的输出：当前为空，因此程序会按缩放后的网格 `x` 向跨度自动估算。

### `aeros_bref`
当前值：`null`

含义：手动覆盖 `AEROS.BREF`。

作用/影响到的输出：当前为空，因此程序会按缩放后的网格 `y` 向跨度自动估算。

### `aeros_sref`
当前值：`null`

含义：手动覆盖 `AEROS.SREF`。

作用/影响到的输出：当前为空，因此程序会按投影面积自动估算。

## 10. `AEPARM/AESTAT/UXVEC/AEPRESS/TRIM`

### `aeparm_variables`
当前值：`[]`

含义：要写入 `AEPARM` 的控制变量列表。

作用/影响到的输出：当前为空，因此 `aero_trim.bdf` 默认**不会写 `AEPARM`**。

备注：当前实现不允许把 `INTERCPT` 当成 `AEPARM` 标签。

### `aestat_variables`
当前值：`[{"id": 5001, "label": "ANGLEA"}]`

含义：要写入 `AESTAT` 的气动状态变量列表。

作用/影响到的输出：当前会生成 `AESTAT,5001,ANGLEA`，供 `UXVEC` 与 `TRIM` 引用。

备注：每个标签必须唯一，且不能与 `AEPARM` 重名。

### `uxvec_id`
当前值：`101`

含义：`UXVEC` 卡片 ID。

作用/影响到的输出：写入 `aero_trim.bdf` 中 `UXVEC` 和 `AEPRESS` 的关联 ID。

### `uxvec_intercpt_value`
当前值：`1.0`

含义：`UXVEC` 第一项固定 `INTERCPT` 的值。

作用/影响到的输出：当前会写成 `UXVEC,101` 续行 `INTERCPT,1.0,...`。

备注：`INTERCPT` 是 `UXVEC` 第一项固定标签，不需要在 `AEPARM/AESTAT` 中单独再定义。

### `uxvec_extra_fields`
当前值：`[{"label":"ANGLEA","value":1.0}]`

含义：`UXVEC` 除 `INTERCPT` 外的其余 `label/value` 项。

作用/影响到的输出：当前会在 `UXVEC` 续行里补上 `ANGLEA,1.0`。

备注：如果标签引用的是 `AESTAT`，当前实现要求其值必须是 `1.0`。当前 `ANGLEA` 就属于这种情况。

### `trim_id`
当前值：`1`

含义：`TRIM` 卡片 ID。

作用/影响到的输出：写入 `aero_trim.bdf` 和 `main_sol144.bdf` 的 `TRIM = 1`。

### `trim_type`
当前值：`TRIM`

含义：当前 trim 卡类型。

作用/影响到的输出：当前仅支持标准 `TRIM` 卡。

### `trim_aeqr`
当前值：`1.0`

含义：`TRIM` 卡中的 `AEQR`。

作用/影响到的输出：写入 `aero_trim.bdf` 中 `TRIM` 的第 9 字段。

备注：当前代码特意保证它固定放在正确字段位，不会被第三个 trim 变量挤占。

### `trim_variables`
当前值：`[{"label":"ANGLEA","value":0.0}]`

含义：`TRIM` 要固定的变量及其值。

作用/影响到的输出：当前 `TRIM` 会固定 `ANGLEA = 0.0`。

备注：这些标签必须先在 `AEPARM` 或 `AESTAT` 中定义；当前就是引用上面的 `ANGLEA`。

### `aeconfig_name`
当前值：`RAERO`

含义：`SOL144` Case Control 中的 `AECONFIG` 名称。

作用/影响到的输出：写入 `main_sol144.bdf` 的 `AECONFIG = RAERO`。

### `aeuxref_mode`
当前值：`TRIM`

含义：`SOL144` Case Control 中的 `AEUXREF` 模式。

作用/影响到的输出：写入 `main_sol144.bdf` 的 `AEUXREF = TRIM`。

## 11. 约束、参考点与模态控制

### `support_mode`
当前值：`cg_spc_suport`

含义：结构约束生成模式。

作用/影响到的输出：当前模式会：

1. 在 `structure_constraints_spc.bdf` 中为 `SOL101/SOL103` 写 `SPC1`。
2. 在 `structure_constraints_modal.bdf` 中为 `SOL103` 写“梁节点专用”的 `SPC1`。
3. 在 `structure_constraints_trim.bdf` 中为 `SOL144` 写 `PARAM GRDPNT + SPC1 + SUPORT`。
4. 在 `main_sol144.bdf` 中写 `SPC = <spc_id>`，并在当前实现下同时写 `METHOD/EIGRL`。

备注：不要把它和 `spc_id`、`suport1_id`、`eigrl_*` 混淆。`support_mode` 决定“走哪条支撑路径”，后面这些字段决定该路径里的具体卡片参数。

### `spc_id`
当前值：`1`

含义：`SPC/SPC1` 约束集 ID。

作用/影响到的输出：影响 `structure_constraints_*.bdf` 里的 `SPC1`，也影响 `main_sol101.bdf`、`main_sol103.bdf`、`main_sol144.bdf` 的 `SPC = 1`。

### `reference_spc_components`
当前值：`1246`

含义：参考截面约束的分量号字符串。

作用/影响到的输出：当前 `cg_spc_suport` 路径下，会对参考截面壳节点或参考梁节点施加 `SPC1 1246`。

### `body_spc1_components`
当前值：`246`

含义：机身其余约束节点的分量号字符串。

作用/影响到的输出：当前 `cg_spc_suport` 路径下，会对机身其余节点施加 `SPC1 246`。

### `reference_suport_components`
当前值：`35`

含义：`SUPORT` 使用的分量号字符串。

作用/影响到的输出：当前 `structure_constraints_trim.bdf` 中会对参考截面代表壳节点写 `SUPORT 35`。

### `suport1_id`
当前值：`1`

含义：`SUPORT1` 集 ID。

作用/影响到的输出：只有在 `support_mode = free_trim` 时才会用于 `SUPORT1 = <id>` 和 `SUPORT1` 卡。

备注：当前 `cg_spc_suport` 路径下它**不会实际生效**，但保留在配置里供切换模式时使用。

### `eigrl_id`
当前值：`1`

含义：模态提取方法 ID。

作用/影响到的输出：当前用于 `main_sol103.bdf` 的 `METHOD = 1` 与 bulk `EIGRL,1,...`；也用于当前 `SOL144` 的 `METHOD/EIGRL` 支撑路径。

### `eigrl_v1`
当前值：`-1.0`

含义：`EIGRL.V1`。

作用/影响到的输出：写入 `main_sol103.bdf` 和当前 `main_sol144.bdf` 的 `EIGRL`。

备注：当前 `SOL144` 路径要求它必须 `<= 0`，否则配置校验会直接报错，因为 `SUPORT + residual vectors` 需要准确刚体模态。

### `eigrl_nd`
当前值：`12`

含义：`EIGRL.ND`，即模态提取阶数。

作用/影响到的输出：写入 `SOL103` 和当前 `SOL144` 主控 deck 的 `EIGRL`。

## 12. 主控 deck 的额外 executive / case control 行

### `executive_lines_sol101`
当前值：`[]`

含义：写入 `main_sol101.bdf` executive 区的附加行。

作用/影响到的输出：当前为空，因此 `SOL101` 不追加额外 executive 内容。

### `executive_lines_sol103`
当前值：`[]`

含义：写入 `main_sol103.bdf` executive 区的附加行。

作用/影响到的输出：当前为空。

### `executive_lines_sol144`
当前值：`[]`

含义：写入 `main_sol144.bdf` executive 区的附加行。

作用/影响到的输出：当前为空。

### `extra_case_control_lines_sol101`
当前值：`[]`

含义：追加到 `main_sol101.bdf` Case Control 的额外行。

作用/影响到的输出：当前为空，因此 `SOL101` 只保留程序内置的基本控制行。

### `extra_case_control_lines_sol103`
当前值：`[]`

含义：追加到 `main_sol103.bdf` Case Control 的额外行。

作用/影响到的输出：当前为空。

### `extra_case_control_lines_sol144`
当前值：`["STRESS = ALL","FORCE  = ALL","AEROF  = ALL","APRES  = ALL","  DISPLACEMENT(PLOT) = ALL"]`

含义：追加到 `main_sol144.bdf` Case Control 的额外输出请求。

作用/影响到的输出：当前会要求 SOL144 输出：

- `STRESS = ALL`
- `FORCE = ALL`
- `AEROF = ALL`
- `APRES = ALL`
- `DISPLACEMENT(PLOT) = ALL`

备注：当前 `main_sol144` 写出逻辑会自动过滤重复的 `ECHO`、`SUBCASE` 和 `PARAM,POST`，因此这类内容不要再手工塞进这个列表。

## 13. 当前项目里最常改的参数入口

### 改真实尺寸
优先改：`coordinate_scale`

影响：全部节点坐标、`AEROS` 参考量、等效梁几何、质量估算、参考点。

### 改质量初值
优先改：`default_thickness`、`component_thickness_map`、`material_properties.density`

影响：壳体估算质量、等效梁 `CONM2` 分配、质量摘要 CSV。

### 改模态提取
优先改：`eigrl_id`、`eigrl_v1`、`eigrl_nd`、`sol103_enabled`

影响：`main_sol103.bdf`，以及当前 `cg_spc_suport` 路径下的 `main_sol144.bdf`。

### 改 trim / 气动压力控制
优先改：`aestat_variables`、`uxvec_extra_fields`、`trim_variables`、`aepress_mach`、`q_inf`

影响：`aero_trim.bdf` 和 `main_sol144.bdf` 的工况定义。

### 改约束路径
优先改：`support_mode`、`spc_id`、`reference_spc_components`、`body_spc1_components`、`reference_suport_components`

影响：`structure_constraints_spc.bdf`、`structure_constraints_modal.bdf`、`structure_constraints_trim.bdf` 和 `main_sol*.bdf`。

### 改 SOL144 输出项
优先改：`extra_case_control_lines_sol144`

影响：`main_sol144.bdf` 的结果请求，不影响几何、耦合或载荷本身。
