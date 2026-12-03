# 变形构型表面网格生成内部结构

使用 `project_config_BG_test_internal_structure.json` 从零舵偏的原生 CBAERO `.msh` 生成承力蒙皮、翼梁腹板、翼肋、机身框梁及内部连接。该配置走通用 `sol103` 建模入口。新构型按输入几何重新生成，不继承历史算例的 BDF 或模态结果。

在项目根目录执行准备命令。

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' -X utf8 -B main.py --config project_config_BG_test_internal_structure.json
```

配置的目标输出为 `output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/connection_corrected`。原23号根目录保留已确认存在局部连接缺陷的BDF和用户原生结果，作为修正前对照。完整自由—自由 SOL103 输入为该目录下的 `main_sol103.bdf` 及其两个 INCLUDE 文件 `structure_model_modal.bdf`、`surface_beam_modal_coupling.bdf`。命令只生成和检查输入，不调用 Nastran。

换用同系列的其他构型时，复制配置并修改以下两项，输出目录使用构型名称。

```json
{
  "input_mesh": "data/BG_test/MAX37B_DOE_BGparam_23.msh",
  "output_dir": "output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/connection_corrected"
}
```

保留以下设置。

```json
{
  "analysis_solution": "sol103",
  "input_format": "cbaero_msh",
  "coordinate_scale": 1.0,
  "sol103_enabled": true,
  "sol101_enabled": false,
  "sol144_enabled": false,
  "sol145_enabled": false,
  "internal_structure_enabled": true,
  "wing_box_enabled": true,
  "structural_triangle_quad_merge_enabled": false,
  "shell_wingbox_generation_enabled": true,
  "active_mass_case": ""
}
```

`coordinate_scale=1.0` 对应本次以米为单位的网格。若上游网格改变单位，需要同步调整。区域4～13的语义映射来自本次 CAS 核对，依次为 elev、fuselage、l_aileron、l_m_wing、l_tail、l_wing、r_aileron、r_m_wing、r_tail、r_wing。新网格标签发生变化时，必须同步修改 `component_name_map`、`component_pid_map` 和 `component_thickness_map`，不能只替换文件名。

新建翼盒模式按单元角色移除独立帽梁，保留承力蒙皮、腹板及翼肋。其余目标梁采用配置中的名义面积、宽厚比5的矩形截面和 Saint-Venant 扭转常数。蒙皮插值位于实际框梁外缘或腹板／翼肋上下缘条，每个蒙皮连接使用自身部件的一个原始三角形。机身内部板和内部接头保留原有连接关系。

主翼肋板按各梁位置分段建网，与前、中、后梁腹板共用完整厚度节点列。新建模型在生成时记录翼盒上下缘节点及侧别，节点合并后继续传递；包络投影改变厚度列的X/Y坐标时，也使用这份身份信息建立同侧蒙皮连接。梁肋交线或已知缘条缺少连接时，入口报错并停止准备。

尾翼贯通板遇到凹截面时，联合调整共享内部节点的高度，使节点、边中点和面片中心满足实际表面截面包络。调整保持该板节点编号和水平位置。若找不到满足约束的几何，程序报错并终止，不把失败模型标为准备完成。检查点通过表示采样包络检查通过，不等于连续实体无干涉证明。

检查结果写在各算例的 `results_analysis` 中。

- `generated_structure_check.json` 记录实际写卡后的读取、交叉引用、有限正几何、质量、连接依赖和部件六维相对运动检查。部件运动检查只允许六个整体刚体运动，不替代完整刚度矩阵的机构检查。
- `skeleton_connectivity.csv` 记录内部骨架、机身框架及部件包围盒检查。
- `internal_structure_containment.csv` 记录检查点、余量、方法与状态。机身及贯通板采用实际三角表面的截面包络，其他翼面采用对应部件凸包。
- `analysis_summary.json` 为本次准备的最终状态，`PREPARED_NOT_RUN` 表示尚未运行原生求解。

生成模型采用本配置的材料、厚度、名义面积和结构自重，不等于既有 `local_bending_refined` 的23.374 t工程化动力学模型。新构型的完整刚度机构、原生质量矩和前20阶弹性振型需由其自身自由—自由 SOL103 验证，不能沿用旧构型的频率或ASE矩阵。后续经授权且带 `--run` 才启动求解。

## 2026-11-12 尾贯通板接缝修正与最终采用

当前独立核验最终采用output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/tail_panel_seams_refined，0.05m尾板网格、50阶自由—自由MASS；0.10m验证为tail_panel_seams_corrected。两档各自完成原生SOL103，连接、质量矩、完整能量及最后两档相关指标通过。原有tail_connection_corrected及各tail_mesh／tail_trace目录为诊断来源，不能作为最终采用。

生成器现在除梁板共节点链外，还匹配加筋线对侧长边及板内斜接缝，按20μm上限焊合未连接的同族自由边节点，保护已有共同短边与从属约束。新增接缝与T点门禁独立于整体材料连通。实际全模型数据已验证生成修正；通用配置的output_dir仍为来源生成／重建位置，现有原生结果的状态以对应摘要为准。

重现本轮最终输入及原生计算（项目根目录）：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' -X utf8 -B -m Nastran.tail_mesh_refinement --source output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/tail_connection_corrected --output output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/tail_panel_seams_refined --max-edge 0.05 --run
```

省略--run仅准备。局部入口从实际来源BDF缝合并共边细化，输出单个完整main_sol103.bdf；refinement_config.json记录实际参数。最终表图见该算例results_analysis；父级报告为[尾板连接修正核验](E:/Project/PanxDissertation/AeroCtrlStruc/output/BG_test_internal_structure/results_analysis/tail_connection_repair_report.md)，纯结果检查脚本为同一父级results_analysis/reproduce_tail_modal_checks.py，不调用求解器。

## 2026-11-12 当前尾封板支撑与5S＋5A基底采用

用户追加前10阶弹性模态无局部的要求后，当前采用改为output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/tail_cap_support_refined。上节tail_panel_seams_refined为本次只读结构来源，其尾贯通板接缝修复继续保留，但M12/14/19封板局部振型不符合新要求。通用配置的output_dir仍为生成来源，不表示已经用重新生成结果替换当前采用解。

新增Nastran/aft_cap_connections.py恢复既有后隔板加筋点至尾封板的局部平移支撑。生成器在通用缘条筛选后保留该特殊支撑，并受fuselage_aft_bulkhead_enabled控制。每处只使用实际封板三角形3个支持节点，REFC=123、Ci=123；开口外投影不跨接，不调整材料、板厚或梁截面。该源模型增加72处连接，1个开口内节点保留。

重现当前细化输入及原生求解：

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' -X utf8 -B -m Nastran.aft_cap_connections --source output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/tail_panel_seams_refined --output output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/tail_cap_support_refined --cap-edge 0.1 --run
```

省略--run仅准备。粗网格验证将--output改为tail_cap_support_corrected并省略--cap-edge，使用原封板网格。输入为独立目录中的单个完整main_sol103.bdf，cap_support_config.json记录来源、网格与命令；专用scratch在D:/SCRATCH/MA37_tail_cap_sol103下。--run完成正常求解后继续原生质量/模态/完整能量/对称性检查及MAT导出；自动状态保持BASIS_NUMERICAL_PASS_PENDING_SHAPE_REVIEW，实际形态和两档比较完成后再登记最终采用。重复命令会重新准备并求解该固定算例，已有正常结果可用以下纯后处理命令读取。

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' -X utf8 -B -m Nastran.modal_basis_audit --case output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/tail_cap_support_refined --mirror-source output/BG_test_internal_structure/MAX37B_DOE_BGparam_23/tail_panel_seams_refined
& 'D:\anaconda3\envs\pyNastran\python.exe' -X utf8 -B output/BG_test_internal_structure/results_analysis/reproduce_aft_cap_basis_checks.py
```

两条后处理命令均不调用求解器。第一条重读实际BDF/F06/OP2，更新数值检查和10阶MAT；第二条读取两档MAT与原始公共蒙皮，重现网格比较及图。重新数值检查会把状态返回待形态复核，最终采用以完成复核的analysis_summary.json为准。

最终M7～M16为前10阶弹性，恰好5S＋5A，组内顺序S=M7/9/11/13/15、A=M8/10/12/14/16。MAT的phi为nGRID×6×10，BASIC TX/TY/TZ/RX/RY/RZ，顺序S1…S5/A1…A5，保持原生MASS归一化与相位，M_modal=I，K_modal为特征值对角阵。原生BDF与OP2直接位于采用算例根目录，MAT、选阶CSV、频率、完整能量和图位于其results_analysis。

本轮两档正常完成50阶，6物理刚体＋44正弹性，前10阶无局部；网格频率/平移形态/转角形态最大差0.015827%/0.109364%/3.195683%，均严格小于5%。当前材料自重34001.508415kg，不继承旧23.374t ASE算子。结论不扩大为全部44阶无局部；本轮仅SOL103，后续气动、载荷与动力学建模需使用同一结构基底。详见[尾封板支撑与低阶基底报告](E:/Project/PanxDissertation/AeroCtrlStruc/output/BG_test_internal_structure/results_analysis/aft_cap_modal_basis_report.md)。
