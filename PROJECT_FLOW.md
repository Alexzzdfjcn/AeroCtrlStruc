# 项目运行流程

> 本文保留早期 Tecplot/外部压力路径的操作说明。当前 `MA37B_RT` 建模约定与跨章冻结真源见 [docs/ma37b_rt_modeling_conventions.md](docs/ma37b_rt_modeling_conventions.md)，现行 MATLAB 7 模块架构见 [docs/matlab_architecture.md](docs/matlab_architecture.md)，不要将下述旧默认值直接套用于当前模型。

论文研究顺序以[总设计流程](E:/Project/PanxDissertation/大论文/大论文笔记本/气动-结构-控制一体化设计工作流程.md)为准：第 3 章先以 $(L_{\mathrm{head}}, H_{\mathrm{body}}, W_{\mathrm{body}}, x_{\mathrm{ns}})$ 完成固定构型气动—质量优化与独立回代，再锁定采用外形 $x_g^*$ 及共享硬件开展翼面变构—三通道控制协同；第 4、5 章沿用该固定外形基准，分别进行静气弹与 ASE 继承及设计。`main.py` 的结构分析分派属于技术入口，不替代上述研究阶段；现行 `MA37B_RT` 口径与交接真源见 [docs/ma37b_rt_modeling_conventions.md](docs/ma37b_rt_modeling_conventions.md)，MATLAB 模块与测试入口见 [docs/matlab_architecture.md](docs/matlab_architecture.md)。

## 解释器

本项目固定使用：

`D:\anaconda3\envs\pyNastran\python.exe`

入口脚本 `main.py`、`batch_process.py` 会自动切换到该解释器。
VS Code 工作区默认解释器也已固定到该环境。

推荐命令（默认 `project_config.json` 已对齐 `MA37B_RT` 12 分区独立隔离基准，输出至 `output/MA37B_RT_default_baseline`）：

- `D:\anaconda3\envs\pyNastran\python.exe main.py --config project_config.json`（不带 `--run` 仅生成 BDF，不启动求解器）
- `D:\anaconda3\envs\pyNastran\python.exe batch_process.py --configs project_config.json`
- 快速纯单元测试（`tests/unit/`，默认 `--fast`，约 10 s 内）：`D:\anaconda3\envs\pyNastran\python.exe tests/run_tests.py --fast`
- 仅集成测试（`tests/integration/`）：`D:\anaconda3\envs\pyNastran\python.exe tests/run_tests.py --integration`
- 全量 Python 回归（支持 `-v` 与可重复 `-k <pattern>`）：`D:\anaconda3\envs\pyNastran\python.exe tests/run_tests.py --all`（或 `python -m unittest discover -s tests`）

## 配置文件

主配置文件为 `project_config.json`，由 `config.py` 中的 `ProjectConfig` 读取。

与当前 BDF 写出相关的关键字段：

- `input_dat`：输入 Tecplot/Fluent `.dat`
- `output_dir`：案例输出目录
- `reference_point`：力矩参考点
- `q_inf`：来流动压
- `dmij_value_mode`：`cp_per_q` 或 `actual_pressure`
- `bdf_field_format`：默认 bulk 写出字段格式，`small` 或 `large`

后续运行使用固定的`output_dir`；父级根部自动生成`任务说明.txt`，解释各任务子目录的用途、实际参数、输入输出及运行关系。准备、完成、复用和失败均更新本次说明，已有但未参与的目录单独标明。必要表格、图、报告进入`results_analysis`，其中`文件说明.txt`解释具体产物与单位。嵌套算例集中在父级任务说明中列出，不另外生成时间戳、jobs/models包装目录或说明台账；历史目录不批量补写，生成说明不启动求解器。

当前规则：

- 默认 `bdf_field_format = "small"`
- 需要更宽字段时自动切到 `Large-Field Format`

## 坐标系

项目内部统一使用右手坐标系：

- `x`：来流方向
- `y`：侧向
- `z`：向上

Tecplot 当前假定原始坐标含义为：

- `x_old`：来流方向
- `y_old`：向上
- `z_old`：侧向

读入后统一转换为：

- `x_new = x_old`
- `y_new = z_old`
- `z_new = y_old`

## 主流程

`main.py` 中的 `run_case_from_config(config)` 按以下顺序执行：

1. `project_io/tecplot_reader.py`
   - `read_tecplot_surface(path)`
   - 读取多 zone Tecplot 表面网格

2. `mesh/mesh_preprocess.py`
   - `prepare_surface_mesh(dataset, config)`
   - 生成全局节点、单元、component 编号

3. `Nastran/structural_model.py`
   - `write_structural_model(mesh, config, output_path)`
   - 生成 `structure_model.bdf`
   - 使用 `pyNastran` 的 `add_mat1/add_pshell/add_grid/add_ctria3/add_cquad4`

4. `Nastran/aero_rigid_mesh.py`
   - `write_aero_rigid_mesh(mesh, config, output_path)`
   - 生成 `aero_rigid_mesh.bdf`
   - `AEROS` 用 `pyNastran`
   - `AEGRID/AETRIA3/AEQUAD4` 通过 generic card 注入

5. `Nastran/aero_trim.py`
   - `write_aero_trim(config, output_path)`
   - 生成 `aero_trim.bdf`
   - 写入 `AEPARM/UXVEC/AEPRESS/TRIM`

6. `Nastran/pressure_mapping.py`
   - `map_element_pressure_to_nodal(mesh, config)`
   - 把单元压力映射到气动节点

7. `Nastran/dmij_writer.py`
   - `write_pressure_dmij(pressure_mapping, validation, config, output_path)`
   - 生成 `aero_pressure_dmij.bdf`
   - `DMIJ` 直接通过 `pyNastran.BDF.add_dmij()` 建模
   - 当前约定采用：
     - `GCj = [[1, 1]]`
     - `GCi = [[AEGRID_ID, 3], ...]`
     - `form = 9`
     - `tin = 1`
     - `tout = 0`
     - `nrows = 0`
     - `ncols = 1`
   - 当前项目直接依赖你本地已修复的 `pyNastran`，不再做运行时补丁
   - `Cp`/压力矩阵值入库前统一保留 5 位小数

8. `Nastran/spline_writer.py`
   - `write_spline_coupling(mesh, config, output_path)`
   - `write_surface_beam_rbe3(config, output_path, beam_model)`
   - 生成 `spline_coupling.bdf`
   - 生成 `surface_beam_rbe3.bdf`
   - `AELIST/SET1` 优先压缩为 `THRU`
   - `SPLINE6/RBE3` 通过 generic card 写出

9. `Nastran/case_control.py`
   - `write_main_sol101(...)`
   - `write_main_sol103(...)`
   - `write_main_sol144(...)`
   - 生成：
     - `main_sol101.bdf`
     - `main_sol103.bdf`
     - `main_sol144.bdf`

10. `Nastran/validation.py`
    - `build_validation_report(...)`
    - `write_validation_csvs(...)`
    - 输出诊断 CSV

## BDF 写出规则

### 1. 字段格式

- 默认写 `Small-Field Format`
- 当配置显式要求 `large`，或字段宽度明显超限时，自动切到 `Large-Field Format`

### 2. DMIJ

- 当前项目的 `DMIJ` 固定为单列矩阵
- 默认写单精度实数矩阵：
  - `form = 9`
  - `tin = 1`
  - `tout = 0`
- 若 `dmij_value_mode = "cp_per_q"`，矩阵值为 `pressure / q_inf`
- 若 `dmij_value_mode = "actual_pressure"`，矩阵值为实际压力
- 入矩阵前统一做 `round(value, 5)`

### 3. 连续编号压缩

以下列表卡尽量写成 `THRU`：

- `AELIST`
- `SET1`

压缩规则：

- 连续 3 个及以上：`start THRU end`
- 连续 2 个：保持逐项写出
- 多段不连续序列：混合写出

## 输出文件

每个案例默认生成：

- `structure_model.bdf`
- `structure_constraints_spc.bdf`
- `structure_constraints_trim.bdf`
- `aero_rigid_mesh.bdf`
- `aero_trim.bdf`
- `aero_pressure_dmij.bdf`
- `surface_beam_rbe3.bdf`
- `spline_coupling.bdf`
- `main_sol101.bdf`
- `main_sol103.bdf`
- `main_sol144.bdf`

可选诊断文件：

- `diagnostics/element_quality.csv`
- `diagnostics/nodal_pressure.csv`
- `diagnostics/load_summary.csv`

## 常用修改入口

- 改输入路径、ID 偏移、材料参数、BDF 格式：`project_config.json`
- 改 Tecplot 解析和坐标转换：`project_io/tecplot_reader.py`
- 改 pressure 映射：`Nastran/pressure_mapping.py`
- 改结构卡片：`Nastran/structural_model.py`
- 改气动网格卡片：`Nastran/aero_rigid_mesh.py`
- 改 trim 卡片：`Nastran/aero_trim.py`
- 改 DMIJ 写出：`Nastran/dmij_writer.py`
- 改样条耦合：`Nastran/spline_writer.py`
- 改批处理：`batch_process.py`
- 已退役历史分析入口（如 `internal_plate_revision`、`sol144_cbaero_hybrid`、`skin_flange_connection_revision` 等）已在 `config.py` 与 `Nastran/output_layout.py` 统一阻断，详见 [docs/project_cleanup.md](docs/project_cleanup.md)。
