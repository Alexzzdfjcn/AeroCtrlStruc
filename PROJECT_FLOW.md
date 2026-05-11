# 项目运行流程

## 解释器

本项目固定使用：

`D:\anaconda3\envs\pyNastran\python.exe`

入口脚本 `main.py`、`batch_process.py`、`test.py` 会自动切换到该解释器。  
VS Code 工作区默认解释器也已固定到该环境。

推荐命令：

- `D:\anaconda3\envs\pyNastran\python.exe main.py --config project_config.json`
- `D:\anaconda3\envs\pyNastran\python.exe batch_process.py --configs project_config.json`
- `D:\anaconda3\envs\pyNastran\python.exe -m unittest discover -s tests`

## 配置文件

主配置文件为 `project_config.json`，由 `config.py` 中的 `ProjectConfig` 读取。

与当前 BDF 写出相关的关键字段：

- `input_dat`：输入 Tecplot/Fluent `.dat`
- `output_dir`：案例输出目录
- `reference_point`：力矩参考点
- `q_inf`：来流动压
- `dmij_value_mode`：`cp_per_q` 或 `actual_pressure`
- `bdf_field_format`：默认 bulk 写出字段格式，`small` 或 `large`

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
