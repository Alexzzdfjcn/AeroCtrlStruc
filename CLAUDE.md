# CLAUDE.md

> 当前开发与输出规范以项目根 `AGENTS.md` 和 `docs/output_layout.md` 为准。以下历史架构及路径说明不要求恢复时间戳目录、审计台账或旧输出格式。

> 以下架构说明保留自早期 Tecplot/外部压力阶段。当前 MA37、SOL145、ASE 与状态空间验证状态请以 [organize.md](organize.md) 及其引用的原始验收表为准；本文的语言规则仍然适用。

## 全局语言规则

**所有回答必须使用简体中文。** 包括但不限于：代码解释、错误分析、方案建议、技术讨论等。代码注释和文档字符串可使用英文或中文，视项目惯例而定。

## 项目概述

这是一个 **Tecplot → Nastran 气动结构耦合分析预处理工具**，用于毕业论文研究（Panx Dissertation - Aero Control Structure）。

### 核心功能

将 Tecplot 格式的 CFD 表面网格数据转换为 Nastran 有限元分析输入文件，自动生成：
- **SOL 101**：静力分析
- **SOL 103**：模态分析
- **SOL 144**：气动弹性静力分析（静气弹 trim）
- **等效梁模型**：从壳网格自动构建简化梁模型
- **样条耦合**：气动网格与结构网格之间的位移/力传递（Spline/RBE3）

### 工作流程（main.py → run_case_from_config）

1. `tecplot_reader.py` — 读取 Tecplot 表面网格数据
2. `mesh_preprocess.py` — 表面网格预处理、法向量计算
3. `equivalent_beam.py` — 从壳网格构建等效梁模型（CBAR + CONM2）
4. `pressure_mapping.py` — 将 CFD 单元压力映射到结构节点
5. `structural_model.py` — 写结构模型 BDF（网格、属性、材料）
6. `spline_writer.py` — 写气动-结构样条耦合（RBE3 等）
7. `case_control.py` — 写各求解序列的工况控制段
8. `aero_trim.py` — 写 SOL 144 气动弹性 trim 卡片
9. `aero_rigid_mesh.py` — 写气动网格
10. `dmij_writer.py` — 写 DMIJ 压力下洗矩阵
11. `validation.py` — 输出验证报告和 CSV

### 项目结构

```
AeroCtrlStruc/
├── main.py                  # 主入口，单工况工作流
├── batch_process.py         # 批量工况处理
├── config.py                # ProjectConfig 数据类定义
├── project_config.json      # 项目配置文件
├── interpreter.py           # 确保使用项目 Python 解释器
├── config_notes.md          # 配置文件各项说明
├── Nastran/                 # Nastran 卡片写入模块
│   ├── structural_model.py  # 结构模型（网格、单元、属性、材料）
│   ├── equivalent_beam.py   # 等效梁模型构建
│   ├── spline_writer.py     # 样条/RBE3 耦合
│   ├── case_control.py      # 工况控制段
│   ├── aero_trim.py         # SOL 144 Trim
│   ├── aero_rigid_mesh.py   # 气动刚性网格
│   ├── dmij_writer.py       # DMIJ 压力矩阵
│   ├── pressure_mapping.py  # 压力映射
│   ├── card_comments.py     # BDF 卡片注释管理
│   ├── pynastran_adapter.py # pyNastran 库适配
│   └── validation.py        # 验证报告
├── mesh/                    # 网格处理模块
│   ├── mesh_data.py         # 网格数据结构
│   ├── mesh_preprocess.py   # 网格预处理
│   ├── mesh_quality.py      # 网格质量检查
│   └── normals.py           # 法向量计算
├── project_io/              # 输入输出模块
│   ├── tecplot_reader.py    # Tecplot 文件读取
│   └── bdf_writer.py        # BDF 写入工具
├── tests/                   # 测试文件
├── data/                    # Tecplot 输入数据（.dat）
└── output/                  # Nastran 输出（.bdf 等）
```

### 关键配置项（project_config.json）

| 配置项 | 含义 |
|--------|------|
| `input_dat` | Tecplot 表面网格数据路径 |
| `output_dir` | 输出文件目录 |
| `unit_system` | 单位制（"SI"） |
| `coordinate_scale` | 坐标缩放因子（100.0） |
| `mass_model` | 质量模型类型（"beam_conm2"） |
| `beam_element_type` | 梁单元类型（"CBAR"） |
| `spline_enabled` | 是否启用样条耦合 |
| `sol101/103/144_enabled` | 是否生成对应求解序列 |
| `mapping_method` | 压力映射方法（"area_weighted"） |
| `sol103_boundary_mode` | 模态边界条件（"free_free"） |
| `pressure_sign` | 压力符号（-1.0 表示吸力为正） |

### 技术栈

- Python 3.12+
- pyNastran：Nastran BDF 读写库
- NumPy：数值计算
- 纯 Python 实现，无其他重型依赖

### 运行方式

```bash
python main.py                          # 单工况运行
python batch_process.py                 # 批量工况处理
python -m pytest tests/                 # 运行测试
```
