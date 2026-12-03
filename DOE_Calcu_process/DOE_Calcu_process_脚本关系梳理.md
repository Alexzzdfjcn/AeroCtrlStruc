# DOE_Calcu_process 脚本关系与数据流梳理

> [!NOTE]
> 本文于2026-11-13更新：0为零参数基准，1～60为原变构样本，零舵偏主线共61外形、305项目、5673工况。舵偏支线D从S7的原CL曲线按33949.75773706909 kg重新计算alpha_trim，并使用本次指定BASIC质心，准备183个舵偏外形和915个单工况项目；不沿用S7旧质量的alpha_trim。实际阶段状态以对应根目录的任务说明、delta_preparation.json和analysis_summary.json为准，CBAERO由用户启动BAT求解。

**常用路径简写**

| 简写 | 实际路径 |
|---|---|
| `SCRIPTS` | `E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process` |
| `DATA` | `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation` |
| `ROOT` | `DATA\MAX37B_DOE_BGparam`（批次根目录，名称取自 DOE 文件名） |

---

## 逐脚本使用说明（Windows CMD）

保留14个Python文件，各配同名README。按用途选择入口；已有结果需要导出时，直接使用提取脚本，不必重做采样、网格转换和求解。

| 脚本 | 使用说明 | 主要用途 |
|---|---|---|
| generate_max37b_doe.py | [generate_max37b_doe_README.md](generate_max37b_doe_README.md) | 生成编号0及LHS参数表 |
| batch_sculptor_doe.py | [batch_sculptor_doe_README.md](batch_sculptor_doe_README.md) | Sculptor变形及CAS整理 |
| cas2msh.py | [cas2msh_README.md](cas2msh_README.md) | CAS壁面转换为MSH |
| generate_max37b_conditions.py | [generate_max37b_conditions_README.md](generate_max37b_conditions_README.md) | 生成17列工况总表 |
| prepare_max37b_cbaero.py | [prepare_max37b_cbaero_README.md](prepare_max37b_cbaero_README.md) | 准备逐外形CBAERO主控/MSH |
| batch_max37b_cbaero.py | [batch_max37b_cbaero_README.md](batch_max37b_cbaero_README.md) | 检查、初始化与求解 |
| extract_cbaero_coefficients.py | [extract_cbaero_coefficients_README.md](extract_cbaero_coefficients_README.md) | 提取九项系数及alpha_trim |
| extract_max37b_delta_coefficients.py | [extract_max37b_delta_coefficients_README.md](extract_max37b_delta_coefficients_README.md) | 提取舵偏915项目九项系数，Delta根目录run_extract_coef.bat调用本入口 |
| build_max37b_aero_coefficients.py | [build_max37b_aero_coefficients_README.md](build_max37b_aero_coefficients_README.md) | DATA下run_AeroCoef.bat处理原变构数据；run_Base_AeroCoef.bat以--base-workflow处理Lhead/Hbody/Wbody基准数据，输出分开；均生成15项定常模型参数及差分/查表，力矩统一到指定质心 |
| prepare_ma37b_base_cbaero.py | [prepare_ma37b_base_cbaero_README.md](prepare_ma37b_base_cbaero_README.md) | 单独准备编号0五组输入 |
| max37b_common.py | [max37b_common_README.md](max37b_common_README.md) | 共享路径与校验模块，非直接运行入口 |
| prepare_max37b_delta.py | [prepare_max37b_delta_README.md](prepare_max37b_delta_README.md) | 按当前质量从零舵偏CL重算alpha_trim，按指定质心准备三种舵偏几何、工况及求解BAT |
| cbaero_native_compat.py | [cbaero_native_compat_README.md](cbaero_native_compat_README.md) | S6自动调用的本机6.0.5搜索指针表初始化兼容模块，非独立入口 |
| ma37b_base_workflow.py | [ma37b_base_workflow_README.md](ma37b_base_workflow_README.md) | 独立的Lhead/Hbody/Wbody基准DOE、零舵偏输入/提取、按结果准备舵偏；选定基准后可再准备变构DOE，不自动启动CBAERO |

## 1. 总体流程（7个阶段与独立基准入口）

| 阶段 | 脚本 | 一句话职责 | 是否启动外部软件 |
|---|---|---|---|
| S1 | [generate_max37b_doe.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/generate_max37b_doe.py) | 生成编号0零参数基准及编号1～60的三变量LHS样本 | 否 |
| S2 | [batch_sculptor_doe.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_sculptor_doe.py) | 按样本改写 DEF/BAT，串行调用 Sculptor 生成变形 CAS | Sculptor 3.8 |
| S3 | [cas2msh.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/cas2msh.py) | 从 Fluent ASCII CAS 中提取壁面三角形，写成 CBAERO 原生 MSH | 否 |
| S4 | [generate_max37b_conditions.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/generate_max37b_conditions.py) | 外形 × 飞行点 × α × β 展开成 17 列工况总表 | 否 |
| S5 | [prepare_max37b_cbaero.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/prepare_max37b_cbaero.py) | 按“外形 / 高度–Ma”生成 CBAERO 项目（`.cbaero` + `.msh`） | 否 |
| S6 | [batch_max37b_cbaero.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_max37b_cbaero.py) | 初始化 STP/标签，串行求解 CBAERO 并验收原生输出 | CBAERO 6.0.5（仅 `--run`） |
| S7 | [extract_cbaero_coefficients.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/extract_cbaero_coefficients.py) | 只读提取CL/CD/CS及六分量Totl系数，并计算alpha_trim | 否 |
| B | [prepare_ma37b_base_cbaero.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/prepare_ma37b_base_cbaero.py) | 基准构型支线：直接准备 5 个项目，并生成启动 BAT | 否（BAT 调用 S6） |
| D | [prepare_max37b_delta.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/prepare_max37b_delta.py) | S7之后的舵偏支线：每原外形生成De±15°和差动Da+10°，按alpha_trim/β=0准备项目及BAT | Sculptor；CBAERO由用户手动启动 |
| — | [max37b_common.py](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/max37b_common.py) | 共享库：默认路径、列定义、外形核对 `read_shapes()`、任务说明分段写入 `record_stage()` | 否 |

**调用顺序：** `S1 → S2 → S3 → S4 → S5 → S6(--run) → S7`。编号0与1～60使用同一工况总表、父级完成记录和提取入口；B可单独准备编号0的五组输入。编号0迁移已完成，一次性迁移工具已清理；日常使用下列保留入口。

---

## 2. 数据流总图

```mermaid
flowchart TD
    P1["MAX37B_sculptor_param.xlsx<br/>参数范围 / 变形组名"]
    P2["MAX37B_DOE_template.xlsx<br/>6列模板"]
    P3["DATA/sculptor/MA37B_Base<br/>基准 mdf/vol/cas/def/bat"]
    P4["MAX37B工况信息.xlsx<br/>H, Ma, alpha列表, beta列表"]
    P5["MAX37B气动力计算工况模板.xlsx<br/>15列模板"]
    P6["CBAERO/template/template.cbaero<br/>主控模板"]
    P7["CBAERO/Batch_test/test_1/test_1.stp<br/>+ TaggedRegions"]

    S1["S1 generate_max37b_doe.py"]
    S2["S2 batch_sculptor_doe.py"]
    S3["S3 cas2msh.py"]
    S4["S4 generate_max37b_conditions.py"]
    S5["S5 prepare_max37b_cbaero.py"]
    S6["S6 batch_max37b_cbaero.py"]
    S7["S7 extract_cbaero_coefficients.py"]
    B["B prepare_ma37b_base_cbaero.py"]

    D1["MAX37B_DOE_BGparam.xlsx<br/>61行：0基准 + 60个LHS样本，舵偏=0"]
    D2["ROOT/MAX37B_DOE_BGparam_i/<br/>_i.def / _i.bat / _i.cas / _i.log"]
    D3["ROOT/..._i/_i.msh<br/>米制, 保留Fluent壁面zone ID"]
    D4["MAX37B计算工况.xlsx<br/>17列, 61x93=5673行"]
    D5["..._i/CBAERO/H{h}km_Ma{m}/<br/>同名 .cbaero + .msh"]
    D6["项目内 .stp/.opt/TaggedRegions<br/>.solver.log / .adb / 24张 .dat"]
    D7["ROOT/results_analysis/analysis_summary.json<br/>stage=CBAERO初始化与求解"]
    D8["ROOT/results_analysis/MAX37B_DOE_BGparam_coefficients.xlsx<br/>31列：17列 + alpha_trim + 9系数 + 状态"]
    DB["ROOT/MAX37B_DOE_BGparam_0/CBAERO/H{h}km_Ma{m}/<br/>+ run_base_cbaero_batch.bat"]

    P1 --> S1
    P2 --> S1
    S1 --> D1
    D1 --> S2
    P1 --> S2
    P3 --> S2
    S2 --> D2
    D2 --> S3
    S3 --> D3
    D1 --> S4
    D2 --> S4
    D3 --> S4
    P4 --> S4
    P5 --> S4
    S4 --> D4
    D1 --> S5
    D3 --> S5
    D4 --> S5
    P6 --> S5
    S5 --> D5
    D5 --> S6
    P7 --> S6
    S6 --> D6
    S6 --> D7
    D4 --> S7
    D1 --> S7
    D6 --> S7
    D7 --> S7
    S7 --> D8

    P4 --> B
    P6 --> B
    P7 --> B
    D2 -.->|"编号0基准CAS由S2复制"| B
    B --> DB
    DB -->|"BAT 调用 S6 --run"| S6
```

---

## 3. 脚本之间的代码依赖（import）

```mermaid
flowchart LR
    C["max37b_common.py"]
    S3["cas2msh.py"]
    S4["generate_max37b_conditions.py"]
    S5["prepare_max37b_cbaero.py"]
    S6["batch_max37b_cbaero.py"]
    S7["extract_cbaero_coefficients.py"]
    B["prepare_ma37b_base_cbaero.py"]
    S1["generate_max37b_doe.py（独立）"]
    S2["batch_sculptor_doe.py（独立）"]

    E1["ModelDesign/MorphingAircraftMesh/stl2msh.py<br/>orient_faces"]
    E2["AeroCtrlStruc/Nastran/wide_mach_atmosphere.py<br/>US1976 atmosphere"]
    E3["AeroCtrlStruc/Nastran/caero_geometry.py<br/>projected_planform, planform_reference"]
    E4["AeroCtrlStruc/project_io/cbaero_fem_reader.py<br/>read_native_msh"]
    E5["DATA/CBAERO/x37b_cbaero.py<br/>group_cases, render"]
    E6["DATA/CBAERO/extract_cbaero_coefficients.py<br/>read_dat"]

    C --> S3
    C --> S4
    C --> S5
    C --> S6
    C --> S7
    C --> B
    E1 --> S3
    E2 --> S4
    E3 --> S4
    E4 --> S4
    E2 --> S5
    E5 --> S5
    E6 --> S6
    S5 --> S7
    S6 --> S7
    S3 --> B
    S4 --> B
    S5 --> B
    S6 --> B
```

> [!IMPORTANT]
> S1 和 S2 不依赖 `max37b_common.py`，各自内置了路径和数值校验。S3～S7 和 B 都依赖它，并通过 `importlib` 加载项目外的 6 个辅助模块；任何一个缺失，脚本在 import 阶段就会失败。

---

## 4. 各脚本的职责、输入输出与前置条件

### S1 generate_max37b_doe.py：三变量 LHS 采样
- **输入：**
  - `DATA\MAX37B_sculptor_param.xlsx`（表头必须为 `序号, param, min, max`）。需包含 `L_/R_m_wing_SF_deg`、`L_/R_m_wing_HL`、`L_/R_tail_deg`，左右两侧范围必须相同；舵偏组 `Elev_deg, L_/R_aileron_deg` 的范围必须包含 0。
  - `DATA\MAX37B_DOE_template.xlsx`（6 列）。
- **处理：** 用 [latin_hypercube](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/generate_max37b_doe.py) 采样，默认 `--samples 60 --seed 42`，随机种子固定，结果可复现。
- **输出：** `DATA\MAX37B_DOE_BGparam.xlsx`，列为 `序号, m_wing_SF_deg, m_wing_HL, tail_deg, Elev_deg=0, aileron_deg=0`。`m_wing_HL` 保留参数表的原始数值和单位，不换算成角度。默认--samples 60表示60个变构样本，另加编号0全零基准，共61行。
- **前置条件：** openpyxl；输出路径不能与任何输入相同。

### S2 batch_sculptor_doe.py：Sculptor 批量变形
- **输入：** S1 生成的 DOE 表；`MAX37B_sculptor_param.xlsx`（提供变形组名和范围）；基准目录 `DATA\sculptor\MA37B_Base`，其中 `.mdf/.def/.bat` 必须各恰好一个，`.vol` 必须包含全部变形组名。
- **处理（[execute_case](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_sculptor_doe.py)）：**
  1. 首次运行时，把基准文件归入 `ROOT\MAX37B_DOE_BGparam_0\`（[organize_base_files](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_sculptor_doe.py)）。
  2. 改写 DEF（[make_def](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_sculptor_doe.py)）：`set_mdf MAX37B_DOE_BGparam_0/MAX37B_DOE_BGparam_0.mdf`，逐组写入 `deform_by_group <组名> <值>`（左右取同一值，舵偏为 0），导出路径设为 `<case>/<case>.cas`。
  3. 生成的 BAT 先 `cd` 到父目录 ROOT，再执行 `Sculptor.exe -d <def>`。编号0直接复用来源CAS而不启动Sculptor；编号1起均从基准重新加载，变形量不会累加。
  4. 校验 CAS 头部的节点总数是否与基准相同（[cas_nodes](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_sculptor_doe.py)），编号1起整理为四文件目录；编号0另保留共用原始工程。
- **输出：** `ROOT\MAX37B_DOE_BGparam_<id>\` 下的 `.bat/.cas/.def/.log`；根目录下的 `analysis_summary.json`（Sculptor 完成记录 `completed_cases`）、`文件说明.txt` 和 `任务说明.txt`。
- **前置条件：** Windows；Sculptor.exe（`--sculptor-exe`、环境变量 `SCULPTOR_EXE`、PATH 或基准 BAT 中的路径）；许可证变量 `optimalsol_LICENSE`。目录已存在但没有完成记录，或者 DEF 内容变了，都会直接停止，不会覆盖。

### S3 cas2msh.py：CAS 转 CBAERO 原生 MSH
- **输入：** Fluent **ASCII** 格式 `.cas`，不接受 HDF5 或二进制。不带参数时递归转换 ROOT 下的**全部** CAS，包括 `MAX37B_DOE_BGparam_0.cas`。
- **处理（[read_fluent_wall_mesh](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/cas2msh.py)）：**
  - 只保留 `wall` 类型的三角形面区，丢弃体单元和内部面。
  - 坐标乘 `--scale 0.001`，即毫米转米。
  - 删除退化面和重复面，再用 `orient_faces` 统一法向。
  - **Fluent 壁面 zone ID 原样写成 CBAERO 面元的 surface ID。**
- **输出：** 与 CAS 同目录、同名的 `.msh`（[write_cbaero_msh](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/cas2msh.py)）。文件格式依次为：表头 `节点数 面元数 0`；X/Y/Z 坐标块（每行 4 个数）；连接表；面元属性 `1 zoneID`。
- **前置条件：** numpy，以及外部的 `stl2msh.py`。网格不封闭时只打印警告，**不会停止**。

### S4 generate_max37b_conditions.py：工况总表
- **输入：**
  - DOE 表和各外形目录：通过 [read_shapes](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/max37b_common.py) 核对 CAS/MSH/DEF 三个文件都存在、MSH 不早于 CAS、DEF 中的变形值与 DOE 逐项一致、舵偏为 0。
  - `MAX37B工况信息.xlsx`：列为 `H(Km), Ma, alpha(deg), beta(deg)`，角度列表用逗号分隔。
  - 15 列工况模板。
- **处理：**
  - 用 US1976 位势高度计算 ρ、a，再由 q = ½ρ(Ma·a)² 得到动压（kPa）。
  - 对每个外形的 MSH，取主翼分区 `6, 7, 9, 10, 11, 13` 的 XY 投影，**逐外形**计算 Sref、Cref、Bref（[geometry_reference](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/generate_max37b_conditions.py)）。
  - CG 统一写为 `(0,0,0)`。
- **输出：** `DATA\MAX37B计算工况.xlsx`，17 列：`序号, m_wing_SF_deg, m_wing_HL, tail_deg, Sref, Cref, Bref, CG, H, rho, a, Ma, q(kPa), Alpha, Beta, Delta_e, Delta_a`。目前是 61个外形 × 93个工况 = 5,673行，工况全局序号0～5672。
- **前置条件：** S3 已完成，因为参考量要从 MSH 计算；需要 numpy、scipy、shapely 环境。

### S5 prepare_max37b_cbaero.py：生成 CBAERO 项目
- **输入：** S4 的工况总表（列名和顺序必须完全一致，序号从0连续编号）；DOE 表与外形 MSH；`template.cbaero`（必须 `FileType=fast`、`scale=1`）。
- **处理：**
  - [read_conditions](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/prepare_max37b_cbaero.py) 用三个变形参数（12 位有效数字）匹配到外形，并复核 US1976、CG=0、舵偏。
  - `group_cases` 按 `(Ma, q, H, Sref, Cref, Bref, CG)` 分组，每组要求 α×β 构成完整的笛卡尔积。
  - `render` 把参考量和 4 个工况列表写入模板，动压从 kPa 除以 100 转成 bar。
- **输出：** `ROOT\MAX37B_DOE_BGparam_<id>\CBAERO\H<h>km_Ma<m>\`，目录内只有两个文件：`<外形名>_H<h>km_Ma<m>.cbaero` 和逐字节复制的 `.msh`。61个外形 × 5个飞行点 = 305个项目。
- **前置条件：** 目标不存在则生成；同名主控/MSH内容完全相同时复用，并保留已有配置和结果；不同内容或不完整输入停止。

### S6 batch_max37b_cbaero.py：初始化、求解与验收
- **三种模式：**

  | 模式 | 行为 |
  |---|---|
  | 不带选项 | 只读检查 |
  | `--prepare-only` | 只做初始化 |
  | `--run` | 初始化后串行求解；可加 `--resume` 复用已验收的结果 |

- **输入：** 在 `--root` 下递归查找同名的 `.cbaero/.msh` 文件对（[discover](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_max37b_cbaero.py)）；`--setup-template test_1.stp` 及同目录的 `test_1.msh` 和 `TaggedRegions`。
- **初始化：**
  - 网格签名（节点数、面元数、连接表、面元属性的 SHA-256）必须与模板一致，坐标可以不同。
  - 一致时，把模板的 `.stp/.opt/.adb2traj/.flex.bat.new/.cbtps` 和标签文件**改名后**写入各项目（[auxiliary](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_max37b_cbaero.py)）。
- **求解：**
  - `--solver-mode auto` 时，所有Ma及工况数量均优先用 `direct`；本机已核实6.0.5版本启用搜索指针表兼容层。仅已识别的退出析构异常可改路重试一次；显式 `cases` 才优先以 `-mp 2` 分发到 `DataBaseCases\Case.N`。
  - 仅当识别为已知的 TRI_LOCATE 退出异常时，归档本次现场后换另一种方式重试一次。
- **验收（[verify_solver_outputs](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/batch_max37b_cbaero.py)）：**
  - 返回码为 0，日志中有结束标记；
  - 没有 stackdump；
  - `CFx/CFy/CFz/CMx/CMy/CMz/CLw/CDw` × `Pres/Visc/Totl` 共 24 张 `.dat` 完整且数值有限；
  - ADB 文件非空。
- **输出：** 各项目内的 `<name>.solver.log`、`.adb`、`.atl` 和 24 张 `<name>.<Coef>.<Comp>.dat`；`ROOT\results_analysis\analysis_summary.json`（`stage="CBAERO初始化与求解"`，逐项目记录 `state`）。
- **前置条件：** CBAERO 6.0.5，可从 PATH 或 `D:\cbaero\CBAERO\cbaero605-cygwin` 找到；环境变量 `CBAERO_TABLES`、`CB_LIC_FILE`、`CB_BIN_DIR`。主控文件末尾必须是 `Control Surfaces 0`。统一DOE批次包含编号0，无须排除基准子目录。

### S7 extract_cbaero_coefficients.py：提取六分量
- **输入：** 17 列工况总表；DOE 表；S6 的 `analysis_summary.json`；各项目根目录下的 Totl `.dat`。
- **处理（[extract_project](E:/Project/PanxDissertation/AeroCtrlStruc/DOE_Calcu_process/extract_cbaero_coefficients.py)）：**
  - 检查项目 MSH 与外形 MSH 逐字节一致；
  - 参考量与工况列表一致；
  - 存在 `DataBaseCases` 时判为“未完成”；
  - 调用 `verify_reusable_result` 重新验收；
  - 按 `(Ma, q_bar, α, β)` 唯一匹配工况。
- **输出：** `ROOT\results_analysis\MAX37B_DOE_BGparam_coefficients.xlsx`（用 `--first N` 时文件名为 `..._前N外形_coefficients.xlsx`）。共31列：原17列 + `alpha_trim, CL, CD, CS, CFx, CFy, CFz, CMx, CMy, CMz` + `外形序号, 结果项目, 提取状态, 提示`；另有“提取汇总”页。未完成的工况系数留空。
- **退出码：** 0 表示全部提取；1 表示部分留空；2 表示输入或保存失败。

### B prepare_ma37b_base_cbaero.py：基准构型支线
- **输入：** `ROOT\MAX37B_DOE_BGparam_0\MAX37B_DOE_BGparam_0.cas`；`MAX37B工况信息.xlsx`（必须是 5 个不同的 Ma）；`template.cbaero`；`test_1.stp`。
- **处理：**
  - 在临时目录中调用 S3 的 `convert_one` 重新转换基准 MSH，与正式 MSH 比对后复用或补建；
  - 调用 S6 的 `mesh_signature` 校验网格拓扑；
  - 调用 S4 的 `geometry_reference` 计算参考量；
  - 调用 S5 的 `plan_projects/write_project` 生成项目，但**不经过 17 列工况总表**。
- **输出：** `ROOT\MAX37B_DOE_BGparam_0\CBAERO\H<h>km_Ma<m>\`，共 5 个项目、93 个工况；以及 `run_base_cbaero_batch.bat`，内容为 `S6 --root MAX37B_DOE_BGparam_0 --resume --solver-mode auto --run`。

---

## 5. 命名约定与关联键

| 对象 | 命名规则 | 示例 |
|---|---|---|
| 批次根目录 | DOE 文件名去掉扩展名 | `MAX37B_DOE_BGparam` |
| 外形目录、文件 | `<根目录名>_<DOE序号>` | `MAX37B_DOE_BGparam_7\MAX37B_DOE_BGparam_7.cas/.def/.bat/.log/.msh` |
| 变形组名 | 参数表中的 `L_/R_` 前缀名；DOE 列名去掉前缀后左右共用 | `L_m_wing_SF_deg` ← DOE 列 `m_wing_SF_deg` |
| CBAERO 项目目录 | `H<高度>km_Ma<马赫数>`，小数点写成 `p` | `H15km_Ma1p4` |
| CBAERO 项目文件 | `<外形名>_<项目标签>.cbaero/.msh` | `MAX37B_DOE_BGparam_7_H15km_Ma1p4.cbaero` |
| 原生结果表 | `<项目名>.<系数>.<分量>.dat` | `..._H15km_Ma1p4.CMy.Totl.dat` |

**跨阶段关联键：**

1. **外形 ↔ DOE 行：** 依据 DOE `序号` 和三个变形参数的 12 位有效数字键，并要求 DEF 中 `deform_by_group` 的值与 DOE 逐项相等。
2. **工况行 ↔ 外形：** 依据三个变形参数的同一个键。**如果在 Excel 中修改了 DOE 或工况表的数值精度，关联会失败。**
3. **工况行 ↔ 原生结果：** 依据 `(Ma, q[bar], α, β)`，按单精度容差唯一匹配，不按行号拼接。
4. **面元分区：** Fluent 壁面 zone ID 依次传递为 MSH surface ID、STP 面元分组和 TaggedRegions 标签。主翼参考量的分区号 `6, 7, 9, 10, 11, 13` 也依赖这一编号。

---

## 6. 状态文件与“任务说明.txt”

| 文件 | 写入者 | 读取者 | 内容 |
|---|---|---|---|
| `ROOT\analysis_summary.json` | S2 | S2（续算） | Sculptor 完成记录 `completed_cases` |
| `ROOT\results_analysis\analysis_summary.json` | S6 | S6（`--resume`）、S7 | CBAERO 各项目的 `state`、工况、参考量、日志、返回码 |
| `ROOT\MAX37B_DOE_BGparam_0\results_analysis\analysis_summary.json` | S6（经由基准 BAT） | S6 | 编号0单独启动时的记录；已完成的5项目同时并入父级305项目记录 |
| `ROOT\任务说明.txt` | S2 整体重写；S3～S7 通过 `record_stage` 按“【气动准备：阶段】”分段替换 | 人工阅读 | S2 重写时会保留其他阶段的分段 |

> [!WARNING]
> 两个 `analysis_summary.json` 文件同名，但位置和用途都不同。S7 只认 `results_analysis\` 下 `stage=CBAERO初始化与求解` 的那一份。

---

## 7. 不变量链

整条流程能自动运行，依赖下面 4 个前后衔接的不变量：

```mermaid
flowchart LR
    A["Sculptor 只移动节点<br/>CAS 节点数 = 基准"] --> B2["cas2msh 输出确定<br/>连接表/zone ID 不变"]
    B2 --> C2["MSH 签名 = test_1 模板<br/>STP/标签可直接复制"]
    C2 --> D2["工况/参考量/MSH 逐字节一致<br/>结果可安全关联与复用"]
```

如果某次变形产生退化面或重复面，S3 会删除它们，拓扑随之改变。这种情况会在 S6 的签名比对时被拦下，表现为“与设置模板不一致”。

---

## 8. 运行环境

| 项目 | 要求 |
|---|---|
| Python | `D:\anaconda3\envs\pyNastran\python.exe`，建议加 `-B -X utf8` |
| 第三方包 | openpyxl（所有 Excel 读写）、numpy（S3/S4）、scipy 与 shapely（S4 参考量）；仅 GUI 初始化需要 pyautogui 和 pywin32 |
| Sculptor | 3.8，Windows，`optimalsol_LICENSE` |
| CBAERO | 6.0.5（cygwin 版），需要 `CBAERO_TABLES`、`CB_LIC_FILE`、`CB_BIN_DIR`，脚本只为子进程补齐这些变量 |
| 外部模块 | 第 3 节列出的 6 个模块，必须保持原路径 |
| 系统 | S2 和 S6 的真实运行只支持 Windows |

---

## 9. 读代码时发现的问题和缺口（供后续决策）

1. **参考面积逐外形变化。** Sref/Cref/Bref 按各外形的主翼投影分别计算，所以不同外形的系数不是用同一组参考量无量纲化的。跨外形比较或建代理模型前，需要先换算成有量纲的力和力矩，或统一参考量。
2. **零舵偏历史结果的力矩参考点是网格原点。** 主线CG=(0,0,0)仅为共同力矩参考点。2026-11-13重准备的Delta支线将指定BASIC质心直接写入新项目；与历史零舵偏数据比较时应迁移到同一参考点，不能再次迁移已经关于质心的新力矩。
3. **没有舵效数据。** `read_shapes`、S1 和 S5 都强制零舵偏，S6 也要求 `Control Surfaces 0`。要得到舵效增量 ΔC(δ)，需要扩展这条链：DOE 增加舵偏样本、改写命名约定，并放开零舵偏校验。
4. **编号0已统一提取。** S7默认处理编号0～60；`--first 10`处理编号0～9。
5. **风轴数据及升力平衡。** S7直接读取CLw/CDw/CSw.Totl.dat；alpha_trim按23373.610793 kg、β=0、1g升力平衡线性插值，不外推，也不联立力矩配平。
6. **没有 Fluent 修正环节。** 本目录只覆盖 CBAERO 链，亚/跨音速的 Fluent 计算与融合尚未接入。
7. **S3 默认全量重转。** 不带参数时会递归重写 ROOT 下所有 MSH。重写会更新输入时间；下游既检查内容，也检查输入与求解日志的时间关系。已有网格和结果齐全时应跳过本阶段。

---

## 10. CMD命令入口

先打开Windows命令提示符CMD。当前已有几何和结果时，可直接检查批次并提取，不必从S1重新生成全部数据。

~~~cmd
chcp 65001 >nul
cd /d "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DOE_DATA=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation"
set "DOE_ROOT=%DOE_DATA%\MAX37B_DOE_BGparam"
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "%DOE_ROOT%" --setup-template "%DOE_DATA%\CBAERO\Batch_test\test_1\test_1.stp" --resume
"%DOE_PY%" -B -X utf8 "extract_cbaero_coefficients.py"
~~~

需要实际求解时再选择下面的运行命令：

~~~cmd
"%DOE_PY%" -B -X utf8 "batch_max37b_cbaero.py" --root "%DOE_ROOT%" --setup-template "%DOE_DATA%\CBAERO\Batch_test\test_1\test_1.stp" --resume --solver-mode auto --run
~~~

新几何任务按S1→S2→S3→S4→S5→S6→S7逐阶段进行，具体输入、参数和是否启动软件见各脚本README。
S3会重写同名MSH并更新时间；已有结果的输入时间关系由S6/S7校验，不能把全量重转当作每次提取的前置步骤。

## 11. 本次文件整理

- 保留原9个有明确用途的脚本及对应README；新增舵偏准备入口、原生兼容模块及各自README，当前共11个。
- 编号0迁移已完成，migrate_max37b_baseline_zero.py为一次性工具，已删除；其功能不再是日常流程前置步骤。
- 旧README_MAX37B_CBAERO.md、README_MAX37B_COEFFICIENTS.md、README_MA37B_BASE.md已由对应脚本名_README.md替代。
- 保留本总览及流程图；命令示例统一为CMD；清除旧Python缓存。
- 本轮只整理说明和目录，不改外部模型、Excel、求解配置或结果，不启动Sculptor/CBSETUP/CBAERO。
