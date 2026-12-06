# 61 构型变构 DOE（CBAERO）与 16 构型 5 Ma × 6 状态 Fluent 全链路使用说明

入口脚本：`DOE_Calcu_process/run_ma37b_morph_doe_61.py`  
Python 环境：本地几何/CBAERO/Pointwise 使用 `D:/anaconda3/envs/pyNastran/python.exe`；SSH 部署/状态查询使用含 `paramiko` 的 `D:/anaconda3/python.exe`。

## 1. 固定目录与固定物理口径

- **变构 DOE 与 CBAERO 目录**：`E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Morph_DOE_61`
- **16 构型 Fluent 独立包目录**：`E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Morph_DOE_Fluent_5Mach_6states`
- **固定机身底座 `x_g*`**：`[-521.6359493701269, 16.90827800412832, -321.7924703273953] mm`（只读核验 `x_b_star.json`）
- **裸结构参考质量**：`31535.26710577486 kg`（沿用阶段 3A `FromFrozenMap` + `NSM=19103` 锁定，质心与惯量随翼尾变构迁移）
- **抽样空间（已验收有效边界）**：`m_wing_SF_deg ∈ [-40°, 40°]`、`m_wing_HL ∈ [0, 2500] mm`、`tail_deg ∈ [-25°, 30°]`（避开 `-30°` 尾根折叠反转三角形），`seed=42` 纯 60 点 LHS + `0` 号只读 `M00_ref` = 61 构型；既有 `MA37B_Morph_9pt_Screening`（`M01–M09`）保留为独立角点/中心外部校验集，不改动历史目录。
- **5 个统一无动力飞行点（`T ≡ 0`）**：`(Ma 0.6, 5 km, n_z=1.0)`、`(Ma 1.4, 13 km, 1.0)`、`(Ma 4, 29 km, 1.0)`、`(Ma 8, 44 km, 0.89)`、`(Ma 12, 52 km, 0.75)`。
- **Fluent 规模（16 构型 × 5 Ma × 6 状态 = 480 点）**：
  - `0` 号 `M00_ref` 纳入 12 拟合集，严格只读复用既有 **28 例 `MONITOR_CONVERGED`** 原生记录（含 Ma 1.4 `ALPHA_p5` 关闭 FMG 重算），新增补算 `Ma 0.6 ALPHA_p5`（替换旧 Knee 未收敛极限保存记录）与 `Ma 0.6 DE_m15` 共 **2 例**（复用既有 `M00 Zero/De_m15` 外场网格）。
  - 从 60 个 LHS 中以归一化 `[0,1]^3` maximin 确定性选出 **15 个构型（11 拟合 + 4 独立验证）**，全 5 Ma × 6 状态（`REF, ALPHA_p5, BETA_p5, DE_p15, DA_p10, DE_m15`）共 **450 例**，生成 **60 份新 Pointwise 外场网格**。合计 **452 例新增 Fluent、62 份外场网格（60 新建 + 2 复用）**。
- **远端双节点 3 路 64 线程切分（均位于 `/home/panx/Documents/MA37B_Morph_DOE_Fluent_5Mach_6states`）**：
  - `10.181.116.53:3389`（256 核，Python `/usr/bin/python3` 3.10.12，Fluent `/opt/ansys/24r1/ansys_inc/v241/fluent/bin/fluent` 24.1）：上传 40 份所需外场网格，启动 `worker_3389_a`（150 例，64 核）与 `worker_3389_b`（150 例，64 核）两个独立 `nohup` 终端。
  - `10.181.116.53:6002`（72 核，Python `/opt/anaconda3/bin/python` 3.9.7，Fluent `/ansys_inc/v241/fluent/bin/fluent` 24.1，`ANSYSLMD_LICENSE_FILE=1055@localhost`）：上传 22 份所需外场网格，启动 `worker_6002_a`（152 例，64 核）单个 `nohup` 终端。
  - 每路统一 `--iterations 3000 --min-iterations 1000 --window 200 --check-every 50 --tol 1e-4 --gui off --tui-version 24.1`，各分片首轮结束后自动对未收敛可重算例关闭 FMG 重试一次；`run_fluent_batch.py` 使用 `--cluster-worker` 共享清单锁 + 单例互斥锁，双终端零锁冲突。

## 2. 命令行参数总表

无交互菜单；`--stage` 为必填参数，无参数将报错退出码 2。所有未带 `--run` 的阶段均只做检查/准备，不启动 Sculptor、CBAERO、Pointwise 或远端上传启动。

| 参数 | 类型 / 默认值 / 可选值 | 作用与前置条件 |
|---|---|---|
| `--stage` | 必填，可选 `plan` / `geometry` / `cbaero` / `extract-cbaero` / `fluent-prepare` / `fluent-deploy` / `fluent-status` | 选择执行阶段；`fluent-prepare` 要求 15 个 Fluent 构型均已完成 `geometry`（四表面）与 `cbaero --mode zero`；`fluent-deploy` 要求本地 `fluent-prepare --run` 通过 |
| `--subset` | 字符串，默认 `fluent15`，可选 `fluent15` / `rest45` / `all60` | `geometry` 与 `cbaero` 阶段处理的构型子集 |
| `--variants` | 字符串，默认 `all`，可选 `all` / `zero` | 仅 `geometry` 阶段生效；`all` 生成 `Zero/De_p15/De_m15/Da_p10` 四套表面并锁定结构质量 |
| `--structure-workers` | 整数，默认 `1`，推荐 `1`～`4` | 仅 `geometry` 阶段生效；串行生成并校验完表面后，多进程并行执行锁定结构质量与包络核验 |
| `--mode` | 字符串，默认 `all`，可选 `zero` / `deflections` / `fastpanel` / `all` | 仅 `cbaero` 阶段生效；`zero` 仅跑零舵偏 5 Ma 并产出 `alpha_reference.json`；`deflections`/`fastpanel` 依赖 `alpha_reference.json` |
| `--shard` | 字符串 `k/N`，默认 `None` | 仅 `cbaero` 阶段生效（如 `1/4`、`2/4`、`3/4`、`4/4`）；将目标构型不相交切片，每片只写各自构型目录，支持多终端并行无冲突 |
| `--ids` | 一个或多个整数，默认 `None` | 显式指定构型编号（1～60），覆盖 `--subset` |
| `--nodes` | 逗号分隔端口字符串，默认 `3389,6002` | 仅 `fluent-deploy` 生效，指定上传启动的节点端口 |
| `--tclsh` | 单路径，默认 Pointwise 2023.2.2 `tclsh.exe` | 仅 `fluent-prepare --run` 使用 |
| `--password-env` | 环境变量名，默认 `MA37B_SSH_PW` | `fluent-deploy` / `fluent-status` 从内存环境变量读取 SSH 密码并立即清除；缺失时交互输入；密码永不落盘 |
| `--run` | 布尔开关，默认 `False` | 显式授权运行外部软件（Sculptor/CBAERO/Pointwise）或远端上传并 `nohup` 启动 Fluent |

## 3. 常用命令组合（重叠两阶段流水线）

```powershell
# 1) 生成 61 构型 DOE 规划与 16 构型 Fluent 划分（零外部调用）
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage plan

# 2) Phase 1：优先生成 15 个 Fluent 构型的四套表面与锁定结构质量
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage geometry --subset fluent15 --variants all --run

# 3) Phase 1：4 终端并行优先跑完 15 个 Fluent 构型的 Zero CBAERO，求取 alpha_ref
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage cbaero --subset fluent15 --mode zero --shard 1/4 --run
# （另开 3 终端分别传 --shard 2/4、3/4、4/4）

# 4) Phase 1：生成 60 份新 Pointwise 外场网格 + 离线 --check 全部 452 例
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage fluent-prepare --run

# 5) Phase 1：双节点 SSH 上传、校验 SHA256 并启动 3 路 64 线程 nohup Fluent（使用含 paramiko 的 Python）
$env:MA37B_SSH_PW = '<runtime-password>'; D:/anaconda3/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage fluent-deploy --run

# 6) Phase 2（与服务器 Fluent 完全并行）：补完剩余 45 构型几何 + 全部 60 构型剩余 CBAERO（4 终端并行）
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage geometry --subset rest45 --variants all --run
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage cbaero --subset all60 --mode all --shard 1/4 --run

# 7) 汇总本地 CBAERO 61 构型数据库 & 查询远端 3 路 Fluent 实时进度
D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage extract-cbaero
$env:MA37B_SSH_PW = '<runtime-password>'; D:/anaconda3/python.exe -B -X utf8 DOE_Calcu_process/run_ma37b_morph_doe_61.py --stage fluent-status
```

## 4. 远端分片入口 `run_worker_shard.py` 参数

打包至远端目录的 `run_worker_shard.py` 支持：`--worker`（必填分片名）、`--cases-file`（必填 case_id 列表）、`-n/--nproc`（默认 64）、`--iterations`（默认 3000）、`--min-iterations`（默认 1000）、`--window`（默认 200）、`--check-every`（默认 50）、`--tol`（默认 1e-4）、`--tui-version`（默认 24.1）、`--check`（仅校验）。单节点多终端通过 `.worker_<name>.lock` 互相隔离，通过 `run_fluent_batch.py --cluster-worker` 避免共享写冲突；全部结束后可在节点目录运行 `PYTHON_BIN ... run_fluent_batch.py --all-mach --extract-only` 统一导出原生 CSV。

## 5. 复用、不覆盖保护与离线单测

- 已有 `PASS` 的几何目录、已收敛 CBAERO 项目与已校验通过的外流场网格均自动复用跳过；不同规划或冲突文件直接报错停止，不覆盖求解现场。
- 离线单元测试（零外部调用）：
  `D:/anaconda3/envs/pyNastran/python.exe -B -X utf8 -m unittest tests/test_ma37b_morph_doe_61.py -v`
