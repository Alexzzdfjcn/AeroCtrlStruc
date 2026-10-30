# Ma=4、攻角 10° 的原生 SOL144

在项目根目录执行：

```text
python -m Nastran.sol144_ma4 --config project_config_sol144_ma4.json --run
```

不附带 `--run` 时只准备独立的 1824 box 输入，不调用求解器。已有原生试算可以用于接续验证：

```text
python -m Nastran.sol144_ma4 --run --existing-pilot output/MA37_Ma4_AoA10_sol144/pilot_YYYYMMDD_HHMMSS_microseconds
```

每个原生作业保存在独立目录。接续同一试算时校验来流、气动输入哈希和原生输出，复用已完成的网格档；新网格及收紧容差的作业另建目录。冻结的 `output/MA37_analysis` 模型只读，结构与连接哈希同时对应已经验收的 79 t ASE 基线。

只重新评价已有结果并更新汇总、CSV 和报告：

```text
python -m Nastran.sol144_ma4 --config project_config_sol144_ma4.json --evaluate-existing
```

该入口先于模型生成和求解分派，即使附带 `--run` 也不调用求解器，不改动原生算例目录。先核对冻结源和全部已记录原生文件哈希，再从原生 F06 与既有验收记录读取结果。

本次 Ma=4 气动网格采用至少两档、最后相邻两档的所有所选指标相对变化严格小于 5% 即通过。早期粗网格未通过不阻断最后一对验收；接近零的量保留既有绝对阈值。其他算例的收敛判据不变，AESTOL 收紧比较仍采用既有 3% 与绝对阈值。

工况采用用户给定的 Ma=4、ρ=0.01801 kg/m³、a=301.8057 m/s，因此 V=1207.2228 m/s、q=13123.768934002761 Pa。高度标签保留为 10 km，不以标准大气替换给定数值。T=226.649 K、P=1171.95 Pa 保存在来流元数据中。原生 TRIM 小字段的实际 q 和攻角舍入值另行记录，量纲换算使用实际卡片值。

原生 CAERO1/PAERO1 在此超声速工况调用 ZONA51。范围为现有 9 个升力面，未包含机身气动力。体轴 CX=0，风轴 CD 为线性升力面载荷投影，不能解释为完整外形的总阻力。

固定 ANGLEA=10°、PITCH=0、URDD5=0，求解 ELEV 和 URDD3，故 n_z=−URDD3 不预设为 1。所有力矩关于结构质心。刚性分项使用同一弹性配平状态下的 `RIGID AIR`；弹性增量使用气动力系数表的 `RESTRAINED INCR.`。MONPNT1 的 `ELASTIC REST.` 为总量，因此有量纲增量取弹性总量减刚性分项。

主要结果位于 `output/MA37_Ma4_AoA10_sol144`：

| 文件 | 内容 |
|---|---|
| `sol144_aerodynamic_forces.csv` | 9 个升力面及 TOTAL 的基本坐标系刚性合力/力矩、弹性总量和增量 |
| `sol144_aerodynamic_coefficients.csv` | 原生体轴/风轴系数、三种分项、原始打印字符串及参考量 |
| `trim_solution_summary.csv` | 原生攻角、舵偏、载荷因子及其单位 |
| `sol144_extraction_validation.csv` | 系数/有量纲载荷、体轴/风轴转换、分部求和核对 |
| `sol144_mesh_convergence.csv` | 相邻网格的配平、导数和气动力分项比较 |
| `sol144_solver_tolerance.csv` | AESTOL=1e−8 和 1e−9 的比较 |
| `sol144_source_hashes.csv` | 保护源模型的前后哈希 |
| `sol144_analysis_summary.json` | 完成档数、原生目录和数值验收状态 |
| `sol144_static_aeroelastic_report.md` | 中文结果与适用范围 |

正常结束的有限网格结果即使未满足网格独立性，也会保留真实数值并标为 `VALID_NATIVE_RESULT_WITH_NUMERICAL_LIMITATION`。不会因原生求解成功而把未收敛的网格判为通过；原生求解、载荷提取或配平验收失败则停止后续发布并保留失败证据。
