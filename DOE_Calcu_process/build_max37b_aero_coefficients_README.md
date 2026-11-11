# build_max37b_aero_coefficients.py 使用说明

将零舵偏和舵偏提取表关联，生成刚性六自由度模型的定常气动查询数据、参考点及静态/舵效差分。保留原力矩参考点，提供前/右/下机体 FRD 系数和真实质心迁移公式。此入口不启动求解器或飞行仿真。

## Windows CMD 使用

先运行 Delta 根目录的 `run_extract_coef.bat`；其返回码为 0 后运行：

```cmd
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process\build_max37b_aero_coefficients.py"
```

默认输入：

- `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam\results_analysis\MAX37B_DOE_BGparam_coefficients.xlsx`。
- `E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam_Delta\results_analysis\MAX37B_DOE_BGparam_Delta_coefficients.xlsx`。
- 同级原始 DOE、零舵偏/舵偏工况表，以及零舵偏外形 DEF/MSH。

默认输出：`E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_AeroCoefficients.xlsx`。

可覆盖输入路径或另设输出文件名；原文件不同则不会覆盖：

```cmd
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process\build_max37b_aero_coefficients.py" --help
"D:\anaconda3\envs\pyNastran\python.exe" -B -X utf8 "E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process\build_max37b_aero_coefficients.py" -o "E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_AeroCoefficients_review.xlsx"
```

## 工作簿接口

| 工作表 | 用途 |
|---|---|
| 参考点系数 | 61 外形×5 高度/Ma，共 305 行。包含变构参数、SI 工况与参考量、alpha_trim、九系数、FRD 力/原参考点力矩、升力平衡残差及质量提示 |
| 静态导数 | 每个参考点×9 系数，共 2745 行。包含每 rad 攻角斜率、攻角插值区间、β=0→2° 的单侧侧滑差分 |
| 舵效差分 | 2745 行。包含零舵偏、升降舵±15°、副翼+10°的系数与每 rad 舵效，另给升降舵两侧斜率和每 rad² 二阶项 |
| 零舵偏查表 | 5673 条源工况与九项原生系数，追加六项 FRD 系数及质量提示 |
| 舵偏查表 | 915 条源工况与九项原生系数，追加六项 FRD 系数及质量提示 |
| 未提供导数 | 36 项，值为空：六项 FRD 系数对 p/q/r、alpha_dot/beta_dot 归一化速率及方向舵的导数；不默认填零 |
| 数据说明 | 定义、归一化、公式、来源与建模边界 |

`Cl` 是小写 l 的滚转系数，`CL` 是升力系数。工况表原 CG 列只代表本批次共同力矩原点，不能直接作为真实质心。

## 建模公式与约定

原网格基本系 A 为 X 向尾、Y 向右、Z 向上；机体系 B 为前/右/下：

```text
S = diag(-1, 1, -1)
[CX,CY,CZ] = [-CFx, CFy, -CFz]
[Cl,Cm,Cn] = [-CMx, CMy, -CMz]
F_B = q_Pa * Sref * [CX,CY,CZ]
M_ref,B = q_Pa * Sref * diag(Bref,Cref,Bref) * [Cl,Cm,Cn]
d_B = S * (r_ref,A - r_CG,A)       # 位置单位m
M_CG,B = M_ref,B + cross(d_B,F_B)
C_M,CG = C_M,ref + diag(Bref,Cref,Bref)^(-1) * cross(d_B,C_F,B)
```

同一构型参考量固定时，对各力/力矩导数应用同样的迁移式。真实质心和惯量须由各构型质量模型提供。

参考点先对 CL/CD/CS 做攻角分段线性插值，然后在查询角度旋转为 FRD 力，保证风轴和机体力一致；力矩分段线性插值。查表页直接保留原生六分量变号后的 FRD。攻角导数包含旋转矩阵对攻角的导数；均以每 rad 为单位，不外推。

```text
h = radians(15)
k_e = (C(+15)-C(-15))/(2*h)
k_ee = (C(+15)+C(-15)-2*C0)/(h*h)
C(delta_e) ~= C0 + k_e*delta_e + 0.5*k_ee*delta_e^2   # delta_e用rad
k_a = (C(左+10/右-10)-C0)/radians(10)
```

升降舵二次表达式只复现三个采样点，不代表中间角度的精度已验证。副翼只有 0→+10° 一侧，不推断负向舵效。两舵同时偏转的耦合没有样本；当前舵效只在各 alpha_trim、β=0 处取得。

alpha_trim 质量固定 23373.610793 kg，g=9.80665 m/s²，仅解 β=0 的 L=mg；没有联立俯仰力矩平衡。侧滑数据只有 0/2/5°，不假定负侧滑对称性。五组 Mach 与高度配对，不独立计算固定高度下的 Mach 偏导。

## 检查、限制与重复运行

- 校验源工况、DOE、DEF、外形编号、九系数完整性、源风轴/机体系一致性、参考量、攻角/侧滑组合和舵偏组合，缺失、重复或混用时停止。
- 负 CD 保留原值并标记，需结合方法、法向、压力/黏性贡献及校正来源复核；本表不宣布气动工程精度合格。
- 定常数据不提供完整角速度阻尼导数。真实 CG/惯量、动力与完整配平也未在本任务中生成；不能将本次数据导出称为六自由度飞行仿真或稳定性验证。
- 当前 `MATLAB/sixdof` 读取器是 90 工况单外形格式；后续模型需按本工作簿字段接入，不应直接替换其输入路径。
- 输出一致则复用；不同则停止，使用 `-o` 另设输出。导出后重读全部值再原子改名，所有临时文件自动清理。
- `DATA\results_analysis\max37b_aero_summary.json` 记录实际覆盖和限制；文件说明/父级任务说明仅更新本阶段。不会改动既有 CBAERO 求解记录。
- 退出码 0 表示本数据表生成/复用成功，2 表示输入或导出失败；0 不代表未提供项已补齐或气动工程精度通过。

依赖与舵偏提取入口相同：现有模块、只读 openpyxl 与本机 bundled Artifact Tool 导出环境。
