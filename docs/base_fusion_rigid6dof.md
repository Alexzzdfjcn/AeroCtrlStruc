# MA37B融合气动的逐构型刚性6DOF评价

本入口对应用户指定的 `MA37B_Base_AeroCoefficients_fusion.xlsx`，与旧 `MAX37B_AeroCoefficients.xlsx`、翼/尾变构任务分开。工作簿含61个Lhead/Hbody/Wbody几何构型、5个H/Ma配对工况；只有Ma0.6的“模型系数”已融合。

## MATLAB复算

```matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof');
summary = run_base_fusion_assessment();
```

配置为项目根目录 `project_config_base_fusion_rigid6dof.json`。每行15项气动数值均来自“模型系数”；参考点页只提供环境，静态导数页只提供局部攻角区间。力矩已关于共同质心，不再次转移。

用户确认所有构型共用与工作簿质量/质心一致的0号参考惯量，来源为 `output/MA37_locked_reference_0_Ma4_5S5A_ASE/results_analysis/aircraft_inputs.mat`。这是共同硬件下的气动几何筛查假设，不表示61种几何的真实惯量相同。定常模型按数据定义不含速率气动导数；惯量张量和Newton–Euler惯性项完整保留。

配平采用平直非旋转地球的局部NED、恒定g、直线定高匀速飞行，beta/roll/rates=0，求alpha、等效升降舵和理想质心推力。副翼对称基线为0，左右定义为+delta_a/−delta_a。输出所需舵偏，不截断超限值；升降舵±15°采样范围与用户±30°舵限分别判断。

## 模型使用

```matlab
folder = 'E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_Base_fusion_rigid6dof_assessment/results_analysis';
data = load(fullfile(folder,'rigid6dof_models.mat'),'models');
models = data.models;
k = find([models.shapeID]==0 & abs([models.Mach]-.6)<1e-12 & [models.Hkm]==10);
m = models(k);
[dx,air,wrench] = max37b_rigid_rhs(m.trim.x,m.trim.u,m.P);
A = m.metrics.A; B = m.metrics.B;
```

`x=[N E D u v w phi theta psi p q r]'`；位置m、速度m/s、姿态rad、角速度rad/s。`u=[delta_e delta_a T]'`，单位rad、rad、N。`A`为12×12、`B`为12×3；8个本体根取`[u v w phi theta p q r]`，不包含位置及航向运动学积分器。

## 文件与边界

- `base_fusion_parameters.m`：将本行15项系数及环境转换为现有FRD动力学接口。
- `base_fusion_trim.m`：完整直线定高匀速配平，保留所需超限舵偏、负推力和无解状态。
- `base_fusion_metrics.m`：固定舵面静裕度、LCDP、经典/含Ixz动判据、A/B及8状态开环谱。
- `run_base_fusion_assessment.m`：按键核对305项输入，组装独立模型实例，输出表格、MAT和状态。
- `tests/matlab/test_base_fusion_6dof.m`：8项解析回归；已纳入`runtests_aeroctrlstruc`。

固定结果目录为 `output/MA37B_Base_fusion_rigid6dof_assessment/results_analysis`。统一表为 `rigid6dof_assessment.xlsx`，CSV为`configuration_condition_summary.csv`，详细方法与实际结果为`assessment_report.md`。MATLAB复算更新数值文件，并将Excel/报告状态置为待更新；Excel公式只复核已计算指标，不在Excel中重解6DOF。不要在改气动输入后沿用旧Excel/报告作为新结果。

LCDP和Cn_beta_dyn为必要筛查，不作为充分动态稳定判据。当前8状态谱仅表示冻结静气动、零速率气动导数模型的开环性质；未拟合真实阻尼或引入闭环控制。局部攻角/舵效外推、共同惯量和高Mach下平地/恒g假设均在报告中说明。本入口不提交Nastran/CBAERO/Fluent。
