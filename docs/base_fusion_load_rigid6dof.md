# 当前融合表的逐构型刚性6DOF与操稳筛查

本入口读取当前`MA37B_Base_AeroCoefficients_fusion.xlsx`，建立61个构型、305个高度/Mach配对状态的参数化刚性六自由度模型。主结果按用户已确认的`q*Sref*CL=n_z*mass*g`与`Cm=0`求攻角和升降舵；严格直线、定高、匀速的六自由度配平独立求解、另列对照。两种定义不能互相替代。源表`n_z`为气动升力与重量之比，不含推进法向分量。

本次工况为(H/km,Ma,n_z)=(5,0.6,1)、(13,1.4,1)、(29,4,1)、(44,8,0.89)、(52,12,0.75)。质量、BASIC质心、Sref/Cref/Bref逐构型读取；气动力矩已经关于当前质心，不重复转移。15项气动参数只使用“模型系数”页；参考点页仅提供环境，静态导数页仅提供攻角区间。Ma0.6/1.4/4/8/12五工况均采用2026-11-29更新的Fluent/CBAERO融合值，标识为`MA37B_BASE_NEW_RIGID_STATIC_CONTROL_AERO_FUSION_5MACH_V1`。

共同惯量沿用用户批准的历史0号质心惯量张量。该历史来源的质量和质心与本次逐构型值不同；只借其张量数值并赋给每个当前质心，不继承历史质量/质心、不作平行轴平移，也不宣称代表各构型真实惯量。完整ODE保留惯量积和Newton–Euler惯性项。缺少速率气动项时按给定静气动模型置零，开环谱结论限于该模型。

## 入口与完整参数

```matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof');
summary = run_base_fusion_load_assessment();
```

`run_base_fusion_load_assessment(configFile)`只有一个可选位置实参，无别名。`configFile`为JSON路径，char或string标量；省略时读取项目根目录`project_config_base_fusion_load_rigid6dof.json`，相对实参按MATLAB当前目录解析。无参数不会打开菜单，而是计算全部305项。没有工况筛选、多值/重复参数、CLI选项、仅提取、失败重试、并行核数、迭代停止或原生求解器开关。

以下11个JSON键全部必填；默认列为随项目提供的配置内容，缺少键时程序报错，没有另一套隐含默认。数值均为实数且有限。

|键|作用、类型和单位|随附配置值|约束及使用条件|
|---|---|---|---|
|workbook|融合xlsx路径，字符串|`E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_AeroCoefficients_fusion.xlsx`|必须存在且包含指定页、61构型305项；相对值以项目根目录为基准|
|inertia_source|共同质心惯量MAT路径，字符串|`output/MA37_locked_reference_0_Ma4_5S5A_ASE/results_analysis/aircraft_inputs.mat`|需包含massKg、cgBasicM、inertiaBodyKgM2；张量3×3、对称正定；相对值以项目根目录为基准|
|output_dir|父级输出路径，字符串|`output/MA37B_Base_fusion_load_rigid6dof_assessment`|相对值以项目根目录为基准；结果写入其results_analysis|
|control_limit_deg|两通道对称舵限，数值/deg|30|非负；保留所需舵角，另判断是否超限|
|elevator_sample_limit_deg|升降舵采样范围，数值/deg|15|非负；只影响覆盖标记，不改变气动模型|
|aileron_sample_limit_deg|副翼采样范围，数值/deg|10|非负；副翼固定0°，仅参与覆盖标记|
|physical_alpha_bounds_deg|求根区间，两个数值/deg|[-89,89]|必须严格递增且位于(-90,90)；不代表气动有效域|
|criterion_tolerance|判据及近零舵效判断容差，数值|1e-10|正数；对应系数/每rad判据的数值近零尺度，不是工程裕度|
|pole_tolerance_per_s|开环根实部近中性尺度，数值/1/s|1e-7|正数；不改变特征根|
|trim_residual_tolerance|归一化配平残差上限，数值|1e-8|正数；主载荷/力矩与严格6DOF分别核对|
|jacobian_comparison_tolerance|半步Jacobian比较上限，数值|1e-6|正数；使用状态/输入缩放后的Frobenius范数|

路径无环境变量覆盖；配置选定后，各JSON键按上述基准解析。程序不读取`project_config.json`或其他求解器设置，没有互斥参数。输入workbook及惯量文件必须先准备好；Excel可关闭后运行以避免来源被用户同时编辑。

源码固定设置包括g=9.80665 m/s²、FRD/NED轴系、无风、局部非旋转平地、恒定密度/声速、理想机体X向过质心推力、beta/roll/角速度参考值0、两个气动操纵通道和305项覆盖要求。主配平使用721点定位变号区间，fzero的TolX=1e-13，选择检出根中距原攻角最近者；严格1g采用解析单调区间分割及fzero。Jacobian中央差分基准步长为`1e-5*max(1,abs(value))`并减半核对。这些不是JSON可调项。

## 直接使用组合

完整计算与显式指定配置：

```matlab
summary = run_base_fusion_load_assessment();
summary = run_base_fusion_load_assessment( ...
    'E:/Project/PanxDissertation/AeroCtrlStruc/project_config_base_fusion_load_rigid6dof.json');
```

仅检查源码/解析回归，不重新计算真实工作簿：

```matlab
checkcode('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof/run_base_fusion_load_assessment.m','-id');
r1 = runtests('E:/Project/PanxDissertation/AeroCtrlStruc/tests/matlab/test_base_fusion_6dof.m');
r2 = runtests('E:/Project/PanxDissertation/AeroCtrlStruc/tests/matlab/test_base_load_trim.m');
assert(all([r1.Passed]) && all([r2.Passed]));
```

读取已算结果、筛选构型或工况不触发重算：

```matlab
folder = 'E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_Base_fusion_load_rigid6dof_assessment/results_analysis';
t = readtable(fullfile(folder,'configuration_condition_summary.csv'),'TextType','string');
shape0 = t(t.shape_id==0,:);
ma4 = t(t.Mach==4,:);
d = load(fullfile(folder,'rigid6dof_models.mat'),'models');
k = find([d.models.shapeID]==0 & [d.models.Mach]==.6 & [d.models.Hkm]==5);
m = d.models(k);
[dx,air,wrench] = max37b_rigid_rhs(m.trim.x,m.trim.u,m.P);
A = m.metrics.A; B = m.metrics.B;
```

`models(k).trim/metrics`属于严格1g平衡；`loadReference/loadMetrics`属于源表n_z参考点。后者有非零法向加速度，`loadMetrics.A/B`为该瞬时参考点的Jacobian，使用时保留`loadReference.dx`仿射漂移，不能当作平衡点稳定性模型。为明确其非平衡性质，其openLoopStatus固定标为`INSTANTANEOUS_REFERENCE_NOT_EQUILIBRIUM_STABILITY`。

模型状态`x=[N,E,D,u,v,w,phi,theta,psi,p,q,r]'`为12×1，单位依次为m、m/s、rad、rad/s；输入`u=[delta_e,delta_a,T]'`为3×1，单位rad、rad、N。现有`max37b_rigid_rhs`接口不变。`metrics.A`为12×12，`B`为12×3。本体8状态取`[u,v,w,phi,theta,p,q,r]`，不含三位置和航向积分器；没有闭环控制器、作动器或独立方向舵。

## 判据和范围

主表在按n_z求出的攻角、固定舵面下评价：

- `LCDP=Cn_beta-Cl_beta*Cn_delta_a/Cl_delta_a`，正值为交叉操纵偏离筛查通过；接近0或滚转舵效不足时标临界/未定义。
- `SM=-Cm_alpha/CL_alpha`，CL_alpha是从机体系系数旋转到风轴后对攻角的固定舵面导数。CL_alpha为正时，SM>0判为纵向静稳定，报告百分数；不沿配平舵角曲线求导。
- `Cn_beta_dyn=Cn_beta*cos(alpha)-(Izz/Ixx)*Cl_beta*sin(alpha)`，正值表示经典动航向抗偏离判据通过，不充分证明荷兰滚、滚转或螺旋模态稳定。
- 另列含Ixz的恢复项近似；这项只补入Ixz，完整ODE仍保留全部惯量积。经典判据与此近似结论不同时保留两列，不择优替代。

同一行`level_1g_`字段使用另一组严格1g的攻角/舵偏/理想推力。其本体谱为零速率气动导数的局部开环性质；真实动阻尼和完整飞行器模态稳定性不能由当前定常数据确立。气动局部攻角/舵偏外推及共同历史惯量仍需在解释时保留。

## 输出与复算行为

固定父目录下只有results_analysis。CSV主表、实际输入表、工况数量、严格1g本体根、305项MAT模型、JSON摘要、文件说明及父级任务说明均由入口更新；没有时间戳目录、历史模型复制或求解器调用。调用成功返回summary，状态为`COMPLETED_WORKBOOK_LOAD_SCREEN_AND_LEVEL_6DOF`。输入/配平/数值检查失败抛出MATLAB异常；`-batch`非零退出，未完成的新计算不得用目录中的旧结果代替。

重算不缓存或跳过行，不自动备份、归档或断点恢复，成功时覆盖本配置管理的数值文件。失败需先解决原因后完整重跑；没有force/retry选项。不删除来源或历史任务目录。

Excel和报告是本次数值计算后的交付快照。MATLAB入口不自动生成这两个文件，复算后把其JSON状态置为`PENDING_EXPORT_AFTER_RECOMPUTATION`及`PENDING_UPDATE_AFTER_RECOMPUTATION`，须同步重新导出后再使用。Excel公式复核主表舵角、判据和数量，但攻角、严格1g解及特征根由MATLAB求解，改气动数据后不能仅依赖Excel重算。

五工况融合的验证边界见`output/MA37B_Base_5Mach_multifidelity/results_analysis/fusion_validation_report.md`：只有4个独立验证构型，各工况18/61个预测位于训练凸包外，其中包含2/4个验证构型。Ma12仅11/15项验证RMSE优于CBAERO，9项R²为负；Cm0、CX_delta_e、CZ_delta_e的RMSE分别由0.0163062、0.0376774、0.0336093增至0.0175373、0.0569072、0.0482692；CZ_alpha零校正后仍为0.575049。配对Mach/高度与局部静气动覆盖不支持连续速域或真实动态稳定性结论。

## 2026-11-30工作簿刷新状态

305行及2440个严格1g本体根已通过Python独立复核。Excel以openpyxl更新数值输入/快照，保留四页、6190条活动公式、冻结窗格、样式与本地条件格式；当前状态为EXPORTED_AND_EXCEL_COM_VERIFIED。用户本机已完成Excel COM CalculateFullRebuild、保存与独立缓存验收：6190条活动公式缓存均非空，公式错误数0；305行缓存数值与CSV最大绝对误差5.186961971048731e-13，严格小于1e-11；文本判读公式及逐工况汇总计数偏差均为0。
