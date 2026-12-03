# MAX37B 外形 0／Ma4 刚性六自由度模型

当前融合表的逐构型质量/质心及源表`n_z`评价使用`run_base_fusion_load_assessment`，主载荷配平与严格1g六自由度平衡分别保存，沿用历史0号共同惯量；完整参数与模型调用见[当前融合6DOF评价说明](../../docs/base_fusion_load_rigid6dof.md)。结果独立保存在`output/MA37B_Base_fusion_load_rigid6dof_assessment`。

当前未融合`MA37B_Base_AeroCoefficients.xlsx`的逐构型舵偏计算使用独立入口`run_base_trim`，按源表各行`n_z`联立升力与俯仰力矩平衡，参数及结果定义见[载荷配平说明](../../docs/base_load_trim.md)。它不使用以下旧MAX37B参数读取器，也不覆盖融合评价任务。

MA37B Base融合气动的61构型×5工况评价是本目录的另一独立入口`run_base_fusion_assessment`，配置为`project_config_base_fusion_rigid6dof.json`。其采用共同0号惯量，直接读取已经关于质心的融合模型系数；不改变以下旧MAX37B模型。使用及模型索引见[逐构型6DOF评价说明](../../docs/base_fusion_rigid6dof.md)。

模型文件为本目录的 MAX37B_Rigid6DOF_Ma4.slx，使用 Aerospace Blockset 的 Custom Variable Mass 6DOF (Euler Angles)。参数 P 已保存在模型工作区，单独打开模型也可以直接运行；默认三个根输入为零，仿真时长 0.1 s。已在 MATLAB R2026b 核验，需要 Simulink 与 Aerospace Blockset。

## 运行

在 MATLAB 命令窗口执行：

```matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof');
[out, summary] = run_max37b_rigid6dof();
```

此入口重新读取气动工作簿和指定的惯量 MAT 文件，以 SimulationInput 覆盖本次参数，不改变保存模型中的初始参数。输出固定到 E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37_shape0_Ma4_rigid6dof_simulink/results_analysis。独立物理核验入口为 verify_max37b_rigid6dof()；核验采用临时输入与参数，结束后恢复模型。运行与核验缓存均使用自动清理的临时目录。

## 输入与输出

根输入按端口号依次为 Elevator_rad、Aileron_rad、Thrust_N。升降舵和副翼均以 rad 输入，正向沿用工作簿；正副翼对应左舵正、右舵负。推力单位 N，沿机体 +X 方向通过实际质心，仅作为外部力接口。默认环境无风。

| 根输出 | 向量顺序与单位 |
|---|---|
| State12 | 北／东／地向位置 m；机体 u/v/w m/s；滚转／俯仰／偏航 rad；p/q/r rad/s |
| AirData5 | α rad、β rad、空速 m/s、Ma、动压 Pa |
| AeroWrench6 | 机体 FX/FY/FZ N；实际质心处 L/M/N N·m，仅气动载荷 |
| Coefficients6 | CX、CY、CZ、Cl、Cm、Cn，力矩系数仍在气动原点处 |

Flight_Response 示波器接入 AirData5、欧拉角和机体角速度；数据单位遵循上述定义。需要自定义输入时，以 Simulink.SimulationData.Dataset 的三个元素按根输入顺序传给 SimulationInput.setExternalInput，时间使用 s。

## 参数与初始状态

质量为 23373.610793 kg，参考面积／弦长／翼展为 81.6003 m²、8.3382 m、15.0000 m。惯量只继承指定旧六自由度任务的质量特性，不继承其气动、弹性或 ASE 状态。模型包含 12 个连续刚体状态。

默认 α=9.08018116386037°、β=0、滚转／偏航与 p/q/r 为零，俯仰角等于 α，初始地向速度为零；速度为 Ma4 对应的 1207.20998126888 m/s，高度为 30 km。零舵偏、零推力状态尚未配平。气动系数及环境密度／声速固定在工作簿外形 0／Ma4／30 km 参考行，动压随实际空速更新。

气动与质心转换方法、实际系数及核验结果见固定输出目录中的 rigid6dof_report.md。修改质量或惯量时须同步保持真实质量口径、重力和质量属性一致；推荐在 max37b_rigid6dof_parameters.m 中修改后用运行入口加载。

## LQR 闭环控制与时域仿真

闭环模型为 MAX37B_Rigid6DOF_LQR_Ma4.slx，使用同一刚性气动与原生 Custom Variable Mass 6DOF (Euler Angles) 模块，加入 LQR_Controller。控制律为 u=sat(uTrim−K(x−xRef))，跟踪 Ma4／30km 匀速向北参考轨迹。原始开环模型独立保留。

```matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/rigid6dof');
summary = run_max37b_lqr();
```

入口重新求配平、线性化和计算 LQR，完成配平保持、600s闭环、同扰动开环和小扰动一致性四工况。正式图表、增益、矩阵、状态与结论输出到 output/MA37_shape0_Ma4_rigid6dof_lqr/results_analysis。design_max37b_lqr() 返回配平参数 P 与控制器 L，max37b_rigid_rhs.m 提供独立方程核验。L.K 的列顺序与原始 State12 相同，行顺序为升降舵rad、副翼rad、推力N。

保存的闭环模型内嵌 L 与默认组合扰动初始参数 P，独立打开后直接运行即可看到600s闭环恢复，不依赖基础工作区。其前4个输出沿用原模型，新增第5个输出为12状态跟踪误差、第6个输出为限幅后命令、第7个输出为限幅前命令。

本轮配平升降舵为+19.919947°，超过气动样本±15°，已按用户确认将线性气动公式外推用于控制方法验证。升降舵±30°、副翼±10°、推力0～245643.053N仅为本轮数值试验限幅，没有真实执行机构或发动机数据。完整方法、Q/R、初始扰动、误差指标和适用范围见本轮 lqr_report.md。
