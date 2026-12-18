# MATLAB 程序入口

在项目根目录执行：

```matlab
addpath(fullfile(pwd,'matlab'));
setup_aeroctrlstruc();
```

初始化只添加 `MA37B_RT` 第 3～5 章现行模块及共享函数目录，不递归添加结果、测试或 `private` 目录。原来的 `addpath('matlab/模块名')` 用法继续有效，已有公开函数均保持原名、原位置及原输入输出。

| 目录 | 职责与主要入口 |
|---|---|
| `rt_base_opt` | 第 3 章基准硬件 4 维混合代理与三通道 LQI 优化；`run_rt_base_fixed_opt`、`rt_backsubstitution_eval` |
| `rt_morph_coopt` | 第 3 章 12 分区翼面三维变构—控制协同优化与闭环指标；`rtm_matlab_simulate`、`verify_rt_morph_ch3_coopt` |
| `rt_morph_backsub` | 第 3 章变构采纳策略原生 Fluent 回代复验；`verify_rt_morph_backsub` |
| `ch4_static` | 第 4 章静气弹协同优化、Step 8/9 原生校核与报告；`run_ch4_coopt`、`ch4_verify_native_backsub`、`ch4_step9_aero_backsub_eval` |
| `ch5_rt_ase` | 第 5 章三通道伺服弹性与物理阵风协同优化及复验；`ch5_rt_ase_run_m2`、`ch5_rt_hardware_reference` |
| `rigid6dof` | 共享通用 Kriging 代理拟合与预测函数；`universal_kriging_fit`、`universal_kriging_predict` |
| `ma37b_multifidelity` | 共享五工况多保真校正预测函数；`ma37b_predict_correction` |
| `+aeroctrl` | 跨模块的 Simulink 临时缓存管理；不含飞机模型参数 |

`rt_base_opt` 与 `rt_morph_coopt` 复用了 `rigid6dof` 下的通用 Kriging 函数及 `ma37b_multifidelity` 下的校正预测函数；其余已归档旧版 10 区/单点模块留存于 Git 历史提交 `0cc0219`。

运行隔离回归与全体 `.m` 语法检查：

```matlab
results = runtests_aeroctrlstruc();
```

此入口运行现行 `tests/matlab` 中的第 5 章回归用例与语法检查，不会自动重跑正式仿真、气动融合、Nastran 或 CBAERO。

完整历史模块演进与接口说明见 [MATLAB 架构与整理说明](../docs/matlab_architecture.md)。
