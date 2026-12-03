# MATLAB 程序入口

在项目根目录执行：

```matlab
addpath(fullfile(pwd,'matlab'));
setup_aeroctrlstruc();
```

初始化只添加五个正式模块及共享包的父目录，不递归添加结果、测试或 `private` 目录。原来的 `addpath('matlab/模块名')` 用法继续有效，已有公开函数和 SLX 文件均保持原名、原位置及原输入输出。

| 目录 | 职责与主要入口 |
|---|---|
| `ma37b_multifidelity` | 五个Mach/高度配对工况的系数融合；`run_ma37b_5mach_fusion`，保留单工况入口和预测接口 |
| `rigid6dof` | 旧质量口径的 12 状态刚性 Euler/Simulink 模型；`run_max37b_rigid6dof`、`run_max37b_lqr` |
| `rigid6dof` 的 Base 独立入口 | 融合气动61构型×5工况、共同0号惯量的配平与本体操稳筛查；`run_base_fusion_assessment` |
| `sixdof` | 603 状态四元数六自由度与局部 ASE 滑翔模型；`run_current_sixdof` |
| `ase_5s5a` | 锁定 0 号共同硬件的 5S/5A ASE；`open_ase5_baseline` 及独立核验入口 |
| `ase_performance` | 已组装连续 ASE 矩阵的谱、回路、阵风和边界指标；`run_current_ase_performance` |
| `+aeroctrl` | 跨模块的 Simulink 临时缓存管理；不含飞机模型参数 |

`ase_5s5a/private` 保存本模块共用的旋转、叉乘和作动器参数转换；`ma37b_multifidelity/private` 保存训练与模型选择实现。这些函数由所属模块自动解析，不直接加入路径。两套六自由度模型的状态、质量、气动来源和用途不同，继续独立保留。

运行隔离回归与全体 `.m` 语法检查：

```matlab
results = runtests_aeroctrlstruc();
```

此入口运行解析算例与基础设施回归，需要 Control System Toolbox 和 Simulink；不会自动重跑正式仿真、气动融合、Nastran 或 CBAERO。原来的 `runtests_ase_performance` 继续可用，只检查通用 ASE 模块。

完整文件职责、SLX 引用关系、输入输出来源、兼容方式、整理记录与已知输入问题见 [MATLAB 架构与整理说明](../docs/matlab_architecture.md)。正式运行前尤其应核对该说明中的气动力矩参考点冲突。
