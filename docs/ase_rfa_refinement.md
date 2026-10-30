# MA37 真实GAF频点加密

```powershell
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_rfa_refinement.json --solution ase_rfa_refinement
D:\anaconda3\envs\pyNastran\python.exe -B main.py --config project_config_ase_rfa_refinement.json --solution ase_rfa_refinement --run
```

不带`--run`时只审核冻结证据并生成36点计划及独立求解输入，所有新求解、拟合和状态空间验收保持未执行。带`--run`时执行本轮一次真实MSC求解，新增数据不能由旧24点插值替代。

结果写入`output/MA37_ase_state_space/rfa_frequency_refinement`。阶段1–6、旧24点OP4、旧702状态候选及转换诊断均只读；冻结证据前后SHA256一致才允许验收。

27点训练、原5点留出、新4点盲检的角色在求解前锁定。原测试集使用旧24点权重和归一化，新盲检单独验收。两个独立测试集及全频重拟合均通过后才执行RFA-PK闭合E，然后执行实现闭合F及极点G/H。任何前置失败都使后续为`NOT_RUN`，总标志为FALSE。

本轮仅比较6、8、10、12项Roger，不自动增加频点或lag。不进行控制器设计、ROM、SOL146、DOE、Mach扫描或颤振搜索。执行机构参数仍为`VERIFICATION_ONLY`。小正刚体实根保留数值和分类，不称为误差。
