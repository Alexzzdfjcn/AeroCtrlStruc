# 当前 Ma4 六自由度模型使用说明

本入口实现初始 15 km／Ma4、无推力、升降舵双脉冲的短时开环仿真。非线性六自由度刚体运动与当前 44 阶弹性模态双向耦合。刚性气动采用用户给定的 CBAERO 表，三个既有 ADB 的全机压力／剪切投影为 44 阶弹性广义力；动态舵效及非定常弹性反馈来自既有 Ma4 ASE。质量采用 23,373.610793 kg 当前结构自重。

在项目原目录运行，默认 Python 入口和其他配置继续使用原有设置。

```cmd
"D:/anaconda3/envs/pyNastran/python.exe" -B scripts/prepare_current_sixdof_inputs.py
```

然后在 MATLAB 中运行：

```matlab
cd('E:/Project/PanxDissertation/AeroCtrlStruc')
addpath('matlab/sixdof')
summary = run_current_sixdof;
```

配置文件为项目根部的 project_config_sixdof_matlab.json。双脉冲在 0.10～0.25 s 为 +0.1°，0.25～0.40 s 为 −0.1°，其余时刻为零指令增量；所有指令叠加于重新求得的初始舵角。二阶舵机为 20 Hz、阻尼比 0.7，沿用既有验证假设。积分步长 0.2 ms，输出间隔 1 ms。每次运行包括无操纵对照、双脉冲响应及 0.1 ms 步长对照。

数据范围检查在每个 RK4 子步执行。超出 Mach、攻角、侧滑、±30°舵角或当前 ±100 m 局部高度保护范围时，保留最后一个范围内状态并停止；不发布范围外插值结果。100 m 是本模型的局部使用保护值，并非已验证的高度包线。当前两个工况都先到侧滑 −2°边界，实际时长约 0.90 s。

已有计算结果可以直接读取：

```matlab
analysis = 'output/MA37_current_Ma4_15km_sixdof_matlab/results_analysis';
data = load(fullfile(analysis,'sixdof_simulation.mat'));
model = data.m;                 % 包括惯量、气动插值器、Roger 系数和恢复矩阵
flight = data.cases(2).flight;   % 双脉冲飞行时程
states = data.cases(2).state;    % 每行对应一个时刻，共 603 列
plot_sixdof_results(analysis,data.cases); % 仅重新绘图
```

state_index.csv 为 MATLAB 从 1 开始的状态索引：1～13 为位置、机体系速度、四元数和角速度；14～57 为 44 个绝对弹性模态坐标；58～101 为其速度；102～601 为 10 组、每组 50 行的力滞后；602～603 为实际升降舵角和舵速。前六阶模态刚体运动已由六自由度方程替代，滞后中的六个刚体力／力矩通道仍用于气动反馈。

sixdof_rhs 的 command 参数是包含本次参考值的绝对升降舵指令，单位 rad；本入口负责把双脉冲增量叠加到参考值。它与原602状态模型的“升降舵指令增量”接口有明确区别。

flight.csv 的 *_elastic_increment_m 是相对原 SOL144 静态形态的代表点增量范数；*_transient_m 是相对本次重新初始化形态的增量范数；*_dz_m 是后者的 BASIC Z 有符号分量，向上为正。模态坐标采用 Nastran MASS 归一化，模态坐标数值本身不能作为米使用。位置采用局部 NED，姿态和角速度采用前—右—下机体系。loads.csv 的刚性、弹性和非定常六分量采用原 BASIC 轴；aero_power_W 仅为平动力与质心速度的点积。

补算顺序及全部待算行见 supplementary_aero_cases.csv。该表没有启动计算。完成非零舵偏数据后应重新更新混合模型及初始化；实际舵偏产生的全机阻力与力矩优先替换当前 CAERO 线性舵效。若需要更长时域，还应补充对应 Mach 的非定常 Qhh／Qhδ，不能仅扩大刚性表后继续沿用冻结 Ma4 ASE 并声称已验证。

ADB 的归一化采用其内部动压，仿真再乘当前 US1976 动压。已有零舵偏全机分布已接入，非零舵偏工况应继续保留 ADB 以更新弹性激励。修改工作簿或 ADB 后，先重新运行准备脚本。
