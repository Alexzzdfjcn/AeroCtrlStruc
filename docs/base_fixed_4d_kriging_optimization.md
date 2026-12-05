# 固定构型4D Universal Kriging优化使用说明

本入口对应第三章前半的固定构型气动—质量配平优化：前三维 `x_g=(Lhead,Hbody,Wbody)` 为跨工况共享的全机固定外形参数，第四维 `x_ns` 为共同非结构质量预算下的安装位置；翼尾保持本数据集的参考状态，结构参数保持基准设置。独立回代后采用的 `x_g*` 与质量布置供第三章后半的翼尾变构—控制研究继承，现有计算是第三章先行优化成果。预测优选、实际回代和最终采用分别记录，采用信息见[项目索引](../organize.md)。

## 任务与前置条件

入口为`matlab/rigid6dof/run_base_fixed_4d_optimization.m`，配置为仓库根目录`project_config_base_fixed_4d_kriging_optimization.json`。本任务独立于历史`run_base_fixed_optimization.m`，不修改原核心函数、原始输入、历史优化或评估结果。仅使用指定的新版五工况融合工作簿和全部61份实算结构质量JSON；不读取旧评估MAT作为训练数据，不调用Nastran、CBAERO或Fluent。

本机已运行环境为MATLAB R2026b Update 1。Kriging、PSO、NSGA-II均自行实现，仅依赖基础MATLAB；无需Statistics and Machine Learning Toolbox、Optimization Toolbox或Global Optimization Toolbox。`fminsearch`用于REML，`fminbnd`用于DOE单变量局部细化，`delaunayTriangulation`用于凸包判断。

Python使用`D:\anaconda3\envs\pyNastran\python.exe`，依赖已安装的NumPy、SciPy、pandas、openpyxl、matplotlib和Pillow。中文图优先使用Windows`C:/Windows/Fonts/msyh.ttc`；缺少该字体时回退matplotlib默认字体，需自行确认中文显示。脚本不安装依赖、不调用MATLAB。

输入工作簿必须包含“模型系数”“参考点系数”“静态导数”三表，模型系数为0～60号构型、每构型5工况，共305行，几何参数为mm，角导数为每rad，质量/尺寸/惯量为SI。工况必须是(H/km,Ma,n_z)=(5,0.6,1)、(13,1.4,1)、(29,4,1)、(44,8,0.89)、(52,12,0.75)。61份JSON位于`structure_root/MA37B_DOE_Base_New_<0..60>/structure/results_analysis/mass_properties.json`。缺项、质量差≥1e-4 kg或BASIC质心差≥1e-5 m均断言退出，不补算结构。

## 直接运行

在MATLAB命令窗口执行：

```matlab
cd('E:/Project/PanxDissertation/AeroCtrlStruc');
addpath(fullfile(pwd,'matlab','rigid6dof'));
summary = run_base_fixed_4d_optimization();
```

等价的PowerShell非交互命令：

```powershell
Set-Location 'E:\Project\PanxDissertation\AeroCtrlStruc'
& 'D:\Program Files\MATLAB\R2026b\bin\matlab.exe' -batch "addpath('matlab/rigid6dof'); run_base_fixed_4d_optimization();" -logfile 'output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/matlab_optimization.log'
```

首次使用`-logfile`时须先建立本任务`results_analysis`目录；不使用`-logfile`时入口会自动建立固定输出目录。无参数直接执行完整流程，没有交互菜单、`--run`开关或隐式求解器调用。

自定义配置路径通过唯一位置参数传递：

```matlab
summary = run_base_fixed_4d_optimization('project_config_base_fixed_4d_kriging_optimization.json');
```

`configFile`为字符路径或字符串标量，无别名，不可重复。省略时使用仓库根目录的上述配置文件；相对配置文件路径按当前MATLAB工作目录解释。配置中的相对`workbook`及`structure_root`按仓库根目录解释；绝对路径直接使用。输出路径按仓库根目录解释，并严格锁定本任务输出目录。

## JSON配置全部字段

配置没有环境变量覆盖、命令行字段覆盖或多配置合并；显式配置文件是唯一配置来源。下表全部字段均必需，省略字段不会自动填入默认值。表中“交付值”是交付JSON的值。“固定”字段虽记录在JSON中，但入口断言本任务指定值，不支持通过编辑它改变研究范围。

| 字段 | 类型/单位 | 交付值 | 作用、限制 |
|---|---|---|---|
| `workbook` | 字符串路径 | `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_AeroCoefficients_fusion.xlsx` | 唯一融合输入；只读，须有三表和305行对应数据 |
| `structure_root` | 字符串目录 | `E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_DOE_Base_New` | 61份质量JSON的共同父目录；只读 |
| `output_dir` | 字符串相对目录 | `output/MA37B_Base_fixed_4d_kriging_optimization` | 固定，不接受其他目录 |
| `lower_bounds` | 4元素数值数组，前三项mm、末项m | `[-1000,0,-500,6.839]` | 固定，顺序Lhead/Hbody/Wbody/x_ns |
| `upper_bounds` | 同上 | `[1000,500,500,13.339]` | 固定，几何还受61点凸包约束 |
| `nonstructural_mass_kg` | 数值/kg | `4000` | 固定；质点y=0、z=当前结构cg_z；无内禀惯量 |
| `seeds` | 5元素整数数组 | `[11,23,37,53,71]` | 固定、两算法逐种子配对相同初始种群 |
| `population_size` | 整数 | `80` | 固定，含0号@BH1与79个凸包体积均匀随机点 |
| `generations` | 整数 | `49` | 固定；80+49×80=4000候选/次 |
| `weights` | 5元素无量纲数组 | `[0.2,0.2,0.2,0.2,0.2]` | 固定，对应Ma递增顺序 |
| `static_margin_min` | 5元素无量纲数组 | `[-0.15,0.02,0.02,0.02,0]` | 固定，按主载荷定舵CLα计算 |
| `ld_ratio_min` | 无量纲数值 | `0.95` | 固定，每工况相对同质量零前移参考的L/D下限 |
| `control_limit_deg` | 数值/deg | `20` | 固定，主载荷双侧升降舵硬约束 |
| `elevator_sample_limit_deg` | 数值/deg | `15` | 当前监测窗口按源代码固定±15°；此字段记录该口径，不作为可调覆盖模型 |
| `physical_alpha_bounds_deg` | 2元素数值数组/deg | `[-89,89]` | 主载荷与严格1g物理解根区间，须下限<上限且位于(-90,90)；改变后须重新核对独立脚本中同一区间 |
| `criterion_tolerance` | 正数、无量纲 | `1e-10` | 舵效/CLα/横航向数值筛选；经典动航向与前两工况LCDP使用该正边界 |
| `pole_tolerance_per_s` | 正数/1/s | `1e-7` | 原核心函数的开环极点状态分类，非优化约束 |
| `trim_residual_tolerance` | 正数、无量纲 | `1e-8` | 原主载荷与严格1g配平残差断言 |
| `jacobian_comparison_tolerance` | 正数、相对范数 | `1e-6` | 原核心函数有限差分与步长减半比较断言 |

无多值参数重复、互斥命令或核数选项。工况、结构模型、外部求解器、迭代控制与停止控制不对外开放；这里的49代只控制本任务已固定的随机搜索预算。若调整源输入，应在同一路径保持61构型和指定五工况约定；不能将配置改成其他任务并复用本报告结论。

源代码内固定设置还包括：87个3D模型、线性趋势、Matérn5/2 ARD、log ell∈[-3,5]、log Nugget∈[-16,-1]；4组REML初值`[0 0 0 -10;2 2 2 -12;-1 1 0 -6;4 3 2 -14]`；fminsearch每初值MaxIter=300、MaxFunEvals=650、TolX=2e-5、TolFun=1e-7。PSO惯性0.9→0.4、c1=c2=1.7、速度限25%变量范围；NSGA-II SBX指数15、变异指数20、每维变异概率1/4。DOE位置扫描131点，边界二分42次，fminbnd TolX=1e-10。这些不是命令行可设置参数。

## 独立验证与绘图参数

```powershell
& 'D:\anaconda3\envs\pyNastran\python.exe' 'E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process\verify_plot_base_fixed_4d_opt.py' --run-tests
```

| 参数 | 类型、默认值 | 行为 |
|---|---|---|
| `--run-tests` | 无值布尔开关，默认False，无别名 | 先运行4个独立unittest，再继续全部验证、绘图、报告生成；不可传`true/false`作为值 |
| `-h` / `--help` | argparse内置，无值 | 打印帮助并退出，不读取或改写结果 |

无参数时跳过unittest，但仍执行完整独立验证、4图与报告生成；没有交互菜单。脚本从自身路径定位仓库和固定输出目录，不依赖当前shell工作目录。`validation_data.json`为必需前置产物；缺失或验证失败立即抛错、进程非零退出，不触发MATLAB补算。通过后写入`analysis_summary.json.independent_validation`，重新生成4张PNG、中文报告和目录说明。科学范围及图件最终目视验收状态保留为待检查，不能把单次脚本运行自动视为人工已完成报告/版式验收。

数值复核精度：Kriging LOO按输出训练标准差标准化；代表预测及标准差按max(训练SD,1)缩放；质量/惯量等参数按max(绝对量值,1)缩放；配平角、静裕度/LCDP/动航向及KA用绝对误差，推力用相对误差；Jacobian以状态/输入尺度缩放的相对Frobenius范数，极点经最小成本配对后用绝对差。各项要求<1e-8。SciPy独立重建核、GLS、方差和KKT，不读取MATLAB gamma/beta作预测；直接用模型原X/y及保存超参数。

## 仅检查、已有结果验证与重算

MATLAB静态检查（不求解）与全部测试（不启动真实求解器）：

```matlab
addpath('matlab/rigid6dof');
files = [dir('matlab/rigid6dof/universal_kriging*.m'); ...
         dir('matlab/rigid6dof/run_base_fixed_4d_optimization.m'); ...
         dir('matlab/rigid6dof/private/base_fixed_4d_*.m'); ...
         dir('tests/matlab/test_base_fixed_4d_kriging.m')];
for k = 1:numel(files)
    issues = checkcode(fullfile(files(k).folder,files(k).name),'-id');
    assert(isempty(issues));
end
r = runtests({'tests/matlab/test_base_fixed_4d_kriging.m', ...
              'tests/matlab/test_base_fusion_6dof.m', ...
              'tests/matlab/test_base_load_trim.m'});
assert(all([r.Passed]));
```

新测试包含6个独立Kriging单测和1个已保存优化产物回归，既有回归为8+6=14项，总计21项。产物回归要求先完成优化；文件缺失或只有拟合阶段的MAT时该项被标为Incomplete，不能作为全部通过。完整执行顺序建议为优化→MATLAB全部检查→Python`--run-tests`→图件目视和报告科学范围检查。

“仅验证/重绘”直接执行Python脚本即可，不重训代理、不重跑搜索；无单独“仅提取”、指定工况、并行核数、界面、失败续跑、失败重试开关。需要完整重算时重新执行MATLAB入口：始终重读输入、重训87模型、重跑10次搜索，不从旧MAT恢复训练，不追加评价预算。函数成功返回summary；断言或异常表示失败，MATLAB`-batch`非零退出。独立Python成功为0退出，unittest或断言失败为非零。

## 模型接口

```matlab
mdl = universal_kriging_fit(X,y);   % X: n×3 double, y: n×1 double
[meanPrediction,stdPrediction] = universal_kriging_predict(mdl,X_batch);
```

`X`、`y`必填，无可选参数或别名，全部有限，n>4，三维均有非零样本标准差且线性趋势满秩。`X_batch`为任意N×3有限double；预测函数自身不做物理凸包限制，优化入口单独强制凸包。输出均为N×1原y单位；标准差是含趋势修正的潜在函数标准差，不含新观测Nugget，也不包含超参数估计及上游融合误差。常数输出返回常量均值、零标准差、LOO RMSE=0、R²=NaN。

mdl保存原始X/y、标准化信息、log超参数、Cholesky/GLS系数、过程方差、REML值及61点LOO预测。Dubrule LOO保持全数据估计的超参数固定，非逐折重训超参数或上游融合模型。纯MATLAB可用`load(...,'models')`读入现有MAT，对新几何使用这两个公开函数；这种查询不自动完成配平、约束检验或高保真验证。

## 输出、覆盖与状态

所有结果写入`output/MA37B_Base_fixed_4d_kriging_optimization/results_analysis/`，父级仅增加UTF-8`任务说明.txt`。正式CSV包括`best_designs`、`trim_by_condition`、`algorithm_runs`、`nsga2_pareto`、`surrogate_loo_metrics`、`design_sensitivity`和`independent_representative_checks`。MAT保留87模型、全部40000次候选历史、配对初始种群、61点LOO及代表6DOF参数/矩阵/极点；JSON用于独立复核和摘要。复极点在交换JSON中以8×2的[实部,虚部]保存，MAT中代表记录采用同一格式。

4张300-DPI PNG固定为`fig1_surrogate_loo_validation.png`、`fig2_pareto_and_convergence.png`、`fig3_representative_5mach_comparison.png`和`fig4_design_space_and_xns_sensitivity.png`。报告为`optimization_report.md`，具体字段/单位见`文件说明.txt`。

重复执行覆盖本任务同名产物，不自动归档、创建时间戳目录或哈希台账，不删除其他文件。MAT在训练完成后先保存训练检查点、全流程结束再覆盖为完整结果；入口不自动从检查点恢复。中断时可能同时存在旧CSV与新训练MAT，不能据旧文件存在判断成功，应结合本次日志、summary状态与独立验证判断。完整MATLAB重跑会将独立验证和报告状态重置为PENDING；必须重新执行Python及最终检查。

归一化参考“0号4t零前移”位于优化x_ns范围之外且不满足±20°舵限，仍保留为不可行参考；其余被称为可行的优化方案须通过全部硬约束。主载荷配平与严格1g平飞分开报告；样本覆盖采用最近DOE攻角区间和±15°窗口，属于监测提示。代理最优点最终状态必须保留“待高保真气动/结构独立回代验证”，数值复核通过不能改写该边界。
