# MA37B 五工况气动系数融合

本任务使用完整的80行Fluent系数表，按Ma=0.6/5 km、1.4/13 km、4/29 km、8/44 km、12/52 km分别训练五个模型。全部给定值直接使用，不重算差分，不按Fluent状态筛选或加权。每个工况沿用相同12个训练构型及4个独立验证构型；模型之间不共享训练目标。

## 五工况入口

仅需基础MATLAB，无交互菜单、环境变量或CFD/Nastran求解器调用。

~~~matlab
addpath('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/ma37b_multifidelity');
batch = run_ma37b_5mach_fusion;
~~~

run_ma37b_5mach_fusion(configInput)仅有一个可选输入，可为配置JSON路径或完整结构体；省略时读取入口所在目录的ma37b_5mach_fusion_config.json。显式配置直接采用，不合并默认字段，无别名或重复参数。配置路径及内部相对路径均按MATLAB当前目录解释；本任务默认使用绝对路径。

| 字段 | 类型／单位 | 当前默认值 | 作用、限制与前置条件 |
|---|---|---|---|
| fluent_csv | 单一路径字符串 | E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_New_Fluent_5Mach_5states/results_analysis/MA37B_Base_New_Fluent_5Mach_5states_model_coefficients.csv | 完整80行表；程序按每个Mach/高度筛选，必须有sample_use、mass_kg、load_factor、状态及15项目标列 |
| cbaero_xlsx | 单一路径字符串 | E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_AeroCoefficients.xlsx | 读取模型系数页，对每个Mach一一匹配构型 |
| fluent_manifest | 单一路径字符串 | E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_New_Fluent_5Mach_5states/cases_manifest.json | 按构型、Mach、高度筛选五状态，核对FRD及参考量 |
| output_dir | 单一路径字符串 | E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_Base_5Mach_multifidelity | 固定父目录，生成Ma0p6/Ma1p4/Ma4/Ma8/Ma12及父级results_analysis |
| conditions | 5个结构体的数组 | (mach,height_km)=(0.6,5),(1.4,13),(4,29),(8,44),(12,52) | 每项必须有mach无量纲、height_km单位km；必须5个不同Mach且数据完整。按数组顺序串行执行，不推断连续Mach/高度数据 |
| export_figures | 逻辑值 | true | false仍拟合、验证和输出MAT/CSV/报告，仅不生成本次PNG/FIG；不删除历史图 |
| geometry_tolerance_m | 非负数，m | 1e-8 | 源mm转m后的坐标匹配容差 |
| alpha_tolerance_deg | 非负数，deg | 1e-6 | 参考攻角匹配容差 |
| reference_tolerance | 非负数 | 1e-6 | 参考量、质量按abs(a-b)/max(1,abs(b))核对，载荷因子按绝对差；不是气动精度门槛 |
| validation_policy | 记录字符串 | use_existing_sample_use_labels | 固定使用拟合/独立验证标签，不提供随机划分算法 |
| fluent_status_policy | 记录字符串 | USE_ALL_PROVIDED_VALUES_NO_STATUS_FILTER_OR_WEIGHT | 固定使用全部给定值，不按状态筛选/加权 |
| difference_policy | 记录字符串 | USE_PROVIDED_MODEL_COEFFICIENTS_NO_DIFFERENCE_RECOMPUTATION | 固定使用现成模型系数 |

conditions是JSON数组或MATLAB结构体数组，不采用命令行多值写法。其余字段均为单值，无互斥字段。没有核数、迭代、界面、停止、求解器重算选项。

各工况每次重新拟合，使用相同固定模型候选和训练折留一RMSE选择；默认75项各用12个训练值。共同训练构型为0、19、23、26、27、40、41、52、55、56、58、60，验证构型为22、32、36、44。逐工况检查模型重载、独立误差复算、验证标签扰动、求解状态扰动、错配几何拒绝及其他Mach目标扰动，共11项；五工况共55项。测试直接编辑目标CSV字段，保留未修改训练值的原始有效位，所有测试副本自动清理。

已有output_dir中由入口管理的同名结果被覆盖，不自动归档或创建时间戳目录，不清理无关历史成果。失败抛出MATLAB异常，批处理非零退出；保留失败前已完成的工况结果，但不生成本次完整汇总。输入只读。程序不自动更新Excel，需将完整305行预测按geometry_id+mach写入交付表；本次工作簿已另行应用这些预测并回读核验。

只复现数值并关闭图形导出：

~~~matlab
cfg = readstruct(fullfile('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/ma37b_multifidelity','ma37b_5mach_fusion_config.json'));
cfg.export_figures = false;
cfg.output_dir = fullfile(tempdir,'MA37B_5Mach_reproduce');
batch = run_ma37b_5mach_fusion(cfg);
~~~

## 保存模型的查询

~~~matlab
S = load('E:/Project/PanxDissertation/AeroCtrlStruc/output/MA37B_Base_5Mach_multifidelity/results_analysis/fusion_models.mat');
k = find([S.conditions.mach] == 4);
[P, coverage] = predict_ma37b_ma06_fusion(S.models{k}, [0;22;32;36;44]);
~~~

父级fusion_models.mat包含models cell、conditions和cfg。每个子目录results_analysis/fusion_model.mat保存单工况model。predict_ma37b_ma06_fusion名称保留历史接口，适用于所传模型对应的一个Mach/高度；两个必填输入为model结构体、geometryIds数值向量。geometryIds可重复、按查询顺序返回，必须属于模型内61个ID；未知ID抛出ma37b:UnknownGeometry。不是任意连续构型坐标查询接口。输出P含geometry_id、mach、height_km、几何m、参考攻角deg和15项系数；角导数每rad，系数无量纲。coverage含训练凸包与标准化最近距离。预测只读保存模型，不读源表、不重新拟合。

## 单工况复现与检查

共享单工况入口保留历史名称run_ma37b_ma06_fusion(configInput)。configInput规则同上；省略时仍读旧单工况配置ma37b_ma06_fusion_config.json（Ma0.6/5 km），不会执行五工况。单工况配置无conditions，改用必填mach和height_km两个数值字段；其他字段同五工况配置。组合CSV先按mach/height_km筛选；CBAERO按mach筛选并核对高度，清单同时按构型/Mach/高度筛选。

~~~matlab
cfg = readstruct(fullfile('E:/Project/PanxDissertation/AeroCtrlStruc/matlab/ma37b_multifidelity','ma37b_5mach_fusion_config.json'));
cfg = rmfield(cfg,'conditions');
cfg.mach = 4; cfg.height_km = 29;
cfg.output_dir = fullfile(tempdir,'MA37B_Ma4_reproduce');
r = run_ma37b_ma06_fusion(cfg);
v = verify_ma37b_ma06_fusion(fullfile(cfg.output_dir,'results_analysis'));
~~~

verify_ma37b_ma06_fusion(modelFolder)的唯一可选输入为results_analysis路径，省略时通过旧单工况配置定位Ma0.6结果。它回读模型和其配置引用的源CSV进行验证，只更新verification.json；不重新写入正式模型。其他工况扰动检查在源CSV包含其他工况时执行。无单独的仅提取模式；直接加载模型查询即可复用，无须拟合。

## 方法及固定设置

融合采用C_corrected=C_CBAERO+d(x,C_CBAERO)，x为Lhead/Hbody/Wbody位移增量，从mm转m。候选为零校正、均值/中位数偏差、仿射岭回归和高斯核岭回归。仿射几何候选正则0.1/1/10，低精度输入候选正则0.1，几何+低精度候选正则1；核长度1/3、正则0.1/1。具体组合以private/ma37b_fit_correction.m为准，不是配置可调项。每折重算标准化；验证构型和其他Mach数据不参与模型选择。Fluent-only为共同口径对照，不按验证误差自动切换最终模型。

保留逐构型源表参考攻角、质量、载荷因子及质心；不重新配平。马赫数和高度仅有5条配对状态，不支持独立的Mach/高度连续外推。

## 输出文件

五工况父级results_analysis：fusion_models.mat、condition_summary.csv、75项holdout_comparison.csv、metrics.csv、predictions_and_residuals.csv、305行corrected_all_geometries.csv和all_prediction_support.csv、validation_overview.png/fig、验证报告及状态JSON。各Ma子目录包含本工况单模型、clean_cbaero.csv、clean_fluent_coefficients.csv、匹配和模型选择表，以及一致性、残差、误差和几何图。父级汇总不替代逐项误差。

交付工作簿E:/Project/PanxDissertation/ModelDesign/Aerodynamic_calculation/MA37B_Base_AeroCoefficients_fusion.xlsx从当前CBAERO源表重建。模型系数页全部305行的15项共4575值应用相应工况模型；其余参考点、导数、舵效及原始查表页保留来源值，数据说明页记录适用范围。

## 代码职责

- run_ma37b_5mach_fusion.m及ma37b_5mach_fusion_config.json：五工况编排、逐工况验证和综合结果。
- run_ma37b_ma06_fusion.m：共享单工况导入、匹配、训练和导出，保留历史函数名。
- private/ma37b_fit_correction.m：内部候选训练、折内标准化、留一选择。
- predict_ma37b_ma06_fusion.m：模型查询和支持域判断。
- ma37b_predict_correction.m：内部求值，输入回归结构体、N×3几何m、N×1低精度值。
- verify_ma37b_ma06_fusion.m：逐工况复现与防泄漏检查。
