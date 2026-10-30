# 90 t全机集中质量SOL103

本任务以已通过的`MA37_beam_plate_physical_sol103`实际BDF为刚度和几何来源，独立建立90,000 kg概念全机质量。原3.567 t模型及其原生结果只读；历史静气弹、颤振采用关系保持。

入口仍为`beam_plate_concept_sol103`，新分支`physical_box_beam_lumped_mass`，配置`project_config_beam_plate_physical_mass_sol103.json`，固定输出`output/MA37_beam_plate_physical_mass_sol103`。

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_beam_plate_physical_mass_sol103.json --solution beam_plate_concept_sol103
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_beam_plate_physical_mass_sol103.json --solution beam_plate_concept_sol103 --run
```

无`--run`只准备；带`--run`才允许原生SOL103。本目录输入一致、原生正常完整且重新验收通过时可以复用，不读取旧模型模态代替新质量模型。使用MSC Nastran 2024.1、4 GB内存、`mapio=no/report/timing`。

## 质量定义

90 t是X‑37B发射总质量按三维包络比例粗估约91.05 t后选定的概念基准，不是结构自重。原已知材料质量3567.301882 kg保留，需要补充86432.698118 kg，不为不同设备虚构分项数值或位置。

机身容积权重为各现有梁段中部闭合截面面积乘梁段长度。填充截面的质心和面积矩从原有效闭合框积分，框站之间插值；首尾按同一外形包络缩放规则处理。翼尾及舵面容积采用裁剪后的实际板面积乘已确认可用高度：固定翼0.325 m、变形翼0.2333 m、尾翼0.1715 m、升降舵0.30 m、副翼0.25 m。裁剪以机身蒙皮投影形成的包络为优先区域，贯通板不再分配附加容积，避免重复。

各区域附加质量为总缺失质量乘该区域容积占比。单一等效体积密度只是质量预算假设，不替换铝密度或生成实体刚度。面板区域完整积分平面质量矩及法向可用高度的二阶矩，机身按分段棱柱质量形状积分；每个质量组保留质量、质心和完整惯量。

机身原材料质量及截面惯量转为CONM2；其PBEAM仅切换到弹性参数相同的独立零密度MAT1，同时移除原机身零质量截面转动惯量补充卡。翼面材料及必要惯量补充保留，不重复计入。新CONM2在实际质量组质心建GRID，以主惯量坐标写卡，避免积惯量符号和近半正定写卡问题。

## 连接及保护

新增局部RBE3的参考节点仅为质量节点，其节点不用于任何承力壳或梁。机身支持为本梁段两端123456，翼面支持为所属壳单元节点123；参考自由度均为123456。检查每个插值的六维运动秩和重现、从属自由度冲突及依赖环。原承力RBE2、GRID、壳梁单元和截面参数保持；原承力网络的六维运动检查继续有效。

原MAT1的E/G/ν仅允许写卡精度内的数值差异（相对1e-12），质量映射及写卡回读误差小于1e-8；新材料与CONM2之和必须闭合90 t。零质量惯量卡是原梁材料惯量的实现方式，不能在独立材料积分之上再次累计。

## SOL103与结论边界

固定50阶MASS、V1/V2空、SHFSCL=8 Hz，自由—自由，无SPC、气动、外载或预应力。保留原生近零正负特征值。F06/OP2、六阶刚体、原生质量矩及全部弹性应变能分别验收；质量矩原生相对范数门槛1e-3，能量总和与λ/2门槛1e-3。

前20阶结合位移图、截面运动及应变能逐阶解释。所有44阶弹性模态均提取机身梁站平移和转角，联合拟合并扣除整体六维刚体运动，输出垂向、侧向曲线及曲率。机身应变能排名靠前的模态仅作为候选展示，不能仅凭排序或微小非零曲率宣布机身模态已识别。

本次保持50阶；如果没有明确机身弯曲身份，专项记录`NOT_IDENTIFIED_WITHIN_50_MODES`，不扩阶、不调刚度、不移动质量追逐频率。总体数值PASS不覆盖该专项未识别状态，也不证明90 t分布等同实际设备安装或薄板强度合理。

根目录仅一份公共`structure.bdf`，主输入及F06/F04/log/OP2在`sol103`；质量预算、CONM2与RBE3参数、频率、前20阶图、机身曲线、独立估算、中文报告及摘要统一在`results_analysis`。任务和文件说明记录本次实际状态、复用情况及GUI路径。

定向验证：

```bat
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B -m unittest tests.test_beam_plate_mass_sol103 tests.test_beam_plate_physical tests.test_beam_plate_concept tests.test_output_layout tests.test_task_description tests.test_modal_energy
```

测试使用临时目录及模拟求解器，不触发真实原生运行。本轮不执行SOL101、优化、飞行载荷、强度、屈曲或气动分析。
