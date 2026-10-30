# 首版全机单层板与梁结构：独立SOL103

入口为 `beam_plate_concept_sol103`，配置为 `project_config_beam_plate_concept_sol103.json`。
固定输出 `output/MA37_beam_plate_concept_sol103`；原结构及既有配平、颤振、ASE采用关系保持。

```text
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_beam_plate_concept_sol103.json --solution beam_plate_concept_sol103
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B main.py --config project_config_beam_plate_concept_sol103.json --solution beam_plate_concept_sol103 --run
```

第一条仅准备，第二条在输入检查通过后执行SOL103。失败记录不会触发其他序列。

## 模型含义

这是新概念结构，不是原三维翼盒的严格等效。以当前带蒙皮内部板修订结构为几何参照，
固定翼、变形翼、尾翼和舵面改为1.5 mm单层铝板；局部贯通板4 mm。梁肋采用宽高比1:5的
实心矩形，长边沿板法向，按当地外形厚度80%限高。面积和惯性矩来自实际矩形，
扭转常数由Saint-Venant矩形级数计算；不将截面极惯性矩作为扭转常数。

物理梁线沿用原截面站位，并保留原梁线在气动外形端部的有限退让。
板网格加密线不增加实体翼肋。固定翼—变形翼和副翼接缝共享节点，保持当前构型锁定；
尾翼空间倾角保留，中央翼身和尾部连接板局部化。

机身只保留分段梁，不生成机身蒙皮壳。截面参考原模型真实承力框的完整外轮廓，
截面属性在有效框线之间线性插值；首尾按原机身几何包络缩放最近有效框线。
2 mm为概念梁截面等效壁厚；不新增跨孔壳材料，也不叠加旧机身框梁质量。
原外皮开孔不作为本版抽象梁模型必须闭合的物理条件。

## 质量、模态及验收

首版质量仅由实际新梁板材料积分，不继承旧设备、燃油或79 t补重。
材料E=70 GPa、ν=0.33、ρ=2700 kg/m³；每个物理承载部分只计一次质量。
自由—自由、无外载、无气动、无预应力，提取最低50阶MASS模态，
不设正频率下限或人为低频上限。初始SHFSCL=8 Hz；首轮显示低阶频率远低于此估计，
当前采用SHFSCL=0.08 Hz作为数值提取估计，不作为结构频率目标。命令保留mapio=no、report和timing。

质量矩阵采用COUPMASS=1。CBEAM未包含的截面横向转动惯量按同一梁材料ρI积分，
用零质量CONM2表示，不添加发动机、燃油、设备或配重，也不重复计入梁已有轴向扭转惯量。
近半正定张量在主轴坐标下写卡，避免舍入后的积惯量产生数值负惯量。
独立质量账仍只积分材料一次，原生GRDPNT另外核对总质量、质心和完整惯量。

检查原生正常结束、F06/OP2覆盖、有限数值、质量/质心/惯量、六维刚体秩及频谱间隔。
保留原生编号及近零正负特征值，重点检查前20阶弹性振型。不生成新旧MAC或频差验收，
不以局部振动本身判失败，不调整材料或配重追旧频率。

根目录 `structure.bdf` 是唯一结构输入；原生文件在 `sol103`，表图和报告在 `results_analysis`。
GUI加载 `sol103/main_sol103.bdf` 与 `sol103/main_sol103.op2`。
结构自重模态不等于完整飞行质量状态；本入口不实施SOL101/144/145、ASE或控制优化。
