"""Evidence-only reporting for the independent geometry and skin-mode task."""

import csv
import json
from pathlib import Path

import numpy as np

from Nastran.beam_plate_concept import write_csv


def geometry_figure(root):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from pyNastran.bdf.bdf import read_bdf
    from Nastran.skin_flange_revision import load_roles, BODY_EDGE_BEAMS
    from Nastran.skin_geometry_repair import connected_sets
    root=Path(root);before=read_bdf(root.parent/'MA37_skin_flange_connection_sol103/structure.bdf',punch=True,xref=False,debug=False)
    after=read_bdf(root/'geometry_repaired/structure.bdf',punch=True,xref=False,debug=False)
    roles=load_roles(root.parent/'MA37_internal_plate_revised_Ma4_AoA10/results_analysis/revised_element_roles.csv')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(14,8),layout='constrained')
    edges=[e.node_ids for eid,e in before.elements.items() if roles[eid][0] in BODY_EDGE_BEAMS]
    skin=[e.node_ids for eid,e in before.elements.items() if roles[eid]==('skin_shell',('fuselage',))]
    for model,color,label in ((before,'#1f77b4','原框梁轴线'),(after,'#e16a2d','按真实截面修正')):
        lines=np.array([[model.nodes[n].xyz[[0,2]] for n in ids] for ids in edges])
        axes[0,0].add_collection(LineCollection(lines,colors=color,linewidths=.5,alpha=.65,label=label))
    skinlines=np.array([[before.nodes[n].xyz[[0,2]] for n in (ids[i],ids[(i+1)%3])] for ids in skin for i in range(3)])
    axes[0,0].add_collection(LineCollection(skinlines,colors='#999999',linewidths=.2,alpha=.25))
    axes[0,0].autoscale();axes[0,0].set(aspect='equal',xlabel='X / m',ylabel='Z / m',title='机身侧视：原蒙皮不动，仅内部几何修正');axes[0,0].legend(fontsize=8)
    rings=list(connected_sets([e.node_ids for eid,e in before.elements.items() if roles[eid][0] in ('internal_fuselage_frame','internal_fuselage_secondary_frame')]))
    for ax,x in zip((axes[0,1],axes[1,0],axes[1,1]),(.674,8.166,28.275)):
        ids=min(rings,key=lambda ns:abs(np.mean([after.nodes[n].xyz[0] for n in ns])-x))
        actual=float(np.mean([after.nodes[n].xyz[0] for n in ids]))
        for model,color,label in ((before,'#1f77b4','原轴线'),(after,'#e16a2d','修正轴线')):
            points=np.array([model.nodes[n].xyz[1:] for n in ids+[ids[0]]]);ax.plot(*points.T,'o-',ms=2,lw=.8,color=color,label=label)
        ax.set(aspect='equal',xlabel='Y / m',ylabel='Z / m',title=f'框站 X={actual:.5g} m（原非共面框按平均X重建）');ax.legend(fontsize=8)
    fig.suptitle('未施加载荷的几何对比，坐标比例1:1；不是变形图')
    fig.savefig(root/'results_analysis/fuselage_geometry_comparison.png',dpi=160);plt.close(fig)


def bulge_comparison(root,selected):
    from pyNastran.bdf.bdf import read_bdf
    from Nastran.structure_native import _op2
    from Nastran.skin_flange_revision import load_roles
    from Nastran.skin_low_modes import all_surface_bays,panel_bulge_review
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root=Path(root);analysis=root/'results_analysis';values={}
    fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    roles=load_roles(analysis/'revised_element_roles.csv')
    for name,ax,title in zip(('before_aileron_bulge_fix','before_body_bulge_fix','local_bending_refined'),axes,
                             ('副翼及机身补处理前','副翼处理后、机身补处理前','最终模型')):
        model=read_bdf(root/name/'structure.bdf',punch=True,xref=False,debug=False)
        groups,_,_=all_surface_bays(model,roles,root.parent/'MA37_analysis/diagnostics/wing_skeleton_summary.csv')
        with (analysis/name/'modal_frequencies.csv').open(encoding='utf-8-sig') as stream:rows=list(csv.DictReader(stream))
        for row in rows:
            row['mode']=int(row['mode'])
            if row['elastic_order']:row['elastic_order']=int(row['elastic_order'])
        table=next(iter(_op2(root/name/'main_sol103.op2',['eigenvectors']).eigenvectors.values()))
        metrics=panel_bulge_review(model,rows,table,groups,selected)
        write_csv(analysis/name/'panel_bulge_review.csv',metrics)
        peaks=[max(r['interior_bulge_per_global_peak'] for r in metrics if r['elastic_order']==i) for i in range(1,16)]
        values[name]=max(peaks)
        ax.bar(range(1,16),100*np.array(peaks),color='#3d8c70' if name=='local_bending_refined' else '#bc704e')
        ax.axhline(10,color='black',ls='--',lw=.8);ax.set(xlabel='本模型弹性阶次',ylabel='相对鼓包 / %',title=title,ylim=(0,70))
    fig.suptitle('12个确认板区的内部法向鼓包；各模型独立排序，不代表逐阶物理身份对应')
    fig.savefig(analysis/'panel_bulge_comparison.png',dpi=150);plt.close(fig)
    return values


def report(root):
    root=Path(root);analysis=root/'results_analysis'
    summary=json.loads((analysis/'analysis_summary.json').read_text(encoding='utf-8'))
    text=['# 机身框梁几何修正与前15阶局部蒙皮振动处理','',
        f'本轮最终算例：`{summary["final_case"]}`；任务状态：{summary["status"]}；原生：{summary["native_status"]}；'
        f'数值：{summary["numerical_status"]}；前15阶目标：{summary["target_status"]}。','',
        '本轮继承三维承力蒙皮、腹板、翼肋和梁，不采用简化模型的90 t质量假设。外蒙皮GRID及三角形拓扑保持原样。'
        '内部机身框梁依据蒙皮实际纵向截面重新定位，局部蒙皮采用独立PSHELL弯曲比例进行动力学工程化处理。','',
        '## 0.382 m偏置的含义与修正','',
        '来源RBE3 14014118的REFGRID 11032435属于机身次纵梁。其坐标为'
        '（27.937946756，−0.360903920，−0.620369708）m，旧搜索选到端封板三角形2494；'
        '最近点为（28.299999，−0.360903920，−0.49809）m。几何差向量为'
        '（0.362052244，0，0.122279708）m，长度0.382144154 m。该量是建模时的连接几何距离，不是求解位移。',
        '旧算法用截面方向判断有皮覆盖后，再在整个机身上选择最近三角形，因而可能跨到端封板。'
        '原纵梁中间节点由粗框站端点直线插值，也未严格沿侧蒙皮截面变化。','',
        '新模型在原框闭环的平均X处建立平面框；纵梁中间站依据其实际X重新提取皮截面。'
        '框梁轴线沿24个周向站布置，保留c=max(0.04R, 0.025 m)的来源径向内缩设计口径。'
        '翼身开口处的内部轴线由前后有真实蒙皮截面的半径插值，不填补蒙皮，也不在缺皮位置建立蒙皮MPC。'
        '外形闭合的6个隔框随轮廓局部重铺，保留其材料和板厚；重铺域由实际框梁轴线围成，未填补材料孔洞。','',
        '直接蒙皮连接仅取同一X截面径向射线击中的一个原三角形，3个支持点Ci=123、REFC=123456；'
        '不再通过全机身最近面替代实际截面。框梁轴线与壳中面允许保留有明确依据的距离，不能把“偏置为零”作为接头正确的充分条件。']
    text+=['','![机身几何修正](fuselage_geometry_comparison.png)',
        '本轮沿用的径向内缩是概念安装参数。一般PBEAM的A、I和J不能唯一确定实际截面外形及接头形心，'
        '因而本轮消除的是跨区最近面选择和不贴合的梁轴几何，不等于已验证实体截面的外形包络与真实接头。']
    if summary.get('geometry'):
        g=summary['geometry'];rotation=g['internal_beam_rotation_support']
        count=rotation['count'] if isinstance(rotation,dict) else len(rotation)
        text+=['',f'本次移动内部GRID {g["changed_internal_grids"]}个；同截面连接最大轴线内缩{g["maximum_axis_inset_m"]:.9f} m，'
            f'中位数{g["median_axis_inset_m"]:.9f} m，连接投影的X差最大为{g["section_projection_x_error_m"]:.3g} m。'
            f'{g["connections_without_skin"]}个框梁站在该方向没有真实蒙皮，因此不建立该直接连接。',
            f'新几何使{count}条内部RBE3的原平移支持成为共线或近共线。针对缺失方向，使用原支持节点上真实梁的相应转角补足支撑，'
            '不使用蒙皮钻孔转角，不增加短弹性梁或扩大蒙皮支持范围。写卡前检查每条插值的刚体重现及条件数，并核对全机相对运动约束秩。']
    if summary.get('component_motion'):
        c=summary['component_motion'];text += [f'材料连通分量{c["material_components"]}个，约束秩{c["constraint_rank"]}，'
            f'允许整体运动{c["admissible_rigid_motions"]}个，全局刚体重现残差{c["global_rigid_motion_residual"]:.6g}。']
    text+=['','## 自重、计算设置与工程化参数','',
        '采用SI、自由—自由、无外载/气动/预应力，不施加SPC或配平参考。MSC Nastran 2024.1采用16 GB、8线程，'
        '保留mapio=no/report/timing，Lanczos提取最低50阶MASS模态；V1/V2为空，SHFSCL=8 Hz，求解容差保持MSC默认。'
        '保留原生近零正负特征值，以物理刚体拟合、运动秩和频谱间隔识别六阶刚体。','',
        '几何修正版保留来源PSHELL弯曲比例，作为本轮对照。初始处理版对确认的完整板区使用100倍弯曲比例。'
        '在取消原封板内部连接后，该倍率仍未满足前15阶目标，故保留该结果，并以其原生振型和蒙皮能量定位补充机身板区。'
        '最终修订版的普通选区取100倍，尾端封板取5000倍；选区外的PSHELL保持来源数值。'
        '封板需更高倍率的依据是其周边支承状态下1.381814 Hz的最低局部模态及100倍版残留的局部弯曲，'
        '保留的2500倍诊断仍有44.87346 Hz局部封板模态进入前15阶，故该版本未被采用。'
        '5000倍是针对该封板的后续工程化参数，板弯曲主导估算相对2500倍为√2倍；该估算不替代全机原生计算。','',
        '修改字段为12I/T³，板厚、膜刚度、横向剪切属性、密度和NSM保持。该处理不增加材料质量；'
        '2 mm封板5000倍弯曲惯性相当于约34.2 mm均质板的弯曲惯性，但不具有后者的质量及完整实体力学含义。'
        '因此最终版是用于整体低阶动力学的工程化模型，不能据此评价真实蒙皮的强度或屈曲稳定性。']
    if summary.get('mass_properties'):
        old=summary['source_mass_properties'];new=summary['mass_properties']
        text+=['',f'材料积分质量由{old["mass_kg"]:.9f} kg变为{new["mass_kg"]:.9f} kg，'
            f'差值{new["mass_kg"]-old["mass_kg"]:.9f} kg（{100*(new["mass_kg"]/old["mass_kg"]-1):.6f}%）。'
            '变化来自内部梁长及隔框面积重算，未用配重恢复旧总质量。各弯曲比例版本之间质量矩不变。',
            f'修正后质心BASIC坐标为{new["cg_m"]} m，完整质心惯量见mass_properties.csv及摘要。']
        write_csv(analysis/'mass_properties.csv',[dict(variant=label,**{k:v for k,v in value.items() if k in ('mass_kg','cg_m','inertia_cg_kg_m2')})
                  for label,value in (('source',old),('repaired_geometry',new))])
    checks=[]
    text+=['','## 原生结果与前15阶检查','','|算例|原生|数值|前15阶局部候选MODE|目标状态|',
           '|---|---|---|---|---|']
    for name,state in summary['cases'].items():
        text += [f'|{name}|{state["native_status"]}|{state["numerical_status"]}|{state.get("first_fifteen_local_modes",[])}|{state["target_status"]}|']
        checks.extend(dict(r,variant=name) for r in state.get('modal',{}).get('mass_checks',[]))
    write_csv(analysis/'mass_moment_checks.csv',checks)
    text+=['','局部候选不再要求蒙皮能量超过90%。先检查高幅值GRID占比低于1%的集中响应，再按实际梁肋/框站板区'
        '扣除刚体平移和转角，结合局部残差、法向运动、构件应变能及图形复核。最大板区残差是辅助指标，不以单一阈值替代振型物理解释。'
        '新增选区只检查可能进入前15阶的频带，以该版第15个分布响应候选的频率作为选区定位上界；它不写入EIGRL。'
        '参考结果不足15个分布响应候选时，仅用该50阶窗口内已有结果定位，并明确记录窗口不足，不虚构第15个频率。'
        '在峰值所属部件内选择完整板区，累计覆盖该部件95%的蒙皮应变能，并补齐对应侧；不以远处的耦合能量扩大其他部件处理范围。'
        '保留全部模态，不删除或重编号局部振型。']
    text+=['','复核还发现，副翼和机身局部鼓包可以叠加在分布响应上，因此参与节点比例不能单独作为通过依据。'
        '针对已确认的4个副翼及8个机身板区，先扣除边界节点拟合的六维刚体运动，再以剩余边界位移作Dirichlet条件，利用表面Laplace单元刚度建立内部位移的调和延拓；'
        '实际内部法向位移减去边界延拓后，得到局部鼓包分量，再除以本阶全机最大平移。该指标对平面板的仿射整体运动为零。'
        '本任务以该12板区前15阶最大相对鼓包不超过10%作为补充形态诊断目标，并结合三维图复核；它不是MSC求解误差或屈曲判据。']
    if summary.get('bulge_comparison'):
        b=summary['bulge_comparison'];text+=['',f'12个确认板区在各版前15阶内的最大相对内部鼓包依次为'
            f'{100*b["before_aileron_bulge_fix"]:.6g}%、{100*b["before_body_bulge_fix"]:.6g}%、{100*b["local_bending_refined"]:.6g}%。',
            '![板区内部鼓包对照](panel_bulge_comparison.png)']
    final=summary['final_case'];p=analysis/final/'modal_frequencies.csv'
    if p.is_file() and summary['cases'].get(final,{}).get('numerical_status')=='PASS':
        with p.open(encoding='utf-8-sig') as stream: rows=list(csv.DictReader(stream))
        elastic=[r for r in rows if r['classification']=='ELASTIC'];state=summary['cases'][final]
        text+=['',f'最终原生50阶中，6阶识别为刚体，44阶为弹性；弹性频率为'
            f'{float(elastic[0]["frequency_hz"]):.7g}～{float(elastic[-1]["frequency_hz"]):.7g} Hz。',
            f'前15阶弹性对应原生MODE 7～21，检查状态为{state["target_status"]}。','',
            '|弹性阶次|原生MODE|频率/Hz|形态解释|','|---|---|---:|---|']
        if 'confirmed_panel_bulge_maximum_first_fifteen' in state:
            text.insert(len(text)-3,f'12个确认板区前15阶最大相对内部鼓包为{100*state["confirmed_panel_bulge_maximum_first_fifteen"]:.6g}%，'
                        '详见最终算例panel_bulge_review.csv。')
        text += [f'|{r["elastic_order"]}|{r["mode"]}|{float(r["frequency_hz"]):.7g}|{r["interpretation"]}|' for r in elastic[:20]]
        write_csv(analysis/'first_15_elastic_modes.csv',[{k:r[k] for k in ('elastic_order','mode','frequency_hz','interpretation')} for r in elastic[:15]])
        text+=['',f'![最终前20阶弹性振型]({final}/modal_overview.png)','',
            '各阶图中的放大系数只用于显示MASS归一化振型，非实际载荷下的振幅。',
            '原生质量、质心和完整惯量均与材料积分按1e-3相对范数核对；模态应变能按全部材料单元覆盖及ΣE=λ/2检查，具体差值见摘要与表。']
    else:
        (analysis/'first_15_elastic_modes.csv').unlink(missing_ok=True)
    text+=['','## 使用范围与文件','',
        '本轮结论限于当前自重三维数值结构的几何一致性、原生模态和工程化低阶振型。单独SOL103中局部正频率振动不等于屈曲失稳，'
        '本次提高弯曲比例也不证明实际蒙皮失稳被消除。未开展SOL101、SOL144、SOL145、优化、气动或控制分析；原配平、颤振和ASE采用关系保留。',
        '模型保留整体弯扭产生的连续板面曲率。本次通过指前15阶没有主导的局部鼓包模态，且12处确认板区达到形态诊断目标，不表示所有蒙皮节点始终共面。',
        f'本轮GUI主输入：`{root/final/"main_sol103.bdf"}`。',f'本轮GUI振型：`{root/final/"main_sol103.op2"}`。',
        '输入、连接和选区来源见任务说明；最终状态以analysis_summary.json为准。']
    if summary.get('error'):text+=['','未解决问题：'+summary['error']]
    (analysis/'geometry_low_modes_report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
