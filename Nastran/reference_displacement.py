"""Compare native displacement fields in one common body reference."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from Nastran.output_layout import plot_path
from Nastran.sol144_results import write_csv
from Nastran.structure_sections import SKIN_PIDS
from Nastran.trim_mean_reference import displacement_reference


def mirrored_pairs(model):
    pids={SKIN_PIDS[name] for name in ('l_wing','r_wing','l_m_wing','r_m_wing','l_aileron','r_aileron')}
    ids=sorted({n for e in model.elements.values() if e.type=='CTRIA3' and e.pid in pids
                for n in e.node_ids})
    xyz=np.array([model.nodes[n].xyz for n in ids])
    distances,indices=cKDTree(xyz).query(xyz*np.array([1.,-1.,1.]))
    return [(n,ids[j]) for n,point,d,j in zip(ids,xyz,distances,indices)
            if point[1]<-1e-6 and d<1e-6 and ids[j]!=n]


def displacement_metrics(model,cg,table,pairs,*,constraints=None):
    reference=displacement_reference(model,cg,table,constraints=constraints)
    positions={int(n):i for i,(n,kind) in enumerate(table.node_gridtype) if int(kind)==1}
    theta=np.array(reference['mean_rotation_rad']);translation=np.array(reference['mean_translation_m'])
    rows=[]
    for left,right in pairs:
        points=np.array([model.nodes[n].xyz for n in (left,right)])
        raw=np.array([table.data[0,positions[n],2] for n in (left,right)],dtype=float)
        rigid=(translation+np.cross(theta,points-np.asarray(cg)))[:,2]
        relative=raw-rigid
        rows.append(dict(left_grid=left,right_grid=right,x_m=float(points[:,0].mean()),
            abs_y_m=float(np.mean(abs(points[:,1]))),z_m=float(points[:,2].mean()),
            left_native_uz_mm=raw[0]*1000.,right_native_uz_mm=raw[1]*1000.,
            native_difference_mm=(raw[0]-raw[1])*1000.,
            left_body_relative_uz_mm=relative[0]*1000.,right_body_relative_uz_mm=relative[1]*1000.,
            body_relative_difference_mm=(relative[0]-relative[1])*1000.,
            reference_difference_mm=(rigid[0]-rigid[1])*1000.))
    if not rows:raise ValueError('No mirrored skin nodes are available for displacement comparison.')
    rms=lambda key:float(np.sqrt(np.mean([r[key]**2 for r in rows])))
    reference.update(mirror_pair_count=len(rows),native_z_difference_rms_mm=rms('native_difference_mm'),
        body_relative_z_difference_rms_mm=rms('body_relative_difference_mm'),
        reference_z_difference_rms_mm=rms('reference_difference_mm'),
        max_native_translation_mm=float(np.max(np.linalg.norm(table.data[0,:,:3].astype(float),axis=1)))*1000.)
    if constraints is not None:
        # Mirror coordinates can differ by up to the matching tolerance. Pitch is
        # released, so include that geometric contribution separately from roll.
        limit=max((2*r['abs_y_m']*reference['mean_roll_rounding_bound_rad']+
            abs(model.nodes[r['left_grid']].xyz[0]-model.nodes[r['right_grid']].xyz[0])*abs(theta[1]))*1000.
            for r in rows)+1e-8
        if max(abs(r['reference_difference_mm']) for r in rows)>limit:
            raise ValueError('Native mirror difference contains an unexplained reference rotation.')
        reference['mirror_reference_difference_bound_mm']=limit
    return reference,rows


def publish_comparison(config,root,model,mass,final,summary):
    from Nastran.cbaero_hybrid_postprocess import require_native
    from Nastran.structure_native import _op2
    root=Path(root);options=config.sol144_cbaero_hybrid
    if options.get('trim_reference_method')!='fuselage_area_mean':return
    baseline=Path(options['reference_baseline_dir']).resolve()
    previous=json.loads((baseline/'results_analysis/analysis_summary.json').read_text(encoding='utf-8'))
    if (baseline/'structure.bdf').read_bytes()!=(root/'structure.bdf').read_bytes():
        raise ValueError('Reference comparison requires the same physical structure.')
    old_name=previous.get('final_case','mesh_7296');old_case=previous['cases'][old_name]
    if old_name!='mesh_7296' or old_case.get('box_count')!=7296:
        raise ValueError('Reference correction must compare the original regular 7296 case.')
    old_dir=Path(previous['final_directory']);require_native(old_dir)
    if old_case['status']!='PASS':raise ValueError('The original reference case failed native checks.')
    pairs=mirrored_pairs(model);comparisons={};rows=[]
    tables={'before':next(iter(_op2(old_dir/'main_sol144.op2',['displacements']).displacements.values())),
            'after':next(iter(final['displacements'].values()))}
    for label,table in tables.items():
        metrics,current=displacement_metrics(model,mass['cg_m'],table,pairs,
            constraints=root/'constraints.bdf' if label=='after' else None)
        case=old_case if label=='before' else final
        metrics.update(directory=str(old_dir if label=='before' else final['directory']),
            angle_of_attack_deg=case['angle_of_attack_deg'],elevator_deg=case['elevator_deg'],
            force_balance_relative_error=case['force_balance_relative_error'],
            pitch_balance_weight_chord_error=case['pitch_balance_weight_chord_error'],forces=case['forces'])
        deformation=old_case['deformation'] if label=='before' else summary['cases'][summary['final_case']]['deformation']
        metrics['deformation']=deformation
        comparisons[label]=metrics;rows.extend(dict(state=label,**r) for r in current)
    summary['reference_comparison']=dict(status='PASS',baseline_directory=str(baseline),**comparisons)
    summary['reference_status']='PASS'
    write_csv(root/'results_analysis/left_right_displacement.csv',rows)
    flat=[]
    for label,metrics in comparisons.items():
        flat.append(dict(state=label,**{k:v for k,v in metrics.items() if isinstance(v,(str,int,float))},
            mean_roll_deg=float(np.rad2deg(metrics['mean_rotation_rad'][0])),
            mean_pitch_deg=float(np.rad2deg(metrics['mean_rotation_rad'][1])),
            mean_yaw_deg=float(np.rad2deg(metrics['mean_rotation_rad'][2]))))
    write_csv(root/'results_analysis/reference_comparison.csv',flat)
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei';plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for j,(label,title) in enumerate((('before','修复前：单侧点参考'),('after','修复后：机身面积平均参考'))):
        selected=[r for r in rows if r['state']==label]
        for i,(field,description) in enumerate((('native_uz_mm','原生Z位移'),('body_relative_uz_mm','扣除同一机身平均运动'))):
            ax=axes[i,j]
            for side,color,marker,text in (('left','#2563aa','o','左侧'),('right','#c45826','x','右侧')):
                ax.scatter([r['abs_y_m'] for r in selected],[r[side+'_'+field] for r in selected],
                    s=9,alpha=.65,c=color,marker=marker,label=text)
            ax.set(title=title+' / '+description,xlabel='|Y|（m）',ylabel='Z位移（mm）');ax.grid(alpha=.25)
        axes[0,j].legend()
    fig.suptitle(f'同一物理结构的{len(pairs)}组镜像机翼蒙皮节点；未修改或镜像原生位移')
    fig.savefig(plot_path(root/'results_analysis/reference_displacement_comparison.png'),dpi=200);plt.close(fig)


def report_lines(summary):
    data=summary.get('reference_comparison')
    if not data:return []
    lines=['','## 参考约束修复与原生位移对照','',
        '以机身蒙皮三角形面积的三分之一作为节点权重，在实际质心处拟合平均平移和转角。',
        '四条分布式MPC约束平均X／Y平移、绕X／Z转角；原两点竖向SUPORT和SUPDOF=35保留，升沉与俯仰释放。',
        '材料、厚度、质量和结构连接保持；没有强制镜像位移。新约束下重新提取攻角／舵效并生成刚性数据库。','',
        '| 指标 | 修复前 | 修复后 |','|---|---:|---:|']
    a,b=data['before'],data['after']
    for title,key in (('攻角 / °','angle_of_attack_deg'),('舵偏 / °','elevator_deg'),
        ('最大原生平移 / mm','max_native_translation_mm'),('原生左右Z差RMS / mm','native_z_difference_rms_mm'),
        ('扣机身平均运动后左右Z差RMS / mm','body_relative_z_difference_rms_mm'),
        ('参考运动引入的左右Z差RMS / mm','reference_z_difference_rms_mm')):
        lines.append(f'| {title} | {a[key]:.9f} | {b[key]:.9f} |')
    lines.append(f'| 机身平均侧倾 / ° | {np.rad2deg(a["mean_rotation_rad"][0]):.9f} | {np.rad2deg(b["mean_rotation_rad"][0]):.12f} |')
    for index,title in ((1,'俯仰'),(2,'偏航')):
        lines.append(f'| 机身平均{title} / ° | {np.rad2deg(a["mean_rotation_rad"][index]):.9f} | {np.rad2deg(b["mean_rotation_rad"][index]):.9f} |')
    for side,text in (('left','左翼'),('right','右翼')):
        for key,title,scale in (('tip_relative_heave_m','翼尖相对翼根挠度 / mm',1000.),
                                ('max_relative_twist_deg','相对翼根扭转 / °',1.)):
            field=side+'_'+key
            if field in a['deformation'] and field in b['deformation']:
                lines.append(f'| {text}{title} | {a["deformation"][field]*scale:.9f} | {b["deformation"][field]*scale:.9f} |')
    for key,title in (('force_balance_relative_error','垂向相对平衡误差'),
                      ('pitch_balance_weight_chord_error','俯仰重量弦长归一化平衡误差')):
        lines.append(f'| {title} | {a[key]:.3e} | {b[key]:.3e} |')
    lines += ['','| 分项 | 修复前Fz / N | 修复后Fz / N | 修复前My / N·m | 修复后My / N·m |',
        '|---|---:|---:|---:|---:|']
    for key,text in (('cbaero_baseline','CBAERO基准'),('caero_alpha_increment','CAERO攻角增量'),
        ('caero_control_increment','CAERO舵偏增量'),('rigid','同状态刚性和'),('elastic_increment','弹性增量'),('total','总量')):
        lines.append(f'| {text} | {a["forces"][key][2]:.6f} | {b["forces"][key][2]:.6f} | '
                     f'{a["forces"][key][4]:.6f} | {b["forces"][key][4]:.6f} |')
    lines += ['',f'镜像节点共 {b["mirror_pair_count"]} 组。原生位移与同一机身参考下的左右差，仅差参考残差与匹配坐标舍入；'
        f'本次最大允许参考差 {b["mirror_reference_difference_bound_mm"]:.3e} mm。',
        f'MPC最大原生残差 {b["max_mpc_residual_m"]:.3e} m，OP2单精度累计舍入界 {b["max_mpc_rounding_bound_m"]:.3e} m。',
        f'修复后剩余弹性左右差RMS为 {b["body_relative_z_difference_rms_mm"]:.6f} mm，作为实际离散结构与载荷的不对称保留；不宣称全模型严格镜像。','',
        f'原基准只读保留在 `{data["baseline_directory"]}`。',
        f'pyNastranGUI加载 `{b["directory"]}/main_sol144.bdf` 与同目录 `main_sol144.op2`；位移为求解器原生结果。','',
        '![修复前后原生与机身参考位移](reference_displacement_comparison.png)','',
        '[逐组左右位移](left_right_displacement.csv)、[参考方式对照](reference_comparison.csv)。']
    return lines
