"""Compact pressure, trim and deformation results for the hybrid SOL144 case."""

from pathlib import Path
import csv

import numpy as np

from Nastran.aerodynamic_twist import extract_twist, prepare_sections, twist_metrics
from Nastran.cbaero_hybrid import AXES
from Nastran.output_layout import plot_path, write_result_text
from Nastran.sol144_ma4 import comparison_rows
from Nastran.sol144_results import write_csv
from Nastran.sol144_shell_wingbox import displacement_summary
from Nastran.trim_diagnostics import stability_derivatives
from Nastran.wingbox_stiffness import read_measurements


def selected_result(results, summary=None):
    name=(summary or {}).get('final_case','mesh_7296')
    return next(item for item in results if item[0]==name)


def comparison_case(case):
    return dict(directory=case['directory'],coefficients=case['coefficients'],trim={
        key:dict(value=value,value_deg=float(np.rad2deg(value)) if key in ('ANGLEA','ELEV') else '')
        for key,value in case['trim'].items()})


def contributions(case, aero, q):
    rows=stability_derivatives((Path(case['directory'])/'main_sol144.f06').read_text(errors='replace'))
    cref,bref,sref=aero.aeros_reference_values
    scales=q*sref*np.array([-1.,1.,-1.,-bref,cref,-bref])
    answer=[]
    for i,axis in enumerate(('CX','CY','CZ','CMX','CMY','CMZ')):
        summed=0.
        for r in [r for r in rows if r['coefficient']==axis]:
            value=(r['elastic_restrained']-r['rigid_splined'])*case['trim'][r['variable']]*scales[i]
            summed+=value
            answer.append(dict(axis=AXES[i],variable=r['variable'],input_value=case['trim'][r['variable']],
                               increment_N_or_Nm=value,source='NATIVE_RESTRAINED_DERIVATIVE'))
        answer.append(dict(axis=AXES[i],variable='INTERCEPT',input_value=1.,
            increment_N_or_Nm=case['forces']['elastic_increment'][i]-summed,
            source='INTERCEPT_FROM_NATIVE_TOTAL_MINUS_VARIABLE_CONTRIBUTIONS'))
    return answer


def figures(root, results, twists, summary=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family']='Microsoft YaHei'
    plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for side,color in (('left','#2563aa'),('right','#c45826')):
        for name,_,_ in results:
            rows=sorted([r for r in twists if r['case']==name and r['side']==side and
                         r['chord_definition']=='COMPLETE_WING_CHORD'],key=lambda r:abs(r['y_m']))
            x=[abs(r['y_m']) for r in rows]
            style='-' if name==selected_result(results,summary)[0] else '--'
            label=f'{"左翼" if side=="left" else "右翼"} / {name}'+('（最终采用）' if style=='-' else '（验证）')
            for ax,key,factor in ((axes[0,0],'relative_twist_deg',1.),(axes[0,1],'raw_twist_deg',1.),
                                  (axes[1,0],'front_uz_m',1000.),(axes[1,1],'rear_minus_front_uz_m',1000.)):
                ax.plot(x,[r[key]*factor for r in rows],color=color,ls=style,label=label,lw=1.5)
    for ax,title,ylabel in zip(axes.ravel(),('扣除根部运动后的扭转','原始弦线转角','前缘竖向位移','后缘减前缘竖向位移'),
                              ('转角（°）','转角（°）','位移（mm）','位移差（mm）')):
        ax.set(title=title,xlabel='|Y|（m）',ylabel=ylabel);ax.grid(alpha=.25)
    axes[0,0].legend(fontsize=8)
    caero_control='cbaero_baseline' in selected_result(results,summary)[2]['forces']
    fig.suptitle('Ma=4、攻角0°：CBAERO基准 + CAERO舵效与弹性反馈' if caero_control else
                 'Ma=4、攻角0°：CBAERO刚性压力 + ZONA51弹性反馈',fontsize=14)
    if selected_result(results,summary)[2].get('trim_mode')=='fixed_load_factor':
        fig.suptitle('Ma=4、1g配平：CBAERO基准 + CAERO攻角、舵效与弹性反馈',fontsize=14)
    fig.savefig(plot_path(root/'results_analysis/spanwise_twist_displacement.png'),dpi=220);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    names=[name for name,_,_ in results]; x=np.arange(len(names))
    for ax,index,title,scale in ((axes[0],2,'全表面竖向气动力（kN）',.001),(axes[1],4,'质心俯仰力矩（kN·m）',.001)):
        groups=(('cbaero_baseline','CBAERO零舵偏基准','#4477aa'),
                ('caero_control_increment','CAERO舵偏直接增量','#aa4499'),
                ('elastic_increment','CAERO弹性增量','#ee7733'),('total','合计','#228833')) if caero_control else (
                ('rigid','同一舵偏下CBAERO刚性','#4477aa'),('elastic_increment','CAERO弹性增量','#ee7733'),('total','合计','#228833'))
        width=.8/len(groups)
        if 'caero_alpha_increment' in selected_result(results,summary)[2]['forces']:
            groups=groups[:1]+(('caero_alpha_increment','CAERO攻角直接增量','#66ccee'),)+groups[1:]
            width=.8/len(groups)
        for j,(key,label,color) in enumerate(groups):
            ax.bar(x+(j-(len(groups)-1)/2)*width,[case['forces'][key][index]*scale for _,_,case in results],
                   width*.93,label=label,color=color)
        ax.set(title=title,xticks=x,xticklabels=names);ax.axhline(0.,color='grey',lw=.6);ax.grid(axis='y',alpha=.2)
    axes[0].legend(fontsize=8,loc='upper left',bbox_to_anchor=(0.,-.13),ncol=2)
    fig.savefig(plot_path(root/'results_analysis/rigid_elastic_loads.png'),dpi=220);plt.close(fig)


def pressure_figure(root,summary):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from project_io.cbaero_fem_reader import read_fem
    meshes=[read_fem(r['fem'],r['lod']) for r in summary['exports']]
    values=[(m.pressure_pa-summary['pressure_state'][i]['p_inf_pa'])/1000. for i,m in enumerate(meshes)]
    norm=TwoSlopeNorm(vmin=min(v.min() for v in values),vcenter=0.,vmax=max(v.max() for v in values))
    figure=plt.figure(figsize=(8*len(meshes),6.5))
    figure.subplots_adjust(left=.025,right=.89,top=.85,bottom=.12,wspace=.18)
    for i,(mesh,value) in enumerate(zip(meshes,values)):
        axis=figure.add_subplot(1,len(meshes),i+1,projection='3d')
        collection=Poly3DCollection(mesh.triangles_xyz(),cmap='coolwarm',norm=norm,
                                   linewidths=.04,edgecolors=(.2,.2,.2,.15))
        collection.set_array(value);axis.add_collection3d(collection)
        lo,hi=mesh.xyz.min(0),mesh.xyz.max(0)
        axis.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),
                 xlabel='X（m）',ylabel='Y（m）',zlabel='Z（m）',
                 title=f'升降舵{summary["exports"][i]["elevator_deg"]:g}° / 14562三角面元')
        axis.set_box_aspect(hi-lo);axis.view_init(25,-65)
        axis.tick_params(labelsize=8,pad=1)
        axis.set_xlabel('X（m）',fontsize=9,labelpad=2)
        axis.set_ylabel('Y（m）',fontsize=9,labelpad=2)
        axis.set_zlabel('Z（m）',fontsize=9,labelpad=1)
    cax=figure.add_axes([.935,.21,.014,.55])
    ticks=[norm.vmin,0.,norm.vmax/4,norm.vmax/2,3*norm.vmax/4,norm.vmax]
    figure.colorbar(collection,cax=cax,ticks=ticks,format='%.2f',label='净压力 p−p∞（kPa），不含剪切')
    figure.suptitle('CBTPS原生LOD压力与各自实际FEM构型：Ma=4，攻角0°')
    figure.savefig(plot_path(root/'results_analysis/cbaero_panel_pressures.png'),dpi=300,
                   bbox_inches='tight',pad_inches=.12);plt.close(figure)


def publish(config,root,model,mass,results,summary):
    mean_reference=config.sol144_cbaero_hybrid.get('trim_reference_method')=='fuselage_area_mean'
    if mean_reference:summary['adoption_status']='NOT_ADOPTED'
    final_name,final_aero,final=selected_result(results,summary)
    summary['final_case']=final_name
    if config.sol144_cbaero_hybrid.get('reference_result_dir'):
        summary['reference_result_dir']=str(Path(config.sol144_cbaero_hybrid['reference_result_dir']).resolve())
    summary['model_size']=dict(GRID=len(model.nodes),
        CTRIA3=sum(e.type=='CTRIA3' for e in model.elements.values()),
        CBEAM=sum(e.type=='CBEAM' for e in model.elements.values()),RBE3=len(model.rigid_elements))
    summary['aeros_reference']=dict(zip(('chord_m','span_m','area_m2'),final_aero.aeros_reference_values))
    trim_rows,forces,coefficients,twists,displacements,parts=[],[],[],[],[],[]
    layout=Path('output/MA37_analysis/diagnostics/wing_skeleton_summary.csv')
    measurements=read_measurements(model,layout,{})
    sections=prepare_sections(model,measurements)
    for name,aero,case in results:
        trim_rows.extend(dict(case=name,**r) for r in case['trim_rows'])
        for i,axis in enumerate(AXES):
            keys=('rigid','elastic_increment','total','inertial')
            if 'cbaero_baseline' in case['forces']:
                keys+=('cbaero_baseline','caero_control_increment')
            if 'caero_alpha_increment' in case['forces']:
                keys+=('caero_alpha_increment','rigid_reconstruction_residual')
            forces.append(dict(case=name,coordinate_system='BASIC',axis=axis,units='N' if i<3 else 'N*m',
                **{key:case['forces'][key][i] for key in keys}))
        coefficients.extend(dict(case=name,**r) for r in case['coefficients'])
        table=next(iter(case['displacements'].values()))
        current=extract_twist(model,table,sections,variant='CBAERO_FEM_E0',case=name)
        twists.extend(current)
        deformation=displacement_summary(case,model,aero)
        raw=[r['raw_twist_deg'] for r in current if r['chord_definition']=='COMPLETE_WING_CHORD']
        deformation.update(min_raw_chord_rotation_deg=min(raw),max_raw_chord_rotation_deg=max(raw))
        displacements.append(dict(**deformation,**twist_metrics(current)))
        summary['cases'][name]['deformation']=displacements[-1]
        parts.extend(dict(case=name,**r) for r in contributions(case,aero,config.q_inf))
    checked=[]
    by_name={r[0]:r for r in results}
    pairs=[]
    if 'mesh_29184' in by_name:pairs.append((by_name['mesh_7296'],by_name['mesh_29184'],True))
    if 'tolerance_7296_1e-9' in by_name:
        pairs.append((by_name['mesh_7296'],by_name['tolerance_7296_1e-9'],False))
    if 'tolerance_1e-9' in by_name:
        pairs.append((by_name['mesh_29184'],by_name['tolerance_1e-9'],False))
    summary.pop('twist_comparison',None)
    for (first_name,first_aero,first),(second_name,second_aero,second),mesh in pairs:
        first_count=sum(len(p.box_ids) for p in first_aero.patches)
        second_count=sum(len(p.box_ids) for p in second_aero.patches)
        rows=comparison_rows(comparison_case(first),comparison_case(second),first_count,second_count,mesh=mesh)
        if summary.get('trim_mode')=='fixed_load_factor':
            from Nastran.sol144_ma4 import mesh_criterion
            a,b=(float(np.rad2deg(c['trim']['ANGLEA'])) for c in (first,second))
            delta=abs(b-a)
            row=dict(label='ELEV',units='deg',baseline_value=a,refined_value=b,absolute_difference=delta,
                     relative_difference=delta/abs(a) if a else '',limit=max(.03*abs(a),.1),
                     status='PASS' if delta<=max(.03*abs(a),.1) else 'FAIL')
            if mesh:mesh_criterion(row)
            row['label']='ANGLEA';rows.append(row)
        checked.extend(dict(comparison='MESH' if mesh else 'TOLERANCE',**r) for r in rows)
        a={(r['side'],r['chord_definition'],r['y_m']):r for r in twists if r['case']==first_name}
        b={(r['side'],r['chord_definition'],r['y_m']):r for r in twists if r['case']==second_name}
        summary.setdefault('twist_comparison',{})['mesh' if mesh else 'tolerance']={
            field:max(abs(b[k][field]-a[k][field]) for k in a) for field in
            ('relative_twist_deg','raw_twist_deg','front_uz_m','rear_uz_m')}
    for kind,key in (('MESH','mesh_status'),('TOLERANCE','tolerance_status')):
        rows=[r for r in checked if r['comparison']==kind]
        summary[key]=('PASS' if all(r['status']=='PASS' for r in rows) else kind+'_NOT_CONVERGED') if rows else 'NOT_RUN'
    summary['status']='PASS' if all(c['status']=='PASS' for _,_,c in results) else 'NATIVE_CHECK_FAILED'
    if any(summary[k] not in ('PASS','NOT_RUN') for k in ('mesh_status','tolerance_status')):
        summary['status']='NUMERICAL_COMPARISON_FAILED'
    summary['final_directory']=final['directory']
    summary['diagnostic_status']=final['diagnostic_status']
    summary['flight_condition']=dict(mach=4.,alpha_deg=0.,beta_deg=0.,q_pa=config.q_inf,
                                   p_inf_pa=summary['pressure_state'][0]['p_inf_pa'],pressure_only=True)
    if summary.get('trim_mode')=='fixed_load_factor':
        summary['flight_condition'].update(alpha_reference_deg=0.,
            alpha_deg=final['angle_of_attack_deg'],upward_load_factor=final['upward_load_factor'])
        summary['numerical_status']=summary['status']
        summary['one_g_trim_status']=('OUTSIDE_ELEVATOR_LIMIT' if any(c['elevator_limit_status']!='WITHIN_LIMIT'
            for _,_,c in results) else summary['status'])
        if summary['one_g_trim_status']!='PASS':summary['status']=summary['one_g_trim_status']
    for filename,rows in (('trim_state.csv',trim_rows),('aerodynamic_forces.csv',forces),
        ('aerodynamic_coefficients.csv',coefficients),('elastic_increment_contributions.csv',parts),
        ('spanwise_aerodynamic_twist.csv',twists),('deformation_summary.csv',displacements)):
        write_csv(root/'results_analysis'/filename,rows)
    comparison_path=root/'results_analysis/numerical_comparison.csv'
    if checked:
        write_csv(comparison_path,checked)
        summary.pop('historical_validation',None)
    elif comparison_path.is_file():
        plot_path(comparison_path)
        summary['historical_validation']=dict(file=str(comparison_path),status='HISTORICAL_ONLY',
            reason='已有网格及容差对照保留；本次未重新验证，不参与最终任务选择。')
    with (root/'results_analysis/cbaero_region_resultants.csv').open(encoding='utf-8-sig',newline='') as stream:
        region_rows=list(csv.DictReader(stream))
    region_data={(float(r['elevator_deg']),int(r['region_id'])):r for r in region_rows}
    region_trim=[]
    names={int(k):v for k,v in config.sol144_cbaero_hybrid['region_map'].items()}
    for name,_,case in results if summary.get('control_effect_source')!='caero' else []:
        for region in sorted(names):
            row=dict(case=name,region_id=region,component=names[region],coordinate_system='BASIC',
                     reference='ACTUAL_STRUCTURAL_CG',quantity='CBAERO_RIGID_PRESSURE_ONLY')
            row.update({axis:case['weight_elev_0']*float(region_data[(0.,region)][axis])+
                             case['weight_elev_20']*float(region_data[(20.,region)][axis]) for axis in AXES})
            region_trim.append(row)
    if region_trim:
        write_csv(root/'results_analysis/trim_rigid_region_resultants.csv',region_trim)
    write_csv(root/'results_analysis/structural_mass_properties.csv',[
        dict(mass_kg=mass['mass_kg'],cg_x_m=mass['cg_m'][0],cg_y_m=mass['cg_m'][1],cg_z_m=mass['cg_m'][2],
             **{f'I_{i}{j}_kg_m2':summary['modal']['native_mass_properties']['inertia_cg_kg_m2'][i][j]
                for i in range(3) for j in range(3)})])
    figures(root,results,twists,summary)
    pressure_figure(root,summary)
    from Nastran.reference_displacement import publish_comparison
    publish_comparison(config,root,model,mass,final,summary)
    report(root,mass,results,summary)
    if mean_reference and summary.get('reference_status')=='PASS' and summary['numerical_status']=='PASS':
        summary['adoption_status']='ADOPTED'


def report(root,mass,results,summary):
    if summary.get('trim_mode')=='fixed_load_factor':
        from Nastran.cbaero_one_g import report_one_g
        return report_one_g(root,mass,results,summary)
    if summary.get('control_effect_source')=='caero':
        return report_caero_control(root,mass,results,summary)
    final_name,final_aero,final=selected_result(results,summary)
    deformation=summary['cases'][final_name]['deformation']
    ratio=100.*abs(final['forces']['elastic_increment'][2]/final['forces']['rigid'][2])
    terms=[r for r in contributions(final,final_aero,summary['flight_condition']['q_pa']) if r['axis']=='Fz']
    term={r['variable']:r['increment_N_or_Nm'] for r in terms}
    lines=['# MA37 CBAERO / ZONA51 混合静气弹配平','',
        f'计算状态：**{summary["status"]}**；诊断状态：**{final["diagnostic_status"]}**。',
        f'气动网格：{summary["mesh_status"]}；求解容差：{summary["tolerance_status"]}。','',
        f'最终采用任务：`{root}`；算例 **{final_name}**，7296个气动box，AESTOL=1e-8。',
        'NOT_RUN表示本次未进行该项验证；历史对照不作为本次新验证。','',
        '## 工况与结构',
        f'- Ma=4，攻角0°，侧滑0°，实际数据库动压 {summary["flight_condition"]["q_pa"]:.8f} Pa。',
        f'- 原生零Cp面元给出的来流静压 {summary["flight_condition"]["p_inf_pa"]:.6f} Pa；未套用之前攻角10°工况的静压。',
        f'- FEM表面7283节点、14562三角形；当前修正版E₀内部结构与连接保持，结构自重 {mass["mass_kg"]:.6f} kg。',
        f'- 结构模型：{summary["model_size"]}；SOL103与两配置SOL144共用根目录的structure.bdf。',
        f'- 质心BASIC坐标：{mass["cg_m"]} m。原生SOL103识别六阶刚体、44阶弹性模态；前20阶见模态表和振型图。',
        f'- AEROS参考量：面积 {summary["aeros_reference"]["area_m2"]:.8f} m²，弦长 '
        f'{summary["aeros_reference"]["chord_m"]:.8f} m，展长 {summary["aeros_reference"]["span_m"]:.6f} m。',
        '- FEM坐标为米，未施加CAS毫米缩放。CBTPS原生FEM区域列全部为1010；通过源MSH的唯一几何和拓扑对应恢复4～13区域，原生身份保留在对应表中。','',
        '## 压力来源与载荷传递',
        '- 两组CBTPS在独立目录使用NoMargins正常导出；两个原CBAERO目录存在崩溃记录，来源状态仍为SOURCE_RUN_COMPLETION_UNCONFIRMED。',
        '- LOD压力为绝对Pa压力，扣除本工况静压后沿内法向积分；不计剪切。LOD与CBTPS生成的ADB压力逐项一致。',
        '- 原生CBTPS处理改变了部分负Cp，且原生Cp归一化压力尺度与数据库q略有不同。因此不将LOD重新缩放成原Pres系数；原Pres与实际LOD积分差值保留在来源比较表。',
        '- 20°构型按自身面积、法向、形心积分；逐三角形映射到0°参考网格，保持合力、力矩与刚体虚功。差分还包含邻近58片机身面元的几何变化。',
        '- 采用 F(δ)=F₀+δ(F₂₀−F₀)/(20π/180)，Nastran变量δ以弧度输入。AEROS使用统一面积、弦长和展长；原CBAERO单位参考量不直接用于最终系数。','',
        '有量纲载荷采用BASIC坐标（X朝尾、Z向上）；最终BODY系数采用AEROS参考系（X朝前、Z向下），WIND的CL向上为正。原CBAERO分量与最终BODY分量的符号不能直接混比。','',
        '## 原生双配置与数值检查',
        '- RAERO外部配置写AEGRID/AETRIA3、AEFORCE/UXVEC/DMIK并保存原生数据库；柔性CAERO1/ZONA51配置通过AERCONFIG读取刚性算子，九个升力面仅提供弹性反馈。',
        '- 小算例核对每弧度载荷算子、AEQR=0刚性退化，以及内外刚性算子相同时复现CAERO结果。未将CAERO刚性气动力额外加到CBAERO上。',
        '- 原生PRG、PERG、PIRG通过只读OUTPUT4提取，分别代表结构侧刚性气动力、弹性增量和惯性力。全表面合力矩从这些原生节点载荷积分，不用九个CAERO面的监测总和代替机身载荷。',
        '- 原生平衡式为PRG+PERG−PIRG；PIRG按Nastran的惯性项定义保留。未使用WKK、WTFACT、W2GJ、FA2J等附加气动修正矩阵，相应2070提示已核对为未提供可选修正，不改变外部压力算子。',
        '- 固定攻角、俯仰速度和俯仰加速度，升降舵及垂向加速度自由；其余四方向沿用参考约束，因此本轮是纵向配平。',
        '- 网格比较沿用严格小于5%及近零绝对量判据；容差复核沿用已有规则。新增扭转指标单列绝对变化，不将5%推广为统一标准。','',
        f'最终相对方程残差：{summary["cases"][results[-1][0]].get("final_relative_equation_residual","见原生F06")}；'
        f'迭代次数：{summary["cases"][results[-1][0]].get("max_native_iterations","见原生F06")}。'
        'AESTOL=10⁻⁸的细网格结果已满足10⁻⁹，故加严复核在同一迭代次数收敛，主要输出在当前原生精度内一致。','',
        '7296／29184面元比较评价CAERO弹性反馈的离散；CBAERO刚性压力采用固定的14562三角面元输入。','',
        '## 配平与弹性增量','',
        '| 算例 | 舵偏/° | 向上载荷因子 | BASIC Fz刚性/N | 弹性增量/N | 合计/N | 最大平移/mm |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,_,case in results:
        lines.append(f'| {name} | {case["elevator_deg"]:.6f} | {case["upward_load_factor"]:.7f} | '
            f'{case["forces"]["rigid"][2]:.5f} | {case["forces"]["elastic_increment"][2]:.5f} | '
            f'{case["forces"]["total"][2]:.5f} | {summary["cases"][name]["deformation"]["max_native_translation_m"]*1000:.5f} |')
    lines += ['',f'最终舵偏 {final["elevator_deg"]:.6f}°；权重w₀={final["weight_elev_0"]:.7f}、w₂₀={final["weight_elev_20"]:.7f}；舵限状态 **{final["elevator_limit_status"]}**。',
        f'距±30°边界的名义余量为 {30.-abs(final["elevator_deg"]):.6f}°。该值来自两点舵效外推，不能把这一很小的角度余量当成已验证的舵效裕量。',
        '超出0～20°时始终保留CONCEPT_DIAGNOSTIC_EXTRAPOLATED；超出±30°时保存无约束解并标明越限，不截断舵角。',
        '载荷表采用BASIC坐标，+Z向上。向上载荷因子=Fz/(mg)；trim_state.csv另外保留Nastran原生URDD3，其参考Z轴向下，符号不能混用。',
        '刚性列取同一弹性配平舵角的CBAERO载荷；刚性配置单独配平时的舵角另在analysis_summary.json中保留。',
        '攻角项为零；弹性增量按原生导数分解为舵偏、垂向惯性及截距贡献。净增量与各项大小应结合展向扭转判断，俯仰总力矩接近零属于配平平衡。','',
        '## 展向变形','',
        '截面前后缘采用上下蒙皮交点中点，由OP2三向平移插值计算弦线角；增加局部攻角为正。分别保留原始角和扣除翼根参考运动后的相对扭转，以及截面拟合残差。','',
        f'最终竖向弹性增量为刚性值绝对量的 {ratio:.4f}%。翼弦原始转角范围为 '
        f'{deformation["min_raw_chord_rotation_deg"]:.6f}～{deformation["max_raw_chord_rotation_deg"]:.6f}°；'
        f'去除翼根参考运动后，左／右翼最大相对扭转分别为 '
        f'{deformation["left_max_relative_twist_deg"]:.6f}°／{deformation["right_max_relative_twist_deg"]:.6f}°。',
        '气动反馈受原始翼面相对来流的运动影响；相对翼根扭转描述翼盒沿展向的附加扭曲，两者需同时解释。',
        f'原生最大平移 {1000.*deformation["max_native_translation_m"]:.6f} mm；在气动耦合节点上拟合参考刚体运动后，'
        f'最大位移残差为 {1000.*deformation["max_coupled_rigid_fit_residual_m"]:.6f} mm。原始位移包含较明显的参考运动。',
        f'竖向增量分解：截距 {term.get("INTERCEPT",0.):+.5f} N，舵偏 {term.get("ELEV",0.):+.5f} N，'
        f'垂向惯性 {term.get("URDD3",0.):+.5f} N，合计 {final["forces"]["elastic_increment"][2]:+.5f} N。'
        '当前较小净增量同时体现了较小的气动角变化和各贡献的抵消。',
        '俯仰总力矩接近零来自配平；刚性与弹性俯仰力矩分别见载荷表。当前线性升力面反馈的Fx增量为零，阻力列保留CBAERO压力阻力口径。','',
        '![展向扭转和位移](spanwise_twist_displacement.png)','',
        '![刚性、增量和合计](rigid_elastic_loads.png)','',
        '![两构型原生面元压力](cbaero_panel_pressures.png)','',
        '本轮结论对应攻角0°、两舵偏压力割线及当前结构自重状态。全表面刚性压力含机身；弹性气动反馈覆盖九个升力面，未包括机身弹性气动力和黏性阻力。','',
        '## 主要数据文件','',
        '- [原生面元压力与载荷](cbaero_panel_pressure_loads.csv)、[源构型区域合力矩](cbaero_region_resultants.csv)。',
        '- [气动力分解](aerodynamic_forces.csv)、[气动力系数](aerodynamic_coefficients.csv)、[配平状态](trim_state.csv)。',
        '- [展向变形与扭转](spanwise_aerodynamic_twist.csv)、[模态频率](modal_frequencies.csv)、[网格与容差比较](numerical_comparison.csv)。',
        '- [文件说明](文件说明.txt)、[计算摘要](analysis_summary.json)。','',
        '[MSC双配置方法与HA144IR/HA144IF示例](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2025.1_Aeroelastic_Analysis_User_Guide/raw/resource/enus/MSC_Nastran_2025.1_Aeroelastic_Analysis_User_Guide.pdf?save_local=true)。']
    write_result_text(root/'results_analysis/cbaero_hybrid_trim_report.md','\n'.join(lines)+'\n',encoding='utf-8')


def report_caero_control(root,mass,results,summary):
    import json
    final_name,final_aero,final=selected_result(results,summary)
    deformation=summary['cases'][final_name]['deformation']
    terms={r['variable']:r['increment_N_or_Nm'] for r in
           contributions(final,final_aero,summary['flight_condition']['q_pa']) if r['axis']=='Fz'}
    lines=['# MA37 CBAERO基准压力 + CAERO/ZONA51舵效与弹性反馈','',
        f'计算状态：**{summary["status"]}**；舵效模型：**CAERO_LINEAR_CONTROL**；舵限：**{final["elevator_limit_status"]}**。',
        f'气动网格：{summary["mesh_status"]}；求解容差：{summary["tolerance_status"]}。','',
        '## 工况与载荷组成','',
        f'- Ma=4、攻角0°、侧滑0°；数据库动压 {summary["flight_condition"]["q_pa"]:.8f} Pa，'
        f'同状态零Cp静压 {summary["flight_condition"]["p_inf_pa"]:.6f} Pa。',
        '- CBAERO仅使用MA_elev_0的全表面净压力，包含机身；MA_elev_20不参与本轮读取和配平。',
        '- 总气动力 = CBAERO零舵偏基准 + CAERO每弧度舵效×实际舵偏 + CAERO弹性增量。',
        '- 九个CAERO1/ZONA51升力面计算舵偏直接增量和结构变形反馈；不计机身弹性气动力及黏性剪切。',
        f'- 当前E₀结构自重 {mass["mass_kg"]:.6f} kg，质心BASIC坐标 {mass["cg_m"]} m；模型规模 {summary["model_size"]}。',
        f'- SOL103状态 {summary["modal"]["status"]}，复用已有原生结果：{summary["modal"].get("reused_native",False)}；六阶刚体及44阶弹性模态重新读取核对。',
        f'- AEROS参考面积 {summary["aeros_reference"]["area_m2"]:.8f} m²，弦长 {summary["aeros_reference"]["chord_m"]:.8f} m，展长 {summary["aeros_reference"]["span_m"]:.6f} m。','',
        '## CAERO舵效与原生连接','',
        '- 当前参与网格采用AEQR=0、±1°舵偏，以中心差分提取共同结构GRID上的每弧度原生PRG载荷；仅在启用29184网格时增加±0.5°核对。',
        '- 保留原AESURF的ELEV面元范围、铰链坐标及LDW设置。正舵偏按该坐标系右手规则定义，输入采用rad。',
        '- 原生载荷直接按GRID对应到FEM表面节点；核对非表面载荷、节点力矩及合力矩，未改变分布来凑合力。',
        '- F06舵角保留原始打印值及末位范围；直接增量由原生PRG减去基准节点载荷提取。前向重构同时考虑角度打印精度与既有3×10⁻⁶载荷评价尺度，覆盖外部矩阵单精度输入的舍入；不从载荷反推更高精度舵角。',
        '- 每档网格拥有独立的外部刚性数据库，AEFORCE/UXVEC中完整状态为F₀及F₀+Bδ；柔性配置通过AERCONFIG读取，弹性反馈保留在PERG。',
        '- 小算例检查零舵偏恢复基准、AEQR=0关闭弹性反馈，以及相同CAERO算子下内外配置的结果复现。','',
        '| box数 | dFz/dδ / N·rad⁻¹ | dMy/dδ / N·m·rad⁻¹ | 半步长相对差 |',
        '|---:|---:|---:|---:|']
    for count,info in summary['control_effect'].items():
        error=info['half_step_relative_error']
        lines.append(f'| {count} | {info["resultant_per_rad"][2]:.6f} | {info["resultant_per_rad"][4]:.6f} | '
                     f'{error if error is not None else "本档使用±1°"} |')
    lines+=['','## 纵向配平与载荷分解','',
        '固定攻角、俯仰速度和俯仰加速度，自由求解ELEV及URDD3；其余四方向沿用参考约束。载荷采用BASIC坐标，X朝尾、Z向上，力矩关于实际质心。',
        'BODY系数的X朝前、Z向下；WIND的CL向上为正。rigid列为同一舵偏下“CBAERO基准＋CAERO舵偏增量”。','',
        '| 算例 | 舵偏/° | 向上载荷因子 | 最大平移/mm |',
        '|---|---:|---:|---:|']
    for name,_,case in results:
        lines.append(f'| {name} | {case["elevator_deg"]:.7f} | {case["upward_load_factor"]:.8f} | '
                     f'{summary["cases"][name]["deformation"]["max_native_translation_m"]*1000:.6f} |')
    lines+=['',f'最终舵限状态 **{final["elevator_limit_status"]}**；距±30°边界余量 {final["elevator_margin_deg"]:.6f}°。'
            '保留实际无约束解，超限时不截断舵偏。采用CAERO线性舵效，无CBAERO两点插值权重。','',
        '| BASIC分量 | CBAERO基准 | CAERO舵偏增量 | 同舵偏刚性和 | CAERO弹性增量 | 总量 |',
        '|---|---:|---:|---:|---:|---:|']
    for i,axis in enumerate(AXES):
        values=[final['forces'][k][i] for k in ('cbaero_baseline','caero_control_increment','rigid','elastic_increment','total')]
        lines.append('| '+axis+(' / N' if i<3 else ' / N·m')+' | '+' | '.join(f'{v:.6f}' for v in values)+' |')
    lines+=['',f'最终相对方程残差 {final["final_relative_equation_residual"]}，迭代次数 {final["max_native_iterations"]}。'
        f'竖向平衡相对误差 {final["force_balance_relative_error"]:.3e}。',
        '向上载荷因子按总Fz/(mg)定义；原生URDD3参考Z轴向下，符号单列保留。俯仰总力矩接近零由纵向配平决定。','',
        '## 变形、贡献与数值比较','',
        f'原生最大平移 {1000*deformation["max_native_translation_m"]:.6f} mm；气动耦合节点去除拟合刚体运动后的最大残差 '
        f'{1000*deformation["max_coupled_rigid_fit_residual_m"]:.6f} mm。',
        f'原始弦线转角 {deformation["min_raw_chord_rotation_deg"]:.7f}～{deformation["max_raw_chord_rotation_deg"]:.7f}°；'
        f'左／右翼最大相对扭转 {deformation["left_max_relative_twist_deg"]:.7f}°／{deformation["right_max_relative_twist_deg"]:.7f}°。',
        f'竖向弹性增量贡献：截距 {terms.get("INTERCEPT",0.):+.6f} N，舵偏 {terms.get("ELEV",0.):+.6f} N，'
        f'垂向惯性 {terms.get("URDD3",0.):+.6f} N，合计 {final["forces"]["elastic_increment"][2]:+.6f} N。',
        f'当前线性模型的Fx舵偏直接增量为 {final["forces"]["caero_control_increment"][0]:+.6f} N，'
        f'弹性增量为 {final["forces"]["elastic_increment"][0]:+.6f} N；压力阻力按各项原生结果汇总。',
        '原生CAERO的dFx/dδ为0；直接载荷差中的毫牛级Fx余量来自外部矩阵单精度输入舍入，不解释为已分辨的阻力舵效。',
        '原始位移、翼面相对来流转角及扣除翼根运动后的扭转分别报告；结合贡献分解解释净弹性响应。',
        f'网格状态 {summary["mesh_status"]}，容差状态 {summary["tolerance_status"]}。网格比较同时包含舵效与弹性反馈离散，'
        '采用相关指标严格小于5%及既有近零绝对量规则；扭转和位移变化另见摘要中的绝对差。']
    reference=summary.get('reference_result_dir')
    path=Path(reference)/'results_analysis/analysis_summary.json' if reference else None
    if path and path.is_file():
        previous=json.loads(path.read_text(encoding='utf-8'))
        if (previous.get('status')=='PASS' and abs(previous['flight_condition']['q_pa']-summary['flight_condition']['q_pa'])<.01
                and final_name in previous.get('cases',{})):
            prior=previous['cases'][final_name]
            rows=[]
            for metric,unit,old,new in (
                ('elevator','deg',prior['elevator_deg'],final['elevator_deg']),
                ('upward_load_factor','1',prior['upward_load_factor'],final['upward_load_factor']),
                ('rigid_Fz','N',prior['forces']['rigid'][2],final['forces']['rigid'][2]),
                ('elastic_increment_Fz','N',prior['forces']['elastic_increment'][2],final['forces']['elastic_increment'][2]),
                ('total_Fz','N',prior['forces']['total'][2],final['forces']['total'][2]),
                ('max_translation','mm',prior['deformation']['max_native_translation_m']*1000,deformation['max_native_translation_m']*1000),
                ('left_max_relative_twist','deg',prior['deformation']['left_max_relative_twist_deg'],deformation['left_max_relative_twist_deg'])):
                rows.append(dict(metric=metric,unit=unit,cbaero_secant=old,caero_control=new,change=new-old))
            summary['previous_control_comparison']=rows
            write_csv(root/'results_analysis/control_source_comparison.csv',rows)
            lines+=['','## 与原两点差分舵效结果比较','','两种结果采用相同0°基准压力及结构，区别为舵效来源。','',
                    '| 指标 | 单位 | 原CBAERO差分 | 本轮CAERO |','|---|---|---:|---:|']
            lines+=['| '+r['metric']+' | '+r['unit']+f' | {r["cbaero_secant"]:.7g} | {r["caero_control"]:.7g} |' for r in rows]
    lines+=['','## 压力来源说明','',
        f'CBTPS使用NoMargins正常导出；来源状态保留 **{summary["source_warning"]}**。LOD与处理后的ADB逐项核对，'
        '扣除同工况零Cp静压后积分，仅计压力。',
        '原始CBAERO目录中的崩溃记录、CBTPS对部分负Cp的处理及原Pres与LOD积分差异保留在来源说明和对照表；不以本轮求解成功消除来源状态。','',
        '![展向扭转与位移](spanwise_twist_displacement.png)','',
        '![载荷分解](rigid_elastic_loads.png)','',
        '![零舵偏基准压力](cbaero_panel_pressures.png)','',
        '## 数据文件','',
        '- [舵效导数](caero_control_effectiveness.csv)：载荷导数N/rad或N·m/rad，系数导数1/rad。',
        '- [气动力分解](aerodynamic_forces.csv)、[系数分解](aerodynamic_coefficients.csv)、[配平变量](trim_state.csv)。',
        '- [展向扭转](spanwise_aerodynamic_twist.csv)、[模态表](modal_frequencies.csv)、[网格与容差比较](numerical_comparison.csv)。',
        '- [文件说明](文件说明.txt)、[计算摘要](analysis_summary.json)。']
    write_result_text(root/'results_analysis/cbaero_hybrid_trim_report.md','\n'.join(lines)+'\n',encoding='utf-8')
