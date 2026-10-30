"""Independent flange-only connection revision of the protected 3-D model."""

import json
from types import SimpleNamespace

import numpy as np
from pyNastran.bdf.bdf import read_bdf

from Nastran.beam_plate_concept import read_modes, write_csv
from Nastran.beam_plate_geometry import require
from Nastran.beam_plate_physical import modal_energy, validate_mode_table, plain
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.pynastran_adapter import write_case_control_deck
from Nastran.runner import run_nastran
from Nastran.shell_thickness_revision import fresh_native
from Nastran.skin_flange_revision import load_roles, revise_connections, protected_structure
from Nastran.skinless_model import relative_motion_audit, validate_dependencies
from Nastran.structure_sections import _model_mass


def settings(config):
    opts=config.skin_flange_connection_revision
    root=config.output_dir_path.resolve();source=(config.base_dir/opts['source_result_dir']).resolve()
    require(root.name=='MA37_skin_flange_connection_sol103' and root.parent==source.parent and root!=source,
            'Use the fixed independent flange-connection output directory.')
    require(config.unit_system=='SI' and not config.active_mass_case,
            'Use SI and the source structural self-weight without extra mass.')
    require(opts.get('normal_modes')==50 and opts.get('modal_shift_scale_hz')==8.,'Keep 50 MASS modes / SHFSCL=8.')
    require('sysfield=mapio=no,report=yes,timing=yes' in config.nastran_command_args,'Preserve mapio/report/timing.')
    return dict(opts,root=root,source=source)


def prepare(config):
    opts=settings(config);root=opts['root'];source=opts['source']
    original=read_bdf(source/'structure.bdf',xref=False,debug=False)
    require(not any((original.masses,original.spcs,original.mpcs,original.loads)),
            'Expected source material self-weight structure without trim/load/mass cards.')
    roles=load_roles(source/'results_analysis/revised_element_roles.csv')
    model,connections,checks=revise_connections(original,roles)
    validate_dependencies(model)
    checks['relative_component_motion']=relative_motion_audit(model)
    require(checks['relative_component_motion']['status']=='PASS','Unconstrained component relative motion remains.')
    expected=_model_mass(original)
    root.mkdir(parents=True,exist_ok=True);directory=root/'sol103';directory.mkdir(exist_ok=True)
    with preserve_identical_inputs([root/'structure.bdf',directory/'main_sol103.bdf']):
        model.write_bdf(str(root/'structure.bdf'),size=16)
        write_case_control_deck(directory/'main_sol103.bdf',103,'MA37 3D local skin flange connections free free',[],
            ['ECHO=NONE','RESVEC=NO','SUBCASE 1','METHOD=1','DISPLACEMENT(PLOT)=ALL',
             'ESE(PLOT,THRESH=0.0)=ALL'],
            ['PARAM,POST,-1','PARAM,GRDPNT,0','PARAM,COUPMASS,1','PARAM,XFLAG,16384',
             'EIGRL,1,,,50,,,8.,MASS',"INCLUDE '../structure.bdf'"])
    checked=read_bdf(root/'structure.bdf',punch=True,xref=False,debug=False)
    checks['protected_structure']=protected_structure(original,checked)
    validate_dependencies(checked)
    actual=_model_mass(checked)
    require(all(np.allclose(actual[k],expected[k],rtol=1e-10,atol=1e-8)
                for k in ('mass_kg','cg_m','inertia_cg_kg_m2')),'Source mass moments changed during revision/writeback.')
    return opts,checked,roles,connections,checks,actual


def describe_modes(model,roles,rows,table):
    owners={n:set() for n in model.nodes}
    for eid,e in model.elements.items():
        for n in e.node_ids:owners[n].update(roles[eid][1])
    elastic=0
    for i,row in enumerate(rows):
        row['variant']='skin_flange_connection_revision'
        if row['classification']!='ELASTIC':continue
        elastic+=1;u=np.asarray(table.data[i,:,:3],dtype=float);amp=np.linalg.norm(u,axis=1)
        peak=int(np.argmax(amp));n=int(table.node_gridtype[peak,0]);fractions=np.sum(u*u,axis=0);fractions/=fractions.sum()
        row.update(elastic_order=elastic,peak_grid=n,peak_components=sorted(owners[n]),
            translation_squared_xyz_fraction=fractions.tolist(),
            active_grid_fraction=float(np.mean(amp>.2*amp.max())),
            peak_xyz_m=model.nodes[n].xyz.tolist(),
            interpretation=f'峰值位于{"/".join(sorted(owners[n]))}；以BASIC {"XYZ"[int(np.argmax(fractions))]}向平移为主。')
        if row['active_grid_fraction']<.01 and fractions[0]>.98 and owners[n]=={'fuselage'}:
            row['interpretation']=f'机身X={model.nodes[n].xyz[0]:.5g} m壳面局部X向弯曲/鼓动；'+row['interpretation']
        elif fractions[2]>.95 and row['active_grid_fraction']>.1 and any('wing' in c for c in owners[n]):
            left=[u[k,2] for k,(nid,_) in enumerate(table.node_gridtype) if model.nodes[int(nid)].xyz[1]<-6.]
            right=[u[k,2] for k,(nid,_) in enumerate(table.node_gridtype) if model.nodes[int(nid)].xyz[1]>6.]
            phase='同相' if np.mean(left)*np.mean(right)>0 else '反相'
            row['interpretation']=f'左右主翼{phase}面外弯曲耦合；'+row['interpretation']
        elif any('tail' in c for c in owners[n]) and row['active_grid_fraction']>.05:
            row['interpretation']='尾翼面外运动与机身后段耦合；'+row['interpretation']
        elif row['active_grid_fraction']<.01 and any('wing' in c for c in owners[n]):
            row['interpretation']='翼面局部壳面振动；'+row['interpretation']


def draw(model,roles,analysis,rows=(),table=None,connections=()):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    plt.rcParams['font.sans-serif']=['Microsoft YaHei'];plt.rcParams['axes.unicode_minus']=False
    edges=set()
    for eid,e in model.elements.items():
        if roles[eid][0]=='skin_shell':
            ns=e.node_ids;edges.update(tuple(sorted((a,b))) for a,b in zip(ns,ns[1:]+ns[:1]))
    # Keep every skin edge in mode pictures: sparse sampling can hide a
    # physically local skin mode on the inherited aerodynamic triangulation.
    edges=sorted(edges)
    xyz=np.array([[model.nodes[n].xyz for n in pair] for pair in edges]);lo=xyz.reshape(-1,3).min(0);hi=xyz.reshape(-1,3).max(0)
    fig,ax=plt.subplots(figsize=(12,6));ax.add_collection(LineCollection(xyz[:,:,:2],linewidths=.3,colors='#287bba'))
    ax.set(xlim=(lo[0]-.5,hi[0]+.5),ylim=(lo[1]-.5,hi[1]+.5),aspect='equal',xlabel='X / m',ylabel='Y / m',title='保留原蒙皮网格的三维壳梁结构：俯视')
    fig.tight_layout();fig.savefig(analysis/'model_planform.png',dpi=150);plt.close(fig)
    internal=[]
    for eid,e in model.elements.items():
        if roles[eid][0]=='skin_shell':continue
        ns=e.node_ids;pairs=[ns] if len(ns)==2 else list(zip(ns,ns[1:]+ns[:1]))
        internal.extend([[model.nodes[n].xyz for n in pair] for pair in pairs])
    fig=plt.figure(figsize=(12,7));ax=fig.add_subplot(111,projection='3d')
    ax.add_collection3d(Line3DCollection(xyz[::3],colors='#91b7cd',linewidths=.18,alpha=.2))
    ax.add_collection3d(Line3DCollection(internal[::max(1,len(internal)//12000)],colors='#ab5f2d',linewidths=.35,alpha=.7))
    ax.set(xlim=(lo[0],hi[0]),ylim=(lo[1],hi[1]),zlim=(lo[2],hi[2]),xlabel='X / m',ylabel='Y / m',zlabel='Z / m')
    ax.set_box_aspect(np.maximum(hi-lo,1));ax.view_init(25,-65)
    ax.set_title('三维蒙皮壳＋内部腹板、翼肋和梁（仅图形抽样，计算保留全部单元）')
    fig.tight_layout();fig.savefig(analysis/'model_3d.png',dpi=150);plt.close(fig)
    active=[r for r in connections if r['action']!='REMOVED']
    if active:
        choices=[]
        for component in ('l_wing','r_wing','l_tail'):
            group=[r for r in active if component in r['components']]
            if group:choices.append((component,sorted(group,key=lambda r:r['gap_m'])[len(group)//2]))
        body=[r for r in active if r['interface']=='body_outer_frame_edge']
        if body:choices.append(('机身最大继承偏置',max(body,key=lambda r:r['gap_m'])))
        fig=plt.figure(figsize=(12,9))
        for index,(label,r) in enumerate(choices,1):
            ax=fig.add_subplot(2,2,index,projection='3d');ref=model.nodes[r['reference_grid']].xyz
            supports=np.array([model.nodes[n].xyz for n in r['independent_grids']])
            ax.plot(*np.vstack((supports,supports[0])).T,color='#287bba');ax.scatter(*supports.T,color='#287bba',s=25)
            for p in supports:ax.plot(*np.array([ref,p]).T,color='#c43b3b')
            ax.scatter(*ref,color='#c43b3b',s=35);points=np.vstack((supports,ref));low=points.min(0);high=points.max(0)
            center=(low+high)/2;span=max(np.ptp(points,axis=0).max(),.05)*.65
            ax.set(xlim=(center[0]-span,center[0]+span),ylim=(center[1]-span,center[1]+span),
                zlim=(center[2]-span,center[2]+span),xlabel='X / m',ylabel='Y / m',zlabel='Z / m')
            ax.set_title(f'{label}：REF {r["reference_grid"]}\n单个三角形3点，偏置{r["gap_m"]:.4g} m')
        fig.suptitle('局部RBE3：红色缘条/外缘参考点，蓝色原蒙皮三角形；REFC=123456，Ci=123')
        fig.tight_layout();fig.savefig(analysis/'local_skin_interfaces.png',dpi=150);plt.close(fig)
    if table is None:return
    indices={int(n):i for i,(n,kind) in enumerate(table.node_gridtype)}
    idx=np.array([[indices[n] for n in pair] for pair in edges]);mode_ids=list(map(int,table.modes))
    shown=[r for r in rows if r['classification']=='ELASTIC'][:20]
    overview,axs=plt.subplots(5,4,figsize=(16,13),layout='constrained')
    for ax,row in zip(axs.flat,shown):
        u=np.asarray(table.data[mode_ids.index(row['mode']),:,:3],dtype=float);peak=np.linalg.norm(u,axis=1).max();factor=.6/peak
        direction=int(np.argmax(np.sum(u*u,axis=0)))
        colors=u[idx,direction].mean(1)/peak
        peak_i=int(np.argmax(np.linalg.norm(u,axis=1)));n=int(table.node_gridtype[peak_i,0]);point=model.nodes[n].xyz
        if direction==0 and row['active_grid_fraction']<.01:
            selected=np.max(abs(xyz[:,:,0]-point[0]),axis=1)<1e-5
            view=xyz[selected][:,:,1:];vlow=view.reshape(-1,2).min(0);vhigh=view.reshape(-1,2).max(0)
            ax.add_collection(LineCollection(view,array=colors[selected],cmap='coolwarm',clim=(-1,1),linewidths=.7))
            ax.set(xlim=(vlow[0]-.1,vhigh[0]+.1),ylim=(vlow[1]-.1,vhigh[1]+.1),aspect='equal',xlabel='Y / m',ylabel='Z / m')
            label=f'局部YZ面 @ X={point[0]:.3g}'
        else:
            ax.add_collection(LineCollection(xyz[:,:,:2],array=colors,cmap='coolwarm',clim=(-1,1),linewidths=.5))
            ax.scatter(*point[:2],s=6,color='black')
            ax.set(xlim=(lo[0]-.3,hi[0]+.3),ylim=(lo[1]-.3,hi[1]+.3),aspect='equal');label='全机XY面'
        ax.set_title(f'E{row["elastic_order"]} / M{row["mode"]}: {row["frequency_hz"]:.5g} Hz / {"XYZ"[direction]}\n{label}',fontsize=9)
        ax.tick_params(labelsize=7)
        fig=plt.figure(figsize=(12,7));a=fig.add_subplot(111,projection='3d')
        a.add_collection3d(Line3DCollection(xyz,colors='#aaaaaa',linewidths=.2,alpha=.25))
        lines=Line3DCollection(xyz+factor*u[idx],array=colors,cmap='coolwarm',clim=(-1,1),linewidths=.45)
        a.add_collection3d(lines)
        a.scatter(*(model.nodes[n].xyz+factor*u[peak_i]),s=20,color='black')
        a.set(xlim=(lo[0]-1,hi[0]+1),ylim=(lo[1]-1,hi[1]+1),zlim=(lo[2]-1,hi[2]+1),
            xlabel='X / m',ylabel='Y / m',zlabel='Z / m');a.set_box_aspect(np.maximum(hi-lo,1));a.view_init(24,-65)
        a.set_title(f'三维壳梁：弹性第{row["elastic_order"]}阶，原生MODE {row["mode"]}，{row["frequency_hz"]:.7g} Hz\n'
            f'MASS振型×{factor:.5g}显示（峰值0.6 m），非实际振动幅值')
        fig.colorbar(lines,ax=a,shrink=.6,label=f'BASIC {"XYZ"[direction]}位移 / 本阶最大三维平移')
        name=f'elastic_mode_{row["elastic_order"]:02d}.png';fig.savefig(analysis/name,dpi=140);plt.close(fig)
        row.update(image=name,display_factor=float(factor))
    overview.suptitle('前20阶弹性模态：各阶主要平移方向分布（见子图X/Y/Z）；颜色范围−1至1，非实际幅值')
    overview.savefig(analysis/'modal_overview.png',dpi=150);plt.close(overview)


def publish(root,summary,model=None,roles=None,connections=(),rows=(),table=None,energy=()):
    analysis=root/'results_analysis';analysis.mkdir(parents=True,exist_ok=True)
    for name,values in (('skin_connections.csv',connections),('modal_frequencies.csv',rows),('modal_strain_energy.csv',energy)):
        if not values:(analysis/name).unlink(missing_ok=True)
    if table is None:
        for p in [analysis/'modal_overview.png',*analysis.glob('elastic_mode_*.png')]:p.unlink(missing_ok=True)
    if model is not None:draw(model,roles,analysis,rows,table,connections)
    write_csv(analysis/'skin_connections.csv',connections);write_csv(analysis/'modal_frequencies.csv',rows)
    write_csv(analysis/'modal_strain_energy.csv',energy)
    text=['# 三维蒙皮壳梁结构的局部缘条连接修订与自由模态','',
        f'本次状态：{summary["status"]}；原生：{summary["native_status"]}；数值：{summary["numerical_status"]}；工程解释：{summary["engineering_status"]}。','',
        '本模型继承内部板修订版三维承力蒙皮、腹板、翼肋和梁；蒙皮GRID、三角形拓扑、材料、板厚、梁截面与偏置保持不变。'
        '本次仅修订直接连接蒙皮的RBE3，内部结构之间的原连接保留；未采用简化模型的90 t质量假设。','',
        '依据真实拓扑边界和厚度列筛选翼梁、翼肋上下缘条，机身仅取外框、纵梁及隔框最外闭合轮廓，排除腹板内部、隔框内孔及中面贯通板。'
        '翼面沿来源BASIC Z厚度列投影到本翼面同侧最近相交的原三角形；与机身共用节点标签时也不以机身蒙皮代替缺失的尾翼上下皮。边界只容许10 μm面内坐标精度误差。'
        '机身外框和纵梁先检查截面方向有皮覆盖，再取单个局部最近机身三角形，包含与实际尾端框邻近的封板。每条连接使用3个非共线节点，等权、Ci=123、REFC=123456。'
        '原内部网格存在内缩和直线化，保留实际偏置，不将其视为额外材料；RBE3不改变蒙皮支持点之间的独立性，但局部离散耦合仍不等于接头真实性已验证。','',
        'SOL103采用SI、自由—自由、无外载、无预应力、无SPC/配平约束，Lanczos提取50阶MASS模态，V1/V2空，SHFSCL=8 Hz，MSC默认求解容差。'
        '以物理刚体拟合、六维运动秩及频谱间隔识别刚体，不截去原生近零正负特征值。','']
    if summary.get('error'):text+=['本次具体问题：'+summary['error'],'']
    if summary.get('mass_properties'):
        m=summary['mass_properties'];c=summary['connections']
        text+=[f'材料积分质量为{m["mass_kg"]:.9f} kg，质心BASIC坐标为{m["cg_m"]} m。',
            f'连接处理：{c["actions"]}；保留内部连接{c["retained_internal_connections"]}条；最大局部偏置{c["maximum_gap_m"]:.6g} m。'
            '较大偏置来自继承网格的几何近似，后续实际接头评估仍须单独核查。',
            f'组件运动检查：{c["relative_component_motion"]}。','']
    if rows:
        elastic=[r for r in rows if r['classification']=='ELASTIC']
        text+=[f'原生读取50阶，其中6阶刚体、44阶弹性，弹性频率为{elastic[0]["frequency_hz"]:.7g}～{elastic[-1]["frequency_hz"]:.7g} Hz。',
            '各阶描述依据位移分布及原生构件应变能；不以旧频率作为通过门槛，不生成MAC对比。','',
            '|弹性阶次|原生MODE|Hz|位移与能量解释|','|---|---|---:|---|']
        text += [f'|{r["elastic_order"]}|{r["mode"]}|{r["frequency_hz"]:.7g}|{r["interpretation"]}|' for r in elastic[:20]]
        text+=['','![前20阶模态](modal_overview.png)','']
        checks=summary['modal']['mass_checks'];text+=['质量、质心及完整惯量与原生GRDPNT的相对差依次为'+
            '、'.join(f'{r["relative_difference"]:.6g}' for r in checks)+'，均小于1e-3。',
            '六阶刚体最大物理拟合残差为'+f'{max(r["rigid_fit_residual"] for r in rows if r["classification"]=="RIGID_BODY"):.6g}'+'；'
            f'刚体／弹性频率比为{summary["modal"]["modal_check"]["rigid_to_elastic_frequency_ratio"]:.6g}。',
            '44阶弹性模态的原生材料单元应变能完整，ΣE与λ/2最大相对差为'+
            f'{max(r["strain_energy_relative_error"] for r in elastic):.6g}。','']
        if summary.get('shape_review'):
            text+=[summary['shape_review']['conclusion'],'']
    text+=['![结构俯视](model_planform.png)','','![三维结构](model_3d.png)','','![局部连接](local_skin_interfaces.png)','',
        '本轮结论仅用于当前三维数值结构和连接的模态诊断。未开展SOL101、配平、颤振、优化或接头强度验证；历史静气弹及颤振结果不随本版结构自动更新。']
    (analysis/'skin_flange_modal_report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (analysis/'analysis_summary.json').write_text(json.dumps(plain(summary),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    (analysis/'文件说明.txt').write_text('analysis_summary.json：本次准备、原生、数值和工程状态。\n'
        'skin_connections.csv：更换、新增和移除的蒙皮连接，含节点、蒙皮三角形、m单位偏置、秩与刚体误差。\n'
        'modal_frequencies.csv：全部原生模态、Hz频率、刚体识别、位移和应变能说明。modal_strain_energy.csv：构件分组应变能及λ/2核验。\n'
        'model_planform.png、model_3d.png、local_skin_interfaces.png：原网格、内部结构及单三角形连接示例。\n'
        'modal_overview.png、elastic_mode_*.png：前20阶弹性振型，颜色取各阶主要平移方向，图中注明显示倍数。\n'
        'skin_flange_modal_report.md：本轮中文方法、结果和适用范围。\n',encoding='utf-8')
    (root/'任务说明.txt').write_text(f'最终任务：MA37_skin_flange_connection_sol103；算例sol103；原三维蒙皮网格；50阶MASS、SHFSCL=8、MSC默认容差。\n'
        f'状态：{summary["status"]}；报告：results_analysis/skin_flange_modal_report.md。\n'
        f'来源：{summary["source"]} → 继承三维结构并仅修订蒙皮连接；来源模态不复用。\n'
        '入口skin_flange_connection_revision；无--run仅准备，--run才执行SOL103。\n'
        'root/structure.bdf是唯一公共结构；sol103/main_sol103.bdf通过../structure.bdf引用；sol103内为本轮原生结果。results_analysis为表图和报告。\n'
        f'GUI BDF：{root/"sol103/main_sol103.bdf"}\nGUI OP2：{root/"sol103/main_sol103.op2"}\n'
        '此前三版简化模型、原23.489 t结构及其静气弹/颤振成果保持原状，本次未参与求解。\n',encoding='utf-8')


def run_revision(config,*,run_requested=False):
    opts=settings(config);root=opts['root'];source=opts['source']
    protected={p:(p.stat().st_size,p.stat().st_mtime_ns) for p in (source/'structure.bdf',source/'results_analysis/revised_element_roles.csv')}
    summary=dict(status='PREPARING',native_status='NOT_RUN',numerical_status='NOT_RUN',engineering_status='NOT_REVIEWED',
        source=str(source/'structure.bdf'),run_requested=run_requested,solver_calls=0,final_case='sol103',
        final_directory=str(root/'sol103'),mass_basis='SOURCE_3D_STRUCTURAL_SELF_WEIGHT',
        gui=dict(bdf=str(root/'sol103/main_sol103.bdf'),op2=str(root/'sol103/main_sol103.op2')),
        normal_modes=50,normalization='MASS',modal_shift_scale_hz=8.,adoption_status='STRUCTURAL_CONNECTION_REVISION_ONLY')
    model=None;roles=None;connections=[];rows=[];table=None;energy=[]
    analysis=root/'results_analysis';analysis.mkdir(parents=True,exist_ok=True)
    prior_path=analysis/'analysis_summary.json'
    prior=json.loads(prior_path.read_text(encoding='utf-8')) if prior_path.is_file() else {}
    prior_path.write_text(json.dumps(plain(summary),ensure_ascii=False,indent=2),encoding='utf-8')
    try:
        opts,model,roles,connections,checks,mass=prepare(config)
        summary.update(input_status='PASS',connections=checks,mass_properties=mass)
        prior_path.write_text(json.dumps(plain(summary),ensure_ascii=False,indent=2),encoding='utf-8')
        if run_requested:
            directory=root/'sol103';inputs=[root/'structure.bdf',directory/'main_sol103.bdf'];reused=False
            builder=SimpleNamespace(model=model,roles={eid:(r,'/'.join(c)) for eid,(r,c) in roles.items()})
            if fresh_native(directory,103,inputs):
                try:
                    modal,rows,table=read_modes(model,directory,mass);validate_mode_table(rows,table)
                    energy=modal_energy(builder,directory,rows)
                    reused=modal['status']=='PASS'
                except (ValueError,RuntimeError):pass
            if not reused:
                summary['solver_calls']+=1
                result=run_nastran(directory,config,bdf_filename='main_sol103.bdf')
                require(result.returncode==0 and not result.has_fatal and not result.timed_out,'Native SOL103 failed.')
                summary['native_status']='NORMAL_END_PENDING_VALIDATION'
                require(fresh_native(directory,103,inputs),'Native outputs predate the revised inputs.')
                modal,rows,table=read_modes(model,directory,mass);validate_mode_table(rows,table)
                summary['elapsed_seconds']=result.elapsed_seconds
            summary.update(native_status='PASS',modal=modal,numerical_status=modal['status'],reused_native=reused)
            summary['mass_properties']['native_grdpnt_status']='PASS'
            for check in modal['mass_checks']:check['variant']='skin_flange_connection_revision'
            describe_modes(model,roles,rows,table)
            if not reused:energy=modal_energy(builder,directory,rows)
            for row in rows:
                if row['classification']=='ELASTIC':
                    top=row['component_energy'][0]
                    row['interpretation']+=f' 最大应变能分组为{top["component"]}/{top["role"]}（{100*top["fraction"]:.1f}%）。'
            summary.update(status='PASS' if modal['status']=='PASS' else 'FAIL',engineering_status='MODE_SHAPES_REQUIRE_REVIEW')
            if reused and prior.get('shape_review',{}).get('status')=='VISUAL_REVIEWED':
                summary.update(shape_review=prior['shape_review'],engineering_status=prior['engineering_status'])
        else:summary['status']='PREPARED_NOT_RUN'
    except Exception as exc:
        summary.update(status='FAIL',error=str(exc))
        if summary['native_status']=='NORMAL_END_PENDING_VALIDATION':summary.update(native_status='NORMAL_END_WITH_FAILED_VALIDATION',numerical_status='FAIL')
        elif summary['native_status']=='PASS':summary['numerical_status']='FAIL'
        elif summary['solver_calls'] and summary['native_status']=='NOT_RUN':summary['native_status']='FAIL'
        if summary.get('input_status')!='PASS':summary['input_status']='FAIL'
        print('Skin flange SOL103 failed: '+str(exc),flush=True)
    finally:
        summary['source_preservation_status']='PASS' if all(p.is_file() and (p.stat().st_size,p.stat().st_mtime_ns)==v for p,v in protected.items()) else 'FAIL'
        if summary['source_preservation_status']!='PASS':summary.update(status='FAIL',numerical_status='FAIL',error='Protected source changed.')
        publish(root,summary,model,roles,connections,rows,table,energy)
    return summary
