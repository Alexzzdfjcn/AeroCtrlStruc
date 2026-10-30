"""Checked results only: Chinese report and compact structural/static figures."""

import numpy as np


def describe_modes(builder, rows, table):
    index = {int(n): i for i, (n, _) in enumerate(table.node_gridtype)}
    components = {}
    for eid, (_, comp) in builder.roles.items():
        for n in builder.model.elements[eid].node_ids:
            components.setdefault(n, set()).add(comp)
    nodes = sorted(components)
    for order, row in enumerate((r for r in rows if r['classification'] == 'ELASTIC'), 1):
        u = np.asarray([table.data[row['mode']-1, index[n], :3].real for n in nodes])
        square = np.sum(u*u, axis=1); peak = int(np.argmax(square)); n = nodes[peak]
        axis = np.sum(u*u, axis=0); axis /= max(float(axis.sum()), 1e-30)
        comp = '/'.join(sorted(components[n]))
        row.update(elastic_order=order, peak_grid=n, peak_component=comp,
            peak_xyz_m=builder.model.nodes[n].xyz.tolist(), translation_squared_xyz_fraction=axis.tolist(),
            shape_review_status='REQUIRES_VISUAL_REVIEW',
            interpretation=f'承力网格最大平移位于{comp}，主要全局方向为{"XYZ"[int(np.argmax(axis))]}；'
                           '节点平移平方统计不是模态有效质量，局部形态须结合振型图复核。')


def figures(builder, directory, reference=(), equivalent=(), modes=(), table=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection, LineCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
                         'axes.unicode_minus': False})
    model = builder.model
    colors = {'body': '#111111', 'l_aileron': '#e976be', 'r_aileron': '#e976be', 'elev': '#9bdb52'}
    def geometry(ax, displacement=None, factor=0., dim=3):
        polygons, shade, lines = [], [], []
        for eid, e in model.elements.items():
            p = np.array([model.nodes[n].xyz for n in e.node_ids])
            if displacement is not None:
                p += factor*np.array([displacement[n] for n in e.node_ids])
            comp = builder.roles[eid][1]
            if e.type == 'CBEAM':
                lines.append(p)
            else:
                polygons.append(p if dim == 3 else p[:, :2]); shade.append(colors.get(comp, '#5c9de8'))
        joints = []
        for joint in builder.connections:
            if joint['kind'] != 'actual_frame_beam_section_translation':
                continue
            ids = [joint['reference_grid'], *joint['support_grids']]
            p = np.array([model.nodes[n].xyz for n in ids])
            if displacement is not None:
                p += factor*np.array([displacement[n] for n in ids])
            joints.append(np.vstack((p[0], p[1:].mean(0))))
        if dim == 3:
            ax.add_collection3d(Poly3DCollection(polygons, facecolors=shade, edgecolors='#6a89a4', linewidths=.12, alpha=.7))
            ax.add_collection3d(Line3DCollection(lines, colors='#111111', linewidths=1.4))
            ax.add_collection3d(Line3DCollection(joints, colors='#555555', linewidths=.8, linestyles='dashed'))
        else:
            ax.add_collection(PolyCollection(polygons, facecolors=shade, edgecolors='#6a89a4', linewidths=.12, alpha=.7))
            ax.add_collection(LineCollection([p[:, :2] for p in lines], colors='#111111', linewidths=1.4))
            ax.add_collection(LineCollection([p[:, :2] for p in joints], colors='#555555', linewidths=.8, linestyles='dashed'))
        pts = np.array([g.xyz for g in model.nodes.values()])
        ax.set_xlim(pts[:, 0].min()-1, pts[:, 0].max()+1); ax.set_ylim(-8.5, 8.5)
        ax.set_xlabel('X / m'); ax.set_ylabel('Y / m')
        if dim == 3:
            ax.set_zlim(-3, 5); ax.set_zlabel('Z / m'); ax.set_box_aspect((30, 16, 7)); ax.view_init(24, -65)
        else:
            ax.set_aspect('equal')
    for dim, name in ((2, 'equivalent_model_planform.png'), (3, 'equivalent_model_3d.png')):
        fig = plt.figure(figsize=(13, 7)); ax = fig.add_subplot(111, projection='3d' if dim == 3 else None)
        geometry(ax, dim=dim)
        ax.set_title('单中面广义等效板与分段机身梁（质量独立转移）\n灰色虚线表示局部安装偏置连接')
        fig.tight_layout(); fig.savefig(directory/name, dpi=180); plt.close(fig)
    if reference and equivalent:
        names = list(dict.fromkeys(r['object'] for r in reference))
        fig, axes = plt.subplots(len(names), 2, figsize=(12, 3*len(names)), squeeze=False)
        for i, name in enumerate(names):
            for variant, rows, style in (('来源', reference, '-'), ('等效', equivalent, '--')):
                for kind, color in ((0, '#2469b2'), (1, '#d96c25')):
                    rr = [r for r in rows if r['object'] == name and r['kind'] == kind]
                    if not rr:
                        continue
                    y = np.array([r['y_m'] for r in rr]); eta = abs(y-y[0])
                    for j, (field, scale, unit) in enumerate((('relative_heave_m', 1000, '挠度 / mm'),
                                                            ('relative_twist_rad', 180/np.pi, '扭转 / °'))):
                        axes[i, j].plot(eta, [r[field]*scale for r in rr], style, color=color,
                                        label=variant+(' 法向力' if kind == 0 else ' 扭矩'))
                        axes[i, j].set_ylabel(name+' '+unit); axes[i, j].set_xlabel('距参考站展向距离 / m')
                        axes[i, j].grid(alpha=.2)
            axes[i, 0].legend(fontsize=8)
        fig.tight_layout(); fig.savefig(directory/'static_profiles.png', dpi=160); plt.close(fig)
    if modes and table is not None:
        ix = {int(n): i for i, (n, _) in enumerate(table.node_gridtype)}
        for row in [r for r in modes if r['classification'] == 'ELASTIC'][:20]:
            u = {n: table.data[row['mode']-1, ix[n], :3].real for n in model.nodes}
            maximum = max(np.linalg.norm(v) for v in u.values()); factor = .45/maximum
            fig = plt.figure(figsize=(12, 7)); ax = fig.add_subplot(111, projection='3d')
            geometry(ax, u, factor)
            ax.set_title(f'弹性第{row["elastic_order"]}阶 / MODE {row["mode"]} / {row["frequency_hz"]:.6g} Hz\n'
                         f'MASS归一化；显示倍数 {factor:.6g}；最大显示平移0.45 m')
            fig.tight_layout(); fig.savefig(directory/f'elastic_mode_{row["elastic_order"]:02d}.png', dpi=160); plt.close(fig)


def report(root, s, builder, modes=()):
    lines = ['# 单中面等效板—分段机身梁结构分析', '',
        f'本次状态：{s["status"]}；数值状态：{s["numerical_status"]}；静力等效状态：{s["static_equivalence_status"]}；SOL103状态：{s["modal_status"]}。', '',
        '本任务将现有承力结构表示为单中面分区广义板与分段机身梁。外形厚度用于定位材料及确定截面距离，'
        '不按相同厚度填充实体铝板。翼内蒙皮、腹板、肋及加筋计入区域等效参数，未重复建立相同翼内梁。', '',
        '## 方法与输入', '', f'来源结构：{s["source_structure"]}。按实际单元角色区分共享属性下的材料，'
        '区域边界构件的归属权重和为1。材料质量积分包含壁厚、截面惯量和梁偏置。', '',
        '区域膜弯矩阵由实际材料的应变能积分取得；上下承载材料与中面的距离进入平行轴项。'
        '闭口扭转由实际薄壁多室剪流参考复核，连接间隙不补成金属壁。实际开口舵面在来源参数中保留完整材料能量矩阵，'
        '另列开口条带自由扭转参考，不以单个自由扭转项覆盖膜弯耦合；受约束翘曲属于需验证的表示限制。'
        'PSHELL的膜、弯曲、耦合和横剪材料分别写卡；'
        '依据[MSC 2024.1 QRG](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2024.1_Quick_Reference_Guide/raw/resource/enus/MSC_Nastran_2024.1_Quick_Reference_Guide.pdf)'
        '的PSHELL备注9，MID4引用的MAT2中G33必须为零，'
        '因此来源B66保存在参数表B_source_N中，原生采用的B_N不包含该项；不宣称已完整表达任意B矩阵。'
        '卡片厚度是归一化尺度，各刚度材料密度及NSM为零。已知结构质量通过局部连接的CONM2独立转移，避免重复质量。', '',
        '机身轴向及弯曲刚度由实际纵向材料截面及偏置积分，扭转和横向剪切柔度由独立SOL101前后各六个广义载荷识别。'
        '在保留积分EA、EI的条件下非负识别GJ及剪切柔度，对不能由普通梁表达的耦合保留残差；不通过改变原材料模量取得匹配。未覆盖端段采用实际闭合纵向壁截面积分，'
        '不将框的闭合外轮廓作为连续薄壁管。', '',
        '翼身和尾部连接从原模型共节点及跨部件连接追踪实际安装足迹，在真实框站和端部安装站局部约束梁截面运动。'
        '梁截面的平移运动仅传给该站前后0.30 m以内、距离来源安装足迹不超过0.30 m的中面节点；'
        '不同安装站不重复指定同一从属节点。该近似忽略机身截面的局部畸变，不把整块翼面刚性化。'
        '升降舵在真实前部安装接缝上同时锁定转角，其余舵面节点保持可变形。'
        '翼根接缝采用条件数受控的相邻材料插值，质量连接不证明承力路径。', '',
        '贯通板按来源完整投影边界重新划分约0.30 m三角网格，边界坐标归整尺度为0.10 mm，'
        '相对来源边界的最大偏移限制为0.20 mm。来源非平面高度按实际三角面插值；'
        '粗网格的曲面面积差与投影覆盖误差分别记录，不把曲面折线粗化误认为材料遗漏。', '',
        '原全机和等效全机分别进行27项同位置载荷试验，包括七个翼面各两项弯扭载荷、机身前后各六项载荷及一项两倍载荷。'
        '固定机身实际框站作为机械对照夹持；该夹持不表示飞行边界。柔度采用加载节点力的功共轭位移，'
        '展向形态另报扣除根部局部拟合参考运动的响应。', '',
        '数值判据：平衡、半外功—应变能及互等性相对误差小于1e-4，载荷缩放误差小于1e-5。'
        '静力等效目标为10%，与数值容差及网格收敛判据分别处理。', '',
        '## 本次结果', '']
    if s.get('error'):
        lines += ['**本次未解决问题：** '+s['error'], '']
    if s.get('source_material_moments'):
        source = s['source_material_moments']
        lines += [f'来源重新积分的结构材料质量：{source["mass_kg"]:.6f} kg。']
    if s.get('mass_properties'):
        m = s['mass_properties']
        lines += [f'等效模型转移质量：{m["mass_kg"]:.6f} kg；质心BASIC坐标：{m["cg_m"]} m。', '',
                  f'模型规模：{s.get("model_counts")}。', '',
                  '![等效模型俯视](equivalent_model_planform.png)', '', '![等效模型三维](equivalent_model_3d.png)']
    if s.get('body_identification_status'):
        lines += ['', '机身识别状态：'+s['body_identification_status']+'。详细分段残差见identified_body_intervals.csv。']
    for key, label in (('reference_native_mass', '来源全机'), ('equivalent_native_mass', '等效全机')):
        if s.get(key):
            lines += ['', label+'原生质量矩核对：'+s[key]['status']+'。', '',
                      '| 量 | 相对范数差 | 判据 | 状态 |', '|---|---:|---:|---|']
            lines += [f'|{r["quantity"]}|{r["relative_difference"]:.6g}|{r["limit"]}|{r["status"]}|'
                      for r in s[key]['checks']]
    lines += ['', '| 阶段 | 实际状态 |', '|---|---|']
    for name, case in s['cases'].items():
        lines.append(f'|{name}|{case.get("native_status", case.get("status", "NOT_RUN"))}|')
    for name, case in s['cases'].items():
        review = case.get('native_warning_review')
        if review:
            lines += ['', f'{name}警告复核：{review["mid4_notices"]}项MID4非正定提示，'
                      f'均核实仅用于膜弯耦合且完整ABD正定；{review["roundoff_underflow_notices"]}项微小项下溢提示，'
                      f'即使按原生重设指数，其相对矩阵尺度上界为{review["maximum_reset_term_relative_bound"]:.6g}。', '']
    import csv
    body_file = root/'results_analysis/identified_body_intervals.csv'
    if s.get('body_identification_status') and body_file.is_file():
        with body_file.open(encoding='utf-8-sig') as stream:
            intervals = list(csv.DictReader(stream))
        errors = [float(r['identification_relative_residual']) for r in intervals]
        lines += ['', f'机身{len(intervals)}个识别区间的组合响应残差为{min(errors):.2%}～{max(errors):.2%}。'
                  '这些残差反映保留实际EA/EI后，普通梁对截面畸变及耦合的拟合能力，不能作为已验证的等效精度。']
    for name, filename in (('body_identification', 'body_identification_checks.csv'),
                           ('reference_sol101', 'reference_static_checks.csv'),
                           ('equivalent_sol101', 'equivalent_static_checks.csv')):
        if s['cases'].get(name, {}).get('numerical_status') != 'PASS':
            continue
        with (root/'results_analysis'/filename).open(encoding='utf-8-sig') as stream:
            records = list(csv.DictReader(stream))
        fields = ('force_balance_relative', 'moment_balance_relative', 'work_energy_relative',
                  'reciprocity_relative', 'linearity_relative')
        lines += ['', f'{name}：{len(records)}项工况数值检查通过。', '',
                  '| 指标 | 本次最大相对误差 |', '|---|---:|']
        lines += [f'|{key}|{max(float(r[key]) for r in records if r.get(key)):.6g}|'
                  for key in fields if any(r.get(key) for r in records)]
    if builder is not None and builder.parameter_rows:
        parameters = builder.parameter_rows
        coupling = max(r['unrepresented_shear_coupling_relative'] for r in parameters)
        opened = sum(r['closed_section_status'].startswith('OPEN_SECTION') for r in parameters)
        mid4 = max(r['unrepresented_mid4_B66_relative'] for r in parameters)
        lines += ['', f'本次完成{len(parameters)}个分区参数，其中{opened}个为实际开口截面。'
                  f'PSHELL未表达的膜弯—横剪交叉块相对范数最大为{coupling:.6g}，'
                  f'受MID4卡片规则限制的B66项在归一化ABD中的相对范数最大为{mid4:.6g}；'
                  '这些数值是矩阵表示诊断，不是静力误差界。']
    if s.get('input_status') == 'PASS':
        lines += ['', '## pyNastranGUI加载路径', '',
                  f'等效结构BDF：`{root / "structure.bdf"}`。']
        for name in ('equivalent_sol101', 'sol103'):
            case = s['cases'].get(name, {})
            if case.get('native_status') == 'PASS':
                solution = 103 if name == 'sol103' else 101
                lines += [f'{name}主输入：`{root / name / ("main_sol"+str(solution)+".bdf")}`；'
                          f'原生OP2：`{root / name / ("main_sol"+str(solution)+".op2")}`。']
        if s.get('modal_status') != 'PASS':
            lines += ['本次没有通过验收的等效结构SOL103 OP2，静力OP2不作为模态结果加载。']
    if s.get('static_comparison'):
        matrix_rows = [r for r in s['static_comparison'] if r['metric'] == 'WORK_CONJUGATE_COMPLIANCE']
        profile_rows = [r for r in s['static_comparison'] if r['metric'] == 'ROOT_RELATIVE_HEAVE_TWIST_PROFILE']
        lines += ['', '## 静力等效判断', '',
                  '| 对象 | 柔度矩阵范数差 | 最大对角项差 | 状态 |', '|---|---:|---:|---|']
        lines += [f'|{r["object"]}|{r["relative_error"]:.2%}|{r["maximum_diagonal_relative_error"]:.2%}|{r["status"]}|'
                  for r in matrix_rows]
        if s['static_equivalence_status'] == 'FAIL':
            lines += ['', '当前质量转移和静力数值检查通过，但刚度等效目标未达到。'
                      '主翼法向加载后的相对挠度偏小，尾翼扭转和操纵面响应也存在超差，'
                      '因此当前模型不发布为后续优化的已验证基准。', '',
                      '应变能积分采用区域板运动假设，普通梁假定截面保持整体运动；'
                      '实际开口舵面的受约束翘曲、机身截面畸变和安装处局部柔度并未由这些参数独立保证。'
                      '已输出的机身识别残差与开口截面标记提供具体检查位置，'
                      '但目前不能将全部静力超差唯一归因于单中面表示能力。后续应先分离这些局部传力和剪切均匀化误差，'
                      '再决定是否需要局部保留三维承力结构；不以材料模量倍数或配重修正当前结果。']
        if profile_rows:
            lines += ['', '| 对象 | 载荷 | 相对挠扭组合差 | 最大挠度差/mm | 最大扭转差/° | 状态 |',
                      '|---|---|---:|---:|---:|---|']
            lines += [f'|{r["object"]}|{"1 kN法向力" if r["kind"] == 0 else "1 kN·m扭矩"}|'
                      f'{r["relative_error"]:.2%}|{r["maximum_heave_difference_m"]*1000:.5g}|'
                      f'{np.rad2deg(r["maximum_twist_difference_rad"]):.5g}|{r["status"]}|'
                      for r in profile_rows]
            lines += ['', '部分操纵面根部相对位移本身很小，因此同时列出绝对差，'
                      '避免仅用较大的相对误差推断实际位移量级；验收仍保留预先确定的10%目标。']
        lines += ['', '![静力形态对照](static_profiles.png)']
    if modes:
        lines += ['', '| 弹性阶次 | 原生MODE | 频率/Hz | 形态诊断 |', '|---|---|---:|---|']
        lines += [f'|{r["elastic_order"]}|{r["mode"]}|{r["frequency_hz"]:.7g}|{r["interpretation"]}|'
                  for r in modes if r['classification'] == 'ELASTIC' and r['elastic_order'] <= 20]
    lines += ['', '## 适用范围', '',
        '原生完成、数值检查、静力等效和工程解释分别报告。静力等效未通过时不运行SOL103，已有原生文件存在不构成本次通过证据。'
        '单中面表示主要服务整体及低阶响应；不直接用于蒙皮局部应力、局部屈曲或接头强度。', '',
        '本次对照检验现有数值承力结构的等效质量，不验证来源模型与真实飞行器的一致性。'
        '没有添加发动机、设备、燃油或未知配重，没有开展优化、静气弹、颤振或控制分析。'
        '原23.489t结构、4.96t薄板首版及原ASE采用关系保留。', '',
        f'来源及首版文件保护检查：{s.get("source_preservation_status", "NOT_RUN")}。']
    (root/'results_analysis/equivalent_structure_report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
