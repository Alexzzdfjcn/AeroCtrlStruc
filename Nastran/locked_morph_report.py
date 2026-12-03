"""Regenerate the locked-pair result tables and concise Chinese analysis report."""
import csv,json
from pathlib import Path
from Nastran.beam_plate_concept import write_csv


def load(path):return json.loads(path.read_text(encoding='utf-8'))


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_report(root):
    root=Path(root).resolve();analysis=root/'results_analysis';state=load(analysis/'analysis_summary.json')
    cases={name:load(root/name/'results_analysis/analysis_summary.json') for name in ('reference_0','mapped_23')}
    names={'reference_0':'0号参考构型','mapped_23':'23号映射构型'};summary=[];stiffness=[]
    for name,c in cases.items():
        p=c['expected_mass_properties'];selection=c['modal_basis_selection']
        summary.append(dict(case=name,mass_kg=p['mass_kg'],cg_x_m=p['cg_m'][0],cg_y_m=p['cg_m'][1],cg_z_m=p['cg_m'][2],
            first_elastic_frequency_hz=c['first_ten'][0]['frequency_hz'],symmetric_native_modes=selection['symmetric_modes'],
            antisymmetric_native_modes=selection['antisymmetric_modes'],modal_status=selection['status'],stiffness_status=c['stiffness']['status']))
        values=rows(root/name/'results_analysis/stiffness_summary.csv')
        for b in values:
            if float(b['factor'])!=1 or b['kind']!='vertical':continue
            t=next(r for r in values if r['side']==b['side'] and r['kind']=='torsion' and float(r['factor'])==1)
            stiffness.append(dict(case=name,component=b['side'],vertical_tip_z_mm=float(b['tip_displacement_z_m'])*1000,
                vertical_root_relative_z_mm=float(b['root_relative_tip_z_m'])*1000,
                torsion_span_rotation_mrad=float(t['tip_span_rotation_rad'])*1000,
                torsion_root_relative_mrad=float(t['root_relative_span_rotation_rad'])*1000,
                C_FF_m_per_N=float(b['C_FF_m_per_N']),C_TT_rad_per_Nm=float(b['C_TT_rad_per_Nm'])))
    write_csv(analysis/'dual_configuration_summary.csv',summary);write_csv(analysis/'stiffness_comparison.csv',stiffness)
    control=state['mass_representation_control']['comparison'];geom=load(root/'reference_0/results_analysis/generated_structure_check.json')
    lines=['# 0/23双构型锁定结构硬件映射、质量与刚度核验','',f"当前状态：{state['status']}。仅评价各构型锁定后的性能。",'',
        '## 共同硬件与质量口径','',
        '以当前通用规则生成的0号结构为参考，23号只变换该结构的材料节点和梁截面方向，保留GRID/EID/PID、单元连通、锁定连接以及材料与截面卡。参考尾板、封板采用0.10 m局部细分。源机身框两个穿出凹形蒙皮的节点局部内移，最大29.761 mm；两构型共同继承该修正。原BG_test及既有静弹、颤振、ASE成果保持原采用关系。','',
        f"共同模型含{geom['grid_count']:,}个GRID、{geom['material_element_counts']['CTRIA3']:,}个CTRIA3、{geom['material_element_counts']['CBEAM']:,}个CBEAM和{geom['rbe3_count']:,}个RBE3。两构型厚度、E/G、泊松比、梁面积/惯性矩/扭转常数及连接拓扑相同。",'',
        f"实际Sculptor控制体复现0→23外形的最大误差为{state['sculptor_surface_check']['maximum_error_m']:.6e} m，映射最小雅可比行列式为{state['mapping']['minimum_jacobian_determinant']:.8f}。HL按原VOL的毫米平移定义读取。该场表示几何构型，内部结构按无预应力锁定等效模型处理。",'',
        '逐材料单元固定0号参考质量，并在当前单元上以正NSM(ELEMENT)分配；求解MAT1的RHO置零以避免重复计入，物理密度仍为2700 kg/m³。零平移质量CONM2保留壳厚和梁截面的内禀惯量。这些量属于原材料质量，不是附加设备或79 t预算。MSC规定NSM集合需由Case Control选取；本模型使用NSM=19103。[MSC NSML1/NSM选择规则](https://documentation-be.hexagon.com/bundle/MSC_Nastran_2022.1_Quick_Reference_Guide/raw/resource/enus/MSC_Nastran_2022.1_Quick_Reference_Guide.pdf)。','',
        '| 构型 | 结构材料质量/kg | 质心X/m | 质心Y/m | 质心Z/m |','|---|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {names[r['case']]} | {r['mass_kg']:.9f} | {r['cg_x_m']:.9f} | {r['cg_y_m']:.9f} | {r['cg_z_m']:.9f} |")
    lines+=['','质量及对应材料分区质量跨构型保持；质心和惯量随材料位置改变。该质量仅为本结构材料自重。逐单元质量、节点内禀惯量和原生质量矩均单独核对。','',
        '## 原生模态与质量表示对照','',
        '两构型均使用自由—自由SOL103、50阶MASS、16 GB及8线程，无气动、配平或热预应力。六个物理刚体由刚体拟合、六维运动秩及谱间隔共同识别，保留实际近零正负特征值。前20阶弹性振型用于诊断；局部筛选结合位移活动范围、尾封闭组件及尾贯通板应变能，并进行图形复核。','',
        '| 构型 | 前10阶频率范围/Hz | 前5S原生编号 | 前5A原生编号 | 局部候选/5S5A |','|---|---:|---|---|---|']
    for name,c in cases.items():
        first=c['first_ten'];s=c['modal_basis_selection'];lines.append(f"| {names[name]} | {first[0]['frequency_hz']:.6f}–{first[-1]['frequency_hz']:.6f} | {s['symmetric_modes']} | {s['antisymmetric_modes']} | {s['first_ten_local_modes']} / {s['status']} |")
    lines+=['',f"同几何普通密度对照中，前20阶最大频率差{100*control['maximum_first_twenty_frequency_relative_error']:.6f}%，单位蒙皮平移形态最大差{100*control['maximum_first_twenty_unit_skin_shape_difference']:.6f}%，惯量张量相对差{100*control['inertia_tensor_relative_difference']:.6f}%；质量与质心一致。各项差值为本算例质量表示对照，不作为一般求解误差界。",'',
        'CONM2的4312提示对应附加截面惯量的半正定方向，9994对应极小乘积惯量下溢。仅当相关卡为零平移质量、惯量与材料积分一致、没有物理负惯量且六个刚体与独立质量对照均通过时才解释这些提示；其余原生提示仍拒绝采用。[MSC CONM2惯量定义与提示](https://nexus.hexagon.com/documentationcenter/en-US/bundle/MSC_Nastran_2026.1.1/page/Nastran/Quick_Reference_Guide/Bulk_Data_Entries/Entries_CO_CY/4_CONM2.htm)。','',
        '前10阶的通过结论不扩大到全部44阶弹性模态。相近高阶振型可能混合；两构型的模态不预设逐阶身份一致，动力学基底按各自5S/5A排序。图中最大显示平移为0.65 m，系MASS归一化后的显示缩放，不是实际振幅。','']
    for name,c in cases.items():
        review=c.get('shape_review',{});lines += [f"{names[name]}形态复核：{review.get('notes','待完成图形复核。')}",'',f"![{names[name]}前20阶弹性振型]({(root/name/'results_analysis/modal_overview.png').as_posix()})",'']
    lines+=['## 连接传力与静刚度','',
        '同一实际机身闭合框夹持，保留物理RBE3传力，必要时只调整MPC从属自由度。左右主翼和尾翼分别施加1 kN BASIC +Z合力、1 kN·m实际展向扭矩，并以双倍载荷复核线性，每构型16个子工况。尾翼加载最外侧完整材料翼肋，主翼加载实际外侧蒙皮截面。全机截面运动与扣除根部参考运动的响应分别记录。','',
        '| 构型/部件 | 1 kN挠度/mm | 扣根部挠度/mm | 1 kN·m展向转角/mrad | 扣根部转角/mrad |','|---|---:|---:|---:|---:|']
    for r in stiffness:lines.append(f"| {names[r['case']]}/{r['component']} | {r['vertical_tip_z_mm']:.6f} | {r['vertical_root_relative_z_mm']:.6f} | {r['torsion_span_rotation_mrad']:.6f} | {r['torsion_root_relative_mrad']:.6f} |")
    lines+=['','反力及力矩平衡、外功/应变能、互等性、双倍载荷线性与材料/MPC截面传力共同用于验收。跨构型刚度响应允许改变，它反映几何、姿态及传力路径变化；质量相同不要求频率或挠度相同。','',
        '| 构型 | 平衡最大值 | 外功/能量 | 互等性 | 线性 | 接口传力 |','|---|---:|---:|---:|---:|---:|']
    for name,c in cases.items():
        t=c['stiffness'];lines.append(f"| {names[name]} | {max(t['maximum_force_balance_relative'],t['maximum_moment_balance_relative']):.3e} | {t['maximum_work_energy_relative']:.3e} | {t['maximum_reciprocity_relative']:.3e} | {t['maximum_linearity_relative']:.3e} | {t['maximum_interface_balance_relative']:.3e} |")
    lines+=['','封闭实际蒙皮三角面检查包括壳中面的顶点/边中点/中心和梁中心线的五点，另以实际凹截面核对内外符号。两构型均须满足原1 mm外穿容差。该检查未扩展到梁完整截面扫掠体的干涉分析。','']
    for name,c in cases.items():
        t=c['containment'];lines.append(f"- {names[name]}：{t['sample_count']:,}次采样，外穿超限{t['failed_samples']}次，最小内侧余量{1000*t['worst_sample']['margin_m']:.6f} mm。")
    verification=state.get('verification_record',{})
    lines+=['','## 计算状态与软件验证','']
    if verification:
        calls=verification['native_submissions']
        lines += [f"累计原生提交尝试{calls['attempts']}次，{calls['launcher_failures_before_f06']}次因启动环境缺少COMSPEC在F06生成前失败；补齐任务进程环境后执行成功。{calls['normal_end']}次正常结束中，{calls['diagnostic_or_superseded']}次为局部几何修正前或早期载荷范围的诊断结果，最终采用{calls['adopted_native_results']}项原生结果（两构型各SOL103/SOL101，加同几何普通密度SOL103对照）。旧诊断未替代最终输入。",'',
            f"相关回归共{verification['regression']['tests']}项：{verification['regression']['passed']}通过、{verification['regression']['skipped']}项记录为跳过；测试不调用真实求解器。最终纯后处理新增原生提交{verification['postprocessing_new_solver_calls']}次。数值判据为本任务的验收尺度，不是试验误差或实物模型误差界。",'']
    else:
        lines+=['原生与回归的综合记录尚未登记；各算例数值状态见对应analysis_summary.json。','']
    lines+=['## 适用范围与输出','',
        '该模型支持概念设计阶段各锁定构型的统一结构比较。Sculptor过渡区的几何映射、固定参考质量和固定名义截面仍是等效假设；未据此证明真实金属构件的伸缩机制或标定接头实际刚度。本轮未进行新网格收敛、预应力、SOL144、SOL145、GAF、RFA及ASE。','',
        '后续静气弹和ASE必须继承本构型的NSM=19103、截面惯量、实际质量矩和对应模态，并重新生成气动/结构耦合及广义气动力；只按MAT1 RHO积分的旧质量函数和旧ASE矩阵不能直接沿用。每个modal_basis_5S5A.mat按S1…S5/A1…A5保存GRID×6×10，BASIC坐标、原生MASS归一化，M_modal=I、K_modal为原生特征值对角阵。','',
        '原生输入/结果、各字段和计算状态见父级任务说明.txt、各results_analysis/文件说明.txt及analysis_summary.json。']
    (analysis/'locked_morph_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    for directory in [analysis,*[root/n/'results_analysis' for n in ('reference_0','mapped_23','reference_mass_control')]]:
        description='本目录为0/23双构型锁定结构任务的实际分析产物。\n'
        if directory==analysis:description+='locked_morph_report.md：中文方法、质量、模态和刚度报告。\ndual_configuration_summary.csv：构型质量kg、质心m、模态基底。\nstiffness_comparison.csv：1kN/1kN·m响应，挠度mm、转角mrad。\nreference_material_mass.npz：参考EID及每个材料单元质量kg，后处理和写卡的功能性输入。\nmass_representation_comparison.csv/json：同几何普通密度对照的频率、形态、惯量差。\n'
        else:description+='analysis_summary.json：该算例原生、数值和形态复核状态。\nmodal_frequencies.csv：原生模态编号、Hz及分类；native_mass_checks.csv：原生质量矩核对。\n'
        if directory.parent.name in ('reference_0','mapped_23'):description+='modal_basis_5S5A.mat、selected_elastic_basis.csv：S1..S5/A1..A5动力学基底及原生编号。\nmodal_overview.png、internal_modal_first10.png、mode_display_scales.json：外蒙皮前20阶及内部梁板前10阶，显示平移上限0.65m。\nmodal_energy_by_property.csv：完整弹性频带按PID汇总的单元能量J与占比。\ngenerated_structure_check.json、structural_property_roles.csv：连接拓扑与语义属性。\nmaterial_containment.csv、containment_summary.json：实际蒙皮包络检查，长度m。\nstiffness_summary.csv/json、stiffness_definition.json：16个SOL101载荷、夹持及数值检查。\ninterface_load_balance.csv、static_strain_energy_groups.csv：截面传力平衡及应变能J。\n'
        (directory/'文件说明.txt').write_text(description,encoding='utf-8')
    guide=[f"最终采用父级任务：{root}",
        '最终算例：reference_0、mapped_23；reference_mass_control仅作质量表示验证，不是优化构型。',
        f"当前状态：{state['status']}；中文报告：results_analysis/locked_morph_report.md。",
        f"共同结构网格：{geom['grid_count']} GRID，{geom['material_element_counts']['CTRIA3']} CTRIA3，{geom['material_element_counts']['CBEAM']} CBEAM，{geom['rbe3_count']} RBE3；尾板/封板局部最大边0.10 m。",
        'SOL103：自由—自由，50阶MASS，SHFSCL=8，搜索上下界留空，16 GB/8线程；不施加气动、配平或热预应力。',
        'SOL101：同一实际闭合机身框，左右主翼和尾翼分别施加1kN +Z及1kN·m展向力偶，另用双倍载荷复核；每构型16个子工况。','',
        '输入与依赖：',f"1. {state['reference_mesh']} → reference_0：用当前通用规则生成参考硬件，不读取历史0号原生振型。",
        f"2. {state['reference_configuration']} → reference_0：物理密度、材料、厚度、梁截面、连接及结构生成参数。",
        '3. project_config_locked_morph_dual.json指定的0号VOL与23号DEF → 空间映射及梁方向；23号MSH仅验证外形/区域/拓扑身份，不独立重建目标结构。',
        f"4. {state['target_mesh']} → mapped_23：外形核对，最大残差{state['sculptor_surface_check']['maximum_error_m']:.9e}m。",
        '5. reference_0材料单元与results_analysis/reference_material_mass.npz → 两构型的固定参考质量；逐单元正NSM选取19103，并补充截面内禀惯量。',
        '6. 各构型main_sol103.bdf → stiffness/structure.bdf：相同材料及连接，只加入诊断载荷/夹持并调整必要MPC从属自由度。',
        '7. reference_0几何 → reference_mass_control：移除质量分离表示，恢复普通物理密度，执行独立SOL103对照。',
        '原BG_test、历史23号尾板/封板任务及旧配平/颤振/ASE文件本次未改写，未将其原生结果用作当前双构型模态。','',
        '实际目录与用途：',
        'reference_0：0号完整SOL103输入/原生结果、generation_config.json与results_analysis；结构参考及优化候选输入。',
        'reference_0/stiffness：0号SOL101主文件、必要structure.bdf及原生结果；仅用于连接/刚度验证。',
        'mapped_23：映射23号完整SOL103输入/原生结果及results_analysis；同一参考硬件的变构候选输入。',
        'mapped_23/stiffness：23号SOL101输入与原生结果，工况和材料节点截面对应0号。',
        'reference_mass_control：同几何普通密度SOL103验证结果；最终正常结果有效，启动失败仅在摘要记录短原因。',
        'results_analysis：双构型结果表、中文报告、参考质量功能性输入、质量表示对照与总体摘要。','',
        '执行顺序：配置检查 → 必要参考结构生成/局部包络修正 → 实际Sculptor映射 → 硬件身份及逐单元质量检查 → 包络与SOL103 → SOL101传力/刚度 → 同几何质量对照 → 形态与导出回读。',
        '入口：python -X utf8 -B -m Nastran.locked_morph_dual --config project_config_locked_morph_dual.json；默认只准备，--run才提交；--postprocess-only仅读取且不补算。','',
        '数值判据：映射外形误差≤1e-6m；每材料单元质量相对误差≤1e-10；包络容许外穿1mm；SOL103完整能量相对差<1e-3；静力平衡/外功能量/互等性<1e-4，倍载线性<1e-5，截面传力<1e-3。',
        '同几何质量对照：前20阶频差<0.1%，单位蒙皮形态差<1%，惯量张量差<0.1%；这是本任务数值检查尺度。未进行新网格、模态数量或容差收敛验证。',
        '工程边界：无预应力锁定等效构型；固定参考材料质量和名义截面不证明真实机构或有限应变材料可实现。当前仅结构材料自重。后续静气弹/ASE须继承NSM、截面惯量与本构型模态，并重建相应气动耦合。SOL144/145/GAF/RFA/ASE本次未运行。']
    (root/'任务说明.txt').write_text('\n'.join(guide)+'\n',encoding='utf-8')
    return dict(report=str(analysis/'locked_morph_report.md'),summary_csv=str(analysis/'dual_configuration_summary.csv'))
