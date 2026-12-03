"""Validate a locked target using existing reference hardware and material mass; no solver."""

import argparse
import json
from pathlib import Path
import numpy as np
from pyNastran.bdf.bdf import read_bdf
from config import ProjectConfig
from project_io.cbaero_fem_reader import read_native_msh
from Nastran.beam_plate_concept import write_csv
from Nastran.generated_structure_validation import check_model
from Nastran.locked_morph_dual import clone_hardware, dump, protected_geometry, read_roles, write_conserved_input
from Nastran.locked_morph_containment import check_case
from Nastran.reference_material_mass import assign_reference_mass, check_reference_mass
from Nastran.sculptor_material_map import SculptorMaterialMap, transform_structure


def load_settings(path):
    path=Path(path).resolve();options=json.loads(path.read_text(encoding='utf-8'))
    options['config_path']=path
    for key in ('reference_case','reference_mass_file','reference_configuration','reference_mesh',
                'target_mesh','sculptor_volume','target_definition','output_dir'):
        options[key]=(path.parent/options[key]).resolve()
    source,output=options['reference_case'],options['output_dir']
    if output==source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError('Use an independent output directory outside the protected reference case.')
    return options,ProjectConfig.from_json(options['reference_configuration'])


def surface_check(options):
    source=read_native_msh(options['reference_mesh']);target=read_native_msh(options['target_mesh'])
    if (not np.array_equal(source.connectivity,target.connectivity) or
            not np.array_equal(source.region_ids,target.region_ids)):
        raise ValueError('Target surface topology/region identity differs from the reference.')
    field=SculptorMaterialMap.from_files(options['sculptor_volume'],options['target_definition'])
    mapped,gradient=field.apply(source.xyz,jacobian=True)
    difference=np.linalg.norm(mapped-target.xyz,axis=1)
    if difference.max()>1e-6:raise ValueError('Sculptor map does not reproduce the actual target surface.')
    return field,dict(status='PASS',nodes=len(source.xyz),same_connectivity=True,same_regions=True,
        maximum_error_m=float(difference.max()),rms_error_m=float(np.sqrt(np.mean(difference**2))),
        minimum_surface_jacobian_determinant=float(np.linalg.det(gradient).min()),tolerance_m=1e-6)


def validate(options,config):
    root=options['output_dir'];analysis=root/'results_analysis';source=options['reference_case']
    state=dict(status='CHECKING',case_name=options['case_name'],solver_calls=0,
        scope='LOCKED_MAPPING_REFERENCE_MASS_AND_INPUT_CONNECTION_ONLY',
        sources={k:str(options[k]) for k in ('reference_case','reference_mass_file','reference_configuration',
                                            'reference_mesh','target_mesh','sculptor_volume','target_definition')},
        native_status='NOT_RUN',modal_status='NOT_RUN',stiffness_status='NOT_RUN')
    dump(analysis/'analysis_summary.json',state)
    try:
        field,state['surface_mapping']=surface_check(options)
        print('SURFACE_MAPPING_PASS '+json.dumps(state['surface_mapping']),flush=True)
        ledger=np.load(options['reference_mass_file'])
        masses=dict(zip(map(int,ledger['element_ids']),map(float,ledger['mass_kg'])))
        reference=read_bdf(source/'main_sol103.bdf',xref=False,debug=False)
        if any(n.cp!=0 or n.cd!=0 for n in reference.nodes.values()):
            raise ValueError('This mapping requires the verified BASIC coordinate reference.')
        print('CHECK_REFERENCE_MATERIAL_MASS',flush=True)
        reference_check=check_reference_mass(reference,masses)
        if float(ledger['physical_density_kg_m3'])!=config.material_properties.density:
            raise ValueError('Reference physical density differs from the inherited hardware configuration.')
        state['reference_mass_properties']=reference_check['mass_properties']
        mapped=clone_hardware(reference);mapped.nsms.clear();mapped.masses.clear()
        for material in mapped.materials.values():material.rho=config.material_properties.density
        state['mapping']=transform_structure(mapped,field)
        roles_path=source/'results_analysis/structural_property_roles.csv';roles=read_roles(roles_path)
        print('CHECK_MAPPED_GEOMETRY_AND_CONNECTIONS',flush=True)
        geometry=check_model(mapped,roles)
        state['geometric_material_mass_kg']=geometry['mass_kg']
        assign_reference_mass(mapped,masses)
        for subcase in mapped.case_control_deck.subcases.values():
            subcase.add('TITLE',options['case_name']+' locked reference hardware',[],'STRING-type')
        print('WRITE_AND_READ_BACK_REFERENCE_MASS',flush=True)
        readback=write_conserved_input(mapped,root/'main_sol103.bdf',masses)
        checked=read_bdf(root/'main_sol103.bdf',xref=False,debug=False)
        state['hardware_protection']=protected_geometry(reference,checked)
        state['mass_check']=readback
        expected,actual=reference_check['mass_properties'],readback['mass_properties']
        if expected['mass_kg']!=actual['mass_kg'] or expected['property_mass_kg']!=actual['property_mass_kg']:
            raise ValueError('Reference material/property mass identity was lost.')
        inertia=np.array(actual['inertia_cg_kg_m2'])
        geometry.update(mass_kg=actual['mass_kg'],cg_m=actual['cg_m'],
            geometric_material_mass_kg=state['geometric_material_mass_kg'],reference_material_mass_check='PASS',
            inertia_cg_kg_m2=inertia.tolist(),inertia_cg_components_kg_m2=[inertia[0,0],inertia[1,1],inertia[2,2],-inertia[0,1],-inertia[0,2],-inertia[1,2]])
        dump(analysis/'generated_structure_check.json',geometry)
        (analysis/'structural_property_roles.csv').write_bytes(roles_path.read_bytes())
        state['geometry_and_connection']=geometry
        dump(analysis/'analysis_summary.json',state)
        print('CHECK_MAPPED_MATERIAL_CONTAINMENT',flush=True)
        state['containment']=check_case(root,config)
        if state['containment']['status']!='PASS':raise ValueError('Mapped material midsurface/beam centerline containment failed.')
        write_csv(analysis/'property_mass_comparison.csv',[dict(pid=pid,role=roles.get(int(pid),'skin_PID_'+str(pid)),
            reference_mass_kg=mass,target_mass_kg=actual['property_mass_kg'][pid],difference_kg=actual['property_mass_kg'][pid]-mass)
            for pid,mass in expected['property_mass_kg'].items()])
        state.update(status='MAPPING_MASS_AND_INPUT_CONNECTION_PASS_NATIVE_NOT_RUN',
            material_mass_difference_kg=actual['mass_kg']-expected['mass_kg'],
            model_assumption='Unprestressed locked equivalent geometry; same nominal sections and material, fixed reference masses; no physical mechanism or finite-strain validation.')
        print('MAPPED_REFERENCE_MASS_PASS '+str(actual['mass_kg']),flush=True)
    except Exception as error:
        state.update(status='FAILED',failure_reason=str(error));dump(analysis/'analysis_summary.json',state)
        raise
    dump(analysis/'analysis_summary.json',state)
    write_report(options,state)
    return state


def write_report(options,state):
    root=options['output_dir'];analysis=root/'results_analysis'
    old=state['reference_mass_properties'];new=state['mass_check']['mass_properties'];g=state['geometry_and_connection'];c=state['containment'];f=state['surface_mapping']
    delta=np.array(new['cg_m'])-old['cg_m']
    text=[f"# {state['case_name']}锁定结构映射与质量验证",'',
        f"映射准备阶段状态：{state['status']}。参考为已验证的0号同一套硬件；本阶段原生求解调用0次。后续原生状态见SOL103报告。",'',
        '## 方法与输入','',
        '使用现有Sculptor三线性控制体映射、梁截面方向传递、参考材料质量和连接/包络检查函数。读取已完成0/23任务的0号完整BDF及逐材料单元质量输入，不重新生成或修正参考硬件；本构型原生MSH用于独立核对实际外形，DEF定义本次映射。',
        f"参考BDF：{options['reference_case']/'main_sol103.bdf'}。参考质量：{options['reference_mass_file']}。",'',
        '## 映射与硬件身份','',
        f"原生网格拓扑与区域一致，{f['nodes']}个外形点最大误差{f['maximum_error_m']:.9e}m（判据≤1e-6m），RMS误差{f['rms_error_m']:.9e}m。全部结构节点的最小映射雅可比行列式{state['mapping']['minimum_jacobian_determinant']:.9f}>0，无检出的折叠。",
        f"写卡回读后的GRID/EID/PID、材料/截面和RBE3连接拓扑与参考一致：{g['grid_count']} GRID、{g['material_element_counts']['CTRIA3']} CTRIA3、{g['material_element_counts']['CBEAM']} CBEAM、{g['rbe3_count']} RBE3。梁方向随映射梯度极分解旋转传递。",'',
        '## 质量与质量矩','',
        '| 指标 | 0号参考 | 本构型 |','|---|---:|---:|',
        f"| 结构材料质量/kg | {old['mass_kg']:.9f} | {new['mass_kg']:.9f} |",
        *[f"| 质心{axis}/m | {old['cg_m'][i]:.9f} | {new['cg_m'][i]:.9f} |" for i,axis in enumerate('XYZ')],'',
        f"材料质量差{state['material_mass_difference_kg']:.9e}kg，逐EID最大相对质量误差{state['mass_check']['maximum_element_mass_relative_error']:.3e}（判据≤1e-10），各PID分区质量均相同。质心变化(X,Y,Z)=({1000*delta[0]:.6f}, {1000*delta[1]:.6f}, {1000*delta[2]:.6f})mm；惯量按当前构型积分并保留截面内禀惯量。",'',
        '以逐单元正NSM=19103承载参考材料质量；求解MAT1 RHO为0防止重复计入，物理密度仍为2700kg/m³。零平移质量CONM2补充截面内禀惯量，未做全机统一缩放或79t补质量。',
        f"若仅按本构型几何、原密度与原名义截面重新计算rho*V，材料质量为{state['geometric_material_mass_kg']:.9f}kg；该值仅说明重新按外形体积计重的差异，不作为本模型实际质量。",'',
        '## 连接与包络','',
        f"输入层部件约束秩{g['component_motion']['constraint_rank']}/{g['component_motion']['expected_constraint_rank']}，允许整体刚体运动维数{g['component_motion']['admissible_rigid_motions']}。尾部加筋线及板缝检查通过；这是输入拓扑/运动约束检查，不等于已取得原生振型。",
        f"实际封闭蒙皮三角面与凹截面符号复核：{c['sample_count']}次采样，外穿超1mm的采样{c['failed_samples']}次，最小内侧余量{1000*c['worst_sample']['margin_m']:.6f}mm。检查对象为壳中面和梁中心线，未扩展到梁完整截面扫掠体或连续间隙证明。",'',
        '## 适用范围','',
        '本构型满足当前程序下的结构硬件身份映射和参考材料质量统一。结论限无预应力锁定等效结构；不证明真实变构机构、有限应变材料和真实接头刚度。本阶段未运行SOL103/SOL101/144/145，未验证本构型模态、前10阶5S/5A或刚度性能；后续实际求解状态见同目录SOL103报告。']
    (analysis/'mapping_mass_report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    (analysis/'文件说明.txt').write_text('本目录属于'+state['case_name']+'锁定构型验证。\nanalysis_summary.json：最终状态、来源、映射、质量、连接和包络检查；原生求解NOT_RUN。\nmapping_mass_report.md：中文方法、结果与适用范围。\nproperty_mass_comparison.csv：各PID材料质量kg的参考/目标及差值。\ngenerated_structure_check.json、structural_property_roles.csv：几何、输入连接及属性角色。\ncontainment_summary.json、material_containment.csv：壳中面及梁中心线包络，长度m。\n',encoding='utf-8')
    (root/'任务说明.txt').write_text('\n'.join([f"最终任务：{root}",f"算例：{state['case_name']}；状态：{state['status']}。",'报告：results_analysis/mapping_mass_report.md。',
        f"结构网格：{g['grid_count']}GRID、{g['material_element_counts']['CTRIA3']}CTRIA3、{g['material_element_counts']['CBEAM']}CBEAM。",
        '映射外形误差≤1e-6m；逐材料单元质量误差≤1e-10；包络外穿容差1mm。未进行网格收敛或原生求解。','',
        *[f"{key}：{value}" for key,value in state['sources'].items()],
        '来源用途：reference_case只读继承结构硬件，reference_mass_file只读继承逐EID质量；reference_mesh/VOL与target DEF用于场映射，target MSH用于实际外形核对。来源原生结果未作为本构型结果复用。',
        '顺序：外形拓扑/映射核对→读取0号硬件及质量→结构节点/梁方向映射→输入连接→逐单元质量分配→完整BDF回读→包络检查。',
        '根目录main_sol103.bdf是唯一结构输入，50阶MASS自由—自由设置仅为后续可用输入；本轮未提交，未产生F06/OP2。results_analysis存放必要结果和说明。',
        f"入口：python -X utf8 -B -m Nastran.locked_morph_sample --config \"{options['config_path']}\"。该入口仅映射/质量及输入检查，不调用求解器。",
        '0/23父任务及全部已有静气弹/ASE成果本次未改写，其他构型未参与。'])+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();options,config=load_settings(args.config);validate(options,config)


if __name__=='__main__':main()
