"""Run/review only SOL103 of an already validated locked target; never rebuild hardware."""
import argparse
import json
from pathlib import Path
import numpy as np
from pyNastran.bdf.bdf import read_bdf
from Nastran.locked_morph_dual import dump
from Nastran.locked_morph_sample import load_settings
from Nastran.locked_morph_results import native_job,modal_review
from Nastran.reference_material_mass import check_reference_mass


def run(options,config,*,run_requested):
    case=options['output_dir'];analysis=case/'results_analysis';path=analysis/'analysis_summary.json'
    state=json.loads(path.read_text(encoding='utf-8'))
    if state.get('hardware_protection',{}).get('status')!='PASS' or state.get('mass_check',{}).get('status')!='PASS':
        raise ValueError('Complete the mapping/reference-mass validation before SOL103.')
    if state['containment']['input_mtime_ns']!=(case/'main_sol103.bdf').stat().st_mtime_ns:
        raise ValueError('The prepared structural input changed after validation; revalidate it before SOL103.')
    state.update(expected_mass_properties=state['mass_check']['mass_properties'],
        scope='LOCKED_MAPPED_HARDWARE_SOL103_ONLY',status='SOL103_REQUESTED' if run_requested else 'SOL103_POSTPROCESSING')
    dump(path,state)
    try:
        native=native_job(case,config,103,run_requested=run_requested)
        print('SOL103_NATIVE_COMPLETE '+json.dumps(native),flush=True)
        model=read_bdf(case/'main_sol103.bdf',xref=False,debug=False)
        ledger=np.load(options['reference_mass_file'])
        masses=dict(zip(map(int,ledger['element_ids']),map(float,ledger['mass_kg'])))
        check_reference_mass(model,masses)
        method=model.methods[1]
        if (model.sol!=103 or method.nd!=50 or method.norm!='MASS' or method.v1 is not None or method.v2 is not None
                or model.spcs or model.spcadds or model.suport or model.suport1 or model.loads):
            raise ValueError('Expected the inherited 50 MASS free-free unprestressed structural input.')
        reference=read_bdf(options['reference_case']/'main_sol103.bdf',xref=False,debug=False)
        state=modal_review(case,model,reference)
        state['native_modal_job']=native;state['modal_status']='NUMERICAL_PASS_PENDING_SHAPE_REVIEW'
        control_path=options['reference_case'].parent/'results_analysis/mass_representation_comparison.json'
        control=json.loads(control_path.read_text(encoding='utf-8'))
        if control.get('status')!='PASS':raise ValueError('Reference mass-formulation control has not passed.')
        state['reference_mass_formulation_control']=dict(source=str(control_path),status='REUSED_REFERENCE_CONTROL',
            current_configuration_control_run=False,comparison=control)
        if isinstance(state.get('native_warning_review'),dict):
            state['native_warning_review']['status']='REVIEWED_INTRINSIC_INERTIA_WITH_REFERENCE_FORMULATION_CONTROL_AND_CURRENT_NATIVE_MASS'
        if state['modal_basis_selection']['status']!='PASS':
            state.update(status='SOL103_COMPLETED_WITH_BASIS_REQUIREMENT_NOT_MET',modal_status='BASIS_REQUIREMENT_NOT_MET')
        else:
            review=state.get('shape_review',{})
            reviewed=(review.get('status')=='PASS' and review.get('input_mtime_ns')==(case/'main_sol103.bdf').stat().st_mtime_ns
                and review.get('native_op2_mtime_ns')==(case/'main_sol103.op2').stat().st_mtime_ns)
            state['status']='COMPLETED_WITH_LOCKED_EQUIVALENT_MODEL_ASSUMPTIONS' if reviewed else 'SOL103_NUMERICAL_PASS_PENDING_SHAPE_REVIEW'
            if reviewed:state['modal_status']='PASS_REVIEWED'
        state.pop('failure_reason',None)
        state['native_status']='NORMAL_END';state['stiffness_status']='NOT_RUN'
        dump(path,state)
        geometry_path=analysis/'generated_structure_check.json';geometry=json.loads(geometry_path.read_text(encoding='utf-8'))
        geometry.update(native_status='NORMAL_END',modal_mechanism_check=state['physical_modes']['status']);dump(geometry_path,geometry)
        write_report(options,state)
        print('SOL103_REVIEW_FINISHED '+state['status'],flush=True)
    except Exception as error:
        current=json.loads(path.read_text(encoding='utf-8'));current.update(status='FAILED',failure_reason=str(error));dump(path,current)
        raise
    return state


def write_report(options,state):
    case=options['output_dir'];analysis=case/'results_analysis'
    first=state['first_ten'];selection=state['modal_basis_selection'];mass=state['expected_mass_properties']
    lines=[f"# {state['case_name']}自由—自由SOL103核验",'',f"当前状态：{state['status']}。",'',
        '## 输入和计算口径','',
        '读取已完成映射、质量与包络检查的main_sol103.bdf，不重新生成结构。50阶MASS、自由—自由、SHFSCL=8、搜索上下界留空，16GB/8线程；mapio=no、report/timing及独立scratch。无气动、配平、热预应力或附加固支，保持原材料、厚度、梁截面、连接及参考质量。',
        f"结构材料质量{mass['mass_kg']:.9f}kg，质心({mass['cg_m'][0]:.9f}, {mass['cg_m'][1]:.9f}, {mass['cg_m'][2]:.9f})m；采用NSM=19103与零平移质量CONM2截面惯量，MAT1 RHO置零防重复计入。本模型为锁定等效结构。",'',
        '## 原生和数值结果','',
        f"原生正常结束，50阶完整，其中{state['physical_modes']['mode_counts']['RIGID_BODY']}阶物理刚体、{state['physical_modes']['mode_counts']['ELASTIC']}阶正弹性；刚体运动秩{state['physical_modes']['rigid_motion_rank']}，刚体/首阶弹性频率比{state['physical_modes']['rigid_to_elastic_frequency_ratio']:.6e}。原生质量/质心/惯量与本构型参考材料积分核对通过；刚体拟合最大残差{state['rigid_fit_max']:.6e}，弹性模态完整单元能量最大相对差{state['maximum_energy_relative_error']:.6e}。",
        'CONM2的4312/9994仅针对已核对的半正定附加截面惯量和极小下溢项解释；复用的是0号同几何质量表示对照，并未额外运行本构型的普通密度对照。本构型原生质量矩另行核对。','',
        '| 原生编号 | 弹性次序 | 频率/Hz | 平移镜像相关 | 尾封板能量/% | 尾贯通板能量/% | 局部候选 |',
        '|---:|---:|---:|---:|---:|---:|---|']
    for i,row in enumerate(first,1):lines.append(f"| {row['mode']} | {i} | {row['frequency_hz']:.6f} | {row['translation_parity']:.6f} | {100*row['cap_energy_fraction']:.6f} | {100*row['tail_web_energy_fraction']:.6f} | {'是' if row['local_candidate'] else '否'} |")
    lines+=['',f"5S/5A筛选：{selection['status']}；对称原生编号{selection['symmetric_modes']}；反对称原生编号{selection['antisymmetric_modes']}；前10阶局部候选{selection['first_ten_local_modes']}。",
        '局部候选依据位移活动范围、尾封闭组件及尾贯通板能量联合筛选，并与下述形态复核共同判断。原生编号跨构型不预设相同身份，不生成MAC对比。','',
        '## 振型形态','',state.get('shape_review',{}).get('notes','图形复核待完成。'),'',
        f"![前20阶弹性外蒙皮振型]({(analysis/'modal_overview.png').as_posix()})",'',
        f"![前10阶弹性内部梁板]({(analysis/'internal_modal_first10.png').as_posix()})",'',
        '图中为原生MASS归一化振型，最大显示平移0.65m，非实际振幅。高阶局部参与不自动判为断连。','',
        '## 适用范围','',
        '本轮仅SOL103及必要后处理，不开展SOL101/144/145、GAF、ASE或控制。未进行新网格/模态数量/求解容差收敛。SOL103正常和数值检查不替代真实机构、接头刚度、有限应变或试验验证。0/23原生结果与旧ASE采用关系不变。']
    prior=state.get('observed_prior_native_failure')
    if prior:
        lines+=['', '本次提交前目录已有启动阶段访问冲突失败记录，F04为空且无OP2，未采用；本轮提交次数单独记录。']
    (analysis/'sol103_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    guide=[f"当前采用任务：{case}；算例：{state['case_name']}。",f"状态：{state['status']}；报告：results_analysis/sol103_report.md。",
        '网格77630 GRID、141950 CTRIA3、10514 CBEAM、15709 RBE3；50 MASS自由—自由SOL103，SHFSCL=8，16GB/8线程。',
        '来源：本目录已经通过映射/质量检查的main_sol103.bdf直接进入求解，结构不重建。0号BDF仅用于共同镜像采样及参考硬件，reference_material_mass.npz用于逐单元质量核对；0号质量表示对照只读复用。',
        'main_sol103.bdf/F06/F04/log/OP2直接位于根目录；results_analysis保存频率、原生质量矩、能量、前20阶形态、5S/5A基底及报告。mapping_mass_report.md记录之前的映射准备阶段。',
        f"入口：python -X utf8 -B -m Nastran.locked_morph_sample_sol103 --config \"{options['config_path']}\" --run；不带--run只后处理，缺失或过期原生结果时失败、不补算。",
        'SOL103数值检查沿用既有物理刚体识别、原生质量矩、完整能量相对差<1e-3及5S/5A筛选；不以旧构型频率差作为验收。',
        '已完成映射：外形误差≤1e-6m、逐EID质量误差≤1e-10、包络外穿容差1mm。此前报告结果保留，本轮不重新生成映射模型。',
        '0/23任务与历史静弹/颤振/ASE目录本次未改写；本轮不运行其他求解序列。']
    (case/'任务说明.txt').write_text('\n'.join(guide)+'\n',encoding='utf-8')
    description=(analysis/'文件说明.txt').read_text(encoding='utf-8')
    description=description.replace('原生求解NOT_RUN。','映射准备阶段为NOT_RUN，当前原生状态见sol103_report.md。')
    marker='\nSOL103当前阶段：'
    if marker in description:description=description.split(marker)[0]
    description+=marker+'原生和数值状态见analysis_summary.json与sol103_report.md。\nmodal_frequencies.csv：原生50阶、Hz、刚体/弹性及形态能量指标。\nnative_mass_checks.csv：原生质量矩与当前参考积分比较。\nmodal_energy_by_property.csv：弹性模态单元能量J及PID占比。\nselected_elastic_basis.csv、modal_basis_5S5A.mat：基底筛选及原生MASS模态，只有筛选通过时导出MAT。\nmodal_overview.png、internal_modal_first10.png、mode_display_scales.json：显示尺度和振型。\n'
    (analysis/'文件说明.txt').write_text(description,encoding='utf-8')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--run',action='store_true')
    args=p.parse_args();options,config=load_settings(args.config);run(options,config,run_requested=args.run)


if __name__=='__main__':main()
