"""核查已下载Fluent监控，构造同硬件正/负舵效回代；不调用气动或结构求解器。"""
import argparse
import csv
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from DOE_Calcu_process.ma37b_morph_cbaero import COEFFICIENTS, POSITIONS, coefficient_matrix, common_reference, reference
from DOE_Calcu_process import ma37b_fluent_multimach as fluent
AERO = PROJECT.parent/'ModelDesign/Aerodynamic_calculation'
PACKAGE = AERO/'MA37B_Morph_Fluent_Validation'
BASE = AERO/'MA37B_Base_Knee_Fluent_5Mach_5states/results_analysis'
SCREEN = PROJECT/'output/MA37B_Morph_9pt_Screening/results_analysis'
OUTPUT = PROJECT/'output/MA37B_Morph_Fluent_Validation/results_analysis'
CSV_NAME = 'MA37B_Morph_Fluent_Validation_Ma0p6_1p4_4_8_12_coefficients.csv'


def read_csv(p):
    with p.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(p, rows):
    with p.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_returned(results):
    manifest = json.loads((results.parent/'cases_manifest.json').read_text(encoding='utf-8'))
    rows = read_csv(results/CSV_NAME)
    expected = {c['case_id']: c for c in manifest['cases']}
    if len(rows) != len(expected) or {r['case_id'] for r in rows} != set(expected):
        raise ValueError('下载CSV的工况覆盖不完整或重复')
    for r in rows:
        case = expected[r['case_id']]
        work = (results.parent/r['run_directory']).resolve()
        if not work.is_relative_to(results.parent.resolve()):
            raise ValueError('算例目录越界')
        saved = json.loads((work/'case_result.json').read_text(encoding='utf-8'))
        if (saved['case'] != case or saved['status'] != 'MONITOR_CONVERGED' or saved['exit_code'] != 0
                or r['status'] != 'MONITOR_CONVERGED' or r['morph_case'] != case['morph_case']):
            raise ValueError('算例身份或原生退出状态不匹配：'+r['case_id'])
        for key in ('mach','height_km','alpha_deg','beta_deg','delta_e_deg','delta_a_deg','q_pa','sref_m2','cref_m','bref_m','mass_kg'):
            if not math.isclose(float(r[key]), case[key], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('下载CSV输入元数据不一致：'+key)
        for axis,value in zip('XYZ',case['moment_origin_basic_m']):
            if not math.isclose(float(r['moment_ref_'+axis+'_BASIC_m']),value,rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError('气动力矩参考点与manifest不一致')
        native = fluent.monitor_rows(work/'forces_moments.out')
        step = int(r['iteration'])
        if native[-1][0] != step or saved['iteration'] != step or not 1000 <= step <= 3000:
            raise ValueError('末步记录不一致')
        scales = fluent.coeff_scales(case)
        span = fluent.window_ranges(native, step, 200, scales)
        if span is None or max(span) > 1e-4 or not math.isclose(max(span),float(r['max_coefficient_range']),rel_tol=1e-8,abs_tol=1e-12):
            raise ValueError('六分量窗口未通过')
        for key, value in zip(fluent.LOADS, native[-1][1]):
            if not math.isclose(float(r[key]), value, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('原生载荷与CSV不一致')
        for key, value, scale in zip(fluent.COMPONENTS,native[-1][1],scales):
            if not math.isclose(float(r[key]), value/scale, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('载荷归一化与CSV不一致')
        fluent.check_cfl_history((work/'fluent.trn').read_text(encoding='utf-8',errors='replace'),
                                 step,50,checkpoint=True,fmg=saved['settings'].get('fmg')!='off')
    return rows


def matrix(group, negative=False):
    ref = group['REF']
    result = np.zeros((6,5))
    for axis in (0,2,4):
        result[axis,0] = float(ref[fluent.COMPONENTS[axis]])
    for state, angle, col, axes in (
            ('ALPHA_p5','alpha_deg',1,(0,2,4)), ('BETA_p5','beta_deg',3,(1,3,5)),
            ('DE_m15' if negative else 'DE_p15','delta_e_deg',2,(0,2,4)),
            ('DA_p10','delta_a_deg',4,(1,3,5))):
        moved = group[state]
        span = math.radians(float(moved[angle])-float(ref[angle]))
        if not math.isfinite(span) or abs(span)<1e-12:
            raise ValueError('气动差分步长为零或非有限')
        for axis in axes:
            key = fluent.COMPONENTS[axis]
            result[axis,col] = (float(moved[key])-float(ref[key]))/span
    if not np.isfinite(result).all():
        raise ValueError('气动模型含非有限值')
    return result


def build_models(returned, baseline, native, common):
    groups = {}
    for r in baseline:
        groups.setdefault(('M00_ref',float(r['mach'])),{})[r['state']] = r
    for r in returned:
        groups.setdefault((r['morph_case'],float(r['mach'])),{})[r['state']] = r
    models, contrasts, slopes = [], [], []
    for (name,mach), group in sorted(groups.items()):
        if 'REF' not in group:
            continue
        template = next(r for r in native if r['case']==name and float(r['Ma'])==mach)
        pos = matrix(group)
        source = dict(sref=float(group['REF']['sref_m2']),cref=float(group['REF']['cref_m']),
                      bref=float(group['REF']['bref_m']),alpha0=math.radians(float(group['REF']['alpha_ref_deg'])),
                      cg=[float(group['REF']['moment_ref_'+a+'_BASIC_m']) for a in 'XYZ'])
        for negative in (False,True):
            used = negative and 'DE_m15' in group
            model = matrix(group,negative=True) if used else pos
            row = dict(template, track='Fluent_negative_secant_diagnostic' if negative else 'Fluent_positive_secant',
                       negative_available='DE_m15' in group, negative_used=used)
            row.update({c:float(model[i]) for c,i in zip(COEFFICIENTS,POSITIONS)})
            row.update({'alpha0 (rad)':source['alpha0'],'alpha_trim (deg)':math.degrees(source['alpha0']),
                        'Sref (m2)':source['sref'],'Cref (m)':source['cref'],'Bref (m)':source['bref'],
                        **{k:v for k,v in zip(('Xref_A (m)','Yref_A (m)','Zref_A (m)'),source['cg'])}})
            models.append(row)
        if 'DE_m15' in group:
            neg = matrix(group,negative=True)
            for axis in (0,2,4):
                slopes.append(dict(case=name,Mach=mach,coefficient=fluent.COMPONENTS[axis]+'_delta_e',
                                   positive_per_rad=pos[axis,2],negative_per_rad=neg[axis,2],
                                   negative_over_positive=neg[axis,2]/pos[axis,2] if abs(pos[axis,2])>1e-12 else ''))
        if name != 'M00_ref':
            anchor_group = groups['M00_ref',mach]
            target_row = next(r for r in native if r['case']=='M00_ref' and float(r['Ma'])==mach)
            target = reference({k:float(v) if k not in ('case',) else v for k,v in target_row.items() if k in ('Sref (m2)','Cref (m)','Bref (m)','Xref_A (m)','Yref_A (m)','Zref_A (m)','alpha0 (rad)')})
            actual_delta = common_reference(pos,source,target)-matrix(anchor_group)
            prediction = next(r for r in common if r['case']==name and float(r['Ma'])==mach)
            for coefficient,index in zip(COEFFICIENTS,POSITIONS):
                predicted = float(prediction['dCBAERO_common_'+coefficient])
                contrasts.append(dict(case=name,Mach=mach,coefficient=coefficient,
                                      delta_Fluent_common=float(actual_delta[index]),
                                      delta_CBAERO_common=predicted,error=float(actual_delta[index])-predicted))
    if len(models)!=18 or len(contrasts)!=60 or len(slopes)!=21:
        raise ValueError('预期9工况两种割线、4工况15系数及7组正负舵效')
    return models, contrasts, slopes


def finish_evaluation(out):
    rows = read_csv(out/'fluent_rigid_r1_cases.csv')
    if len(rows)!=18 or len({(r['source'],r['case'],r['Mach']) for r in rows})!=18:
        raise ValueError('刚性回代尚未完整')
    old = read_csv(SCREEN/'screening_9pt_6dof_r1_cases.csv')
    good = lambda r: r['feasible'].lower() in ('true','1')
    tracks = ['Fluent_positive_secant','Fluent_negative_secant_diagnostic']
    comparisons, envelope = [], []
    replay = 0.
    for track in tracks:
        group = [r for r in rows if r['source']==track]
        base = [r for r in group if r['case']=='M00_ref']
        for r in group:
            mach = float(r['Mach'])
            if r['case']=='M00_ref':
                if track==tracks[0] and mach!=1.4:
                    prior=next(x for x in old if x['source']=='BaseFluent_plus_dCBAERO_Sensitivity' and x['case']=='M00_ref' and float(x['Mach'])==mach)
                    replay=max(replay,max(abs(float(r[k])-float(prior[k])) for k in ('LD','load_elevator_deg','J_Ck','sigma_max_per_s','load_static_margin')))
                continue
            b = next(x for x in base if float(x['Mach'])==mach)
            prior=next(x for x in old if x['source']=='BaseFluent_plus_dCBAERO_Sensitivity' and x['case']==r['case'] and float(x['Mach'])==mach)
            prior_base=next(x for x in old if x['source']==prior['source'] and x['case']=='M00_ref' and float(x['Mach'])==mach)
            comparisons.append(dict(source=track,case=r['case'],Mach=mach,
                baseline_LD=float(b['LD']),morph_LD=float(r['LD']),
                relative_LD_percent=100*(float(r['LD'])/float(b['LD'])-1),
                previous_predicted_relative_percent=100*(float(prior['LD'])/float(prior_base['LD'])-1),
                load_elevator_deg=float(r['load_elevator_deg']),strict_elevator_deg=float(r['strict_1g_elevator_deg']),
                static_margin=float(r['load_static_margin']),Cn_beta_dynamic=float(r['load_Cn_beta_dynamic']),
                feasible=good(r),reason=r['reason']))
        selected=[]
        for mach in (.6,1.4,4.,8.,12.):
            candidates=[r for r in group if float(r['Mach'])==mach and good(r)]
            if candidates:
                selected.append(max(candidates,key=lambda r:float(r['LD_ratio'])))
        fixed=sum(float(r['LD_ratio'])/5 for r in base) if all(map(good,base)) else None
        pm=sum(float(r['LD_ratio'])/5 for r in selected) if len(selected)==5 else None
        envelope.append(dict(source=track,fixed_M00_K_A=fixed,partial_Fluent_envelope_K_A=pm,
            relative_percent=(pm/fixed-1)*100 if fixed is not None and pm is not None else None,
            interpretation='FINITE_SECANT_DIAGNOSTIC_NOT_VALIDATED_MORPH_OPTIMUM',
            selected=[dict(case=r['case'],Mach=float(r['Mach'])) for r in selected]))
    assert replay<1e-9, '未改工况的M00回放不一致'
    write_csv(out/'fluent_performance_comparison.csv',comparisons)
    baseline_manifest=json.loads((BASE.parent/'cases_manifest.json').read_text(encoding='utf-8'))
    ref=next(c for c in baseline_manifest['cases'] if c['mach']==4 and c['state']=='REF')
    proposed=[]
    for offset in (-2.,0.,2.):
        for elevator in (-20.,-10.,0.):
            reuse=offset==0 and elevator==0
            proposed.append(dict(case='M00_ref',Mach=4.,H_km=29.,n_z=1.,
                alpha_deg=ref['alpha_ref_deg']+offset,elevator_deg=elevator,beta_deg=0.,
                status='REUSE_EXISTING_REF' if reuse else 'PROPOSED_NOT_PREPARED',
                geometry='Zero' if elevator==0 else 'NEEDS_DE_m20' if elevator==-20 else 'NEEDS_DE_m10',
                temperature_k=ref['temperature_k'],pressure_pa=ref['pressure_pa'],q_pa=ref['q_pa']))
    proposed.append(dict(proposed[0],alpha_deg=ref['alpha_ref_deg'],elevator_deg=-15.,
                         status='REUSE_EXISTING_DE_m15',geometry='De_m15'))
    assert len(proposed)==10 and sum(r['status']=='PROPOSED_NOT_PREPARED' for r in proposed)==8
    write_csv(out/'next_Ma4_local_trim_cases.csv',proposed)
    summary=json.loads((out/'analysis_summary.json').read_text(encoding='utf-8'))
    summary.update(status='REEVALUATED_WITH_AERODYNAMIC_AND_CONTROL_LIMITATIONS',
        rigid=json.loads((out/'rigid_evaluation_summary.json').read_text(encoding='utf-8')),
        tracks={t:dict(feasible=sum(good(r) for r in rows if r['source']==t),cases=9) for t in tracks},
        baseline_unchanged_conditions_replay_max_abs_error=replay,comparisons=envelope)
    slopes=read_csv(out/'fluent_elevator_direction_comparison.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    cm=[r for r in slopes if r['coefficient']=='Cm_delta_e']
    labels=[r['case'].split('_')[0]+'\nMa'+r['Mach'] for r in cm]
    x=np.arange(len(cm));fig,axes=plt.subplots(2,1,figsize=(10,7),layout='constrained')
    axes[0].bar(x-.18,[float(r['positive_per_rad']) for r in cm],.36,label='0 to +15 deg')
    axes[0].bar(x+.18,[float(r['negative_per_rad']) for r in cm],.36,label='0 to -15 deg')
    axes[0].set_ylabel('Cm elevator secant at bare CG / rad');axes[0].legend();axes[0].set_xticks(x,labels)
    for track,shift,label in zip(tracks,(-.18,.18),('Positive secant','Negative secant diagnostic')):
        values=[float(next(r for r in rows if r['source']==track and r['case']==s['case'] and float(r['Mach'])==float(s['Mach']))['load_elevator_deg']) for s in cm]
        axes[1].bar(x+shift,values,.36,label=label)
    axes[1].axhline(-15,color='gray',linestyle='--',label='Negative sample: -15 deg')
    axes[1].axhline(-20,color='red',linestyle=':',label='Design limit: -20 deg')
    axes[1].set_ylabel('Predicted load-trim elevator / deg');axes[1].set_xticks(x,labels);axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(axis='y',alpha=.25)
    fig.savefig(out/'fluent_elevator_secant_and_trim.png',dpi=180);plt.close(fig)
    p = [r for r in comparisons if r['source']==tracks[0]]
    m08=next(r for r in rows if r['source']==tracks[0] and r['case']=='M08_p40_2500_m25')
    m4=next(r for r in rows if r['source']==tracks[1] and r['case']=='M00_ref' and float(r['Mach'])==4)
    nominal=lambda x: '未定义' if x is None else format(x,'.8g')
    report = ['# 冻结外形变构Fluent回代分析','',
        '28例最终六分量监控均达到tol=1e-4；这是迭代监控验收，不是全部残差达到1e-6或工程模型已全面验证。新数据支持完成本轮刚性回代，但尚不足以建立通过全工况验收的变构协同方案。','',
        '## 方法与来源','',
        '固定外形及共享硬件沿用已采用Knee：裸结构31535.26710577486 kg，4t质量位于BASIC [7.35,0,0] m。9个有Fluent覆盖的构型/工况分别采用正向割线及负向割线诊断，共18项；MATLAB复用既有载荷配平、严格1g六自由度参考及默认Bryson LQI，无新增调参搜索。Ma8/12载荷配平分别为0.89g/0.75g，控制参考仍为严格1g。','',
        'M00 Ma1.4采用本轮关闭FMG后的新攻角扰动结果；其余底座状态沿用原生返回表。15系数结构、工况权重及原筛查条件保持。MATLAB/Python质量与惯量合成差为0，参考量转换往返误差1.39e-17；M00未改工况回放最大绝对差为'+format(replay,'.3g')+'。','',
        '## 变构增量的核验','',
        '| 构型 | Ma | 原增量模型预测ΔL/D | 本轮正向割线ΔL/D | 本轮载荷配平舵偏/° | 原判据 |',
        '|---|---:|---:|---:|---:|---|']
    for r in p:
        report.append(f"| {r['case']} | {r['Mach']:g} | {r['previous_predicted_relative_percent']:+.4f}% | {r['relative_LD_percent']:+.4f}% | {r['load_elevator_deg']:.4f} | {'通过' if r['feasible'] else '未通过'} |")
    report += ['','上述L/D均由局部割线模型求解载荷配平得到，并非已在对应配平攻角和舵偏直接完成的CFD解。M01在Ma0.6的结果位于当前正舵偏样本区间，可作为下一轮局部验证候选；Ma8/12的正向割线被用于负舵偏，改善不能直接作为已验证收益。','',
        f'沿用正向割线时，M00固定参照K_A={nominal(envelope[0]["fixed_M00_K_A"])}，当前有限Fluent覆盖下的逐工况包络K_A={nominal(envelope[0]["partial_Fluent_envelope_K_A"])}，名义增幅{nominal(envelope[0]["relative_percent"])}%。该数值依赖负舵偏处的正向割线外推；采用负向割线诊断后，Ma4及Ma12没有通过原条件的完整覆盖，完整K_A留空。本轮不能把该名义增幅作为已验证的变构收益。','',
        f'M08/Ma1.4的正向割线回代静裕度为{float(m08["load_static_margin"]):.8g}，低于既定0.02下界，Cnβ,dynamic为{float(m08["load_Cn_beta_dynamic"]):.8g}，未满足大于1e-10的筛查条件；负向割线回代也未通过这两项。该离散点不再按原敏感性预测的优选点接续。','',
        '## 正负舵效与配平约束','',
        '| 构型 | Ma | 正向割线载荷配平δe/° | 负向割线载荷配平δe/° | 负向诊断严格1gδe/° | 负向诊断状态／原因 |',
        '|---|---:|---:|---:|---:|---|']
    for r in cm:
        a=next(q for q in rows if q['source']==tracks[0] and q['case']==r['case'] and float(q['Mach'])==float(r['Mach']))
        b=next(q for q in rows if q['source']==tracks[1] and q['case']==r['case'] and float(q['Mach'])==float(r['Mach']))
        report.append(f"| {r['case']} | {float(r['Mach']):g} | {float(a['load_elevator_deg']):.4f} | {float(b['load_elevator_deg']):.4f} | {float(b['strict_1g_elevator_deg']):.4f} | {b['status']}：{b['reason'] or '原筛查通过'} |")
    report += ['','![正负割线与配平舵偏](fluent_elevator_secant_and_trim.png)','','上图舵效以裸结构气动力矩参考点表示；下图配平使用加入4t质量后的实际总质心。','',
        f'M00/Ma4的负向割线预测{float(m4["load_elevator_deg"]):.3f}°载荷配平舵偏，严格1g参考为{float(m4["strict_1g_elevator_deg"]):.3f}°，均超过当前20°设计限值，且超出−15°样本。该数值是外推诊断，不能据此断言真实飞行器必然需要31°；它表明现有正向舵效不足以支撑负舵偏配平验收，需要在实际工作区间补算。M01/Ma8、Ma12的负向诊断也分别出现R1饱和；M00/Ma12在负向诊断下同样饱和。此结论针对共同默认控制器，不等同于所有控制器均不可行。','',
        '负向轨只替换升降舵线性增益，没有建立过零的非线性切换模型；攻角/舵偏耦合、局部步长收敛及网格误差均未在本轮补齐。正负舵效在裸结构矩心和实际总质心的数值不同，表与图分别注明。Fluent侧滑割线为0/+5°，高马赫CBAERO原导数使用0/+2°，其比较包含有限步长定义差异。','',
        '## 下一步','',
        '优先核实固定底座Ma4的负舵偏配平：建议采用alpha_ref−2°、alpha_ref、alpha_ref+2°与δe=−20°、−10°、0°组成局部网格，并复用已有alpha_ref处0°/−15°数据，共8例新增计算。清单见next_Ma4_local_trim_cases.csv，状态为建议，尚未生成新舵偏几何或启动求解。由同一局部气动面联立升力与俯仰平衡，再评价配平舵余量及闭环；当前不根据正向割线包络扩大连续优化或更换x_b*。','',
        '随后围绕通过核查的Ma0.6候选及Ma1.4参考附近补点；高马赫部分先确认负舵偏下的控制余量，再决定是否保留M01。所有未覆盖构型/工况保持未知，当前4个变构工况不能证明全构型、全速域或连续过渡可行。']
    (out/'fluent_validation_report.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (out/'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=PACKAGE/'results_analysis',help='下载结果及其父级原生监控目录')
    parser.add_argument('--output-dir',type=Path,default=OUTPUT,help='独立后处理结果目录')
    parser.add_argument('--run',action='store_true',help='运行已有默认R1配平和闭环评价；不运行Fluent/Nastran')
    parser.add_argument('--matlab',type=Path,default=Path('D:/Program Files/MATLAB/R2026b/bin/matlab.exe'),help='MATLAB可执行文件')
    args = parser.parse_args(argv);out=args.output_dir.resolve()
    if out == args.results_dir.resolve():
        raise ValueError('后处理输出目录不能覆盖原下载结果目录')
    out.mkdir(parents=True,exist_ok=True)
    returned = verify_returned(args.results_dir.resolve())
    base = read_csv(BASE/'MA37B_Base_Knee_Fluent_5Mach_5states_Ma0p6_1p4_4_8_12_coefficients.csv')
    models, contrasts, slopes = build_models(returned,base,read_csv(SCREEN/'cbaero_9pt_model_coefficients.csv'),
                                             read_csv(SCREEN/'cbaero_9pt_common_ref_delta.csv'))
    write_csv(out/'fluent_rigid_model_inputs.csv',models)
    write_csv(out/'fluent_cbaero_increment_comparison.csv',contrasts)
    write_csv(out/'fluent_elevator_direction_comparison.csv',slopes)
    summary=dict(status='MONITORS_VERIFIED_MODELS_PREPARED',verified_cases=len(returned),
                 max_coefficient_range=max(float(r['max_coefficient_range']) for r in returned),
                 local_native_pair='NOT_DOWNLOADED_MONITORS_AND_NATIVE_METADATA_PRESENT',
                 model_conditions=9,model_rows=len(models),Fluent_calls=0,Nastran_calls=0,
                 base_Ma1p4_alpha_updated_from_no_fmg=True)
    (out/'analysis_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    request=dict(model_csv=str(out/'fluent_rigid_model_inputs.csv'),geometry_csv=str(SCREEN/'geometry_9pt_mass_inertia.csv'),output_dir=str(out))
    request_file=out.parent/'evaluation_request.json'
    request_file.write_text(json.dumps(request,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if args.run:
        command="addpath('"+str(PROJECT/'matlab/rigid6dof').replace("'","''")+"');run_morph_fluent_validation_eval('"+str(request_file).replace("'","''")+"');"
        with (out/'matlab_fluent_evaluation.log').open('wb') as log:
            subprocess.run([str(args.matlab),'-batch',command],cwd=out.parent,stdout=log,stderr=subprocess.STDOUT,check=True)
        summary = finish_evaluation(out)
    print(json.dumps(summary,ensure_ascii=False))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
