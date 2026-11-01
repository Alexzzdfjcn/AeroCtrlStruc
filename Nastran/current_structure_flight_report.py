"""Evidence-bound Chinese delivery for the current single-condition task."""

import csv
import numpy as np


def rows(path):
    if not path.is_file():return []
    with path.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))


def figures(root,summary,inputs):
    from Nastran.beam_plate_concept import plotting
    from matplotlib.collections import PolyCollection
    a=root/'results_analysis';plt=plotting()
    if summary.get('trim_numerical_status')=='PASS' and inputs is not None:
        table=np.load(a/'trim_displacement.npz',allow_pickle=False)
        index={int(n):i for i,(n,kind) in enumerate(table['node_gridtype']) if kind==1}
        xyz={n:np.asarray(p.xyz) for n,p in inputs['model'].nodes.items()}
        u=table['displacement_m_rad'][0,:,:3].astype(float)
        t=np.asarray(summary['trim']['reference']['mean_translation_m'])
        w=np.asarray(summary['trim']['reference']['mean_rotation_rad']);cg=np.asarray(summary['mass_properties']['cg_m'])
        elastic={n:u[i]-t-np.cross(w,xyz[n]-cg) for n,i in index.items()}
        selected=[inputs['model'].elements[eid] for eid,(role,_) in inputs['roles'].items() if role=='skin_shell']
        faces=[np.array([xyz[n][:2] for n in e.node_ids]) for e in selected]
        color=[np.mean([elastic[n][2] for n in e.node_ids])*1000 for e in selected]
        fig,ax=plt.subplots(figsize=(11,5));limit=max(abs(np.asarray(color)))
        patch=PolyCollection(faces,array=np.asarray(color),cmap='coolwarm',clim=(-limit,limit),edgecolors='none')
        ax.add_collection(patch);ax.autoscale();ax.set_aspect('equal');ax.set_xlabel('BASIC X / m');ax.set_ylabel('BASIC Y / m')
        ax.set_title('15 km / Ma4 / 纵向1g：蒙皮弹性Z位移（扣除机身平均刚体运动）\n平面投影，外形未放大；颜色单位mm')
        fig.colorbar(patch,ax=ax,label='弹性Z位移 / mm');fig.tight_layout();fig.savefig(a/'trim_elastic_displacement.png',dpi=180);plt.close(fig)
        forces=rows(a/'sol144_aerodynamic_forces.csv')
        lift=[r for r in forces if r['monitor']!='TOTAL' and r['quantity']=='FZ']
        if lift:
            x=np.arange(len(lift));fig,ax=plt.subplots(figsize=(11,4.5))
            ax.bar(x-.18,[float(r['rigid'])/1000 for r in lift],.36,label='同攻角、同舵偏刚性气动力')
            ax.bar(x+.18,[float(r['elastic_total'])/1000 for r in lift],.36,label='弹性总量')
            ax.set_xticks(x,[r['component'] for r in lift],rotation=20);ax.set_ylabel('BASIC FZ / kN');ax.legend()
            ax.set_title('九升力面分部载荷；均为本轮弹性配平设置，非独立刚性1g解')
            fig.tight_layout();fig.savefig(a/'trim_component_loads.png',dpi=180);plt.close(fig)
    native=rows(a/'native_root_inventory.csv');ss=rows(a/'state_space_poles.csv')
    if native and ss and summary.get('ase',{}).get('state_count'):
        fig,ax=plt.subplots(figsize=(9,5))
        for data,real,imag,label,marker in [(native,'eigenvalue_real_per_s','eigenvalue_imag_per_s','原生PK','o'),
                                         (ss,'eigenvalue_real','eigenvalue_imag','Roger ASE','x')]:
            points=[(float(r[real]),abs(float(r[imag]))/(2*np.pi)) for r in data
                    if r.get(real) and r.get(imag) and float(r[imag])>=0]
            ax.scatter(*np.array(points).T,s=22,label=label,marker=marker,alpha=.7)
        # Lag/actuator poles remain in the CSV; display the native airframe scale.
        real=[float(r['eigenvalue_real_per_s']) for r in native];freq=[abs(float(r['eigenvalue_imag_per_s']))/(2*np.pi) for r in native]
        width=max(max(real)-min(real),1.);ax.set_xlim(min(real)-.15*width,max(real)+.15*width)
        ax.set_ylim(-1,max(freq)*1.1+1);ax.axvline(0,color='k',linewidth=.7)
        ax.set_xlabel(r'增长率 Re(λ) / $\mathrm{s}^{-1}$');ax.set_ylabel('频率 |Im(λ)|/(2π) / Hz');ax.legend();ax.grid(alpha=.25)
        ax.set_title('15 km / Ma4 极点；绘图区取原生机体尺度，完整极点见CSV')
        fig.tight_layout();fig.savefig(a/'ase_pole_comparison.png',dpi=180);plt.close(fig)


def write_report(root,summary,inputs=None):
    a=root/'results_analysis';flight=summary['flight'];trim=summary.get('trim');ase=summary.get('ase',{})
    lines=['# 当前三维结构在15 km、Ma=4的纵向1g静气弹配平与ASE建模','',
        f'本次任务状态：`{summary["status"]}`。原生SOL144为`{summary["trim_native_status"]}`，'
        f'静配平数值检查为`{summary["trim_numerical_status"]}`，ASE为`{summary["ase_status"]}`。',
        f'独立原生根对照：`{summary.get("independent_native_check_status",ase.get("independent_native_completion_status","NOT_RUN"))}`。',
        '本报告分别评价求解完成、数值重构和工程适用性；状态空间数值通过不表示实际飞行器或闭环系统已验证。','',
        '## 1. 输入与方法','',
        '结构只读继承`MA37_skin_geometry_low_modes_sol103/local_bending_refined`。'
        '保留蒙皮、内部腹板及翼肋、机身框梁和现有连接，包含该版已采用的局部PSHELL弯曲刚度工程化处理。'
        '机身连接保留最大0.101613 m轴线内缩设计偏置；实体截面与实际接头尚未独立验证。'
        '本轮不修改结构或补充质量；结构自重口径不包含未知设备、燃油、有效载荷。',
        '气动几何、SPLINE及升降舵定义继承`MA37_internal_plate_revised_Ma4_AoA10/mesh_7296`，'
        '采用九升力面、7296个box和ZONA51。仅复用几何与插值定义，重新计算当前气动力；忽略机身气动力及完整阻力、推力平衡。',
        '高度按几何高度15,000 m解释，换算位势高度后用US1976分层公式计算。'
        '参数来自本项目`wide_mach_atmosphere.py`；大气模型依据[NASA US Standard Atmosphere 1976](https://ntrs.nasa.gov/citations/19770009539)。','',
        '|量|数值|','|---|---:|',
        f'|几何／位势高度 / m|{flight["altitude_m"]:.6f} / {flight["geopotential_altitude_m"]:.6f}|',
        f'|温度 / K|{flight["temperature_k"]:.6f}|',f'|静压 / Pa|{flight["pressure_pa"]:.9f}|',
        f'|密度 / kg·m⁻³|{flight["density_kg_m3"]:.12f}|',f'|声速 / m·s⁻¹|{flight["speed_of_sound_m_s"]:.9f}|',
        f'|速度 / m·s⁻¹|{flight["velocity_m_s"]:.9f}|',f'|动压 / Pa|{flight["dynamic_pressure_pa"]:.9f}|']
    if 'mass_properties' in summary:
        m=summary['mass_properties'];lines +=[f'|材料积分质量 / kg|{m["mass_kg"]:.9f}|',
            f'|质心BASIC XYZ / m|{m["cg_m"]}|']
    lines +=['','配平固定URDD3=−1、PITCH=0、URDD5=0，ANGLEA和ELEV自由求解，舵限±30°。'
        '按新质心平移气动力矩参考原点，并保留原参考坐标轴；按角色覆盖全部机身蒙皮，重建四条面积平均参考MPC。'
        'AESTOL=10⁻⁸、最大迭代100、静气弹方程残差判据10⁻⁵。原生命令采用16 GB内存、8线程及mapio=no/report/timing。','',
        '## 2. 静气弹结果与适用范围','']
    if trim:
        b=trim['balance'];loads=rows(a/'sol144_aerodynamic_forces.csv')
        total={r['quantity']:float(r['elastic_total']) for r in loads if r['monitor']=='TOTAL'}
        lines +=[f'攻角为{trim["alpha_deg"]:.9f}°，升降舵为{trim["elevator_deg"]:.9f}°；BASIC向上法向载荷因子为1。'
            f'总向上气动力为{b["aerodynamic_FZ_N"]:.6f} N，材料重量为{b["required_upward_force_N"]:.6f} N，'
            f'质心处俯仰力矩为{b["aerodynamic_My_Nm_at_CG"]:.6f} N·m。'
            f'力和俯仰力矩残差分别为{b["force_residual_ratio"]:.6g}及{b["pitch_residual_ratio"]:.6g}。',
            f'原生最大节点平移为{trim["max_translation_m"]:.9f} m；此量包含配平参考允许的机身运动，'
            '弹性位移图已扣除机身平均刚体运动。刚性、弹性增量和总量在相同攻角及舵偏下比较，不能当作两个独立1g解。',
            '','|左右载荷检查|相对差|状态|','|---|---:|---|']
        lines +=[f'|{r["check"]}|{100*r["value"]:.6f}%|{r["status"]}|' for r in trim['symmetry_checks']]
        lines +=['',f'全机BASIC侧向力为{total.get("FY",0.):.6f} N，滚转和偏航力矩为'
            f'{total.get("MX",0.):.6f}及{total.get("MZ",0.):.6f} N·m。'
            '本次只求法向力及俯仰平衡，侧向参考由约束保持；未求侧滑与副翼配平。'
            '左右副翼载荷差异超过原2%对称性判据，该项保留FAIL，并未降低判据或修改结构。'
            '两侧副翼蒙皮面积与加刚区基本对应，当前证据尚不能将差异唯一归因于某条连接。'
            '因此本结果是纵向1g参考点，不能表述为完整六自由度自由飞行平衡。',
            '','![弹性位移](trim_elastic_displacement.png)','', '![分部载荷](trim_component_loads.png)']
    else:lines +=['本次尚未取得重新验收通过的静配平结果，不引用历史配平量替代。']
    lines +=['','## 3. ASE模型与验证','',
        '动力学采用当前未变形、无预应力的50阶MASS基底，包含6阶刚体和44阶弹性模态，结构阻尼取零。'
        '静配平量作为攻角和舵偏偏置；未建立变形后的切线结构或新增重力／姿态飞行力学方程。'
        '两个单点SOL145分别导出机体Qhh(k)和升降舵Qhδ(k)，另以导出矩阵原生重放并作同工况独立根对照，不进行速度扫描。',
        '气动力导出阶段使用1个数值时间单位=100 s，E/G和动压数值乘10⁴、速度及SHFSCL乘100。'
        '原生根参考采用10 s数值时间单位，相应E/G、KHH及动压数值为物理值的100倍、速度及SHFSCL为10倍。'
        '这些是等价单位变换；几何、质量、Mach和约化频率不变。全部交付ASE矩阵及结果表已转回秒制SI；'
        '`ase_native/structure.bdf`属于换单位的必要原生输入，其数值模量不能按Pa直接解读。',
        '100 s气动力导出作业的LABEL沿用通用导出器的“PA”字样，其动压数值实际处于100 s单位制；'
        '应除以10⁴得到Pa，该阶段频率及增长率除以100；最终10 s根参考的频率及增长率除以10。本报告及交付矩阵均使用物理量。',
        '91个实际写入的k样本包含10⁻⁷、3×10⁻⁷和10⁻⁶低频锚点。'
        '六阶刚体子空间按物理运动和跨基底泄漏复核，保留原生KHH及近零正负特征值，两者符号差异单列，见`rigid_modal_stiffness.csv`。'
        '控制导出使用一个无质量EPOINT及几何D1JE/D2JE；机体结构块在数值判据内一致。'
        'SOL103到本次原生PK基底由互不重叠的物理GRID样本重建，并用留出节点、质量／刚度及IMU节点运动核验。',
        '首个含Qhh导出的原生作业中，根与导出的Qhh未通过算子一致性检查，其根未作为ASE验收参考。'
        '将同一套MHH、KHH、PHDH与91点Qhh经INPUTT4送入原生FA1后，主要阻尼与RFA一致。'
        '100 s重放仍有近零实根力残差约5.26×10⁻⁶；1 s重放丢失一个低频振荡对的分类。'
        '10 s重放同时保留根分类，并使近零实根及振荡根力残差降至约1.30×10⁻⁸和7.12×10⁻⁹。'
        '冻结模态算子的物理质量和刚度保持，未截零、翻转刚体刚度或通过材料修正拟合频率。',
        '独立原生对照使用相同冻结MASS基底与10 s单位，重新生成91点ZONA51矩阵；'
        '该路径不含Qhh输出钩子，用于进一步检验原生根与ASE的一致性。其实际状态单独报告。',
        'Roger表达为Q(p)=A₀+pA₁+p²A₂+Σ[p/(p+βⱼ)]Aⱼ₊₂，p=s·c/(2V)。'
        '在6、8、10、12个滞后根候选中按训练／留出集选择，并独立检查盲点。'
        '状态顺序为η、η̇、各50维气动力滞后状态、升降舵增量及其角速度。'
        '二阶执行机构采用20 Hz、阻尼比0.7、静增益1；这些是验证参数。'
        '结构模态仍使用锁定舵面，舵偏通过气动下洗通道输入，未另行识别舵面相对运动的质量耦合或执行机构支座反力。'
        '输入为升降舵指令增量rad，输出为暂定梁节点IMU俯仰角速度、BASIC Z运动学加速度、舵角增量和舵速。'
        '该加速度不包含真实IMU比力的重力及姿态修正。']
    if ase:
        lines +=['','|检查／结果|本次状态或数值|','|---|---|']
        for key in ('native_status','native_reference_case','independent_native_completion_status','rfa_fit_status','effective_mass_status','realization_closure_status',
                    'native_pole_status','selected_lag_count','state_count','matched_count','native_pole_count',
                    'validation_qualification','open_loop_status','native_max_real_per_s','state_max_real_per_s'):
            if key in ase:lines +=[f'|{key}|{ase[key]}|']
        if ase.get('error'):lines +=['',f'未解决问题：{ase["error"]}。']
        if ase.get('native_pole_count'):
            lines +=['',f'{ase.get("native_representative_count",ase.get("matched_count"))}条代表根计入共轭后对应{ase["native_pole_count"]}个机体极点。两个另列实根没有原生物理向量，'
                '按低频算子重构的一维子空间核对，其向量不称为原生振型；各根身份及匹配方式见`native_pole_comparison.csv`。']
        if ase.get('numerical_time_unit_check'):
            lines +=['','|原生路径|数值时间单位 / s|振荡代表根数|实代表根数|诊断状态|',
                '|---|---:|---:|---:|---|']
            for row in ase['numerical_time_unit_check']:
                lines +=[f'|{row["case"]}|{row["time_unit_seconds"]:g}|{row.get("oscillatory_representatives","—")}|'
                    f'{row.get("real_representatives","—")}|{row["status"]}|']
            lines +=['','此表只评价同一物理工况的数值路径；`NOT_ADOPTED`目录的根未替代最终参考。']
        if ase.get('native_max_real_per_s',0.)>0:
            lines +=['','原生正增长根在本次数值模型中保留。刚体相关根不能直接认定为实际飞行器的弹性颤振或发散；'
                '其工程解释还需核实近零结构刚度的数值敏感性，并以完整侧向平衡为前提。'
                '完整根类型、参与度及重构误差见极点表。']
        if ase.get('state_space_file'):lines +=['',f'本次矩阵：`{ase["state_space_file"]}`；MATLAB文件：`{ase["matlab_file"]}`。']
        if ase.get('state_count'):
            n=ase['state_count'];lines +=['',f'实现形式为ẋ=Ax+Bu、y=Cx+Du，矩阵尺寸A为{n}×{n}、B为{n}×1、C为4×{n}、D为4×1。'
                '所有变量均为配平参考点附近的增量，输入输出顺序与单位见`input_output_index.csv`。']
        if (a/'ase_pole_comparison.png').is_file():lines +=['','![极点对照](ase_pole_comparison.png)']
    else:lines +=['','ASE当前尚未完成，不引用旧30 km矩阵或旧极点证明本次状态。']
    lines +=['','## 4. 交付与结论边界','',
        '共同SI结构为根目录`structure.bdf`；静配平原生输入及F06/F04/log/OP2位于`sol144`。'
        '在pyNastranGUI加载`sol144/main_sol144.bdf`及同目录`main_sol144.op2`可查看本次静变形。'
        '气动力导出位于`ase_native/pk_reference`和`control_export`；10 s矩阵重放在`pk_operator_replay_time10`，'
        '独立原生对照在`pk_independent_time10`。最终根参考以摘要`native_reference_case`为准；其原生频率除以10为Hz。'
        '1 s及100 s重放目录保留为数值单位诊断，未作为最终参考。',
        '当前结构仍包含局部弯曲刚度工程化处理，完整六自由度平衡、实际IMU／执行机构参数、'
        '气动网格、模态数量和求解容差的收敛复核均未在本轮完成。'
        '本轮未进行强度、屈曲、热载荷、气动非线性、颤振边界搜索、优化或闭环控制设计。'
        '若原生或重构出现正增长极点，保留其实际值，不据数值模型重构通过宣称全机稳定。',
        f'来源结构／SOL103保护检查：`{summary.get("source_preservation_status","PENDING")}`。历史任务及采用关系保持原状。','']
    if summary.get('error'):lines +=[f'当前错误：{summary["error"]}。','']
    (a/'current_15km_trim_ase_report.md').write_text('\n'.join(lines),encoding='utf-8')
