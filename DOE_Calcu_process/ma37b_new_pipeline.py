# -*- coding: utf-8 -*-
"""安装新基准的总批处理与分任务入口；安装本身不运行求解器。"""
from pathlib import Path
import sys

import ma37b_base_workflow as base
import batch_max37b_cbaero as batch
from prepare_ma37b_base_cbaero import write_content


def message(text):
    # CMD只解析ASCII转义，中文交给已有Python输出，避免UTF-8 BAT行被截断。
    return f'"{sys.executable}" -B -X utf8 -c "print({ascii(text)})"'


def chain(title, commands):
    lines=['@echo off','chcp 65001 >nul','setlocal','set "exitCode=0"',message(title)]
    for label,command in commands:
        lines += [message('[步骤] '+label),command,'set "exitCode=%errorlevel%"',
                  'if not "%exitCode%"=="0" goto finished']
    lines += [':finished','echo.',
        'if "%exitCode%"=="0" '+message('本入口已完成。'),
        'if not "%exitCode%"=="0" '+message('流程已停止，错误码：%exitCode%。后续步骤未启动。'),
        'if /i not "%~1"=="--no-pause" pause','exit /b %exitCode%','']
    return '\r\n'.join(lines).encode('utf-8')


def launcher_files(root):
    root=Path(root).resolve()
    if root.name!='MA37B_DOE_Base_New' or root.parent!=base.DATA_DIR.resolve():
        raise ValueError('总批处理只管理Aerodynamic_calculation/MA37B_DOE_Base_New')
    driver=Path(__file__).with_name('ma37b_new_fluent.py')
    call=lambda relative:f'call "%~dp0{relative}" --no-pause'
    zero='MA37B_DOE_Base_New'
    delta=zero+'_Delta'
    files={
        'run_Base_Zero_CBAERO.bat':chain('新基准零舵偏CBAERO与参考攻角提取',[
            ('305个零舵偏项目：Ma0.6 Low AR，五组Mach/高度',call(zero+'\\run_cbaero_batch.bat')),
            ('检查原生结果并提取L=n_z mg参考攻角',call(zero+'\\run_extract_coef.bat'))]),
        'run_Base_Delta_Prepare.bat':chain('新基准参考攻角舵偏文件生成',[
            ('核对本轮参考攻角并生成三种舵偏几何和915个项目',call(zero+'\\run_prepare_delta.bat'))]),
        'run_Base_Delta_CBAERO.bat':chain('新基准舵偏CBAERO计算与提取',[
            ('计算915个已准备的舵偏项目',call(delta+'\\run_cbaero_batch.bat')),
            ('检查并提取本轮舵偏原生系数',call(delta+'\\run_extract_coef.bat'))]),
        'run_Base_FastPanel_Beta.bat':chain('新基准Ma0.6 Fast Panel侧滑补算',[
            ('以Low AR参考攻角生成beta=0/+5项目',call(zero+'\\run_prepare_fastpanel_beta.bat')),
            ('计算61项目/122工况',call('MA37B_Base_New_FastPanel_Beta_Ma0p6\\run_cbaero_batch.bat'))]),
        'run_Base_Fluent_Prepare.bat':chain('新基准五Ma Fluent五状态文件生成，Fluent不求解',[
            ('读取本轮各Ma参考攻角，生成工况/Pointwise外流场网格/journal',
             f'"{sys.executable}" -B -X utf8 "{driver}" generate --root "%~dp0{zero}"')]),
    }
    sequence=[('1/6 零舵偏CBAERO与参考攻角','run_Base_Zero_CBAERO.bat'),
        ('2/6 参考攻角下舵偏几何及CBAERO文件','run_Base_Delta_Prepare.bat'),
        ('3/6 Fluent工况、外流场网格与journal，Fluent不求解','run_Base_Fluent_Prepare.bat'),
        ('4/6 舵偏CBAERO与提取','run_Base_Delta_CBAERO.bat'),
        ('5/6 Ma0.6 Fast Panel beta0/+5补算','run_Base_FastPanel_Beta.bat'),
        ('6/6 新基准气动系数汇总','run_Base_AeroCoef.bat')]
    files['run_Base_AeroWorkflow.bat']=chain('新基准总流程：将实际运行CBAERO和Pointwise；Fluent只生成文件',
        [(label,call(name)) for label,name in sequence])
    return files


def install(root):
    root=Path(root).resolve()
    files=launcher_files(root)
    for name,content in files.items():
        batch.atomic_write(root.parent/name,content)
    base.record_stage(root.parent,'新基准串行气动总流程',[
        f'采用{root}；入口run_Base_AeroWorkflow.bat；本次只安装入口，未启动总流程/CBAERO/Pointwise/Fluent。',
        '六步：零舵偏求解/提取 -> 舵偏几何与输入 -> Fluent文件/Pointwise网格 -> 舵偏求解/提取 -> Ma0.6 Fast Panel beta0/+5 -> 系数汇总。',
        '子bat均以call同步执行，传--no-pause；错误码非0立即终止后续，总入口仅结束时暂停一次。',
        'Fluent覆盖：原16个DOE序号，五组Ma/高度/n_z，REF/alpha+5/beta+5/De+15/差动Da+10，共400工况/48网格；Flow Type为0.6/subsonic、1.4/supersonic、4/8/12/hypersonic，Linux可选Ma运行和提取。',
        '原生项目重复运行按现有resume验收复用；可以单独点击失败阶段继续；不会自动删除失败现场或覆盖内容不同的输入。'])
    base.record_stage(root,'串行启动与Fluent生成',[
        '入口：父级run_Base_AeroWorkflow.bat；本次已安装六个分任务入口，尚未运行总流程。',
        '依次：零舵偏计算/提取 -> 舵偏几何/输入 -> Fluent五Ma文件/Pointwise网格 -> 舵偏计算/提取 -> Ma0.6 Fast Panel beta0/+5 -> 系数汇总。',
        'Fluent为16构型×5Ma×5状态=400工况/48网格；本轮各Ma自己的参考攻角、质量/CG及n_z；不填旧攻角。',
        'Linux包：兄弟目录MA37B_Base_New_Fluent_5Mach_5states；等待本轮参考攻角，生成完整包后上传，支持按Ma运行/提取。',
        '错误码非0立即停止后续；原生求解由用户启动；其它历史原生结果未参与。'])
    fluent_root=root.parent/'MA37B_Base_New_Fluent_5Mach_5states'
    (fluent_root/'results_analysis').mkdir(parents=True,exist_ok=True)
    for source,target in (('ma37b_fluent_multimach.py','run_fluent_batch.py'),
                          ('ma37b_fluent_multimach.sh','run_fluent_batch.sh'),
                          ('ma37b_fluent_cluster.py','run_fluent_cluster.py'),
                          ('ma37b_fluent_cluster.sh','run_fluent_cluster.sh'),
                          ('ma37b_fluent_cluster_README.md','集群运行说明.md'),
                          ('ma37b_fluent_multimach.jou.in','fluent_case.jou.in'),
                          ('ma37b_fluent_multimach_README.md','运行说明.md')):
        write_content(fluent_root/target,Path(__file__).with_name(source).read_bytes())
    if not (fluent_root/'cases_manifest.json').exists():
        base.record_stage(fluent_root,'新基准Fluent准备',[
            f'采用父级{fluent_root}；状态WAITING_CBAERO_REFERENCE_ANGLES；Fluent未运行，Pointwise本轮未运行。',
            f'依赖{root}本轮原生结果按每构型质量/CG与n_z求参考攻角；需要新Delta提供De+15/差动Da+10几何。',
            '已安装便于检查的Linux启动器、菜单、journal模板及运行说明；尚无工况表、manifest、外流场CAS或预填参考攻角。',
            '五组Ma/高度/n_z=0.6/5/1、1.4/13/1、4/29/1、8/44/0.89、12/52/0.75；16构型×五状态，共400工况/48共用网格。',
            'Flow Type为0.6/subsonic、1.4/supersonic、4/8/12/hypersonic；沿用当前空气/湍流及显式Steering其它参数，尚未验证高焓或网格精度。',
            '运行父级run_Base_Fluent_Prepare.bat后生成完整包；整个目录上传Linux，菜单或--mach/--all-mach选择计算与提取，--extract-only仅提取。',
            '旧Fluent原生结果未参与；本目录输入准备与Linux实际求解状态分别记录。'])
        batch.atomic_write(fluent_root/'results_analysis/fluent_preparation.json',base.json_bytes(dict(
            status='WAITING_CBAERO_REFERENCE_ANGLES',intended_cases=400,intended_meshes=48,fluent_solver='NOT_RUN')))
        base.description(fluent_root,'fluent_preparation.json记录当前准备状态；Linux启动器、模板、运行说明位于根目录；工况、manifest和外流场网格需等待本轮参考攻角，未用旧值占位。')
    return list(files)
