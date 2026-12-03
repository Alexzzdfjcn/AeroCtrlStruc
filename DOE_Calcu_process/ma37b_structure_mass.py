"""Build each body-design sample using the current shell/internal-structure generator.

This prepares and reads a BDF only; it never invokes MSC Nastran.
"""
import json
import csv
from pathlib import Path
import sys
from copy import deepcopy

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from config import ProjectConfig
from project_io.surface_reader import read_surface_mesh
from mesh.mesh_preprocess import prepare_surface_mesh
from Nastran.internal_structure import augment_with_internal_structure
from Nastran.structural_model import write_structural_model_modal
from Nastran.spline_writer import write_surface_beam_modal_coupling
from Nastran.case_control import write_main_sol103
from Nastran.generated_structure_validation import check_model
from pyNastran.bdf.bdf import read_bdf


def build_mass(shape, source_config):
    folder = Path(shape['folder'])/'structure'
    folder.mkdir(parents=True, exist_ok=True)
    results = folder/'results_analysis'
    results.mkdir(exist_ok=True)
    output = folder/'structure.bdf'
    summary = results/'mass_properties.json'
    roles_file = results/'structural_property_roles.csv'
    config = ProjectConfig.from_json(source_config)
    config = deepcopy(config)
    config.input_mesh = str(Path(shape['msh']).resolve())
    config.input_dat = ''
    config.input_format = 'cbaero_msh'
    config.output_dir = str(folder.resolve())
    config.case_name = shape['name']
    config.active_mass_case = ''
    config.export_csv = False
    config.nastran_cleanup_previous_results = False
    config.sol101_enabled = config.sol144_enabled = config.sol145_enabled = False
    config.sol103_enabled = True
    config.shell_wingbox_generation_enabled = True
    if output.is_file() and summary.is_file():
        previous = json.loads(summary.read_text(encoding='utf-8'))
        if (previous['input_mesh'] != config.input_mesh or previous['source_config'] != str(Path(source_config).resolve())
                or output.stat().st_mtime_ns < Path(shape['msh']).stat().st_mtime_ns
                or output.stat().st_mtime_ns < Path(source_config).stat().st_mtime_ns):
            raise ValueError(f'已有结构来源不一致或已过期，未覆盖：{folder}')
        model = read_bdf(str(output), xref=False, validate=True, debug=False)
        with roles_file.open(encoding='utf-8', newline='') as stream:
            roles = {int(row['pid']): row['role'] for row in csv.DictReader(stream)}
        state = check_model(model, roles)
    else:
        if output.exists() or summary.exists():
            raise ValueError(f'已有不完整结构，未覆盖：{folder}')
        print(f"[结构生成] {shape['name']}：内部梁板与连接",flush=True)
        dataset = read_surface_mesh(shape['msh'], 'cbaero_msh')
        mesh = prepare_surface_mesh(dataset, config, mesh_role='structural')
        internal = augment_with_internal_structure(mesh, None, config)
        roles = {}
        for element in internal.beam_elements+internal.internal_shell_elements:
            roles.setdefault(element.pid, set()).add(element.component_name)
        roles = {pid: '; '.join(sorted(names)) for pid, names in roles.items()}
        with roles_file.open('w',encoding='utf-8',newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow(['pid','role'])
            writer.writerows(sorted(roles.items()))
        material = write_structural_model_modal(mesh, config, folder/'material.bdf', internal)
        connections = write_surface_beam_modal_coupling(config, folder/'connections.bdf', internal)
        main = write_main_sol103(config, folder/'main_sol103.bdf', material.name, connections.name, '')
        print(f"[结构回读] {shape['name']}：质量/质心与输入检查",flush=True)
        model = read_bdf(str(main), xref=False, validate=True, debug=False)
        state = check_model(model, roles)
        model.write_bdf(str(output), size=16, is_double=False)
        for temporary in (main, material, connections):
            temporary.unlink()
        reread = read_bdf(str(output), xref=False, validate=True, debug=False)
        again = check_model(reread, roles)
        import numpy as np
        if not np.allclose([state['mass_kg'], *state['cg_m']], [again['mass_kg'], *again['cg_m']], rtol=1e-12, atol=1e-10):
            raise ValueError('结构写卡回读后的质量/质心不一致')
        state = again
    state.update(shape_id=shape['id'], shape=shape['name'], input_mesh=config.input_mesh,
                 source_config=str(Path(source_config).resolve()), bdf=str(output.resolve()),
                 mass_definition='structural_material_self_weight; same material/thickness/section rules; no fuel/equipment budget',
                 native_status='NOT_RUN', solver_calls=0)
    summary.write_text(json.dumps(state, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    (results/'文件说明.txt').write_text('mass_properties.json：本构型BDF回读的结构材料质量kg、BASIC质心m和质心惯量kg·m²；材料几何/输入连接检查。未运行模态或刚度求解。\n',encoding='utf-8')
    return state
