"""Locked 0/23 hardware mapping, reference mass and native structural checks."""

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
from pyNastran.bdf.bdf import read_bdf

from config import ProjectConfig
from Nastran.cbaero_hybrid_native import preserve_identical_inputs
from Nastran.generated_structure_validation import check_model
from Nastran.reference_material_mass import NSM_ID, assign_reference_mass, check_reference_mass, element_geometry, reference_element_masses, intrinsic_section_inertias, inertia_card_values
from Nastran.sculptor_material_map import SculptorMaterialMap, transform_structure
from Nastran.tail_mesh_refinement import refine_tail_mesh


def dump(path, value):
    path = Path(path);path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


def load_options(path):
    path = Path(path).resolve();options = json.loads(path.read_text(encoding='utf-8'))
    base = path.parent
    for key in ('reference_configuration', 'reference_mesh', 'target_mesh', 'sculptor_volume', 'target_definition', 'output_dir'):
        options[key] = (base/options[key]).resolve()
    return options, ProjectConfig.from_json(options['reference_configuration'])


def read_roles(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return {int(r['pid']): r['role'] for r in csv.DictReader(stream)}


def refine_closing_skin(model, maximum):
    end = max(model.nodes[n].xyz[0] for e in model.elements.values() if e.pid == 2 for n in e.node_ids)
    temporary = max(model.properties)+1
    for e in model.elements.values():
        if e.pid == 2 and all(abs(model.nodes[n].xyz[0]-end) < 1e-5 for n in e.node_ids):
            e.pid = temporary
    state = refine_tail_mesh(model, maximum, pid=temporary)
    for e in model.elements.values():
        if e.pid == temporary:
            e.pid = 2
    return state


def clone_hardware(model):
    cloned = copy.deepcopy(model)
    # BDF deepcopy re-derives nearly redundant MAT1 G; preserve the supplied card.
    cloned.materials = {mid: copy.copy(material) for mid, material in model.materials.items()}
    return cloned


def protected_geometry(reference, mapped):
    if reference.nodes.keys() != mapped.nodes.keys() or reference.elements.keys() != mapped.elements.keys():
        raise ValueError('Material GRID/element identities changed across configurations.')
    if any(e.node_ids != mapped.elements[eid].node_ids or e.pid != mapped.elements[eid].pid
           for eid, e in reference.elements.items()):
        raise ValueError('Mapped material connectivity or property identity changed.')
    if reference.rigid_elements.keys() != mapped.rigid_elements.keys() or any(
            r.raw_fields() != mapped.rigid_elements[eid].raw_fields() for eid, r in reference.rigid_elements.items()):
        raise ValueError('Locked connection topology changed across configurations.')
    if any(p.raw_fields() != mapped.properties[pid].raw_fields() for pid, p in reference.properties.items()):
        raise ValueError('Thickness or beam section changed across configurations.')
    if any(m.raw_fields() != mapped.materials[mid].raw_fields() for mid, m in reference.materials.items()):
        raise ValueError('Material constants changed across configurations.')
    return dict(status='PASS', material_and_section_cards='IDENTICAL', grid_and_element_ids='IDENTICAL',
                element_connectivity='IDENTICAL', locked_connection_topology='IDENTICAL')


def write_conserved_input(model, path, masses):
    # Freeze the actual written geometry before setting the mass/area or mass/length.
    # Small/slender inherited facets amplify otherwise harmless GRID formatting roundoff.
    with preserve_identical_inputs([path]):
        model.write_bdf(path, size=16, is_double=True)
    checked = read_bdf(path, xref=False, debug=False)
    for card in checked.nsms[NSM_ID]:
        card.value = masses[card.id]/element_geometry(checked, checked.elements[card.id])[0]
    inertias = intrinsic_section_inertias(checked,masses)
    for card in checked.masses.values():card.I = np.array(inertia_card_values(inertias[card.nid]))
    with preserve_identical_inputs([path]):
        checked.write_bdf(path, size=16, is_double=True)
    checked = read_bdf(path, xref=False, debug=False)
    return check_reference_mass(checked, masses)


def prepare(options, config):
    from project_io.cbaero_fem_reader import read_native_msh
    from Nastran.aft_cap_connections import restore_bdf_cap_supports
    root = options['output_dir'];analysis = root/'results_analysis'
    prior_counts = {}
    for name in ('reference_0','mapped_23'):
        prior_path = root/name/'results_analysis/analysis_summary.json'
        if prior_path.is_file():
            prior_counts[name] = json.loads(prior_path.read_text(encoding='utf-8')).get('solver_calls',0)
    reference_dir = root/'reference_0';target_dir = root/'mapped_23'
    reference_input = reference_dir/'main_sol103.bdf'
    source = root/'results_analysis/analysis_summary.json'
    state = dict(status='PREPARING', scope='LOCKED_CONFIGURATIONS_ONLY', solver_calls=0,
        reference_mesh=str(options['reference_mesh']), target_mesh=str(options['target_mesh']),
        reference_configuration=str(options['reference_configuration']), cases={})
    dump(source, state)
    source_configuration = json.loads(options['reference_configuration'].read_text(encoding='utf-8'))
    saved_configuration = reference_dir/'generation_config.json'
    configuration_changed = (saved_configuration.is_file() and
        json.loads(saved_configuration.read_text(encoding='utf-8')) != source_configuration)
    if not reference_input.is_file() or configuration_changed:
        from main import run_case_from_config
        run_case_from_config(config, run_sol144=False)
    dump(saved_configuration, source_configuration)
    roles_path = reference_dir/'results_analysis/structural_property_roles.csv'
    roles = read_roles(roles_path)
    print('LOCKED_READ_REFERENCE', flush=True)
    reference = read_bdf(reference_input, xref=False, debug=False)
    if reference.nsms:
        # Rebuilding this independent prepared case uses the physical density,
        # then replaces it exactly once with the same reference-mass formulation.
        reference.nsms.clear();reference.masses.clear()
        for material in reference.materials.values():
            material.rho = config.material_properties.density
    from Nastran.locked_morph_containment import repair_reference_frame_envelope
    frame_envelope = repair_reference_frame_envelope(reference, roles, config)
    refinement = dict(tail=refine_tail_mesh(reference, options['maximum_tail_edge_m']),
                      closing_skin=refine_closing_skin(reference, options['maximum_cap_edge_m']))
    _, cap = restore_bdf_cap_supports(reference, roles, config.internal_structure_min_clearance)
    field = SculptorMaterialMap.from_files(options['sculptor_volume'], options['target_definition'])
    native_a, native_b = read_native_msh(options['reference_mesh']), read_native_msh(options['target_mesh'])
    if (not np.array_equal(native_a.connectivity, native_b.connectivity)
            or not np.array_equal(native_a.region_ids, native_b.region_ids)):
        raise ValueError('Native Sculptor surface material identities differ.')
    prediction = field.apply(native_a.xyz)
    error = np.linalg.norm(prediction-native_b.xyz, axis=1)
    if error.max() > 1e-6:
        raise ValueError('The actual Sculptor control volumes do not reproduce this target surface.')
    state.update(refinement=refinement,frame_envelope_correction=frame_envelope,cap_supports=cap,
        sculptor_surface_check=dict(status='PASS', maximum_error_m=float(error.max()), rms_error_m=float(np.sqrt(np.mean(error**2)))))
    print('LOCKED_MAP_MATERIAL', flush=True)
    mapped = clone_hardware(reference)
    mapping = transform_structure(mapped, field)
    protection = protected_geometry(reference, mapped)
    masses = reference_element_masses(reference)
    analysis.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(analysis/'reference_material_mass.npz', element_ids=np.asarray(list(masses), dtype=np.int64),
                        mass_kg=np.asarray(list(masses.values())), physical_density_kg_m3=config.material_properties.density)
    for case, model in ((reference_dir, reference), (target_dir, mapped)):
        destination = case/'results_analysis';destination.mkdir(parents=True, exist_ok=True)
        if case != reference_dir:
            (destination/'structural_property_roles.csv').write_bytes(roles_path.read_bytes())
        print('LOCKED_GEOMETRY_CHECK '+case.name, flush=True)
        geometry = check_model(model, roles)
        state['cases'][case.name] = dict(status='PREPARING_MASS',geometry=geometry)
        dump(source, state)
        mass = assign_reference_mass(model, masses)
        model.methods[1].v1 = None;model.methods[1].v2 = None
        model.methods[1].nd = 50;model.methods[1].norm = 'MASS';model.methods[1].shfscl = 8.
        path = case/'main_sol103.bdf'
        readback = write_conserved_input(model, path, masses)
        inertia = np.asarray(readback['mass_properties']['inertia_cg_kg_m2'])
        geometry.update(inertia_cg_components_kg_m2=[inertia[0,0],inertia[1,1],inertia[2,2],-inertia[0,1],-inertia[0,2],-inertia[1,2]], native_status='NOT_RUN', mass_kg=readback['mass_properties']['mass_kg'],
                        cg_m=readback['mass_properties']['cg_m'], reference_material_mass_check='PASS',
                        geometric_material_mass_kg=geometry['mass_kg'],
                        inertia_cg_kg_m2=readback['mass_properties']['inertia_cg_kg_m2'])
        dump(destination/'generated_structure_check.json', geometry)
        case_state = dict(status='PREPARED_NOT_RUN', mapping=mapping if case == target_dir else {'status':'REFERENCE'},
            hardware_protection=protection, physical_density_kg_m3=config.material_properties.density,
            solver_mass_representation='POSITIVE_REFERENCE_ELEMENT_NSM_PLUS_INTRINSIC_SECTION_INERTIA',
            mass_check=readback, expected_mass_properties=readback['mass_properties'],
            source_reference_configuration=str(options['reference_configuration']), solver_calls=prior_counts.get(case.name,0))
        dump(destination/'analysis_summary.json', case_state)
        state['cases'][case.name] = dict(status='PREPARED_NOT_RUN', directory=str(case),
            mass_properties=readback['mass_properties'], geometry_status='PASS')
        print('LOCKED_MASS_PASS '+case.name+' '+str(mass['mass_properties']['mass_kg']), flush=True)
    state.update(status='PREPARED_NOT_RUN', mapping=mapping, hardware_protection=protection,
        reference_mass_kg=sum(masses.values()), actual_source_note='Corrected 0 mesh hardware; no independent regeneration of target hardware.',
        material_map_assumption='Strain-free locked equivalent configurations; Sculptor geometry mapping is not a finite-strain material or detailed mechanism solution.')
    dump(source, state)
    (root/'任务说明.txt').write_text('本任务仅评价0/23号各自锁定构型，输出reference_0与mapped_23。两者共用0号修正硬件与逐单元参考质量，Sculptor控制体来自配置指定VOL/DEF。\n'
        '只准备不求解；--run后执行必要SOL103及SOL101连接/刚度核验。原BG_test模型和既有静弹/ASE不替换。\n'
        'reference_material_mass.npz为可复现的参考材料质量输入，NSM仅作为这份材料质量的求解表示，不是补足目标总质量。\n'
        '当前状态见results_analysis/analysis_summary.json；各算例原生输入输出直接位于其对应目录。\n',encoding='utf-8')
    # These two includes were only the generator's intermediate representation;
    # the final case now has one complete SOL103 input.
    for name in ('structure_model_modal.bdf','surface_beam_modal_coupling.bdf','任务说明.txt'):
        path = reference_dir/name
        if path.is_file():
            path.unlink()
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('project_config_locked_morph_dual.json'))
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--postprocess-only', action='store_true')
    args = parser.parse_args()
    if args.run and args.postprocess_only:
        parser.error('--run and --postprocess-only are mutually exclusive')
    options, config = load_options(args.config)
    try:
        if not args.postprocess_only:
            prepare(options, config)
        if args.run or args.postprocess_only:
            from Nastran.locked_morph_results import run_checks
            run_checks(options, config, run_requested=args.run)
    except Exception as error:
        path = options['output_dir']/'results_analysis/analysis_summary.json'
        state = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
        state.update(status='FAILED', error=str(error));dump(path, state)
        raise


if __name__ == '__main__':
    main()
