"""CBAERO FEM reference structure and native rigid/flexible SOL144 workflow."""

import json
from pathlib import Path

import numpy as np

from project_io.cbaero_fem_reader import CbaeroSurface, match_mesh, read_fem, read_native_msh
from Nastran.cbaero_loads import (closed_surface_check, export_fem, mapped_pressure_loads,
                                 native_pressure_state, resultant)
from Nastran.output_layout import describe_task_directory, write_result_text
from Nastran.sol144_results import write_csv
from Nastran.structure_sections import SKIN_PIDS, _model_mass
from Nastran.structure_trim import _read_structure
from Nastran.wingbox_stiffness import clean_model


LABEL = 'CBAERO_HYBRID_TRIM'
AXES = ('Fx', 'Fy', 'Fz', 'Mx', 'My', 'Mz')


def selected_cases(config):
    cases = [('mesh_7296', 7296, 1e-8)]
    if config.caero_mesh_convergence_enabled:
        cases.append(('mesh_29184', 29184, 1e-8))
    if config.sol144_cbaero_hybrid.get('tolerance_verification_enabled', False):
        cases.append(('tolerance_7296_1e-9', 7296, 1e-9))
    return cases


def prepare_sources(options, root, run_requested):
    control_source = options.get('control_effect_source', 'cbaero_secant')
    expected = [0.] if control_source == 'caero' else [0., 20.]
    if control_source not in ('caero', 'cbaero_secant'):
        raise ValueError('Unknown hybrid control_effect_source: '+str(control_source))
    if [float(s['elevator_deg']) for s in options['sources']] != expected:
        raise ValueError(f'{control_source} requires CBAERO elevator sources {expected}.')
    records, meshes, sources, states = [], [], [], []
    baseline=None
    if options.get('reference_baseline_dir'):
        saved=Path(options['reference_baseline_dir'])/'results_analysis/analysis_summary.json'
        baseline=json.loads(saved.read_text(encoding='utf-8'))
    for spec in options['sources']:
        source = Path(spec['directory']).resolve()
        work = root/f'cbaero_elev_{spec["elevator_deg"]:g}'
        if baseline is None:
            describe_task_directory(work, 'CBTPS无裕量导出表面FEM、LOD压力与同工况状态，供结构及基准载荷读取。',
                inputs=[source], outputs=['FemLoadCases/*.fem、*.lod', 'ADBLoadCases/'],
                parameters={'来源舵偏/°': spec['elevator_deg']})
        if baseline is not None:
            matches=[r for r in baseline['exports'] if float(r['elevator_deg'])==float(spec['elevator_deg'])
                     and Path(r['source_directory']).resolve()==source]
            if len(matches)!=1:raise ValueError('The baseline pressure export source is ambiguous.')
            record=dict(matches[0],reused_native=True)
            for key in ('fem','lod','state_file'):
                record[key]=Path(record[key])
                if not record[key].is_file():raise ValueError('Missing baseline pressure export: '+str(record[key]))
        else:
            record = export_fem(source, work, options['cbaero_install'], run_requested=run_requested)
        if baseline is None:describe_task_directory(work, parameters=record['condition'], state=record)
        record['elevator_deg'] = float(spec['elevator_deg'])
        records.append(record)
        if not record['fem'].is_file() or not record['lod'].is_file():
            continue
        mesh = read_fem(record['fem'], record['lod'])
        record['surface_topology'] = closed_surface_check(mesh)
        native = read_native_msh(source/(source.name+'.msh'))
        nodes, faces = match_mesh(native, mesh)
        if (len(nodes), len(faces), set(native.region_ids)) != (7283, 14562, set(range(4, 14))):
            raise ValueError('Unexpected MA37 surface size or physical regions.')
        if 'state_file' not in record:
            candidates = list((work/'ADBLoadCases').glob('*.Mach_*.tecplot.dat'))
            if len(candidates) != 1:
                continue
            record['state_file'] = candidates[0]
        state = native_pressure_state(record['state_file'], mesh, record['condition']['q_pa'])
        mesh.physical_regions = native.region_ids[faces]
        meshes.append(mesh); sources.append(native); states.append(state)
    for key, expected in (('mach', 4.), ('alpha_deg', 0.), ('beta_deg', 0.)):
        if any(abs(r['condition'][key]-expected) > 1e-8 for r in records):
            raise ValueError('The requested CBAERO Mach / alpha / beta is not present.')
    if len(records)==2 and abs(records[0]['condition']['q_pa']-records[1]['condition']['q_pa']) > .01:
        raise ValueError('CBAERO cases have different dynamic pressures.')
    if len(states)==2 and abs(states[0]['p_inf_pa']-states[1]['p_inf_pa'])>.001:
        raise ValueError('The two control cases have different native freestream static pressures.')
    if len(sources)==2 and not np.array_equal(sources[0].region_ids,sources[1].region_ids):
        raise ValueError('The two control geometries have different physical region identities.')
    return records, meshes, sources, states


def prepare_structure(options, surface, native_surface, root):
    source = _read_structure(options['structure_source'])
    model = clean_model(source)
    skin = [e for e in model.elements.values() if e.type == 'CTRIA3' and e.pid in SKIN_PIDS.values()]
    ids = np.array(sorted({n for e in skin for n in e.node_ids}))
    reference = CbaeroSurface(ids, np.array([model.nodes[n].xyz for n in ids]),
        np.array([e.eid for e in skin]), np.array([e.node_ids for e in skin]), np.array([e.pid for e in skin]))
    nodes, faces = match_mesh(reference, surface)
    _, source_faces = match_mesh(native_surface, surface)
    mapping = {int(n): str(v) for n, v in options['region_map'].items()}
    if set(mapping) != set(range(4, 14)):
        raise ValueError('An explicit physical region map for all ten surface components is required.')
    structural_ids = reference.node_ids[nodes]
    lookup = dict(zip(map(int, surface.node_ids), map(int, structural_ids)))
    node_rows, face_rows = [], []
    for fem_id, nid, xyz in zip(surface.node_ids, structural_ids, surface.xyz):
        node_rows.append(dict(record='NODE', fem_id=int(fem_id), structural_id=int(nid),
                             coordinate_change_m=float(np.linalg.norm(model.nodes[nid].xyz-xyz))))
        model.nodes[nid].xyz = xyz.copy()
    surface_xyz = surface.triangles_xyz()
    for index, face in enumerate(faces):
        element = model.elements[int(reference.triangle_ids[face])]
        region = int(native_surface.region_ids[source_faces[index]])
        pid = SKIN_PIDS[mapping[region]]
        if element.pid != pid:
            raise ValueError('FEM region mapping disagrees with the actual current structural skin.')
        original = np.array([source.nodes[n].xyz for n in element.node_ids])
        new = surface_xyz[index]
        conn = [lookup[int(n)] for n in surface.connectivity[index]]
        # Retain structural shell normal / local material orientation.
        if np.dot(np.cross(original[1]-original[0], original[2]-original[0]),
                  np.cross(new[1]-new[0], new[2]-new[0])) < 0:
            conn[1], conn[2] = conn[2], conn[1]
        element.nodes = conn
        face_rows.append(dict(record='TRIANGLE', fem_id=int(surface.triangle_ids[index]),
                              structural_id=element.eid, physical_region=region, component=mapping[region], pid=pid))
    root.mkdir(parents=True, exist_ok=True)
    from Nastran.cbaero_hybrid_native import preserve_identical_inputs
    with preserve_identical_inputs([root/'structure.bdf']):
        model.write_bdf(str(root/'structure.bdf'), size=16)
    if options.get('reference_baseline_dir'):
        baseline=Path(options['reference_baseline_dir'])/'structure.bdf'
        if baseline.read_bytes()!=(root/'structure.bdf').read_bytes():
            raise ValueError('Reference correction must preserve the baseline physical structure exactly.')
    mass = _model_mass(model)
    write_csv(root/'results_analysis/surface_structure_identity.csv', node_rows+face_rows)
    return model, structural_ids, mass


def prepare_loads(records, surfaces, native, states, root, cg):
    nodal, panels, regions, comparisons = [], [], [], []
    for record, mesh, original, state in zip(records, surfaces, native, states):
        forces, groups, face_forces, centers, areas = mapped_pressure_loads(
            surfaces[0], native[0], mesh, original, state['p_inf_pa'])
        nodal.append(forces)
        for eid, group, native_region, p, center, area, force in zip(mesh.triangle_ids, groups, mesh.region_ids,
                                                                   mesh.pressure_pa, centers, areas, face_forces):
            panels.append(dict(elevator_deg=record['elevator_deg'], triangle_id=int(eid),
                region_id=int(group), native_fem_region=int(native_region),
                absolute_pressure_pa=float(p), net_pressure_pa=float(p-state['p_inf_pa']),
                area_m2=float(np.linalg.norm(area)), **dict(zip(('x_m','y_m','z_m'), center)),
                **dict(zip(('Fx_N','Fy_N','Fz_N'), force))))
        for group in sorted(set(groups)):
            selected = groups == group
            regions.append(dict(elevator_deg=record['elevator_deg'], region_id=int(group),
                **dict(zip(AXES, resultant(centers[selected], face_forces[selected], cg)))))
        q = record['condition']['q_pa']
        condition=record['condition']
        reference=np.array([condition[k] for k in ('X_cg','Y_cg','Z_cg')])
        factors=q*condition['Sref']*np.array([1.,1.,1.,condition['Bref'],condition['Cref'],condition['Bref']])
        total=resultant(centers,face_forces,reference)
        source_dir = Path(record['source_directory'])
        for i, axis in enumerate(('CFx','CFy','CFz','CMx','CMy','CMz')):
            words = (source_dir/f'{source_dir.name}.{axis}.Pres.dat').read_text().splitlines()[-1].split()
            native_coefficient = float(words[-1])
            comparisons.append(dict(elevator_deg=record['elevator_deg'], axis=axis,
                original_pres_coefficient=native_coefficient,
                lod_integrated_coefficient=total[i]/factors[i],
                dimensional_difference=total[i]-native_coefficient*factors[i],
                pressure_basis='CBTPS_LOD_PA_AFTER_NATIVE_PROCESSING'))
    write_csv(root/'results_analysis/cbaero_panel_pressure_loads.csv', panels)
    write_csv(root/'results_analysis/cbaero_region_resultants.csv', regions)
    write_csv(root/'results_analysis/cbaero_source_comparison.csv', comparisons)
    return nodal[0], (nodal[1]-nodal[0])/np.deg2rad(20.) if len(nodal)==2 else None


def trim_domain(delta_rad, allow_extrapolation=True, limit_deg=30., *, control_effect_source='cbaero_secant'):
    degrees = float(np.rad2deg(delta_rad))
    if control_effect_source == 'caero':
        return dict(elevator_deg=degrees, elevator_rad=float(delta_rad),
            elevator_margin_deg=limit_deg-abs(degrees), control_effect_source='caero',
            diagnostic_status='CAERO_LINEAR_CONTROL',
            elevator_limit_status='OUTSIDE_LIMIT' if abs(degrees)>limit_deg else 'WITHIN_LIMIT')
    extrapolated = degrees < 0. or degrees > 20.
    return dict(elevator_deg=degrees, elevator_rad=float(delta_rad),
        weight_elev_20=degrees/20., weight_elev_0=1.-degrees/20.,
        elevator_margin_deg=limit_deg-abs(degrees),
        diagnostic_status=('CONCEPT_DIAGNOSTIC_EXTRAPOLATED' if extrapolated else 'WITHIN_SOURCE_INTERVAL'),
        extrapolation_allowed=bool(allow_extrapolation or not extrapolated),
        elevator_limit_status='OUTSIDE_LIMIT' if abs(degrees)>limit_deg else 'WITHIN_LIMIT')


def _summary(root, record):
    write_result_text(root/'analysis_summary.json', json.dumps(record, ensure_ascii=False, indent=2,
        default=lambda x: str(x) if isinstance(x, Path) else x.tolist() if isinstance(x, np.ndarray) else x.item()), encoding='utf-8')


def run_hybrid(config, *, run_requested=False):
    root = Path(config.output_dir).resolve()
    options = config.sol144_cbaero_hybrid
    from Nastran.cbaero_one_g import validate_trim_mode
    validate_trim_mode(options)
    protected=[Path(s['directory']).resolve() for s in options.get('sources',[])]
    if options.get('structure_source'):
        protected.append(Path(options['structure_source']).resolve().parent)
    if options.get('reference_baseline_dir'):
        protected.append(Path(options['reference_baseline_dir']).resolve())
    if any(root==p or root.is_relative_to(p) or p.is_relative_to(root) for p in protected):
        raise ValueError('The hybrid output directory must be independent of all source directories.')
    root.mkdir(parents=True, exist_ok=True)
    summary = dict(label=LABEL, status='RUNNING' if run_requested else 'PREPARED_NOT_RUN',
                   run_requested=run_requested, output_dir=str(root), cases={},
                   control_effect_source=options.get('control_effect_source','cbaero_secant'))
    if options.get('reference_result_dir'):
        summary['reference_result_dir']=str(Path(options['reference_result_dir']).resolve())
    summary['trim_reference_method']=options.get('trim_reference_method','point')
    if options.get('reference_baseline_dir'):
        summary['reference_baseline_dir']=str(Path(options['reference_baseline_dir']).resolve())
        summary['adoption_status']='NOT_ADOPTED'
    _summary(root, summary)
    write_result_text(root/'results_analysis/cbaero_hybrid_trim_report.md',
        '# CBAERO混合配平\n\n本次状态：'+summary['status']+'。最终结果将在本次计算完成后更新。\n',encoding='utf-8')
    try:
        records, surfaces, native, states = prepare_sources(options, root, run_requested)
        for record, spec in zip(records, options['sources']):
            record['source_directory'] = str(Path(spec['directory']).resolve())
        summary['exports'] = [{k:v for k,v in r.items() if k != 'original_state_file'} for r in records]
        if len(surfaces) != len(records):
            if run_requested:
                raise ValueError('Complete native FEM/LOD and pressure states are required for every source.')
            _summary(root, summary); return summary
        model, structural_ids, mass = prepare_structure(options, surfaces[0], native[0], root)
        summary['mass_properties'] = mass
        f0, fd = prepare_loads(records, surfaces, native, states, root, np.asarray(mass['cg_m']))
        summary['pressure_state'] = [{k:v for k,v in s.items() if k != 'cp'} for s in states]
        summary['source_warning'] = ('SOURCE_RUN_COMPLETION_UNCONFIRMED' if any(
            r['condition'].get('source_completion')=='SOURCE_RUN_COMPLETION_UNCONFIRMED' for r in records)
            else 'NO_CRASH_RECORD_PRESENT')
        _summary(root, summary)
        from Nastran.cbaero_hybrid_run import run_native_cases
        run_native_cases(config, options, root, model, structural_ids, mass,
                         surfaces[0], f0, fd, summary, run_requested)
    except Exception as exc:
        summary.update(status='FAILED', failure_reason=str(exc))
        _summary(root, summary)
        write_result_text(root/'results_analysis/cbaero_hybrid_trim_report.md',
            '# CBAERO混合配平\n\n本次状态：FAILED。\n\n原因：'+str(exc)+'\n\n已生成的原生算例保留，未发布通过结论。\n',encoding='utf-8')
        raise
    _summary(root, summary)
    return summary
