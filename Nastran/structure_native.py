"""Independent native static/modal checks for preliminary rectangular wing caps.

The geometry gate precedes deck preparation and every solver call.  A failed
section fit therefore produces evidence headers, never fabricated compliance.
"""

from __future__ import annotations

from Nastran.output_layout import describe_task_directory, open_result, read_result_text, result_is_file, write_result_text

import copy
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran.ase_validation import solver_messages
from Nastran.flutter_search import read_modal_eigenvalues_f06, subspace_mac
from Nastran.pynastran_adapter import new_bulk_model, write_bulk_include, write_case_control_deck
from Nastran.runner import run_nastran


STATIC_FIELDS = ['variant', 'component', 'subcase', 'load_type', 'station',
    'span_fraction', 'displacement_m', 'rotation_rad', 'root_region', 'native_op2']
COMPARISON_FIELDS = ['component', 'load_type', 'quantity', 'station', 'beam_shell_value',
    'explicit_reference_value', 'relative_difference', 'reference_refinement_change', 'status']
MODAL_FIELDS = ['variant', 'mode', 'eigenvalue', 'frequency_hz', 'generalized_mass', 'classification', 'native_f06']
MATCH_FIELDS = ['baseline_mode', 'current_mode', 'baseline_frequency_hz', 'current_frequency_hz',
    'relative_frequency_difference', 'physical_translation_mac', 'subspace_mac', 'identity_status', 'status']


def _csv(path, rows, fields):
    with open_result(Path(path), 'w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _hash(path):
    digest = hashlib.sha256()
    with open_result(Path(path), 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _read_model(path):
    from pyNastran.bdf.bdf import read_bdf
    return read_bdf(str(path), punch=True, xref=False, validate=False, debug=False)


def _op2(path, results):
    from cpylog import SimpleLogger
    from pyNastran.op2.op2 import read_op2
    return read_op2(str(path), include_results=results, debug=False,
                    build_dataframe=False, log=SimpleLogger(level='error'))


def section_motion(xyz, translations):
    """Fit reference translation/rotation; not a mass modal decomposition."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape[0] < 3 or xyz.shape[1:] != (3,):
        raise ValueError('A section measurement needs at least three physical GRID points.')
    blocks = []
    for x, y, z in xyz - xyz.mean(axis=0):
        blocks.append(np.array([[1, 0, 0, 0, z, -y], [0, 1, 0, -z, 0, x], [0, 0, 1, y, -x, 0]]))
    mapping = np.vstack(blocks)
    if np.linalg.matrix_rank(mapping) < 6:
        raise ValueError('Section measurement cannot identify all six reference motions.')
    return np.linalg.lstsq(mapping, np.asarray(translations).ravel(), rcond=None)[0]


def unit_section_forces(xyz, force, moment):
    """Distribute one resultant without imposing a rigid tip section."""
    xyz = np.asarray(xyz, dtype=float)
    blocks = []
    for x, y, z in xyz - xyz.mean(axis=0):
        blocks.append(np.vstack((np.eye(3), [[0, -z, y], [z, 0, -x], [-y, x, 0]])))
    mapping = np.hstack(blocks)
    wanted = np.r_[force, moment].astype(float)
    values = np.linalg.lstsq(mapping, wanted, rcond=None)[0]
    if np.linalg.norm(mapping @ values - wanted) > 1e-10:
        raise ValueError('Section cannot represent the requested unit resultant.')
    return values.reshape(-1, 3)


def bending_axes(axis):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    direction = np.array([0., 0., 1.])
    direction -= direction.dot(axis) * axis
    if np.linalg.norm(direction) < 1e-8:
        direction = np.array([1., 0., 0.])
        direction -= direction.dot(axis) * axis
    direction /= np.linalg.norm(direction)
    return direction, np.cross(axis, direction)


def strict_relative_pass(actual, reference):
    """Strict 5%; no arbitrary relative error for an unmeasurable response."""
    if not np.isfinite([actual, reference]).all() or abs(reference) <= 1e-16:
        return None, False
    error = abs(actual / reference - 1)
    return float(error), error < .05


def _bulk_without_analysis(model):
    model = copy.deepcopy(model)
    for name in ('spcs', 'spcadds', 'loads', 'load_combinations', 'methods', 'nsms', 'nsmadds', 'masses'):
        getattr(model, name).clear()
    model.case_control_deck = None
    model.params.clear()
    return model


def local_wingbox(source, measurement):
    """Extract actual shell/cap topology, not a geometry replacement coupon."""
    model = _bulk_without_analysis(_read_model(source))
    selected = set(map(int, measurement['element_ids']))
    if not selected or not selected.issubset(model.elements):
        raise ValueError('Local wing-box element inventory is missing or inconsistent.')
    model.elements = {eid: element for eid, element in model.elements.items() if eid in selected}
    used = {n for element in model.elements.values() for n in element.node_ids if n is not None}
    model.rigid_elements = {eid: element for eid, element in model.rigid_elements.items()
                            if set(element.node_ids).issubset(used)}
    model.nodes = {nid: node for nid, node in model.nodes.items() if nid in used}
    if not set(map(int, measurement['root_nodes'])).issubset(used):
        raise ValueError('Clamp nodes are not contained in the local wing-box model.')
    return model


def explicit_cap_reference(model, sections, level=0):
    """Replace each cap by a swept CHEXA8 rectangle; retain all shell cards.

    Coincident solid nodes are merged.  RBE3 section averages associate existing
    center-line GRID points with the explicit cap, while allowing section warping.
    These interpolation constraints are recorded and audited by modal checks.
    """
    if level not in (0, 1, 2):
        raise ValueError('At most three independent reference mesh levels are permitted.')
    # Preserve the accepted skin/cap bond.  A new section-average equation may
    # not reuse DOFs that are already dependent in that bond.  The default
    # RBE3 dependent set is REFGRID/REFC; UM explicitly replaces that set.
    dependent = {}
    for rigid in model.rigid_elements.values():
        if rigid.type == 'RBE3':
            nodes = rigid.Gmi if rigid.Gmi else [rigid.refgrid]
        elif rigid.type in ('RBE2', 'RBE1'):
            nodes = rigid.Gmi
        else:
            raise ValueError(f'REFERENCE_CONNECTION_NOT_SUPPORTED: {rigid.type} {rigid.eid} dependency not audited.')
        for node in nodes:
            dependent[int(node)] = rigid.eid
    for section in sections:
        element = model.elements.get(int(section['eid']))
        if element is None:
            continue
        for node in (element.ga,element.gb):
            if node in dependent:
                raise ValueError(f'REFERENCE_CONNECTION_NOT_SUPPORTED: cap GRID {node} is already dependent '
                                 f'in rigid element {dependent[node]}; preserve the skin bond and redesign '
                                 'the solid-face interpolation before native verification.')
    model = copy.deepcopy(model)
    next_nid = max(model.nodes, default=0) + 1
    next_eid = max([*model.elements, *model.rigid_elements], default=0) + 1
    next_pid = max(model.properties, default=0) + 1
    solid_pids, coordinate_ids, faces = {}, {}, {}
    additions = []
    subdivisions = 2 ** (level + 1)
    for section in sections:
        eid = int(section['eid'])
        if eid not in model.elements:
            continue
        element = model.elements[eid]
        if element.type != 'CBEAM':
            raise ValueError('The explicit reference cap inventory contains a non-CBEAM element.')
        width, thickness = float(section['b_m']), float(section['t_m'])
        y = np.asarray(section['width_axis_basic'], dtype=float)
        z = np.asarray(section['thickness_axis_basic'], dtype=float)
        a = np.asarray(model.nodes[element.ga].xyz, dtype=float) + np.asarray(section['offset_a_m'])
        b = np.asarray(model.nodes[element.gb].xyz, dtype=float) + np.asarray(section['offset_b_m'])
        length = np.linalg.norm(b-a)
        x = (b-a)/length
        if (width <= 0 or thickness <= 0 or length <= 0
                or abs(np.linalg.norm(y)-1) > 1e-6 or abs(np.linalg.norm(z)-1) > 1e-6
                or max(abs(x.dot(y)), abs(x.dot(z)), abs(y.dot(z))) > 1e-6
                or np.dot(np.cross(x, y), z) < 1-1e-6):
            raise ValueError('Invalid rectangular cap sweep geometry or local axes.')
        mid = model.properties[element.pid].mid
        if mid not in solid_pids:
            solid_pids[mid] = next_pid
            model.add_psolid(next_pid, mid)
            next_pid += 1
        nz, ny = subdivisions, subdivisions
        nx = max(2, math.ceil(length / max(width/subdivisions, thickness/subdivisions)))
        grid = {}
        for i in range(nx+1):
            for j in range(ny+1):
                for k in range(nz+1):
                    point = a + (b-a)*i/nx + y*width*(j/ny-.5) + z*thickness*(k/nz-.5)
                    key = tuple(np.round(point, 10))
                    if key not in coordinate_ids:
                        coordinate_ids[key] = next_nid
                        model.add_grid(next_nid, point)
                        next_nid += 1
                    grid[i, j, k] = coordinate_ids[key]
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    nodes = [grid[p] for p in ((i,j,k),(i+1,j,k),(i+1,j+1,k),(i,j+1,k),
                            (i,j,k+1),(i+1,j,k+1),(i+1,j+1,k+1),(i,j+1,k+1))]
                    model.add_chexa(next_eid, solid_pids[mid], nodes)
                    next_eid += 1
        for original, end in ((element.ga, 0), (element.gb, nx)):
            faces.setdefault(original, set()).update(grid[end,j,k] for j in range(ny+1) for k in range(nz+1))
        additions.append(dict(original_eid=eid, b_m=width, t_m=thickness, axial_cells=nx,
                              width_cells=ny, thickness_cells=nz, reference_level=level))
        del model.elements[eid]
    if not additions:
        raise ValueError('Independent reference contains no explicit rectangular caps.')
    for original, nodes in sorted(faces.items()):
        model.add_rbe3(next_eid, original, '123456', [1.], ['123'], [sorted(nodes)])
        next_eid += 1
    return model, faces, additions


def _write_static(directory, model, measurement, *, faces=None):
    model = _bulk_without_analysis(model)
    for nid in measurement['root_nodes']:
        if faces and nid in faces:
            model.add_spc1(1, '123', sorted(faces[nid]))
        else:
            model.add_spc1(1, '123456', [int(nid)])
    model.add_param('POST', [-1])
    model.add_param('GRDPNT', [0])
    axis = np.asarray(measurement['axis'], dtype=float)
    axis /= np.linalg.norm(axis)
    directions = bending_axes(axis)
    cases, loads = ['ECHO = NONE', 'SPC = 1', 'RESVEC = NO'], []
    tip = measurement['tip']
    for sid, kind in enumerate(('torsion', 'bending_1', 'bending_2'), 1):
        forces = unit_section_forces(tip['xyz'], np.zeros(3) if sid == 1 else directions[sid-2],
                                     axis if sid == 1 else np.zeros(3))
        for nid, force in zip(tip['nodes'], forces):
            magnitude = float(np.linalg.norm(force))
            if magnitude:
                model.add_force(sid, int(nid), magnitude, force / magnitude)
        loads.append(dict(subcase=sid, type=kind, forces=forces.tolist(), nodes=list(tip['nodes'])))
        cases += [f'SUBCASE {sid}', f'  LABEL = {kind} unit load', f'  LOAD = {sid}',
                  '  DISPLACEMENT(PLOT) = ALL', '  SPCFORCES(PLOT,PRINT) = ALL']
    write_bulk_include(model, directory/'structure.bdf', size=16)
    write_case_control_deck(directory/'main_sol101.bdf', 101, 'Independent wing-box compliance', [],
                           cases, ["INCLUDE 'structure.bdf'"])
    return loads


def _write_modal(directory, source):
    model = _bulk_without_analysis(_read_model(source) if isinstance(source, (str, Path)) else source)
    model.add_param('POST', [-1])
    model.add_param('GRDPNT', [0])
    model.add_eigrl(1, nd=50, norm='MASS')
    write_bulk_include(model, directory/'structure.bdf', size=16)
    write_case_control_deck(directory/'main_sol103.bdf', 103, 'Preliminary structure free modes', [],
                           ['ECHO = NONE', 'RESVEC = NO', 'METHOD = 1', 'DISPLACEMENT(PLOT) = ALL'],
                           ["INCLUDE 'structure.bdf'"])


def _job_directory(destination, label):
    directory = Path(destination)/label
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def native_mass_properties(output):
    """Recover basic-frame CG and inertia from native rigid-body mass matrix."""
    records = list(output.grid_point_weight.values())
    if len(records) != 1 or records[0].reference_point != 0:
        raise ValueError('Native GRDPNT=0 rigid-body mass matrix is missing or ambiguous.')
    return _mass_matrix_properties(np.asarray(records[0].MO, dtype=float))


def _mass_matrix_properties(matrix):
    mass = float(np.mean(np.diag(matrix[:3,:3])))
    if (not np.isfinite(matrix).all() or mass <= 0
            or np.linalg.norm(matrix[:3,:3]-mass*np.eye(3))/mass > 1e-5):
        raise ValueError('Native structural mass is nonfinite, nonpositive or direction dependent.')
    cg = np.array([matrix[1,5],matrix[2,3],matrix[0,4]])/mass
    inertia = matrix[3:,3:] - mass*(cg.dot(cg)*np.eye(3)-np.outer(cg,cg))
    return dict(mass_kg=mass,cg_m=cg.tolist(),inertia_cg_kg_m2=inertia.tolist())


def native_mass_properties_f06(path):
    """POST=-1 SOL103 can omit OGPWG from OP2; retain the native F06 MO evidence."""
    from Nastran.trim_diagnostics import FLOAT
    text = read_result_text(Path(path), errors='replace')
    title = 'G R I D   P O I N T   W E I G H T   G E N E R A T O R'
    if text.count(title) != 1:
        raise ValueError('Native F06 weight table is missing or ambiguous.')
    block = text.split(title, 1)[1]
    if not re.search(r'REFERENCE POINT\s*=\s*0\b', block[:200]):
        raise ValueError('Native F06 weight reference is not BASIC origin.')
    block = block.split('M O', 1)[1]
    rows = []
    for line in block.splitlines():
        if '*' not in line:
            continue
        fields = re.findall(FLOAT, line)
        if len(fields) != 6:
            break
        rows.append([float(v.replace('D','E')) for v in fields])
        if len(rows) == 6:
            break
    if len(rows) != 6:
        raise ValueError('Native F06 MO matrix is incomplete.')
    result = _mass_matrix_properties(np.asarray(rows))
    result['source'] = 'NATIVE_F06_MO_PRINTED_MATRIX'
    result['source_f06'] = str(Path(path).resolve())
    return result


def _native_job(directory, config, solution, run_requested):
    """Run only the requested case and validate current native outputs."""
    stem = f'main_sol{solution}'
    state = dict(solution=solution, status='PREPARED_NOT_RUN', directory=str(directory.resolve()))
    describe_task_directory(directory, state=state)
    if not run_requested:
        return state
    local = copy.copy(config)
    local.nastran_run_mode = 'in_place'
    local.nastran_cleanup_previous_results = False
    try:
        result = run_nastran(directory, local, bdf_filename=stem+'.bdf')
        messages = []
        for suffix in ('f06', 'f04', 'log', 'op2'):
            path = directory/(stem+'.'+suffix)
            if not result_is_file(path) or not path.stat().st_size:
                raise ValueError(f'Missing native {suffix} evidence.')
            if suffix != 'op2':
                messages.extend(solver_messages(path))
        _csv(directory/'solver_message_audit.csv', messages,
             ['file', 'line', 'category', 'status', 'message', 'context'])
        if (result.returncode or result.has_fatal or result.timed_out
                or any(r['status'] in ('FAIL', 'UNVERIFIED') for r in messages)):
            raise ValueError('Native solver completion/message audit failed.')
        if 'END OF JOB' not in read_result_text(directory/(stem+'.f06'), errors='replace'):
            raise ValueError('F06 has no END OF JOB.')
        if not re.search(r'Analysis complete\s+0', read_result_text(directory/(stem+'.log'), errors='replace')):
            raise ValueError('Native log has no successful completion record.')
        output = _op2(directory/(stem+'.op2'), [])
        state['native_mass_properties'] = (native_mass_properties(output) if output.grid_point_weight else
                                           native_mass_properties_f06(directory/(stem+'.f06')))
        state['status'] = 'PASS'
    except Exception as exc:
        state.update(status='FAIL', reason=str(exc))
    return state


def section_coupon(section, material, *, count=20):
    """Long uniform cap; internal slopes exclude restrained end warping."""
    model = new_bulk_model()
    width, thickness = float(section['b_m']), float(section['t_m'])
    length = 20*width
    area = width*thickness
    # MSC PBEAM Figure 9-113 and PBMSECT integrals: I1=Izz=int(y^2)dA,
    # I2=Iyy=int(z^2)dA.  A moment about local y therefore measures E*I2.
    i1, i2 = thickness*width**3/12, width*thickness**3/12
    large, small = max(width,thickness), min(width,thickness)
    series = sum(math.tanh(n*math.pi*large/(2*small))/n**5 for n in range(1,202,2))
    jt = large*small**3/3*(1-192*small/(math.pi**5*large)*series)
    model.add_mat1(1,float(material.e),float(material.g),float(material.nu),rho=float(material.rho))
    model.add_pbeam(1,1,[0.],['YES'],[area],[i1],[i2],[0.],[jt],nsm=[0.])
    coupons = []
    for station in range(count+1):
        model.add_grid(station+1,[length*station/count,0.,0.])
    for station in range(count):
        model.add_cbeam(station+1,1,[station+1,station+2],[0.,1.,0.],None)
        coupons.append(dict(eid=station+1,b_m=width,t_m=thickness,width_axis_basic=[0.,1.,0.],
            thickness_axis_basic=[0.,0.,1.],offset_a_m=[0.,0.,0.],offset_b_m=[0.,0.,0.]))
    return model,coupons,dict(length_m=length,i1_m4=i1,i2_m4=i2,jt_m4=jt,
        expected_gj_nm2=material.g*jt,expected_ei1_nm2=material.e*i1,expected_ei2_nm2=material.e*i2,
        start_grid=count//4+1,end_grid=3*count//4+1,measurement_length_m=length/2)


def _write_coupon(directory, model, end_grid, *, root_faces=None):
    model = _bulk_without_analysis(model)
    model.add_param('POST',[-1])
    model.add_param('GRDPNT',[0])
    model.add_spc1(1,'123' if root_faces else '123456',sorted(root_faces) if root_faces else [1])
    cases = ['ECHO = NONE','SPC = 1','RESVEC = NO']
    for sid,direction in enumerate(np.eye(3),1):
        model.add_moment(sid,end_grid,1.,direction)
        cases += [f'SUBCASE {sid}',f'  LOAD = {sid}','  DISPLACEMENT(PLOT) = ALL']
    write_bulk_include(model,directory/'structure.bdf',size=16)
    write_case_control_deck(directory/'main_sol101.bdf',101,'Rectangular cap internal curvature check',[],
                           cases,["INCLUDE 'structure.bdf'"])


def _coupon_values(directory, theory):
    output = _op2(directory/'main_sol101.op2',['displacements'])
    values = {}
    for sid,quantity in enumerate(('gj_nm2','ei2_nm2','ei1_nm2'),1):
        table = next(v for v in output.displacements.values() if v.isubcase==sid)
        indices = {int(n):i for i,n in enumerate(table.node_gridtype[:,0])}
        rotation = [float(table.data[0,indices[theory[key]],sid+2]) for key in ('start_grid','end_grid')]
        change = rotation[1]-rotation[0]
        if not math.isfinite(change) or change<=1e-18:
            raise ValueError('Unmeasurable or inconsistent native cap internal curvature.')
        values[quantity] = theory['measurement_length_m']/change
    return values


def _run_coupons(config,prepared,destination,run_requested,summaries):
    source = _read_model(prepared['rebuilt_bdf'])
    unique = {}
    for section in prepared['sections']:
        element = source.elements[int(section['eid'])]
        mid = source.properties[element.pid].mid
        unique.setdefault((section['b_m'],section['t_m'],mid),(section,source.materials[mid]))
    rows = []
    for number,(section,material) in enumerate(unique.values(),1):
        beam,sections,theory = section_coupon(section,material)
        directory = _job_directory(destination,f'cap_coupon_{number}_beam')
        _write_coupon(directory,beam,max(beam.nodes))
        native = _native_job(directory,config,101,run_requested)
        summaries.append(native)
        if native['status']=='FAIL':
            raise ValueError(native.get('reason','Native cap beam coupon failed.'))
        actual = _coupon_values(directory,theory) if run_requested else None
        previous,accepted = None,False
        for level in range(3):
            reference,faces,_ = explicit_cap_reference(beam,sections,level)
            directory = _job_directory(destination,f'cap_coupon_{number}_solid_l{level}')
            _write_coupon(directory,reference,max(beam.nodes),root_faces=faces[1])
            native = _native_job(directory,config,101,run_requested)
            summaries.append(native)
            if native['status']=='FAIL':
                raise ValueError(native.get('reason','Native cap solid coupon failed.'))
            if not run_requested:
                break
            measured = _coupon_values(directory,theory)
            checks = []
            for quantity in ('gj_nm2','ei1_nm2','ei2_nm2'):
                analytical = theory['expected_'+quantity]
                beam_error,beam_pass = strict_relative_pass(actual[quantity],analytical)
                solid_error,solid_pass = strict_relative_pass(measured[quantity],analytical)
                refinement,converged = (None,False) if previous is None else strict_relative_pass(
                    previous[quantity],measured[quantity])
                passed = beam_pass and solid_pass and converged
                checks.append(dict(coupon=number,quantity=quantity,reference_level=level,
                    analytical=analytical,beam_native=actual[quantity],solid_native=measured[quantity],
                    beam_error=beam_error,solid_error=solid_error,reference_refinement_change=refinement,
                    status='PASS' if passed else 'FAIL'))
            rows += checks
            _csv(Path(destination)/'structure_section_coupons.csv',rows,['coupon','quantity','reference_level',
                'analytical','beam_native','solid_native','beam_error','solid_error','reference_refinement_change','status'])
            if previous is not None and all(r['status']=='PASS' for r in checks):
                accepted=True
                break
            previous=measured
        if run_requested and not accepted:
            raise ValueError(f'Cap coupon {number}: analytical/beam/solid stiffness did not pass strict 5%.')
    return rows


def static_results(directory, measurement, loads, variant):
    output = _op2(directory/'main_sol101.op2', ['displacements', 'spc_forces'])
    axis = np.asarray(measurement['axis'], dtype=float)
    axis /= np.linalg.norm(axis)
    directions = bending_axes(axis)
    rows, balance = [], []
    for load in loads:
        sid, kind = load['subcase'], load['type']
        table = next(v for v in output.displacements.values() if v.isubcase == sid)
        indices = {int(n): i for i, n in enumerate(table.node_gridtype[:,0])}
        if not np.isfinite(table.data).all():
            raise ValueError('Nonfinite native SOL101 displacement.')
        root = measurement['root']
        root_motion = section_motion(root['xyz'], [table.data[0, indices[n], :3] for n in root['nodes']])
        stations = measurement.get('stations') or [dict(measurement['tip'], span_fraction=1.)]
        for number, station in enumerate(stations):
            points = np.asarray(station['xyz'], dtype=float)
            motion = section_motion(points, [table.data[0, indices[n], :3] for n in station['nodes']])
            offset = points.mean(axis=0)-np.asarray(root['xyz']).mean(axis=0)
            translation = motion[:3]-root_motion[:3]-np.cross(root_motion[3:], offset)
            rotation = motion[3:]-root_motion[3:]
            fraction = float(station.get('span_fraction', number/max(1,len(stations)-1)))
            rows.append(dict(variant=variant, component=measurement['component'], subcase=sid,
                load_type=kind, station=number, span_fraction=fraction,
                displacement_m=float(np.linalg.norm(translation) if sid == 1 else translation.dot(directions[sid-2])),
                rotation_rad=float(rotation.dot(axis) if sid == 1 else np.linalg.norm(rotation)),
                root_region=fraction < .1, native_op2=str((directory/'main_sol101.op2').resolve())))
        reaction = next((v for v in output.spc_forces.values() if v.isubcase == sid), None)
        if reaction is None or not np.isfinite(reaction.data).all():
            raise ValueError('Native SPC force output is missing or nonfinite.')
        model = _read_model(directory/'structure.bdf')
        force = np.zeros(3)
        moment = np.zeros(3)
        origin = np.asarray(root['xyz']).mean(axis=0)
        absolute = 0.
        for nid, values in zip(reaction.node_gridtype[:,0], reaction.data[0]):
            f, m = values[:3], values[3:]
            position = np.asarray(model.nodes[int(nid)].xyz)-origin
            force += f
            moment += m + np.cross(position, f)
            absolute += np.linalg.norm(f) + np.linalg.norm(m)
        for nid, f in zip(load['nodes'], np.asarray(load['forces'])):
            force += f
            moment += np.cross(np.asarray(model.nodes[nid].xyz)-origin, f)
            absolute += np.linalg.norm(f)
        tolerance = max(1e-6, 5e-6*absolute)
        passed = max(np.linalg.norm(force), np.linalg.norm(moment)) <= tolerance
        balance.append(dict(component=measurement['component'], subcase=sid, load_type=kind,
                            force_residual_n=float(np.linalg.norm(force)), moment_residual_nm=float(np.linalg.norm(moment)),
                            allowance=tolerance, status='PASS' if passed else 'FAIL'))
    return rows, balance


def modal_results(directory, variant):
    modes = read_modal_eigenvalues_f06(directory/'main_sol103.f06')
    rigid = [r for r in modes.values() if abs(r['frequency_hz']) <= 1e-3]
    elastic = [r for r in modes.values() if abs(r['frequency_hz']) > 1e-3]
    if len(rigid) != 6 or len(elastic) < 44 or any(r['eigenvalue'] < 0 for r in elastic):
        raise ValueError('Free modes do not contain six rigid modes plus 44 positive elastic modes; inspect mechanisms.')
    output = _op2(directory/'main_sol103.op2', ['eigenvectors'])
    table = next(v for v in output.eigenvectors.values() if not np.iscomplexobj(v.data))
    if not np.isfinite(table.data).all() or len(table.modes) < 50:
        raise ValueError('Native physical mode shapes are incomplete or nonfinite.')
    rows = [dict(variant=variant, **row, classification='RIGID' if abs(row['frequency_hz']) <= 1e-3 else 'ELASTIC',
                 native_f06=str((directory/'main_sol103.f06').resolve())) for row in modes.values()]
    return rows, table


def physical_mode_comparison(base, current):
    """Global assignment on common GRID translations, including near degeneracy."""
    a_ids = {int(n): i for i,n in enumerate(base.node_gridtype[:,0])}
    b_ids = {int(n): i for i,n in enumerate(current.node_gridtype[:,0])}
    common = sorted(a_ids.keys() & b_ids.keys())
    if len(common) < 4:
        raise ValueError('Insufficient common physical GRID points for modal matching.')
    a = [i for i,f in enumerate(base.mode_cycles) if abs(f) > 1e-3]
    b = [i for i,f in enumerate(current.mode_cycles) if abs(f) > 1e-3]
    u = base.data[a][:, [a_ids[n] for n in common], :3].reshape(len(a), -1)
    v = current.data[b][:, [b_ids[n] for n in common], :3].reshape(len(b), -1)
    norms_u, norms_v = np.linalg.norm(u,axis=1), np.linalg.norm(v,axis=1)
    if np.any(norms_u == 0) or np.any(norms_v == 0):
        raise ValueError('Zero physical mode shape in modal comparison.')
    u, v = u/norms_u[:,None], v/norms_v[:,None]
    mac = abs(u @ v.T)**2
    assignment = list(zip(*linear_sum_assignment(1-mac)))
    rows = []
    for i,j in assignment:
        f, g = float(base.mode_cycles[a[i]]), float(current.mode_cycles[b[j]])
        identity, confidence = 'INDIVIDUAL', float(mac[i,j])
        cluster = [p for p,q in assignment if abs(float(base.mode_cycles[a[p]])/f-1) < .001]
        peers = [q for p,q in assignment if p in cluster]
        smac = ''
        if len(cluster)>1 and max(float(current.mode_cycles[b[q]]) for q in peers)/min(
                float(current.mode_cycles[b[q]]) for q in peers)-1 < .001:
            smac = subspace_mac(u[cluster], v[peers])
            confidence, identity = smac, 'NEAR_MULTIPLE_SUBSPACE'
        error, passed = strict_relative_pass(g, f)
        rows.append(dict(baseline_mode=int(base.modes[a[i]]), current_mode=int(current.modes[b[j]]),
            baseline_frequency_hz=f, current_frequency_hz=g, relative_frequency_difference=error,
            physical_translation_mac=float(mac[i,j]), subspace_mac=smac, identity_status=identity,
            status='PASS' if passed and confidence >= .9 else 'FAIL'))
    return rows


def _compare_static(beam, reference, previous=None):
    index = {(r['component'],r['load_type'],r['station']): r for r in reference}
    old = {(r['component'],r['load_type'],r['station']): r for r in previous or []}
    rows = []
    for item in beam:
        key = item['component'],item['load_type'],item['station']
        other = index[key]
        # Clamp and first root station are retained in trajectories, but no
        # near-zero relative error is declared there.
        if item['root_region']:
            continue
        for quantity in ('displacement_m','rotation_rad'):
            if item['load_type']=='torsion' and quantity=='displacement_m':
                continue
            error, passed = strict_relative_pass(item[quantity],other[quantity])
            refinement, converged = (None, False) if key not in old else strict_relative_pass(
                old[key][quantity],other[quantity])
            rows.append(dict(component=key[0],load_type=key[1],quantity=quantity,station=key[2],
                beam_shell_value=item[quantity],explicit_reference_value=other[quantity],
                relative_difference=error,reference_refinement_change=refinement,
                status='PASS' if passed and converged else 'UNMEASURABLE' if error is None else 'FAIL'))
    return rows


def _connection_rows_accepted(rows):
    """Accept recorded source topology, without declaring a physical bond calibrated.

    An auxiliary reference GRID need not own a material element.  Its retained
    RBE link is acceptable when the complete material graph was verified as
    connected.  Unknown review reasons and actual failures remain blockers.
    """
    graph_pass = any(row.get('card') == 'GLOBAL_CONNECTION_GRAPH'
        and row.get('status') == 'PASS' and row.get('connected_material_groups') in (1,'1') for row in rows)
    for row in rows:
        status = row.get('status')
        if status == 'PASS':
            continue
        if row.get('card') not in ('RBE2','RBE3') or row.get('modification') != 'NONE' or not graph_pass:
            return False
        reason = row.get('reason','')
        if status == 'REVIEWED' and reason in (
                'ORIGINAL_CONNECTION_PRESERVED; RIGID_PATCH_EXTENT_RECORDED',
                'REFERENCE_HAS_NO_DIRECT_ELEMENT; RBE_DEPENDENCY_PRESERVED'):
            continue
        if status == 'REVIEW_REQUIRED' and reason == 'REFERENCE_HAS_NO_DIRECT_ELEMENT; RBE_DEPENDENCY_PRESERVED':
            continue
        return False
    return True


def run_structural_checks(config, prepared: dict, destination: Path, run_requested: bool) -> dict:
    """Run geometry-gated independent SOL101 checks, then free SOL103 modes."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    paths = dict(static=destination/'structure_static_compliance.csv',
        static_comparison=destination/'structure_static_comparison.csv',
        balance=destination/'structure_static_balance.csv',
        modal=destination/'structure_modal_frequencies.csv',
        modal_comparison=destination/'structure_modal_comparison.csv',
        coupons=destination/'structure_section_coupons.csv',
        native_mass=destination/'structure_native_mass_validation.csv',
        status=destination/'structure_native_status.json')
    _csv(paths['static'], [], STATIC_FIELDS)
    _csv(paths['static_comparison'], [], COMPARISON_FIELDS)
    _csv(paths['balance'], [], ['component','subcase','load_type','force_residual_n','moment_residual_nm','allowance','status'])
    _csv(paths['modal'], [], MODAL_FIELDS)
    _csv(paths['modal_comparison'], [], MATCH_FIELDS)
    _csv(paths['coupons'],[],['coupon','quantity','reference_level','analytical','beam_native','solid_native',
                             'beam_error','solid_error','reference_refinement_change','status'])
    _csv(paths['native_mass'],[],['quantity','expected','native','relative_difference','status'])
    result = dict(status='NOT_RUN', artifacts={key:str(path.resolve()) for key,path in paths.items()},
                  summaries=[], static_status='NOT_RUN', modal_status='NOT_RUN')
    geometry = prepared.get('geometry_audit', [])
    geometry_failed = (prepared.get('status') == 'SECTION_GEOMETRY_INFEASIBLE'
        or prepared.get('geometry_status') == 'SECTION_GEOMETRY_INFEASIBLE'
        or any(row.get('status') in ('FAIL','SECTION_GEOMETRY_INFEASIBLE') for row in geometry))
    if geometry_failed:
        result['reason'] = 'SECTION_GEOMETRY_INFEASIBLE'
        write_result_text(paths['status'], json.dumps(result, indent=2), encoding='utf-8')
        return result
    if (prepared.get('status') != 'PASS'
            or any(row.get('status') != 'PASS' for row in geometry)
            or not _connection_rows_accepted(prepared.get('connection_audit', []))):
        result['reason'] = 'PREPARATION_NOT_ACCEPTED'
        write_result_text(paths['status'], json.dumps(result, indent=2), encoding='utf-8')
        return result
    result['connection_audit_scope'] = 'PRESERVED_SOURCE_TOPOLOGY_ONLY; NOT_PHYSICAL_BOND_CALIBRATION'
    try:
        measurements = prepared.get('measurements', [])
        if not measurements:
            raise ValueError('Independent wing-box measurement geometry is missing.')
        _run_coupons(config,prepared,destination,run_requested,result['summaries'])
        all_static, all_balance, comparisons = [], [], []
        for measurement in measurements:
            component = measurement['component']
            local = local_wingbox(prepared['rebuilt_bdf'],measurement)
            directory = _job_directory(destination, component+'_beam_shell_sol101')
            loads = _write_static(directory,local,measurement)
            native = _native_job(directory,config,101,run_requested)
            result['summaries'].append(native)
            if native['status']=='FAIL':
                raise ValueError(native.get('reason','Native beam-shell static solve failed.'))
            beam_rows, balance = static_results(directory,measurement,loads,'REBUILT_BEAM_SHELL') if run_requested else ([],[])
            all_static += beam_rows
            all_balance += balance
            previous, accepted = None, False
            for level in range(3):
                reference, faces, mesh = explicit_cap_reference(local,prepared['sections'],level)
                directory = _job_directory(destination, f'{component}_explicit_caps_l{level}_sol101')
                _csv(directory/'explicit_cap_mesh.csv', mesh,
                     ['original_eid','b_m','t_m','axial_cells','width_cells','thickness_cells','reference_level'])
                loads = _write_static(directory,reference,measurement,faces=faces)
                native = _native_job(directory,config,101,run_requested)
                result['summaries'].append(native)
                if native['status']=='FAIL':
                    raise ValueError(native.get('reason','Native explicit-cap static solve failed.'))
                if not run_requested:
                    break
                reference_rows, balance = static_results(directory,measurement,loads,f'EXPLICIT_CAPS_LEVEL_{level}')
                all_static += reference_rows
                all_balance += balance
                check = _compare_static(beam_rows,reference_rows,previous)
                comparisons = [r for r in comparisons if r['component'] != component]+check
                if previous is not None and check and all(r['status']=='PASS' for r in check) and all(
                        r['status']=='PASS' for r in all_balance):
                    accepted = True
                    break
                previous = reference_rows
            _csv(paths['static'],all_static,STATIC_FIELDS)
            _csv(paths['balance'],all_balance,['component','subcase','load_type','force_residual_n','moment_residual_nm','allowance','status'])
            _csv(paths['static_comparison'],comparisons,COMPARISON_FIELDS)
            if run_requested and not accepted:
                raise ValueError(f'{component}: independent compliance did not pass strict 5% within three meshes.')
        if not run_requested:
            result.update(status='PREPARED_NOT_RUN',static_status='PREPARED_NOT_RUN',modal_status='PREPARED_NOT_RUN')
            # Prepare the rebuilt free-modal deck without invoking the solver.
            directory = _job_directory(destination,'rebuilt_sol103')
            _write_modal(directory,prepared['rebuilt_bdf'])
            result['summaries'].append(_native_job(directory,config,103,False))
        else:
            result['static_status']='PASS'
            modal_rows = []
            directory = _job_directory(destination,'rebuilt_sol103')
            _write_modal(directory,prepared['rebuilt_bdf'])
            native = _native_job(directory,config,103,True)
            result['summaries'].append(native)
            if native['status']!='PASS':
                raise ValueError(native.get('reason','Native rebuilt free-modal solve failed.'))
            expected = prepared['masses']['rebuilt']
            measured = native['native_mass_properties']
            mass_checks=[]
            for quantity in ('mass_kg','cg_m','inertia_cg_kg_m2'):
                a,b=np.asarray(expected[quantity]),np.asarray(measured[quantity])
                difference=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),1e-12))
                mass_checks.append(dict(quantity=quantity,expected=a.tolist(),native=b.tolist(),
                    relative_difference=difference,status='PASS' if difference<1e-3 else 'FAIL'))
            _csv(paths['native_mass'],mass_checks,['quantity','expected','native','relative_difference','status'])
            if any(r['status']!='PASS' for r in mass_checks):
                raise ValueError('Native mass/CG/inertia differ from the generated structure ledger by at least 0.1%.')
            rows, main_modes = modal_results(directory,'REBUILT_BEAM_SHELL')
            modal_rows += rows
            result['modal_op2']=str((directory/'main_sol103.op2').resolve())
            result['modal_f06']=str((directory/'main_sol103.f06').resolve())
            reference, _, mesh = explicit_cap_reference(_bulk_without_analysis(_read_model(prepared['rebuilt_bdf'])),
                                                        prepared['sections'],level)
            directory = _job_directory(destination,'explicit_caps_sol103')
            _write_modal(directory,reference)
            native = _native_job(directory,config,103,True)
            result['summaries'].append(native)
            if native['status']!='PASS':
                raise ValueError(native.get('reason','Native explicit reference free-modal solve failed.'))
            rows, reference_modes = modal_results(directory,'EXPLICIT_CAPS')
            modal_rows += rows
            matches = physical_mode_comparison(main_modes,reference_modes)
            _csv(paths['modal'],modal_rows,MODAL_FIELDS)
            _csv(paths['modal_comparison'],matches,MATCH_FIELDS)
            if not matches or any(r['status']!='PASS' for r in matches):
                raise ValueError('Independent physical modal comparison did not pass frequency/MAC criteria.')
            result.update(status='PASS',modal_status='PASS')
    except Exception as exc:
        result.update(status='FAIL',reason=str(exc))
        if result['static_status']!='PASS':
            result['static_status']='FAIL'
        else:
            result['modal_status']='FAIL'
    write_result_text(paths['status'], json.dumps(result,indent=2),encoding='utf-8')
    return result
