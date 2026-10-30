"""Read native static results and report stiffness, energy and connection effects."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from Nastran.output_layout import plot_path, write_result_text
from Nastran.structure_native import _op2
from Nastran.structure_trim import _read_structure
from Nastran.wingbox_section_theory import swept_reference_compliance, wing_sections
from Nastran.wingbox_stiffness import (AMPLITUDE, SIDE_PARTS, fit_motion,
    relative_motion, rigid_nodes, table_for, write_rows)


MANAGED = ('stiffness_summary.csv', 'spanwise_response.csv', 'section_theory.csv',
    'strain_energy_groups.csv', 'connection_load_path.csv', 'interface_patch_comparison.csv',
    'stiffness_diagnosis.md', 'loads_and_constraints.png', 'static_deformation.png',
    'spanwise_response.png', 'stiffness_comparison.png', 'section_theory.png',
    'connection_findings.csv', 'connection_findings.png')


def near_coincident_shells(model):
    """Screen near-identical parallel footprints, not every shell intersection."""
    from scipy.spatial import cKDTree
    from shapely.geometry import Polygon
    elements = [e for e in model.elements.values() if e.type == 'CTRIA3']
    points = np.array([[model.nodes[n].xyz for n in e.node_ids] for e in elements])
    centers = points.mean(axis=1)
    normal = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1)[:, None], 1e-30)
    radius = np.linalg.norm(points-centers[:, None, :], axis=2).max(axis=1)
    thickness = np.array([model.properties[e.pid].t for e in elements])
    tree = cKDTree(centers)
    matches = []
    for i, candidates in enumerate(tree.query_ball_point(centers, .05*radius+thickness.max())):
        for j in candidates:
            if j <= i or abs(normal[i] @ normal[j]) < .9999:
                continue
            separation = abs((centers[j]-centers[i]) @ normal[i])
            if separation > (thickness[i]+thickness[j])/2+1e-6:
                continue
            projection = [k for k in range(3) if k != np.argmax(abs(normal[i]))]
            a, b = Polygon(points[i][:, projection]), Polygon(points[j][:, projection])
            ratio = a.intersection(b).area/max(min(a.area, b.area), 1e-30)
            if ratio >= .95:
                matches.append(dict(first_eid=elements[i].eid, second_eid=elements[j].eid,
                    footprint_overlap_fraction=ratio, normal_separation_m=separation))
    return dict(near_coincident_shell_pair_count=len(matches), near_coincident_shell_examples=matches[:10])


def shell_finding_details(model, roles, issues, cases, native_available):
    from summarize_ma37_structure import ROLES
    rows = []
    for number, item in enumerate(issues['near_coincident_shell_examples'], 1):
        a, b = item['first_eid'], item['second_eid']
        center = np.mean([model.nodes[n].xyz for eid in (a, b)
                          for n in model.elements[eid].node_ids], axis=0)
        owners = set(roles[a][1]) | set(roles[b][1])
        rows.append(dict(index=number, **item, first_role=ROLES[roles[a][0]],
            second_role=ROLES[roles[b][0]], first_pid=model.elements[a].pid,
            second_pid=model.elements[b].pid, x_m=center[0], y_m=center[1], z_m=center[2],
            location='主翼—变形翼接口' if owners.intersection({'l_m_wing','r_m_wing'}) else '翼根承力盒交接'))
    totals = {}
    if rows and native_available:
        energy = _op2(Path(cases['assembled']['directory'])/'main_sol101.op2', ['strain_energy.*'])
        target_ids = {r[k] for r in rows for k in ('first_eid', 'second_eid')}
        for sid in (1, 2, 3, 4):
            values, total = {}, 0.
            for family in vars(energy.op2_results.strain_energy).values():
                if not isinstance(family, dict):
                    continue
                for table in family.values():
                    if table.isubcase != sid:
                        continue
                    for eid, value in zip(table.element[0], table.data[0, :, 0]):
                        if int(eid) == 100000000:
                            total += float(value)
                        else:
                            values[int(eid)] = float(value)
            totals[str(sid)] = sum(values.get(eid, 0.) for eid in target_ids)/total
            for row in rows:
                row[f'assembled_subcase_{sid}_energy_fraction'] = (
                    values.get(row['first_eid'], 0.)+values.get(row['second_eid'], 0.))/total
    issues['near_coincident_energy_fraction_by_subcase'] = totals
    return rows


def _sum_resultants(model, table, nodes=None, origin=None):
    origin = np.zeros(3) if origin is None else origin
    force, moment = np.zeros(3), np.zeros(3)
    for nid, values in zip(table.node_gridtype[:, 0], table.data[0]):
        nid = int(nid)
        if nid not in model.nodes or (nodes is not None and nid not in nodes):
            continue
        force += values[:3]
        moment += values[3:]+np.cross(model.nodes[nid].xyz-origin, values[:3])
    return force, moment


def strain_energy(output, sid, model, roles, variant):
    rows, total, partial = [], 0., defaultdict(float)
    for name, tables in vars(output.op2_results.strain_energy).items():
        if not isinstance(tables, dict) or not tables:
            continue
        entries = [t for t in tables.values() if t.isubcase == sid]
        if not entries:
            continue
        table = entries[0]
        if not np.isfinite(table.data[0, :, 0]).all():
            raise ValueError('Nonfinite native strain energy.')
        eids = table.element[0]
        totals = table.data[0, eids == 100000000, 0]
        if len(totals) != 1:
            raise ValueError('Native strain energy has no unique total.')
        total += float(totals[0])
        for eid, value in zip(eids, table.data[0, :, 0]):
            eid = int(eid)
            if eid not in model.elements:
                continue
            element = model.elements[eid]
            role = 'skin_PID_'+str(element.pid) if element.pid <= 10 else roles[eid][0]
            partial[role] += float(value)
    if total <= 0:
        raise ValueError('Native strain energy is missing or nonpositive.')
    for group, value in sorted(partial.items()):
        rows.append(dict(variant=variant, subcase=sid, group=group, strain_energy_J=value,
                         fraction_of_native_total=value/total))
    return total, rows, float(sum(partial.values())/total)


def interface_freebody(output, sid, model, roles, measurement, load, variant):
    """Topological cut through wing material, including crossing MPC forces."""
    side = measurement['side']
    station = next(s for s in measurement['stations'] if s['name'] == 'interface')
    cut = abs(station['center'][1])
    parts = set(SIDE_PARTS[side])
    pids = {4, 6} if side == 'left' else {8, 10}
    wings = {eid for eid, e in model.elements.items() if e.pid in pids or
             (eid in roles and roles[eid][0] in {'internal_wing_spar_web', 'internal_wing_rib_panel'}
              and parts.intersection(roles[eid][1]))}
    outside = {eid for eid in wings if np.mean([abs(model.nodes[n].xyz[1])
                                               for n in model.elements[eid].node_ids]) > cut}
    outnodes = {n for eid in outside for n in model.elements[eid].node_ids}
    inside_nodes = {n for eid in wings-outside for n in model.elements[eid].node_ids}
    boundary = outnodes & inside_nodes
    exclusive = outnodes-boundary
    gpf = table_for(output.grid_point_forces, sid)
    pairs = gpf.node_element[0] if gpf.node_element.ndim == 3 else gpf.node_element
    force, moment = np.zeros(3), np.zeros(3)
    origin = station['center']
    for (nid, eid), values in zip(pairs, gpf.data[0]):
        nid, eid = int(nid), int(eid)
        if nid in boundary and eid in outside:
            force -= values[:3]
            moment -= values[3:]+np.cross(model.nodes[nid].xyz-origin, values[:3])
    mpc = table_for(output.mpc_forces, sid)
    mf, mm = _sum_resultants(model, mpc, exclusive, origin)
    force += mf
    moment += mm
    external_force = np.asarray(load['force'])
    external_moment = np.asarray(load['moment'])+np.cross(measurement['tip']['center']-origin, external_force)
    fscale = max(np.linalg.norm(external_force), AMPLITUDE/measurement['length_m'])
    mscale = max(np.linalg.norm(external_moment), AMPLITUDE)
    error = max(np.linalg.norm(force+external_force)/fscale, np.linalg.norm(moment+external_moment)/mscale)
    patch_nodes = {n for card in model.rigid_elements.values()
        if measurement['sign']*model.nodes[card.refgrid].xyz[1] > 0
        and abs(abs(model.nodes[card.refgrid].xyz[1])-cut) < 1.
        for n in rigid_nodes(card)}
    peak = max((np.linalg.norm(v[:3]) for n, v in zip(mpc.node_gridtype[:, 0], mpc.data[0])
                if int(n) in patch_nodes), default=0.)
    return dict(variant=variant, subcase=sid, side=side, load_type=load['kind'],
        cut_y_m=station['center'][1], material_boundary_nodes=len(boundary),
        cut_Fx_N=force[0], cut_Fy_N=force[1], cut_Fz_N=force[2],
        cut_Mx_Nm=moment[0], cut_My_Nm=moment[1], cut_Mz_Nm=moment[2],
        balance_relative=float(error), interface_peak_mpc_force_N=float(peak),
        status='BALANCED' if error < 1e-3 else 'CUT_REQUIRES_REVIEW')


def read_case(variant, case, roles, measurements):
    directory = Path(case['directory'])
    model = _read_structure(directory/'structure.bdf')
    output = _op2(directory/'main_sol101.op2', ['displacements', 'spc_forces', 'mpc_forces',
        'grid_point_forces', 'strain_energy.*', 'force.*'])
    if not any(isinstance(v, dict) and v for v in vars(output.op2_results.force).values()):
        raise ValueError('Native element force output is missing.')
    rows, curves, energies, transfer, fields = [], [], [], [], {}
    for load in case['loads']:
        sid, side, kind, factor = (load[k] for k in ('subcase', 'side', 'kind', 'factor'))
        measurement = measurements[side]
        table = table_for(output.displacements, sid)
        indices = {int(n): i for i, n in enumerate(table.node_gridtype[:, 0])}
        points = {s['name']: s for s in measurement['stations']}
        motion = {}
        for name, station in points.items():
            u = np.array([table.data[0, indices[n], :3] for n in station['nodes']])
            motion[name] = fit_motion(station['xyz'], u)
        root = measurement['root']
        root_q = motion[root['name']][0]
        tip = measurement['tip']
        tip_q, tip_residual = motion[tip['name']]
        relative = relative_motion(root['center'], root_q, tip['center'], tip_q)
        for station in measurement['stations']:
            q, residual = motion[station['name']]
            rel = relative_motion(root['center'], root_q, station['center'], q)
            curves.append(dict(variant=variant, subcase=sid, side=side, load_type=kind,
                load_factor=factor, station=station['name'], y_m=station['center'][1],
                eta_m=abs(station['center'][1]-root['center'][1]),
                raw_displacement_z_m=q[2], relative_displacement_z_m=rel[2],
                raw_twist_rad=q[4]*measurement['sign'], relative_twist_rad=rel[4]*measurement['sign'],
                section_fit_residual_m=residual))
        spc = table_for(output.spc_forces, sid)
        rf, rm = _sum_resultants(model, spc, origin=root['center'])
        af = np.asarray(load['force'])
        am = np.asarray(load['moment'])+np.cross(tip['center']-root['center'], af)
        fscale = max(np.linalg.norm(af), factor*AMPLITUDE/measurement['length_m'])
        mscale = max(np.linalg.norm(am), factor*AMPLITUDE)
        force_error, moment_error = np.linalg.norm(rf+af)/fscale, np.linalg.norm(rm+am)/mscale
        work = .5*sum(np.dot(f, table.data[0, indices[n], :3])
                       for n, f in zip(load['nodes'], load['forces']))
        energy, energy_rows, captured = strain_energy(output, sid, model, roles, variant)
        energies.extend(energy_rows)
        energy_error = abs(energy-work)/max(abs(work), 1e-30)
        row = dict(variant=variant, subcase=sid, side=side, load_type=kind,
            load_factor=factor, applied_force_N=np.linalg.norm(af),
            applied_torque_Nm=np.linalg.norm(load['moment']),
            loaded_section=tip['name'], geometric_tip_y_m=measurement['geometric_tip_y_m'],
            loaded_y_m=tip['center'][1], reference_length_m=measurement['length_m'],
            raw_tip_z_m=tip_q[2], relative_tip_z_m=relative[2],
            raw_tip_twist_rad=tip_q[4]*measurement['sign'],
            relative_tip_twist_rad=relative[4]*measurement['sign'],
            root_z_m=root_q[2], root_twist_rad=root_q[4]*measurement['sign'],
            section_fit_residual_m=tip_residual, external_half_work_J=work,
            native_strain_energy_J=energy, grouped_energy_fraction=captured,
            force_balance_relative=float(force_error), moment_balance_relative=float(moment_error),
            work_energy_relative=energy_error)
        if kind == 'vertical':
            row['EI_app_Nm2'] = factor*AMPLITUDE*measurement['length_m']**3/(3*relative[2])
        else:
            row['GJ_app_Nm2'] = factor*AMPLITUDE*measurement['length_m']/(relative[4]*measurement['sign'])
        row['status'] = ('PASS' if max(force_error, moment_error, energy_error, abs(captured-1)) < 1e-4
                         else 'NUMERICAL_CHECK_FAILED')
        rows.append(row)
        fields[(side, kind, factor)] = (table.node_gridtype[:, 0].copy(), table.data[0, :, :3].copy())
        if factor == 1:
            transfer.append(interface_freebody(output, sid, model, roles, measurement, load, variant))
    for side in {r['side'] for r in rows}:
        vertical = next(r for r in rows if r['side'] == side and r['load_type'] == 'vertical' and r['load_factor'] == 1.)
        torsion = next(r for r in rows if r['side'] == side and r['load_type'] == 'torsion' and r['load_factor'] == 1.)
        cff, cft = vertical['raw_tip_z_m']/AMPLITUDE, torsion['raw_tip_z_m']/AMPLITUDE
        ctf, ctt = vertical['raw_tip_twist_rad']/AMPLITUDE, torsion['raw_tip_twist_rad']/AMPLITUDE
        reciprocal = abs(cft-ctf)/max(np.sqrt(abs(cff*ctt)), 1e-30)
        for r in (vertical, torsion):
            r.update(C_FF_m_per_N=cff, C_FT_per_N=cft, C_TF_per_N=ctf, C_TT_rad_per_Nm=ctt,
                reciprocity_relative=reciprocal, coupling_ratio=abs((cft+ctf)/2)/max(np.sqrt(abs(cff*ctt)), 1e-30))
            if reciprocal > 1e-4 or cff <= 0 or ctt <= 0:
                r['status'] = 'NUMERICAL_CHECK_FAILED'
        for kind in ('vertical', 'torsion'):
            if (side, kind, 2.) not in fields:
                continue
            a, b = fields[side, kind, 1.][1], fields[side, kind, 2.][1]
            linearity = float(np.linalg.norm(b-2*a)/max(np.linalg.norm(b), 1e-30))
            for r in rows:
                if r['side'] == side and r['load_type'] == kind:
                    r['linearity_relative'] = linearity
                    if linearity > 1e-5:
                        r['status'] = 'NUMERICAL_CHECK_FAILED'
    warnings = []
    text = (directory/'main_sol101.f06').read_text(errors='replace').splitlines()
    for i, line in enumerate(text):
        if 'WARNING MESSAGE' in line:
            warnings.append(' '.join(x.strip() for x in text[i:i+4]))
    return rows, curves, energies, transfer, fields, warnings


def model_issues(model, roles):
    geometry = defaultdict(list)
    beam_groups = defaultdict(list)
    duplicates = []
    for eid, e in model.elements.items():
        if e.type == 'CTRIA3':
            key = tuple(sorted(tuple(np.round(model.nodes[n].xyz, 6)) for n in e.node_ids))
            geometry[key].append(eid)
        elif e.type == 'CBEAM':
            beam_groups[e.pid].append(eid)
    for ids in geometry.values():
        if len(ids) > 1:
            duplicates.append(ids)
    dependent, references, issues = set(), {}, []
    largest = []
    for eid, e in model.rigid_elements.items():
        from Nastran.wingbox_stiffness import dependent_dofs
        current = dependent_dofs(e)
        if dependent.intersection(current):
            issues.append(f'DUPLICATE_DEPENDENT_DOF RBE3 {eid}')
        dependent.update(current)
        references[e.refgrid] = e
        ids = rigid_nodes(e)
        if not ids <= model.nodes.keys():
            issues.append(f'MISSING_GRID RBE3 {eid}')
            continue
        radius = max(np.linalg.norm(model.nodes[n].xyz-model.nodes[e.refgrid].xyz) for n in ids)
        largest.append((float(radius), eid))
    active, done = set(), set()
    def visit(n):
        if n in active:
            raise ValueError(f'Connection dependency cycle at GRID {n}.')
        if n in done:
            return
        active.add(n)
        for group in references[n].Gijs:
            for other in group:
                if other in references:
                    visit(other)
        active.remove(n); done.add(n)
    for n in references:
        visit(n)
    return dict(near_coincident_shells(model), coincident_triangle_groups=duplicates[:20],
        coincident_triangle_group_count=len(duplicates), dependent_dof_issues=issues[:20],
        maximum_patch_radius_m=max(largest)[0], maximum_patch_rbe3=max(largest)[1],
        beam_pids={pid: len(ids) for pid, ids in beam_groups.items()},
        wing_cbeam_count=sum(e.type == 'CBEAM' and eid in roles and
            any(p in SIDE_PARTS['left']+SIDE_PARTS['right'] for p in roles[eid][1])
            for eid, e in model.elements.items()))


def make_plots(destination, model, measurements, cases, rows, curves, sections, diagrams, fields, findings):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei'], 'axes.unicode_minus': False,
                         'font.size': 10})
    colors = {'local_left': '#3576ac', 'local_right': '#3576ac', 'assembled': '#e08a32',
              'assembled_interface_localized': '#259b79'}
    labels = {'local_left': '独立左翼盒', 'local_right': '独立右翼盒', 'assembled': '装配原连接',
              'assembled_interface_localized': '装配接口局部化'}
    skin = [np.array([model.nodes[n].xyz for n in e.node_ids])
            for e in model.elements.values() if e.pid <= 10 and e.type == 'CTRIA3']
    allpoints = np.array([n.xyz for n in model.nodes.values()])
    low, high = allpoints.min(axis=0), allpoints.max(axis=0)
    def shape(ax, displacements=None, scale=1., wing_only=False):
        polygons = ([np.array([model.nodes[n].xyz for n in e.node_ids])
            for e in model.elements.values() if e.pid in {4, 6}] if wing_only else skin)
        if displacements is not None:
            polygons = [np.array([model.nodes[n].xyz+scale*displacements.get(n, np.zeros(3))
                         for n in e.node_ids]) for e in model.elements.values() if e.pid <= 10 and e.type == 'CTRIA3']
        facecolors = '#b4c8d5'
        if displacements is not None:
            maximum = max(np.linalg.norm(v) for v in displacements.values())
            norm = plt.Normalize(0., max(maximum*1000, 1e-30))
            values = [np.mean([np.linalg.norm(displacements.get(n, np.zeros(3)))*1000 for n in e.node_ids])
                      for e in model.elements.values() if e.pid <= 10 and e.type == 'CTRIA3']
            facecolors = plt.get_cmap('viridis')(norm(values))
        ax.add_collection3d(Poly3DCollection(polygons, facecolors=facecolors, edgecolors='#778590',
                                           linewidths=.08, alpha=.65))
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
               xlabel='X / m', ylabel='Y / m', zlabel='Z / m')
        ax.set_box_aspect(high-low); ax.view_init(30, -57); ax.set_proj_type('ortho')
        if wing_only:
            points = np.vstack(polygons)
            lo, hi = points.min(axis=0), points.max(axis=0)
            pad = (hi-lo)*.03
            ax.set(xlim=(lo[0]-pad[0], hi[0]+pad[0]),
                   ylim=(lo[1]-pad[1], hi[1]+pad[1]), zlim=(lo[2]-pad[2], hi[2]+pad[2]))
            ax.set_box_aspect(hi-lo); ax.set_zticks([])
        return plt.cm.ScalarMappable(norm=norm, cmap='viridis') if displacements is not None else None
    fig = plt.figure(figsize=(15, 7))
    for i, key in enumerate(('local_left', 'assembled'), 1):
        ax = fig.add_subplot(1, 2, i, projection='3d'); shape(ax, wing_only=i == 1)
        clamp = np.array([model.nodes[n].xyz for n in cases[key]['fixture']['clamp_nodes']])
        ax.scatter(*clamp.T, c='#c73a46', s=5, label='试验夹持')
        for side, m in measurements.items():
            if i == 1 and side != 'left':
                continue
            p = m['tip']['center']
            ax.scatter(*p, c='#206b46', s=35)
        ax.text2D(.02, .92, '分别加载：Fz=1000 N；T=1000 N·m\n'
                  '扭矩沿各侧向外Y轴，绿点为加载截面', transform=ax.transAxes, fontsize=9)
        ax.set_title('独立翼盒实际根部夹持' if i == 1 else '装配模型机身框补丁夹持')
        ax.legend(loc='upper right', fontsize=8)
    fig.suptitle('MA37 SOL101载荷与边界；红色标记为试验夹持，不代表飞行配平约束')
    fig.savefig(plot_path(destination/'loads_and_constraints.png'), dpi=300, bbox_inches='tight'); plt.close(fig)
    if findings:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        top = axes[0]
        top.add_collection(LineCollection([p[[0,1,2,0], :2] for p in skin], colors='#a1afb7', linewidths=.18))
        top.autoscale(); top.set_aspect('equal')
        groups = []
        for row in findings:
            point = np.array([row['x_m'], row['y_m']])
            group = next((g for g in groups if np.linalg.norm(point-g[0]) < .35), None)
            if group is None:
                groups.append([point, [row['index']]])
            else:
                group[1].append(row['index'])
        for point, indices in groups:
            top.scatter(*point, color='#bf354a', s=24)
            top.annotate(','.join(map(str, indices)), point, xytext=(5, 5), textcoords='offset points',
                         fontsize=8, color='#9b2440')
        top.set(title='近重合候选位置；编号对应CSV', xlabel='X / m', ylabel='Y / m')
        for ax, sign, title in zip(axes[1:], (-1, 1), ('左翼接口局部', '右翼接口局部')):
            subset = [r for r in findings if r['location'] == '主翼—变形翼接口' and r['y_m']*sign > 0]
            for row in subset:
                for key, color, style in (('first_eid','#c13b48','-'),('second_eid','#d7932f','--')):
                    element = model.elements[row[key]]
                    xyz = np.array([model.nodes[n].xyz for n in element.node_ids])
                    ax.plot(*xyz[[0,1,2,0]][:, [0,2]].T, color=color, ls=style, lw=1.3)
                ax.annotate(str(row['index']), (row['x_m'], row['z_m']), xytext=(-18, 3),
                            textcoords='offset points', fontsize=9)
            ax.set(title=title+'：肋板／腹板', xlabel='X / m', ylabel='Z / m')
            ax.set_aspect('equal', adjustable='box'); ax.grid(alpha=.2)
        fig.suptitle('局部壳面近重合筛查：红实线与橙虚线为不同单元，未修改原模型')
        fig.tight_layout(); fig.savefig(plot_path(destination/'connection_findings.png'), dpi=300); plt.close(fig)
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for side, style in (('left', '-'), ('right', '--')):
        for variant in cases:
            for kind, col in (('vertical', 0), ('torsion', 1)):
                subset = [r for r in curves if r['side'] == side and r['variant'] == variant
                          and r['load_type'] == kind and r['load_factor'] == 1.]
                if not subset:
                    continue
                axes[0, col].plot([r['eta_m'] for r in subset], [r['relative_displacement_z_m']*1000 for r in subset],
                    style, color=colors[variant], label=labels[variant]+' '+side)
                axes[1, col].plot([r['eta_m'] for r in subset], [np.degrees(r['relative_twist_rad']) for r in subset],
                    style, color=colors[variant], label=labels[variant]+' '+side)
    for col, title in enumerate(('竖向合力1000 N', '纯扭矩1000 N·m')):
        axes[0, col].set(title=title, ylabel='扣除根部运动的挠度 / mm')
        axes[1, col].set(xlabel='距测量根截面的投影展长 / m', ylabel='扣除根部运动的扭转角 / °')
    for ax in axes.ravel():
        ax.grid(alpha=.25); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(plot_path(destination/'spanwise_response.png'), dpi=300); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, kind, quantity, title in zip(axes, ('vertical', 'torsion'),
        ('EI_app_Nm2', 'GJ_app_Nm2'), ('整体表观EI', '整体表观GJ')):
        subset = [r for r in rows if r['load_type'] == kind and r['load_factor'] == 1.]
        ax.bar(range(len(subset)), [r[quantity]/1e6 for r in subset],
               color=[colors[r['variant']] for r in subset])
        ax.set_xticks(range(len(subset)), [labels[r['variant']]+'\n'+r['side'] for r in subset], rotation=25, fontsize=8)
        ax.set(title=title, ylabel='MN·m²'); ax.grid(axis='y', alpha=.25)
    fig.tight_layout(); fig.savefig(plot_path(destination/'stiffness_comparison.png'), dpi=300); plt.close(fig)
    fig = plt.figure(figsize=(14, 6))
    for col, kind in enumerate(('vertical', 'torsion'), 1):
        ids, data = fields['assembled'][('right', kind, 1.)]
        displacement = dict(zip(map(int, ids), data))
        maximum = float(np.linalg.norm(data, axis=1).max())
        scale = .04*(high[0]-low[0])/max(maximum, 1e-20)
        ax = fig.add_subplot(1, 2, col, projection='3d')
        colorbar = shape(ax, displacement, scale)
        ax.view_init(32, 56)
        fig.colorbar(colorbar, ax=ax, shrink=.48, pad=.03, label='原生平移模 / mm')
        name = '竖向力1000 N' if kind == 'vertical' else '扭矩1000 N·m'
        ax.set_title(f'装配右翼{name}；显示放大{scale:.1f}倍\n原生最大平移{maximum*1000:.4f} mm')
    fig.savefig(plot_path(destination/'static_deformation.png'), dpi=300, bbox_inches='tight'); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    left = [r for r in sections if r['side'] == 'left']
    for ax, index in zip(axes, (0, len(left)//2, len(left)-1)):
        row = left[index]
        segments = diagrams.get(('left', index), [])
        for s in segments:
            ax.plot([s['a'][0], s['b'][0]], [s['a'][1], s['b'][1]],
                    '--' if s['reference_extension'] else '-', color='#397aa4' if s['skin'] else '#d18431', lw=1.4)
        ax.set(title=f'|Y|={abs(row["y_m"]):.3f} m；{row.get("cell_count", "?")}室',
               xlabel='X / m', ylabel='Z / m')
        ax.set_aspect('equal', adjustable='datalim'); ax.grid(alpha=.2)
    fig.suptitle('实际壳面截线与多室薄壁参考；虚线表示原RBE3支持的无材料连接')
    fig.tight_layout(); fig.savefig(plot_path(destination/'section_theory.png'), dpi=300); plt.close(fig)


def finish_diagnosis(config, model, roles, sections_metadata, measurements, cases, summary):
    destination = config.output_dir_path/'results_analysis'
    destination.mkdir(parents=True, exist_ok=True)
    issues = model_issues(model, roles)
    section_rows, diagrams = wing_sections(model, roles, measurements)
    rows, curves, energies, transfer, fields, warnings = [], [], [], [], {}, {}
    for variant, case in cases.items():
        if summary['run_requested']:
            values = read_case(variant, case, roles, measurements)
            rr, cc, ee, tt, ff, ww = values
            rows.extend(rr); curves.extend(cc); energies.extend(ee); transfer.extend(tt)
            fields[variant] = ff; warnings[variant] = ww
            passed = all(r['status'] == 'PASS' for r in rr)
            summary['jobs'][variant]['status'] = 'PASS' if passed else 'NUMERICAL_CHECK_FAILED'
    for side, m in measurements.items():
        reference = swept_reference_compliance(section_rows, m)
        for row in rows:
            if row['side'] != side or reference is None:
                continue
            row.update(reference_C_FF_m_per_N=reference[0, 0], reference_C_FT_per_N=reference[0, 1],
                reference_C_TT_rad_per_Nm=reference[1, 1],
                reference_EI_app_Nm2=m['length_m']**3/(3*reference[0, 0]),
                reference_GJ_app_Nm2=m['length_m']/reference[1, 1])
    comparisons = []
    for side in ('left', 'right'):
        for kind, key in (('vertical', 'EI_app_Nm2'), ('torsion', 'GJ_app_Nm2')):
            base = next((r for r in rows if r['variant'] == 'assembled' and r['side'] == side
                         and r['load_type'] == kind and r['load_factor'] == 1.), None)
            current = next((r for r in rows if r['variant'].endswith('localized') and r['side'] == side
                            and r['load_type'] == kind), None)
            if base and current:
                comparisons.append(dict(side=side, load_type=kind, quantity=key,
                    original=base[key], localized=current[key],
                    relative_change=current[key]/base[key]-1,
                    original_fit_residual_m=base['section_fit_residual_m'],
                    localized_fit_residual_m=current['section_fit_residual_m']))
    for name, values in [('stiffness_summary.csv', rows), ('spanwise_response.csv', curves),
        ('section_theory.csv', section_rows), ('strain_energy_groups.csv', energies),
        ('connection_load_path.csv', transfer), ('interface_patch_comparison.csv', comparisons)]:
        write_rows(destination/name, values)
    findings = shell_finding_details(model, roles, issues, cases, bool(rows))
    write_rows(destination/'connection_findings.csv', findings)
    summary['stiffness_checks'] = dict(model_issues=issues, solver_warnings=warnings,
        interface_connections_changed=sum(r['status'] == 'LOCALIZED_ORIGINAL_SUPPORTS'
            for r in cases['assembled_interface_localized']['changes']),
        native_numeric_pass=all(r['status'] == 'PASS' for r in rows) if rows else None,
        interface_cut_balanced=all(r['status'] == 'BALANCED' for r in transfer) if transfer else None)
    fuselage_beam_roles = {roles[eid][0] for eid, e in model.elements.items() if e.type == 'CBEAM'
                           and eid in roles and roles[eid][0].startswith('internal_fuselage_')}
    summary['stiffness_checks']['fuselage_beam_energy_fraction'] = {
        str(sid): sum(r['fraction_of_native_total'] for r in energies
            if r['variant'] == 'assembled' and r['subcase'] == sid and r['group'] in fuselage_beam_roles)
        for sid in (1, 2, 3, 4)} if rows else {}
    if summary['run_requested']:
        from Nastran.structure_native import native_mass_properties_f06
        native_mass = [native_mass_properties_f06(Path(cases[k]['directory'])/'main_sol101.f06')
                       for k in ('assembled', 'assembled_interface_localized')]
        if (not np.isclose(native_mass[0]['mass_kg'], summary['mass_properties']['mass_kg'], rtol=1e-6)
                or not np.allclose(native_mass[0]['cg_m'], summary['mass_properties']['cg_m'], atol=5e-6)
                or not np.isclose(native_mass[0]['mass_kg'], native_mass[1]['mass_kg'], rtol=1e-10)
                or not np.allclose(native_mass[0]['cg_m'], native_mass[1]['cg_m'], atol=1e-10)
                or not np.allclose(native_mass[0]['inertia_cg_kg_m2'],
                                   native_mass[1]['inertia_cg_kg_m2'], rtol=1e-10)):
            raise ValueError('The native assembled mass/CG or localized-model inertia changed.')
        summary['mass_properties']['native_grdpnt_status'] = 'MASS_CG_AND_VARIANT_INVARIANCE_CHECKED'
        summary['mass_properties']['native_mass_kg'] = native_mass[0]['mass_kg']
        summary['mass_properties']['native_inertia_cg_kg_m2'] = native_mass[0]['inertia_cg_kg_m2']
        numerical_ok = (bool(rows) and all(r['status'] == 'PASS' for r in rows)
                        and all(r['status'] == 'BALANCED' for r in transfer))
        summary['status'] = ('PASS' if numerical_ok and not any(warnings.values()) else
                            'NUMERICAL_REVIEW_REQUIRED' if numerical_ok else 'NUMERICAL_CHECK_FAILED')
    make_plots(destination, model, measurements, cases, rows, curves, section_rows, diagrams, fields, findings)
    write_report(destination, summary, cases, measurements, rows, section_rows, energies, comparisons, findings)
    return summary


def write_report(destination, summary, cases, measurements, rows, sections, energies, comparisons, findings):
    text = ['# MA37翼盒弯扭刚度与连接传力诊断', '',
        f'原生数值检查状态：{summary["status"]}。本轮保持材料、厚度、梁属性与质量不变，仅执行SOL101。',
        f'来源：{summary["source_structure"]}', '',
        '## 试验定义', '',
        '每侧翼尖分别施加Fz=1000 N及绕向外Y轴的T=1000 N·m，分布节点力与截面运动拟合互为功共轭。',
        '独立翼盒夹持实际翼根材料边界；RBE3采用UM重选从属自由度，保留原插值和权重。',
        f'装配夹持机身X={summary["fixture"]["frame_x_m"]:.5f} m闭合框的'
        f'{summary["fixture"]["skin_patch_nodes"]}个蒙皮补丁节点。这是本轮静力试验夹持，不代表飞行中的实际固定边界。',
        '变形翼按当前构型锁定、连续传力处理。装配与独立翼盒的差异还包含根部翘曲边界和操纵面传力影响。',
        '', '![载荷与夹持](loads_and_constraints.png)', '',
        '| 翼侧 | 加载截面 | 加载Y / m | 几何翼尖绝对Y / m | 投影测试长度 / m |',
        '|---|---|---:|---:|---:|']
    for side, m in measurements.items():
        text.append(f'| {side} | {m["tip"]["name"]} | {m["tip"]["center"][1]:.6f} | '
                    f'{m["geometric_tip_y_m"]:.6f} | {m["length_m"]:.6f} |')
    text += ['', '## 原生静力结果', '',
        '| 模型 | 侧 | 荷载 | 相对翼尖挠度 / mm | 相对扭转角 / ° | 表观EI或GJ / MN·m² | 数值状态 |',
        '|---|---|---|---:|---:|---:|---|']
    for r in rows:
        if r['load_factor'] != 1:
            continue
        rigidity = r.get('EI_app_Nm2', r.get('GJ_app_Nm2'))
        text.append(f'| {r["variant"]} | {r["side"]} | {r["load_type"]} | '
            f'{1000*r["relative_tip_z_m"]:.6f} | {np.degrees(r["relative_tip_twist_rad"]):.6f} | '
            f'{rigidity/1e6:.6f} | {r["status"]} |')
    text += ['', '整体表观EI=F L³/(3δ)，GJ=T L/Δθ；L采用上表投影展长。'
        '扣除根部参考运动后的值用于分离装配柔度，不能直接当作沿展向不变的局部截面刚度。',
        '柔度矩阵与互等性使用原始翼尖功共轭运动检查；根部扣除后的交叉量不强加互等性条件。',
        '', '![展向响应](spanwise_response.png)', '', '![刚度对比](stiffness_comparison.png)', '',
        '![变形](static_deformation.png)', '',
        '## 截面理论与刚度来源', '',
        '从实际蒙皮、腹板截线积分EA与EI，按共享壁剪流相容方程求多室Bredt–Batho GJ。'
        '对由原RBE3支持的腹板边界，以无材料、零参考剪流柔度的链接连接蒙皮。'
        '链接不计入EA、EI、质量或剪切面积，不把几何间隙补成金属壁，也不修改原模型。',
        '后掠参考梁保留竖向力到扭矩的力臂、变截面及近似剪切柔度；使用E加权形心作为参考线，'
        '不将它假定为已确定的剪心。端部翘曲、肋板约束和局部壳变形由原生模型体现。',
        '局部截面中仍有不能确认闭合的内部壁端点，表中单独记录。理论参考中的室数变化'
        '不直接解释为实际翼盒断开；它也受到局部截面与离散连接位置的影响。'
        '截面理论和有限元用于量级及趋势判断，不设置统一5%刚度验收门槛。',
        '', '![多室截面](section_theory.png)', '',
        '## 连接与重复材料检查', '',
        f'当前翼部保留CBEAM数量：{summary["stiffness_checks"]["model_issues"]["wing_cbeam_count"]}。'
        '主翼与变形翼的直接承力材料为蒙皮、腹板和翼肋；合理加强条与壳共同承载不自动认定为重复。',
        f'顶点集合一致（按1微米坐标舍入）的重复三角形组：'
        f'{summary["stiffness_checks"]["model_issues"]["coincident_triangle_group_count"]}；'
        f'重复从属自由度问题：{len(summary["stiffness_checks"]["model_issues"]["dependent_dof_issues"])}。',
        f'厚度范围内、投影重合至少95%的近平行壳面候选对：'
        f'{summary["stiffness_checks"]["model_issues"]["near_coincident_shell_pair_count"]}。'
        '这是近重合筛查，不将正常相交的腹板与蒙皮或翼肋视为重复材料。',
        f'接口局部化改变{summary["stiffness_checks"]["interface_connections_changed"]}个RBE3，'
        '仅使用各连接原支持节点中距离最近的一半，保持参考分量和传力秩。'
        '此模型用于量化补丁范围影响，不作为已批准的设计修改。',
        '', '| 侧 | 量 | 原连接 / MN·m² | 局部化 / MN·m² | 变化 / % |',
        '|---|---|---:|---:|---:|']
    for r in comparisons:
        text.append(f'| {r["side"]} | {r["quantity"]} | {r["original"]/1e6:.6f} | '
                    f'{r["localized"]/1e6:.6f} | {100*r["relative_change"]:.4f} |')
    if findings:
        text += ['', '![局部近重合候选位置](connection_findings.png)', '',
            '| 编号 | 区域 | 单元对 | 构件 | 投影重合 / % | 法向间距 / mm |',
            '|---:|---|---|---|---:|---:|']
        for r in findings:
            text.append(f'| {r["index"]} | {r["location"]} | {r["first_eid"]} / {r["second_eid"]} | '
                f'{r["first_role"]} / {r["second_role"]} | {100*r["footprint_overlap_fraction"]:.2f} | '
                f'{1000*r["normal_separation_m"]:.3e} |')
        fractions = summary['stiffness_checks']['model_issues']['near_coincident_energy_fraction_by_subcase']
        if fractions:
            text.append(f'\n上述单元去重后，在四个装配加载工况中的总应变能占比为'
                        f'{100*min(fractions.values()):.6f}%～{100*max(fractions.values()):.6f}%。'
                        '这说明它们在本组试验中的受载能量贡献很小，不能据此直接推算删除后的刚度变化。')
        text.append('建议先整理翼根肋板与机身承力盒的交接面，以及变形翼接口后缘的肋板／腹板局部面片，'
            '确认同一物理板件只保留一份材料表示。当前仅标记候选并保留原模型，没有自动删除单元。')
    if rows and summary['status'] == 'PASS':
        text += ['', '## 工程判断', '']
        local_bending = [r for r in rows if r['variant'].startswith('local_')
                         and r['load_type'] == 'vertical' and r['load_factor'] == 1.]
        local_torsion = [r for r in rows if r['variant'].startswith('local_')
                         and r['load_type'] == 'torsion' and r['load_factor'] == 1.]
        ei = [r['EI_app_Nm2']/1e6 for r in local_bending]
        gj = [r['GJ_app_Nm2']/1e6 for r in local_torsion]
        angles = [np.degrees(r['relative_tip_twist_rad']) for r in local_torsion]
        text.append(f'独立翼盒在1 kN竖向力下翼尖挠度为'
            f'{min(r["relative_tip_z_m"] for r in local_bending)*1000:.6f}～'
            f'{max(r["relative_tip_z_m"] for r in local_bending)*1000:.6f} mm，'
            f'表观EI={min(ei):.3f}～{max(ei):.3f} MN·m²；'
            f'1 kN·m扭矩下扭转角为{min(angles):.6f}～{max(angles):.6f}°，'
            f'表观GJ={min(gj):.3f}～{max(gj):.3f} MN·m²。')
        if all(
                r.get('reference_EI_app_Nm2', 0) > r['EI_app_Nm2'] for r in local_bending) and all(
                r.get('reference_GJ_app_Nm2', 0) > r['GJ_app_Nm2'] for r in local_torsion):
            text.append('有限元翼盒的弯曲与扭转柔度均大于本轮理想薄壁参考，且与之处于同一数量级；'
                '就整翼柔度而言，本轮结果未显示闭合翼盒比理想参考异常偏硬。'
                '上列局部近重合候选仍需单独整理。'
                '参考模型使用理想连接及近似参考线，因此不将两者差异作为精确建模误差。')
        bend_change = [abs(r['relative_change'])*100 for r in comparisons if r['load_type'] == 'vertical']
        twist_change = [abs(r['relative_change'])*100 for r in comparisons if r['load_type'] == 'torsion']
        if bend_change and twist_change:
            text.append(f'局部化{summary["stiffness_checks"]["interface_connections_changed"]}个接口RBE3后，'
                f'表观EI变化{min(bend_change):.3f}%～{max(bend_change):.3f}%，'
                f'GJ变化{min(twist_change):.3f}%～{max(twist_change):.3f}%。'
                '本组对照未显示接口补丁范围主导整体刚度，不能据此认定所有接头细节均已排除问题。')
        text.append('装配模型竖向挠度较独立夹根翼盒更大；扣除根部参考运动后仍有差别，'
            '说明根部翘曲边界、机身／贯通结构及操纵面传力对响应有可见影响，'
            '不能把装配差值全部归因于单一连接刚度。')
        for kind, sid in (('竖向力', 1), ('扭矩', 2)):
            energy = [r for r in energies if r['variant'] == 'local_left' and r['subcase'] == sid]
            skin_share = sum(r['fraction_of_native_total'] for r in energy if r['group'].startswith('skin_'))
            web_share = sum(r['fraction_of_native_total'] for r in energy if r['group'] == 'internal_wing_spar_web')
            rib_share = sum(r['fraction_of_native_total'] for r in energy if r['group'] == 'internal_wing_rib_panel')
            text.append(f'左独立翼盒{kind}工况应变能：蒙皮{skin_share*100:.2f}%，'
                        f'腹板{web_share*100:.2f}%，翼肋{rib_share*100:.2f}%。'
                        '该比例描述当前载荷下能量分布，不是各构件可直接相加的独立刚度份额。')
        text.append('本轮单位量级静力测试表明结构有明确柔度，不能仅因Ma=4配平最大平移约40 mm就认定结构被锁死。'
            '配平中的分布载荷、惯性载荷及局部气动扭转需要共同解释，1 kN翼尖载荷不等同于配平载荷分布。')
    text += ['', '机身保留的等效梁直接使用当前PBEAM属性；缺少独立尺寸来源时不据面积反推实体形状。'
        '其与承力壳是否代表同一材料区域，需要结合角色、偏置及本轮应变能贡献判断。',
        '', '## 数值检查与结论', '']
    beam_energy = summary['stiffness_checks']['fuselage_beam_energy_fraction']
    if beam_energy:
        text.append('机身等效梁在装配左翼竖向力、左翼扭矩、右翼竖向力、右翼扭矩四个工况下的'
                    '应变能占比分别为'+ '、'.join(f'{100*v:.3f}%' for v in beam_energy.values())+'。'
                    '主翼无梁壳重复项；机身梁壳组合是否需要进一步精简，应结合具体构件的材料分工，'
                    '本轮不将合理的共同承载自动判为重复刚度。')
    if rows:
        text.append(f'最大力平衡相对残差：{max(r["force_balance_relative"] for r in rows):.3e}；'
                    f'最大力矩残差：{max(r["moment_balance_relative"] for r in rows):.3e}；'
                    f'最大半外功—总应变能差：{max(r["work_energy_relative"] for r in rows):.3e}。')
        text.append(f'最大功共轭互等性差：{max(r.get("reciprocity_relative",0.) for r in rows):.3e}；'
                    f'最大2倍载荷线性缩放差：{max(r.get("linearity_relative",0.) for r in rows):.3e}。')
    for variant, warnings in summary['stiffness_checks']['solver_warnings'].items():
        for warning in warnings:
            text.append(f'- {variant}原生警告：{warning}')
    text += ['', '本轮结果用于定位刚度来源，不预设应降低刚度或增大变形。'
        '数值检查失败时保留原生证据和候选数值，不发布刚度合理性通过结论。',
        '', '参数与完整结果：',
        '- [翼尖响应与表观刚度](stiffness_summary.csv)',
        '- [展向响应与截面拟合残差](spanwise_response.csv)',
        '- [截面刚度与几何闭合记录](section_theory.csv)',
        '- [构件组应变能](strain_energy_groups.csv)',
        '- [接口截面传力](connection_load_path.csv)',
        '- [连接补丁影响](interface_patch_comparison.csv)',
        '- [局部壳面近重合候选及能量](connection_findings.csv)', '']
    import re
    text = [line for line in text if not (
        (link := re.search(r'!\[[^]]*\]\(([^)]+)\)', line)) and not (destination/link.group(1)).is_file())]
    write_result_text(destination/'stiffness_diagnosis.md', '\n'.join(text), encoding='utf-8')
