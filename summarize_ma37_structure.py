"""Read the current MA37 BDF and produce its structural parameter atlas."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from Nastran.sol103_shell_wingbox import REMOVED_ROLES
from Nastran.structure_sections import SKIN_PIDS, _model_mass, beam_axes
from Nastran.structure_trim import _read_structure
from Nastran.output_layout import write_task_description


ROOT = Path(__file__).resolve().parent
PARTS = {
    'fuselage': ('机身', '#82909d'), 'l_wing': ('左主翼', '#377eb8'),
    'r_wing': ('右主翼', '#377eb8'), 'l_m_wing': ('左变形翼', '#179e8b'),
    'r_m_wing': ('右变形翼', '#179e8b'), 'l_tail': ('左平尾', '#8661ab'),
    'r_tail': ('右平尾', '#8661ab'), 'l_aileron': ('左副翼', '#df932f'),
    'r_aileron': ('右副翼', '#df932f'), 'elev': ('升降舵', '#df932f'),
}
ROLES = {
    'skin': '承力蒙皮',
    'internal_wing_spar_web': '翼梁腹板',
    'internal_wing_rib_panel': '翼肋板',
    'internal_wing_root_carrythrough_web': '主翼根贯通承力壳',
    'internal_control_surface_spar_web': '操纵面梁腹板',
    'internal_control_surface_rib_panel': '操纵面肋板',
    'internal_control_surface_web_stringer': '操纵面腹板加强条',
    'internal_horizontal_tail_spar_web': '平尾梁腹板',
    'internal_horizontal_tail_rib_panel': '平尾肋板',
    'internal_horizontal_tail_web_stringer': '平尾腹板加强条',
    'internal_horizontal_tail_root_carrythrough_web': '平尾根贯通承力壳',
    'internal_horizontal_tail_root_carrythrough_stringer': '平尾贯通加强条',
    'internal_horizontal_tail_root_carrythrough_frame_tie': '平尾贯通框架连接梁',
    'internal_fuselage_frame': '机身框',
    'internal_fuselage_longeron': '机身纵梁',
    'internal_fuselage_secondary_frame': '机身次框',
    'internal_fuselage_secondary_longeron': '机身次纵梁',
    'internal_fuselage_bulkhead': '机身隔框壳',
    'internal_fuselage_bulkhead_ring_stiffener': '隔框环向加强梁',
    'internal_fuselage_bulkhead_radial_stiffener': '隔框径向加强梁',
    'internal_fuselage_longitudinal_box': '机身纵向承力盒',
    'internal_fuselage_longitudinal_box_stringer': '机身承力盒加强梁',
}
FIGURES = [
    ('structure_overview.png', '结构形状总览'),
    ('structure_skin_parameters.png', '蒙皮参数分区图'),
    ('wingbox_parameters.png', '主翼与变形翼翼盒图'),
    ('fuselage_and_connections.png', '机身骨架与连接图'),
    ('tail_and_control_parameters.png', '平尾与操纵面结构图'),
    ('beam_section_parameters.png', '保留梁截面参数图'),
]


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load_labels(model, role_path, section_path):
    """Historical records describe only elements present in the current BDF."""
    roles, sections = {}, {}
    for row in read_csv(role_path):
        eid = int(row['element_id'])
        if row['sample_index'] == '0' and eid in model.elements:
            value = row['component'], tuple(sorted(row['owner_components'].split()))
            if eid in roles and roles[eid] != value:
                raise ValueError(f'Conflicting role labels for element {eid}.')
            roles[eid] = value
    for row in read_csv(section_path):
        eid = int(row['eid'])
        if eid not in model.elements:
            continue
        element = model.elements[eid]
        if element.type != 'CBEAM' or element.pid != int(row['bdf_pid']):
            raise ValueError(f'Section record does not describe current element {eid}.')
        prop = model.properties[element.pid]
        for field, actual in (('area_m2', prop.A), ('i1_m4', prop.i1),
                              ('i2_m4', prop.i2), ('jt_m4', prop.j)):
            if not np.allclose(actual, float(row[field]), rtol=1e-8, atol=1e-16):
                raise ValueError(f'Section property mismatch: {eid}, {field}.')
        sections[eid] = row
    return roles, sections


def group_elements(model, roles):
    skin_names = {pid: name for name, pid in SKIN_PIDS.items()}
    groups = defaultdict(list)
    for eid, element in model.elements.items():
        if element.type not in ('CTRIA3', 'CBEAM'):
            raise ValueError(f'Unsupported current material element: {element.type}.')
        if element.type == 'CTRIA3' and element.pid in skin_names:
            key = 'skin', (skin_names[element.pid],)
        else:
            if eid not in roles:
                raise ValueError(f'Missing component role for element {eid}.')
            key = roles[eid]
            if key[0] in REMOVED_ROLES:
                raise ValueError(f'An independent cap remains in the selected model: {eid}.')
        groups[key].append(eid)
    if sum(map(len, groups.values())) != len(model.elements):
        raise ValueError('Material element grouping is incomplete.')
    return dict(groups)


def part_label(owners):
    return '／'.join(PARTS[name][0] for name in owners)


def group_label(key):
    role, owners = key
    return f'{part_label(owners)}：{ROLES[role]}'


def _constant(values):
    values = np.asarray(values, dtype=float)
    return bool(np.allclose(values, values[0], rtol=1e-12, atol=1e-18))


def collect_data(model, roles, sections):
    groups = group_elements(model, roles)
    if model.masses or model.nsms or model.nsmadds:
        raise ValueError('The selected model contains added mass.')
    xyz = np.array([node.xyz for node in model.nodes.values()])
    if not np.isfinite(xyz).all() or any(node.cp != 0 or node.cd != 0 for node in model.nodes.values()):
        raise ValueError('This MA37 atlas expects finite BASIC GRID coordinates.')
    for prop in model.properties.values():
        if np.any(np.asarray(getattr(prop, 'nsm', 0.)) != 0):
            raise ValueError('A property contains nonstructural mass.')
    mass = _model_mass(model)
    geometry, parameters = [], []
    for key, eids in sorted(groups.items()):
        role, owners = key
        nodes = sorted({nid for eid in eids for nid in model.elements[eid].node_ids})
        points = np.array([model.nodes[nid].xyz for nid in nodes])
        subset = SimpleNamespace(nodes=model.nodes, properties=model.properties,
            materials=model.materials, elements={eid: model.elements[eid] for eid in eids})
        ledger = _model_mass(subset)
        counts = Counter(model.elements[eid].type for eid in eids)
        row = dict(scope='GROUP', component=part_label(owners), role=ROLES[role],
            source_role=role, owner_components=' '.join(owners), element_count=len(eids),
            grid_count=len(nodes), ctria3_count=counts['CTRIA3'], cbeam_count=counts['CBEAM'],
            mass_kg=ledger['mass_kg'], cg_x_m=ledger['cg_m'][0],
            cg_y_m=ledger['cg_m'][1], cg_z_m=ledger['cg_m'][2])
        for i, name in enumerate('xyz'):
            row.update({f'{name}_min_m': points[:, i].min(), f'{name}_max_m': points[:, i].max(),
                        f'{name}_extent_m': np.ptp(points[:, i])})
        geometry.append(row)
        by_pid = defaultdict(list)
        for eid in eids:
            by_pid[model.elements[eid].pid].append(eid)
        for pid, ids in sorted(by_pid.items()):
            prop = model.properties[pid]
            base = dict(component=part_label(owners), role=ROLES[role], source_role=role,
                owner_components=' '.join(owners), pid=pid, property_type=prop.type,
                element_type=model.elements[ids[0]].type, element_count=len(ids), example_eid=ids[0])
            if prop.type == 'PSHELL':
                offsets = [float(model.elements[eid].zoffset) for eid in ids]
                parameters.append(dict(base, mid=prop.mid1, mid_bending=prop.mid2,
                    mid_shear=prop.mid3, thickness_mm=1000*prop.t,
                    bending_inertia_ratio=prop.twelveIt3, transverse_shear_ratio=prop.tst,
                    z1_mm=1000*prop.z1, z2_mm=1000*prop.z2,
                    shell_offset_min_mm=1000*min(offsets), shell_offset_max_mm=1000*max(offsets),
                    nsm_kg_m2=prop.nsm, property_source='CURRENT_BDF_PSHELL'))
            elif prop.type == 'PBEAM':
                dimensions = {(float(sections[eid]['b_m']), float(sections[eid]['t_m']))
                              for eid in ids if eid in sections}
                if dimensions and (len(dimensions) != 1 or any(eid not in sections for eid in ids)):
                    raise ValueError(f'Incomplete or mixed physical section dimensions for PID {pid}.')
                b, t = next(iter(dimensions)) if dimensions else (None, None)
                element = model.elements[ids[0]]
                a, end = [model.nodes[nid].xyz for nid in element.node_ids]
                direction = element.x if element.g0 is None else model.nodes[element.g0].xyz-a
                axes = beam_axes(a, end, direction)
                offsets = [np.linalg.norm(vector) for eid in ids
                           for vector in (model.elements[eid].wa, model.elements[eid].wb)]
                constant = all(_constant(getattr(prop, field)) for field in ('A', 'i1', 'i2', 'i12', 'j'))
                mat = model.materials[prop.mid]
                for station in ([0] if constant else range(len(prop.xxb))):
                    parameters.append(dict(base, mid=prop.mid,
                        station_fraction='CONSTANT' if constant else float(prop.xxb[station]),
                        b_mm=b*1000 if b is not None else '', t_mm=t*1000 if t is not None else '',
                        area_m2=float(prop.A[station]), i1_m4=float(prop.i1[station]),
                        i2_m4=float(prop.i2[station]), i12_m4=float(prop.i12[station]),
                        j_m4=float(prop.j[station]), ea_N=mat.e*prop.A[station],
                        ei1_N_m2=mat.e*prop.i1[station], ei2_N_m2=mat.e*prop.i2[station],
                        gj_N_m2=mat.g*prop.j[station], nsm_kg_m=0.,
                        centroid_offset_min_mm=1000*min(offsets), centroid_offset_max_mm=1000*max(offsets),
                        example_axis_x=axes[0].tolist(), example_axis_y=axes[1].tolist(),
                        example_axis_z=axes[2].tolist(), offset_coordinates='BASIC (WA/WB, GGG)',
                        property_source='RECTANGLE_DIMENSIONS_AND_CURRENT_BDF' if dimensions else 'EXISTING_EQUIVALENT_PBEAM'))
            else:
                raise ValueError(f'Unsupported current property {prop.type}.')
    grouped_mass = sum(row['mass_kg'] for row in geometry)
    grouped_cg = sum(row['mass_kg']*np.array([row[f'cg_{n}_m'] for n in 'xyz']) for row in geometry)/grouped_mass
    if not np.isclose(grouped_mass, mass['mass_kg'], rtol=1e-12) or not np.allclose(grouped_cg, mass['cg_m'], atol=1e-10):
        raise ValueError('Grouped mass or CG does not reproduce the complete model.')
    overall = dict(scope='TOTAL', component='全机', role='全部材料单元', element_count=len(model.elements),
        grid_count=len(model.nodes), ctria3_count=sum(e.type=='CTRIA3' for e in model.elements.values()),
        cbeam_count=sum(e.type=='CBEAM' for e in model.elements.values()), mass_kg=mass['mass_kg'],
        cg_x_m=mass['cg_m'][0], cg_y_m=mass['cg_m'][1], cg_z_m=mass['cg_m'][2])
    for i, name in enumerate('xyz'):
        overall.update({f'{name}_min_m': xyz[:, i].min(), f'{name}_max_m': xyz[:, i].max(),
                        f'{name}_extent_m': np.ptp(xyz[:, i])})
    materials = [dict(mid=mid, type=mat.type, e_Pa=mat.e, g_Pa=mat.g,
        poisson_ratio=mat.nu, density_kg_m3=mat.rho, thermal_expansion_per_K=mat.a,
        reference_temperature_K=mat.tref) for mid, mat in sorted(model.materials.items())]
    if not all(np.isfinite([row['e_Pa'], row['g_Pa'], row['poisson_ratio'], row['density_kg_m3']]).all()
               for row in materials):
        raise ValueError('Nonfinite material properties.')
    return dict(model=model, groups=groups, parameters=parameters,
                geometry=[overall]+geometry, materials=materials, mass=mass)


def read_layouts(directory, model):
    layouts = []
    for name, key in [('wing_skeleton_summary.csv', 'chain'),
                      ('control_surface_box_summary.csv', 'component'),
                      ('tail_box_summary.csv', 'component')]:
        records = defaultdict(dict)
        for row in read_csv(directory/name):
            if not row.get('station_index', '').strip():
                continue
            ids = [int(row[field]) for field in ('front_lower_grid', 'front_upper_grid',
                   'rear_lower_grid', 'rear_upper_grid')]
            if not all(nid in model.nodes for nid in ids):
                raise ValueError(f'Layout station is not present in the current GRID set: {name}.')
            records[row[key]][int(row['station_index'])] = np.array([model.nodes[nid].xyz for nid in ids])
        for component, stations in records.items():
            centers = np.array([points.mean(axis=0) for _, points in sorted(stations.items())])
            distances = np.linalg.norm(np.diff(centers, axis=0), axis=1)
            layouts.append(dict(component=component, station_count=len(centers),
                spacing_min_m=float(distances.min()), spacing_max_m=float(distances.max()),
                source=name, centers=centers.tolist()))
    return layouts


def _color(key):
    return PARTS[next((n for n in key[1] if n != 'fuselage'), key[1][0])][1]


def render_atlas(data, destination):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection, LineCollection
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Patch, Rectangle
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection

    plt.rcParams.update({'font.family': FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
                         'font.size': 10, 'axes.unicode_minus': False})
    model = data['model']
    shells, beams = {}, {}
    for key, ids in data['groups'].items():
        if model.elements[ids[0]].type == 'CTRIA3':
            shells[key] = np.array([[model.nodes[n].xyz for n in model.elements[eid].node_ids] for eid in ids])
        else:
            beams[key] = np.array([[model.nodes[e.ga].xyz+e.wa, model.nodes[e.gb].xyz+e.wb]
                for e in (model.elements[eid] for eid in ids)])
    all_xyz = np.array([node.xyz for node in model.nodes.values()])
    material = data['materials'][0]
    material_note = (f'MAT1 / MID {material["mid"]}   E={material["e_Pa"]/1e9:g} GPa   '
        f'G={material["g_Pa"]/1e9:.3f} GPa   ν={material["poisson_ratio"]:g}   '
        f'ρ={material["density_kg_m3"]:g} kg/m³')

    def save(fig, filename, title, note):
        fig.suptitle(f'MA37 | {title}', fontsize=19, x=.06, ha='left')
        fig.text(.06, .015, note, fontsize=10, color='#45515a')
        fig.savefig(destination/filename, dpi=300, facecolor='white', bbox_inches='tight')
        plt.close(fig)
        print(f'Generated {filename}', flush=True)

    def three_d(ax, keys, lower_skin=False):
        points = []
        for key in keys:
            if key in shells:
                vertices = shells[key]
                if lower_skin and key[0]=='skin':
                    vertices = vertices[vertices[:, :, 2].mean(axis=1) <= np.median(vertices[:, :, 2])]
                points.append(vertices.reshape(-1, 3))
                ax.add_collection3d(Poly3DCollection(vertices, facecolors=_color(key),
                    edgecolors='none', alpha=.23 if key[0]=='skin' and lower_skin else .66))
            if key in beams:
                points.append(beams[key].reshape(-1, 3))
                ax.add_collection3d(Line3DCollection(beams[key], colors=_color(key), linewidths=.65))
        pts = np.concatenate(points)
        low, high = pts.min(axis=0), pts.max(axis=0)
        extent = np.maximum(high-low, .12)
        for axis, lo, hi, span in zip('xyz', low, high, extent):
            getattr(ax, f'set_{axis}lim')(lo-.05*span, hi+.05*span)
        ax.set_box_aspect(extent)
        ax.view_init(elev=34, azim=-56)
        ax.set(xlabel='X / m', ylabel='Y / m', zlabel='Z / m')
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.zaxis.set_major_locator(MaxNLocator(3))
        if extent[2]/extent[:2].max() < .06:
            ax.set_zticks([])
        ax.set_proj_type('ortho')

    def two_d(ax, keys, axes=(0, 1)):
        for key in keys:
            if key in shells:
                ax.add_collection(PolyCollection(shells[key][:, :, axes], facecolors=_color(key),
                                                edgecolors='none', alpha=.88))
            if key in beams:
                ax.add_collection(LineCollection(beams[key][:, :, axes], colors=_color(key), linewidths=.5))
        ax.autoscale_view()
        ax.set_aspect('equal')
        ax.set(xlabel=f'{"XYZ"[axes[0]]} / m', ylabel=f'{"XYZ"[axes[1]]} / m')
        ax.grid(alpha=.15)

    def info(ax, title, text):
        ax.axis('off')
        ax.text(0, .97, title, va='top', fontsize=15, color='#263744', weight='bold')
        ax.text(0, .88, text, va='top', fontsize=11, linespacing=1.65)

    def shell_t(role, owners=None):
        rows = [r for r in data['parameters'] if r['source_role']==role and
                (owners is None or owners in r['owner_components'].split())]
        return '/'.join(f'{t:g}' for t in sorted({r['thickness_mm'] for r in rows}))

    def dimensions_for(role):
        row = next(r for r in data['parameters'] if r['source_role']==role)
        return f'{row["b_mm"]:.3f}×{row["t_mm"]:.3f} mm'

    skins = [key for key in shells if key[0]=='skin']
    legend = [Patch(color=PARTS[name][1], label=label) for name, label in
              [('fuselage', '机身'), ('l_wing', '主翼'), ('l_m_wing', '变形翼'),
               ('l_tail', '平尾'), ('elev', '操纵面')]]
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 2, left=.04, right=.97, top=.88, bottom=.1, width_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[:, 0], projection='3d')
    three_d(ax, skins)
    cg = data['mass']['cg_m']
    ax.scatter(*cg, s=40, c='#b32435', depthshade=False)
    ax.text2D(.04, .9, '红点：结构质心', transform=ax.transAxes, fontsize=11)
    ax.set_title('未变形结构外表面 · 等比例三维')
    top = fig.add_subplot(gs[0, 1]); two_d(top, skins)
    top.scatter(cg[0], cg[1], color='#b32435', s=25)
    top.set_title('俯视（XY）')
    top.legend(handles=legend, loc='upper right', fontsize=9)
    side = fig.add_subplot(gs[1, 1]); two_d(side, skins, axes=(0, 2))
    side.scatter(cg[0], cg[2], color='#b32435', s=25)
    side.set_title('侧视（XZ）')
    dimensions = np.ptp(all_xyz, axis=0)
    save(fig, FIGURES[0][0], FIGURES[0][1],
         f'GRID包络 X×Y×Z = {dimensions[0]:.3f}×{dimensions[1]:.3f}×{dimensions[2]:.3f} m；'
         f'质量 {data["mass"]["mass_kg"]/1000:.3f} t；质心 BASIC = ({cg[0]:.4f}, {cg[1]:.6f}, {cg[2]:.4f}) m')

    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(1, 2, left=.05, right=.96, top=.86, bottom=.12, width_ratios=[2, 1])
    ax = fig.add_subplot(gs[0, 0]); two_d(ax, skins)
    ax.set_ylim(-10.5, 10.5); ax.set_xlim(-1, 34)
    callouts = [
        ('fuselage', (3, -7.5)), ('l_wing', (4, 8.5)),
        ('l_m_wing', (17, 8.5)), ('l_aileron', (17, -9.5)),
        ('l_tail', (29, 7.8)), ('elev', (29, -7)),
    ]
    paired = {'l_wing':'r_wing', 'l_m_wing':'r_m_wing', 'l_aileron':'r_aileron', 'l_tail':'r_tail'}
    for name, location in callouts:
        key = 'skin', (name,)
        pid = SKIN_PIDS[name]; label = PARTS[name][0]
        if name in paired:
            label = {'l_wing':'主翼（左右）', 'l_m_wing':'变形翼（左右）',
                     'l_aileron':'副翼（左右）', 'l_tail':'平尾（左右）'}[name]
        pids = f'{pid}/{SKIN_PIDS[paired[name]]}' if name in paired else str(pid)
        text = f'{label}\nt={model.properties[pid].t*1000:g} mm | PID {pids}'
        anchor_name = paired.get(name, name) if location[1]>0 else name
        anchor = shells['skin', (anchor_name,)][:, :, :2].mean(axis=(0, 1))
        ax.annotate(text, xy=anchor, xytext=location, ha='center', va='center', fontsize=11,
            bbox=dict(boxstyle='round,pad=.4', fc='white', ec=PARTS[name][1]),
            arrowprops=dict(arrowstyle='->', color=PARTS[name][1], linewidth=1.2))
    info(fig.add_subplot(gs[0, 1]), '蒙皮 / PSHELL',
         f'机身：{shell_t("skin", "fuselage")} mm\n主翼：{shell_t("skin", "l_wing")} mm\n'
         f'变形翼：{shell_t("skin", "l_m_wing")} mm\n'
         f'副翼 / 升降舵：{shell_t("skin", "elev")} mm\n平尾：{shell_t("skin", "l_tail")} mm\n\n'
         f'E = {material["e_Pa"]/1e9:g} GPa\nG = {material["g_Pa"]/1e9:.3f} GPa\n'
         f'ν = {material["poisson_ratio"]:g}\nρ = {material["density_kg_m3"]:g} kg/m³\n\n'
         'MID1 = MID2 = MID3 = 1\n弯曲惯性比：1\n横向剪切比：5/6\nNSM：0')
    save(fig, FIGURES[1][0], FIGURES[1][1], '颜色对应部位；标注来自实际PSHELL。单位：厚度 mm、几何坐标 m。')

    wing_keys = [key for key in data['groups'] if key[0].startswith('internal_wing') or
                 (key[0]=='skin' and key[1][0] in ('l_wing', 'l_m_wing'))]
    wing_keys = [key for key in wing_keys if not any(n.startswith('r_') for n in key[1])]
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 3, left=.05, right=.96, top=.87, bottom=.12, height_ratios=[2, 1])
    ax = fig.add_subplot(gs[0, :2], projection='3d'); three_d(ax, wing_keys, lower_skin=True)
    ax.set_title('左主翼、变形翼及翼根贯通区 · 局部隐藏上蒙皮')
    info(fig.add_subplot(gs[0, 2]), '承力壳翼盒',
         f'主翼蒙皮：{shell_t("skin", "l_wing")} mm\n变形翼蒙皮：{shell_t("skin", "l_m_wing")} mm\n'
         f'前后腹板：{shell_t("internal_wing_spar_web")} mm\n'
         f'翼肋板：{shell_t("internal_wing_rib_panel")} mm\n'
         f'翼根贯通壳：{shell_t("internal_wing_root_carrythrough_web")} mm\n\n'
         '上下独立帽梁：已取消\n翼肋独立帽梁：已取消\n\n截面下方由实际壳面求交得到。\n局部截面仍采用真实坐标比例。')
    for index, station in enumerate((-2.2, -5.15, -7.25)):
        ax = fig.add_subplot(gs[1, index])
        for key in wing_keys:
            if key not in shells:
                continue
            triangles = shells[key]
            signed = triangles[:, :, 1]-station
            triangles = triangles[(signed.min(axis=1)<0) & (signed.max(axis=1)>0)]
            segments = []
            for triangle in triangles:
                hits = []
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    da, db = triangle[a, 1]-station, triangle[b, 1]-station
                    if da*db<0:
                        hits.append((triangle[a]+da/(da-db)*(triangle[b]-triangle[a]))[[0, 2]])
                if len(hits)==2:
                    segments.append(hits)
            if segments:
                ax.add_collection(LineCollection(segments, colors=_color(key), linewidths=1))
        ax.autoscale_view(); ax.set_aspect('equal')
        ax.set(xlabel='X / m', ylabel='Z / m', title=f'壳面截线 Y={station:g} m')
        ax.yaxis.set_major_locator(MaxNLocator(2))
        ax.grid(alpha=.15)
    save(fig, FIGURES[2][0], FIGURES[2][1], material_note+'；截线图不是放大的实体壳厚图。')

    fuselage_keys = [key for key in data['groups'] if 'fuselage' in key[1]]
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 3, left=.04, right=.96, top=.87, bottom=.11, height_ratios=[2, 1])
    ax = fig.add_subplot(gs[0, :2], projection='3d')
    three_d(ax, [key for key in fuselage_keys if key[0]!='skin'])
    ax.set_title('机身内部材料结构 · 外蒙皮隐藏')
    samples = []
    for eid, rigid in sorted(model.rigid_elements.items()):
        ref = model.nodes[rigid.refgrid].xyz
        if not (11<ref[0]<21 and abs(ref[1])<2.6):
            continue
        independent = list(dict.fromkeys(n for group in rigid.Gijs for n in group))
        points = [model.nodes[n].xyz for n in independent if n in model.nodes]
        if len(points)>2:
            samples.extend([[ref, point] for point in points[::max(1, len(points)//12)]])
            if len(samples)>=70:
                break
    if samples:
        ax.add_collection3d(Line3DCollection(samples, colors='#c5296b', linestyles='dashed', linewidths=1.2))
    info(fig.add_subplot(gs[0, 2]), '机身与连接',
         f'机身蒙皮：{shell_t("skin", "fuselage")} mm\n'
         f'纵向承力盒：{shell_t("internal_fuselage_longitudinal_box")} mm\n'
         f'主翼贯通壳：{shell_t("internal_wing_root_carrythrough_web")} mm\n'
         f'隔框壳：{shell_t("internal_fuselage_bulkhead")} mm\n\n'
         '框 / 纵梁 / 次框 / 次纵梁：\n现有等效PBEAM截面\n具体A、I1、I2、J见截面图\n\n'
         f'RBE3：{len(model.rigid_elements)} 个\n粉色虚线：插值连接抽样\n不计材料质量\n\nSOL144求解参考约束单列于报告。')
    ax = fig.add_subplot(gs[1, :]); two_d(ax, [key for key in fuselage_keys if key[0]!='skin'], axes=(0, 2))
    ax.set_title('机身承力结构侧视 · 材料壳和梁')
    save(fig, FIGURES[3][0], FIGURES[3][1], '梁按含WA/WB偏置的形心线绘制；RBE3虚线是连接示意，不是实体杆件。')

    tail_keys = [key for key in data['groups'] if 'horizontal_tail' in key[0] or
                 (key[0]=='skin' and key[1][0] in ('l_tail', 'r_tail'))]
    control_keys = [key for key in data['groups'] if 'control_surface' in key[0] or
                    (key[0]=='skin' and key[1][0] in ('l_aileron', 'r_aileron', 'elev'))]
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 3, left=.04, right=.96, top=.86, bottom=.12, width_ratios=[1, 1, .95])
    ax = fig.add_subplot(gs[0, 0], projection='3d'); three_d(ax, tail_keys, lower_skin=True)
    ties = next(key for key in beams if key[0]=='internal_horizontal_tail_root_carrythrough_frame_tie')
    ax.add_collection3d(Line3DCollection(beams[ties], colors='#bb273b', linewidths=2))
    ax.set_title('平尾及贯通结构\n红色：43个框架连接梁')
    detail = fig.add_subplot(gs[1, 0])
    detail.add_collection(LineCollection(beams[ties][:, :, (0, 2)], colors='#bb273b', linewidths=1.5))
    endpoints = beams[ties].reshape(-1, 3)
    detail.scatter(endpoints[:, 0], endpoints[:, 2], s=8, color='#bb273b')
    detail.autoscale_view(); detail.set_aspect('equal'); detail.grid(alpha=.15)
    detail.yaxis.set_major_locator(MaxNLocator(2))
    detail.set(xlabel='X / m', ylabel='Z / m', title='中线框架连接梁位置（Y≈0）\n43个单元，线段为实际形心线')
    ax = fig.add_subplot(gs[:, 1], projection='3d'); three_d(ax, control_keys, lower_skin=True)
    ax.set_title('副翼 / 升降舵承力结构')
    info(fig.add_subplot(gs[:, 2]), '各部位参数',
         f'平尾蒙皮：{shell_t("skin", "l_tail")} mm\n'
         f'平尾腹板 / 肋板：{shell_t("internal_horizontal_tail_spar_web")} / '
         f'{shell_t("internal_horizontal_tail_rib_panel")} mm\n'
         f'平尾加强条：{dimensions_for("internal_horizontal_tail_web_stringer")}\n\n'
         f'操纵面蒙皮：{shell_t("skin", "elev")} mm\n'
         f'操纵面腹板 / 肋板：{shell_t("internal_control_surface_spar_web")} / '
         f'{shell_t("internal_control_surface_rib_panel")} mm\n'
         f'操纵面加强条：{dimensions_for("internal_control_surface_web_stringer")}\n\n'
         f'平尾贯通承力壳：{shell_t("internal_horizontal_tail_root_carrythrough_web")} mm\n'
         f'贯通加强条：{dimensions_for("internal_horizontal_tail_root_carrythrough_stringer")}\n'
         f'框架连接梁：{dimensions_for("internal_horizontal_tail_root_carrythrough_frame_tie")}\n\n'
         '目标矩形截面宽厚比：5\n上下独立帽梁：已取消')
    save(fig, FIGURES[4][0], FIGURES[4][1], material_note+'；图中仅局部隐藏蒙皮，模型未改变。')

    physical = {}
    for row in data['parameters']:
        if row.get('b_mm') not in (None, ''):
            physical.setdefault((row['b_mm'], row['t_mm']), []).append(row)
    fig = plt.figure(figsize=(18, 11))
    gs = fig.add_gridspec(2, 3, left=.06, right=.95, top=.87, bottom=.1, height_ratios=[1.3, 1])
    for index, ((b, t), rows) in enumerate(sorted(physical.items())):
        ax = fig.add_subplot(gs[0, index])
        row = rows[0]; color = _color((row['source_role'], tuple(row['owner_components'].split())))
        ax.add_patch(Rectangle((-b/2, -t/2), b, t, facecolor=color, edgecolor='#263744', alpha=.7))
        ax.annotate('', xy=(b/2, -t/2-10), xytext=(-b/2, -t/2-10), arrowprops=dict(arrowstyle='<->'))
        ax.text(0, -t/2-17, f'b={b:.3f} mm', ha='center')
        ax.annotate('', xy=(b/2+8, t/2), xytext=(b/2+8, -t/2), arrowprops=dict(arrowstyle='<->'))
        ax.text(b/2+13, 0, f't={t:.3f}', ha='left', va='center', rotation=90)
        ax.set_xlim(-130, 130); ax.set_ylim(-75, 75); ax.set_aspect('equal')
        ax.set(xlabel='局部 y（宽度） / mm', ylabel='局部 z（厚度） / mm')
        ax.grid(alpha=.15)
        pids = '/'.join(str(pid) for pid in sorted({r['pid'] for r in rows}))
        names = ' / '.join(dict.fromkeys(r['role'] for r in rows))
        ax.set_title(f'{names}\nPID {pids}', fontsize=11)
        ax.text(.5, -.29, f'A={row["area_m2"]:.6g} m²\nI1={row["i1_m4"]:.6g} m⁴   I2={row["i2_m4"]:.6g} m⁴\n'
            f'J={row["j_m4"]:.6g} m⁴', ha='center', va='top', transform=ax.transAxes, fontsize=10)
    ax = fig.add_subplot(gs[1, :]); ax.axis('off')
    equivalent = {row['pid']:row for row in data['parameters']
                  if row['property_source']=='EXISTING_EQUIVALENT_PBEAM'}
    cells = [[str(pid), row['role'], f'{row["area_m2"]:.5g}', f'{row["i1_m4"]:.5g}',
              f'{row["i2_m4"]:.5g}', f'{row["j_m4"]:.5g}'] for pid, row in sorted(equivalent.items())]
    table = ax.table(cellText=cells, colLabels=['PID', '机身等效构件（共享属性）', 'A / m²', 'I1 / m⁴', 'I2 / m⁴', 'J / m⁴'],
                     cellLoc='center', colWidths=[.13, .29, .14, .14, .14, .14], bbox=[0, .02, 1, .65])
    table.auto_set_font_size(False); table.set_fontsize(11)
    ax.text(0, .83, '机身等效梁：按原生PBEAM属性列出，不由面积反推矩形尺寸。', fontsize=12, weight='bold')
    save(fig, FIGURES[5][0], FIGURES[5][1],
         '三种矩形截面采用相同毫米尺度；局部x沿梁轴，垂直截面。I1、I2和J标注为BDF属性。')


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_report(data, layouts, sources, constraint_text, destination):
    mass = data['mass']; overall = data['geometry'][0]
    lines = ['# MA37当前结构模型设置', '',
        '本报告汇总Ma=4配平实际使用的无独立帽梁壳翼盒。图形采用实际未变形网格，参数来自当前BDF。',
        '主翼、变形翼、操纵面和平尾由承力蒙皮、腹板、翼肋及保留加强条组成；机身保留现有等效骨架与承力盒。',
        '质量只计壳、梁材料自重。', '',
        '## 模型与外形', '',
        f'GRID：{len(data["model"].nodes)}；CTRIA3：{overall["ctria3_count"]}；'
        f'CBEAM：{overall["cbeam_count"]}；RBE3：{len(data["model"].rigid_elements)}。', '',
        f'GRID包络尺寸X×Y×Z：{overall["x_extent_m"]:.6f}×{overall["y_extent_m"]:.6f}×'
        f'{overall["z_extent_m"]:.6f} m；这是离散模型坐标包络。', '',
        f'![{FIGURES[0][1]}]({FIGURES[0][0]})', '',
        '## 材料与蒙皮', '', '| MID | 类型 | E / GPa | G / GPa | ν | ρ / kg·m⁻³ |',
        '|---:|---|---:|---:|---:|---:|']
    for row in data['materials']:
        lines.append(f'| {row["mid"]} | {row["type"]} | {row["e_Pa"]/1e9:g} | {row["g_Pa"]/1e9:.6f} | '
                     f'{row["poisson_ratio"]:g} | {row["density_kg_m3"]:g} |')
    lines += ['', '材料为当前输入的常量；本轮已有SOL103与SOL144没有施加结构温度载荷或热预应力。', '',
        '| 部位 | PID | 蒙皮厚度 / mm | 壳单元数 |', '|---|---:|---:|---:|']
    for row in data['parameters']:
        if row['source_role']=='skin':
            lines.append(f'| {row["component"]} | {row["pid"]} | {row["thickness_mm"]:g} | {row["element_count"]} |')
    lines += ['', 'PSHELL的膜、弯曲、横向剪切材料均为MID 1；弯曲惯性比为1、横向剪切比为5/6，NSM为0。',
        '壳面节点表示参考面，实际壳厚见属性；图中没有把壳厚放大为实体体积。', '',
        f'![{FIGURES[1][1]}]({FIGURES[1][0]})', '', '## 内部构件与布局', '',
        '| 部位 / 连接区域 | 构件 | PID | 单元类型 | 数量 | 壳厚 / mm |',
        '|---|---|---:|---|---:|---:|']
    for row in data['parameters']:
        if row['source_role']!='skin':
            lines.append(f'| {row["component"]} | {row["role"]} | {row["pid"]} | {row["element_type"]} | '
                         f'{row["element_count"]} | {row.get("thickness_mm", "")} |')
    lines += ['', '独立翼梁帽、翼肋帽、操纵面帽、平尾帽及贯通帽已取消。'
        '保留的平尾贯通框架连接梁为43个CBEAM，功能为连接构件。', '',
        '| 布局记录部位 | 站位数 | 相邻站位中心距离范围 / m |', '|---|---:|---:|']
    for row in layouts:
        label = row['component']
        if label in PARTS:
            label = PARTS[label][0]
        elif label=='l_wing_l_m_wing':
            label='左主翼—变形翼'
        elif label=='r_wing_r_m_wing':
            label='右主翼—变形翼'
        lines.append(f'| {label} | {row["station_count"]} | {row["spacing_min_m"]:.4f}～{row["spacing_max_m"]:.4f} |')
    lines += ['', '站位与间距从现有布局记录中的前后梁上下节点计算，并核对节点仍存在于当前模型；'
        '站位记录用于解释布局，不等同于均匀肋间距。', '',
        f'![{FIGURES[2][1]}]({FIGURES[2][0]})', '',
        f'![{FIGURES[3][1]}]({FIGURES[3][0]})', '',
        f'![{FIGURES[4][1]}]({FIGURES[4][0]})', '', '## 保留梁的截面与方向', '',
        '目标保留梁采用宽厚比5的矩形截面，独立使用截面惯性矩与Saint-Venant扭转常数。'
        '机身原有等效梁保留原生A、I1、I2、J，不根据A推断其实体形状。', '',
        '| 属性来源 | PID | 构件角色 | A / m² | I1 / m⁴ | I2 / m⁴ | J / m⁴ |',
        '|---|---:|---|---:|---:|---:|---:|']
    unique = {}
    for row in data['parameters']:
        if row['property_type']=='PBEAM':
            unique.setdefault(row['pid'], row)
    for pid, row in sorted(unique.items()):
        label='矩形尺寸记录+BDF' if row['b_mm']!='' else '现有等效PBEAM'
        lines.append(f'| {label} | {pid} | {row["role"]} | {row["area_m2"]:.8g} | '
                     f'{row["i1_m4"]:.8g} | {row["i2_m4"]:.8g} | {row["j_m4"]:.8g} |')
    lines += ['', '局部x沿GA→GB；局部y由CBEAM方向向量在垂直梁轴的平面内投影确定，局部z=x×y。'
        '有矩形尺寸来源的梁局部y对应宽度、局部z对应厚度。梁形心线包含WA/WB偏置。',
        'CSV保留代表单元的局部轴与偏置范围；EA、EI1、EI2、GJ是单梁属性乘材料模量，'
        '不作为整翼盒的等效刚度。', '',
        f'![{FIGURES[5][1]}]({FIGURES[5][0]})', '', '## 连接与分析约束', '',
        '当前结构使用RBE3插值连接，图中的虚线只展示代表连接。RBE3不作为材料梁，不计质量。',
        f'参考分量统计：{dict(Counter(str(e.refc) for e in data["model"].rigid_elements.values()))}。', '',
        '自由—自由SOL103用于模态分析，不施加气动载荷、配平约束或热预应力。'
        'SOL144的下列参考约束用于惯性平衡与求解参考，不代表实体翼根夹持：', '',
        chr(96)*3+'text', constraint_text.strip(), chr(96)*3, '',
        '## 结构质量、质心与惯量', '',
        f'总质量：**{mass["mass_kg"]:.6f} kg**。质心BASIC（m）：'
        f'({mass["cg_m"][0]:.8f}, {mass["cg_m"][1]:.8f}, {mass["cg_m"][2]:.8f})。', '',
        '质心惯量矩阵 / kg·m²：', '', chr(96)*3+'text']
    lines += [' '.join(f'{value: .9e}' for value in row) for row in mass['inertia_cg_kg_m2']]
    lines += [chr(96)*3, '', '分组质量按材料体积计算，并包含梁形心偏置及截面惯性贡献。'
        '每个材料单元只归入一个“角色+所属区域”分组，跨部位构件单列；分组质量相加得到总质量。',
        '不同分组可能共享GRID，因此分组节点数量不能直接相加。无CONM2/CMASS附加质量，无NSM补偿。',
        '', '## 参数表与来源', '',
        '- [材料参数](structure_materials.csv)',
        '- [壳、梁及截面参数](structure_parameters.csv)',
        '- [分组质量与几何](structure_mass_geometry.csv)', '']
    lines += [f'- {name}：{path}' for name, path in sources.items()]
    lines += ['', '在项目根目录运行'+chr(96)+'python summarize_ma37_structure.py'+chr(96)+'可重新生成本图册。',
        '本轮仅整理已有模型；输出状态表示汇总数据和图册完整，不新增结构或气动弹性求解结论。', '']
    (destination/'MA37_structure_settings.md').write_text('\n'.join(lines), encoding='utf-8')


def generate(project_root=ROOT):
    project_root = Path(project_root).resolve()
    destination = project_root/'output/MA37_struc/results_analysis'
    destination.mkdir(parents=True, exist_ok=True)
    summary_path = destination/'analysis_summary.json'
    summary_path.write_text('{"status": "GENERATING"}', encoding='utf-8')
    summary = dict(status='GENERATING')
    write_task_description(destination.parent, summary=summary, entry='summarize_ma37_structure', run_requested=False)
    try:
        reference_path = project_root/'output/MA37_shell_wingbox_Ma4_AoA10_sol144/results_analysis/analysis_summary.json'
        reference = json.loads(reference_path.read_text(encoding='utf-8'))
        case = Path(reference['final_directory'])
        source = case/'structure_self_weight.bdf'
        role_path = project_root/'output/MA37_analysis/diagnostics/internal_structure_containment.csv'
        section_path = Path(reference['modal_source_dir']).parents[1]/'section_properties.csv'
        constraint_path = case/'structure_constraints_trim.bdf'
        sources = dict(structure_bdf=str(source), role_records=str(role_path),
            section_records=str(section_path), trim_constraints=str(constraint_path),
            reference_summary=str(reference_path))
        before = {path: (Path(path).stat().st_size, Path(path).stat().st_mtime_ns) for path in sources.values()}
        model = _read_structure(source)
        roles, sections = load_labels(model, role_path, section_path)
        data = collect_data(model, roles, sections)
        expected = reference['mass_properties']
        for field in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2'):
            if not np.allclose(data['mass'][field], expected[field], rtol=1e-9, atol=1e-8):
                raise ValueError(f'Current BDF does not match the trim mass reference: {field}.')
        ties = [eid for key, ids in data['groups'].items()
                if key[0]=='internal_horizontal_tail_root_carrythrough_frame_tie' for eid in ids]
        if len(ties)!=43:
            raise ValueError('Expected the 43 retained frame connection beams.')
        layouts = read_layouts(project_root/'output/MA37_analysis/diagnostics', model)
        write_table(destination/'structure_materials.csv', data['materials'])
        write_table(destination/'structure_parameters.csv', data['parameters'])
        write_table(destination/'structure_mass_geometry.csv', data['geometry'])
        print(f'Read current model: {len(model.nodes)} GRID, {len(model.elements)} material elements; '
              f'{data["mass"]["mass_kg"]:.6f} kg; {len(data["groups"])} disjoint groups.', flush=True)
        render_atlas(data, destination)
        constraint_text = constraint_path.read_text(encoding='utf-8')
        constraint_text = '\n'.join(line for line in constraint_text.splitlines() if not line.startswith('$'))
        write_report(data, layouts, sources, constraint_text, destination)
        after = {path: (Path(path).stat().st_size, Path(path).stat().st_mtime_ns) for path in sources.values()}
        if before != after:
            raise ValueError('A source file changed while generating the atlas.')
        outputs = ['MA37_structure_settings.md', 'structure_materials.csv', 'structure_parameters.csv',
                   'structure_mass_geometry.csv']+[name for name, _ in FIGURES]
        summary = dict(status='SUMMARY_COMPLETE', sources=sources, output_directory=str(destination),
            counts=dict(grid=len(model.nodes), material_elements=len(model.elements),
                        ctria3=data['geometry'][0]['ctria3_count'], cbeam=data['geometry'][0]['cbeam_count'],
                        rigid_elements=dict(Counter(e.type for e in model.rigid_elements.values()))),
            mass_properties={key: data['mass'][key] for key in ('mass_kg', 'cg_m', 'inertia_cg_kg_m2')},
            retained_frame_ties=len(ties), disjoint_material_groups=len(data['groups']),
            layout_stations=layouts, outputs=outputs+['analysis_summary.json', '文件说明.txt'])
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        descriptions = ['MA37_structure_settings.md：当前结构模型详细设置报告，包含六张工程参数图及数据表链接。',
            'structure_materials.csv：MAT1材料；E/G单位Pa，密度kg/m³，热膨胀系数1/K。',
            'structure_parameters.csv：各部位、构件角色、PID及壳/梁参数；厚度和截面尺寸mm，'
            '面积m²，惯性矩及扭转常数m⁴，单梁EI/GJ为N·m²。',
            'structure_mass_geometry.csv：按独立材料分组统计数量、坐标范围、质量和质心；单位m、kg。']
        descriptions += [f'{name}：{title}；实际未变形网格，300 dpi，图中标注单位。' for name, title in FIGURES]
        descriptions += ['analysis_summary.json：来源路径、汇总状态、质量及图册文件列表。',
                         '文件说明.txt：本次实际产物内容与单位。']
        (destination/'文件说明.txt').write_text('\n'.join(descriptions)+'\n', encoding='utf-8')
        print(f'SUMMARY_COMPLETE: {destination}', flush=True)
        return summary
    except Exception as exc:
        summary = dict(status='FAIL', error=str(exc))
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                encoding='utf-8')
        raise
    finally:
        write_task_description(destination.parent, summary=summary, entry='summarize_ma37_structure', run_requested=False,
            files=[destination/p for p in summary.get('outputs', [])])


if __name__ == '__main__':
    generate()
