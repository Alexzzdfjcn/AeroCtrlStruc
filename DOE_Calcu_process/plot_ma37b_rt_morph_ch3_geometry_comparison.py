"""只读61份原生网格，拟合精确运动学并生成两张几何对照图。"""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
import numpy as np
from project_io.cbaero_fem_reader import read_native_msh

ROOT = PROJECT / 'output/MA37B_RT_Morph_Ch3_AeroCtrl_CoOpt/results_analysis'
DATA = PROJECT.parent / 'ModelDesign/Aerodynamic_calculation'
PARAMETERS = ['m_wing_SF_deg', 'm_wing_TW_deg', 'm_wing_HL']
COLORS = ['#4b5563', '#163a59', '#2874a6', '#23806a', '#bc7134', '#79599a', '#b24457']


def kinematic_features(params):
    a = np.atleast_2d(np.asarray(params, dtype=float))
    if a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError('参数必须为有限N x 3数组，顺序SF/TW/HL，单位deg/deg/mm')
    sf, tw = np.deg2rad(a[:, 0]), np.deg2rad(a[:, 1])
    # Composed rotations and sweep translation give a complete trigonometric tensor basis.
    sf_basis = np.column_stack([np.ones(len(a)), np.cos(sf)-1, np.sin(sf)])
    tw_basis = np.column_stack([np.ones(len(a)), np.cos(tw)-1, np.sin(tw)])
    hl_basis = np.column_stack([np.ones(len(a)), a[:, 2]/1000])
    full = np.einsum('ni,nj,nk->nijk', sf_basis, tw_basis, hl_basis).reshape(len(a), -1)
    return full[:, 1:]


def fit_kinematic_mesh_model(params, meshes, tolerance_mm=1e-3):
    if len(meshes) != len(params) or len(meshes) < 20:
        raise ValueError('运动学拟合至少20个同序样本')
    ref = meshes[0]
    if not np.array_equal(np.asarray(params)[0], [0, 0, 0]):
        raise ValueError(f'61点LOOCV重建误差超限：{errors.max():.9g} mm')
    for mesh in meshes:
        for key in ['node_ids', 'triangle_ids', 'connectivity', 'region_ids']:
            if not np.array_equal(getattr(mesh, key), getattr(ref, key)):
                raise ValueError('首行必须为M00_ref')
        if not np.isfinite(mesh.xyz).all() or mesh.xyz.shape != ref.xyz.shape:
            raise ValueError('网格拓扑或身份不一致')
    features = np.column_stack([np.ones(len(params)), kinematic_features(params)])
    if np.linalg.matrix_rank(features) != features.shape[1]:
        raise ValueError('坐标无效')
    values = np.asarray([mesh.xyz-ref.xyz for mesh in meshes]).reshape(len(meshes), -1)
    weights = np.linalg.lstsq(features, values, rcond=None)[0]
    residual = values-features@weights
    Q = np.linalg.qr(features, mode='reduced')[0]
    leverage = (Q*Q).sum(axis=1)
    if np.max(leverage) >= 1-1e-10:
        raise ValueError('运动学基底秩亏')
    loo = (residual/(1-leverage[:, None])).reshape(len(meshes), -1, 3)
    errors = np.linalg.norm(loo, axis=2)*1000
    if errors.max() >= tolerance_mm:
        raise ValueError(f'61点LOOCV重建误差超限：{errors.max():.9g} mm')
    return dict(base=ref, weights=weights, loo_max_mm=float(errors.max()),
                loo_mean_mm=float(errors.mean()), loo_per_shape_mm=errors.max(axis=1).tolist(),
                basis_terms=features.shape[1], motion_terms=17, reference_held_out_in_loocv=True, condition_number=float(np.linalg.cond(features)))


def reconstruct_xyz(model, params):
    f = kinematic_features(params)
    xyz = model['base'].xyz+(np.column_stack([np.ones(len(f)), f])@model['weights']).reshape(-1, 3)
    tri = xyz[model['base'].connectivity-1]
    if np.min(np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)) <= 1e-14:
        raise ValueError('无法计算留一误差')
    return xyz


def load_meshes():
    root = DATA/'MA37B_RT_Morph_DOE_61'
    with (root/'results_analysis/structure_mass_properties.csv').open(encoding='utf-8-sig') as f:
        rows = sorted(csv.DictReader(f), key=lambda x: int(x['shape_id']))
    if [int(r['shape_id']) for r in rows] != list(range(61)):
        raise ValueError('重建出现退化面片')
    paths = [DATA/'MA37B_RT_Base_Knee_Validation/Zero/MA37B_RT_Base_Knee.msh']
    paths += [root/f'MA37B_RT_Morph_DOE_61_{i}'/f'MA37B_RT_Morph_DOE_61_{i}.msh' for i in range(1, 61)]
    return np.array([[float(r[k]) for k in PARAMETERS] for r in rows]), [read_native_msh(str(p)) for p in paths]


def target_configs(handoff):
    s = handoff['strategies']
    configs = [('M00_ref', [0, 0, 0])]
    configs += [(r'$P_F^{R*}$ Knee', [s['P_F_R_star_knee']['per_mach'][0]['x_m'][k] for k in PARAMETERS])]
    for row in s['P_M_R_star_knee']['per_mach']:
        configs.append((rf'$P_M^{{R*}}$ Ma {row["Mach"]:g}', [row['x_m'][k] for k in PARAMETERS]))
    return configs


def wingtip_section(xyz, connectivity, station):
    """Intersect the native triangles with Y=station and join the exact segments."""
    faces = xyz[connectivity-1]
    distance = faces[:, :, 1]-station
    faces = faces[(distance.min(axis=1) < 0) & (distance.max(axis=1) > 0)]
    segments = []
    for face in faces:
        points = []
        for i, j in [(0, 1), (1, 2), (2, 0)]:
            a, b = face[i, 1]-station, face[j, 1]-station
            if a*b < 0:
                points.append((face[i]+a/(a-b)*(face[j]-face[i]))[[0, 2]])
            elif abs(a) < 1e-12:
                points.append(face[i, [0, 2]])
        points = np.unique(np.asarray(points), axis=0)
        if len(points) == 2 and np.linalg.norm(points[1]-points[0]) > 1e-10:
            segments.append(points)
    assert segments, '翼尖截面没有与原生三角面相交。'
    points = np.asarray(segments).reshape(-1, 2)
    # Rounding identifies shared endpoints only; plotted coordinates stay unrounded.
    _, first, inverse = np.unique(np.round(points, 8), axis=0, return_index=True, return_inverse=True)
    vertices = points[first]
    edges = np.unique(np.sort(inverse.reshape(-1, 2), axis=1), axis=0)
    neighbours = [[] for _ in vertices]
    for a, b in edges:
        neighbours[a].append(b); neighbours[b].append(a)
    assert all(len(a) == 2 for a in neighbours), '翼尖截面必须是无开口、无分叉的闭合轮廓。'
    order = [0]; previous = -1; current = 0
    while True:
        following = next(a for a in neighbours[current] if a != previous)
        if following == order[0]:
            break
        assert following not in order, '翼尖截线提前闭合。'
        order.append(following); previous, current = current, following
    assert len(order) == len(vertices), '翼尖截面包含未连接的轮廓。'
    section = vertices[order]
    before = section-np.roll(section, 1, axis=0)
    after = np.roll(section, -1, axis=0)-section
    cross = before[:, 0]*after[:, 1]-before[:, 1]*after[:, 0]
    collinear = (np.abs(cross) <= 1e-10*np.linalg.norm(before, axis=1)*np.linalg.norm(after, axis=1)) & (np.sum(before*after, axis=1) > 0)
    section = section[~collinear]
    return np.vstack([section, section[0]])


def generate_geometry(out=ROOT, dpi=300, write_summary=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d import proj3d
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
    from DOE_Calcu_process.plot_ma37b_morph_ch3_geometry_comparison import _silhouette_2d, _plot_silhouette_rings
    params, meshes = load_meshes()
    model = fit_kinematic_mesh_model(params, meshes)
    handoff = json.loads((out/'chapter3_rt_adopted_morph_strategies.json').read_text(encoding='utf-8-sig'))
    configs = target_configs(handoff)
    xyzs = [reconstruct_xyz(model, x) for _, x in configs]
    tri = model['base'].connectivity
    bounds = np.array([a for a in xyzs]); lo = bounds.min(axis=(0, 1)); hi = bounds.max(axis=(0, 1))
    displacement = [np.linalg.norm(xyz-model['base'].xyz, axis=1) for xyz in xyzs]
    norm = Normalize(0, max(a.max() for a in displacement)); cmap = plt.get_cmap('viridis')
    wing = tri[np.isin(model['base'].region_ids, [7, 11])]
    edges = np.unique(np.sort(np.vstack([wing[:, [0, 1]], wing[:, [1, 2]], wing[:, [2, 0]]]), axis=1), axis=0)
    outline = model['base'].xyz[edges-1]
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.titleweight': 'normal',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False})
    fig = plt.figure(figsize=(16, 6.6))
    fig.subplots_adjust(left=.01, right=.99, bottom=.04, top=.84, wspace=.01, hspace=.30)
    gallery_axes = []; gallery_tiles = []
    for j, ((label, x), xyz) in enumerate(zip(configs, xyzs)):
        ax = fig.add_subplot(2, 4, j+1, projection='3d', proj_type='ortho')
        colors = COLORS[0] if j == 0 else cmap(norm(displacement[j][tri-1].mean(axis=1)))
        faces = Poly3DCollection(xyz[tri-1], facecolor=colors, edgecolor=(.1, .2, .3, .12), linewidth=.08)
        ax.add_collection3d(faces)
        if j:
            ax.add_collection3d(Line3DCollection(outline, colors='#65717b', linewidths=.25, alpha=.22))
        ax.set(xlim=(lo[0]-.2, hi[0]+.2), ylim=(lo[1]-.2, hi[1]+.2), zlim=(lo[2]-.2, hi[2]+.2))
        ax.set_box_aspect(hi-lo, zoom=1.25); ax.view_init(elev=28, azim=-128); ax.set_axis_off()
        tile = ax.get_subplotspec().get_position(fig)
        square_height = tile.width*fig.get_figwidth()/fig.get_figheight()
        ax.set_position([tile.x0, (tile.y0+tile.y1-square_height)/2, tile.width, square_height])
        fig.text((tile.x0+tile.x1)/2, tile.y1+.025,
                 label+'\n'+rf'SF {x[0]:.1f}$^\circ$ | TW {x[1]:.1f}$^\circ$ | HL {x[2]:.0f} mm',
                 ha='center', va='bottom', fontsize=10, linespacing=1.35)
        gallery_axes.append(ax)
        gallery_tiles.append(tile)
    ax = fig.add_subplot(2, 4, 8); ax.axis('off')
    ax.text(.02, .98, 'Displacement from M00_ref\nGrey wireframe: reference outer wing', va='top', linespacing=1.6)
    box = ax.get_position()
    cax = fig.add_axes([box.x0+.02, box.y0+.03, box.width-.04, .022])
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation='horizontal')
    bar.set_label(r'$\Vert\Delta\mathbf{r}\Vert$ [m]', labelpad=3)
    axes3d = fig.add_axes([box.x0+.01, box.y0+.10, .105, .14], projection='3d', proj_type='ortho')
    for vector, color, label in zip(np.eye(3), ['#a94c48', '#4b8060', '#426d93'], ['X', 'Y', 'Z']):
        axes3d.quiver(0, 0, 0, *vector, color=color, linewidth=1.4, arrow_length_ratio=.14)
        axes3d.text(*(1.16*vector), label, color=color, fontsize=9)
    axes3d.set(xlim=(-.1, 1.2), ylim=(-.1, 1.2), zlim=(-.1, 1.2))
    axes3d.set_box_aspect([1, 1, 1]); axes3d.view_init(elev=28, azim=-128); axes3d.set_axis_off()
    ax.text(.53, .50, 'BASIC axes\n\n61-mesh LOOCV\n'+f'{model["loo_max_mm"]:.2e} mm', va='center', fontsize=8.5, linespacing=1.5)
    # Keep a square isometric projection while fitting the rectangular panel.
    fig.canvas.draw()
    factors = []
    for ax, tile, xyz in zip(gallery_axes, gallery_tiles, xyzs):
        px, py, _ = proj3d.proj_transform(*xyz.T, ax.get_proj())
        pixels = ax.transData.transform(np.column_stack([px, py])); frame = tile.transformed(fig.transFigure)
        span = np.ptp(pixels, axis=0)
        factors.append(min(.94*frame.width/span[0], .86*frame.height/span[1]))
    for ax, tile, xyz in zip(gallery_axes, gallery_tiles, xyzs):
        ax.set_box_aspect(hi-lo, zoom=1.25*min(factors))
        matrix = ax.get_proj(); px, py, _ = proj3d.proj_transform(*xyz.T, matrix)
        centre = (np.array([px.min(), py.min()])+np.array([px.max(), py.max()]))/2
        frame = tile.transformed(fig.transFigure)
        target = ax.transData.inverted().transform([(frame.x0+frame.x1)/2, (frame.y0+frame.y1)/2])
        shift = np.linalg.pinv(matrix[:2, :3]/matrix[3, 3])@(centre-target)
        ax.set_xlim(np.array(ax.get_xlim())+shift[0]); ax.set_ylim(np.array(ax.get_ylim())+shift[1]); ax.set_zlim(np.array(ax.get_zlim())+shift[2])
        px, py, _ = proj3d.proj_transform(*xyz.T, ax.get_proj())
        pixels = ax.transData.transform(np.column_stack([px, py]))
        assert pixels[:, 0].min() > frame.x0 and pixels[:, 0].max() < frame.x1
        assert pixels[:, 1].min() > frame.y0 and pixels[:, 1].max() < frame.y1
    fig.savefig(out/'fig_ch3_rt_morph_geometry_3d_gallery.png', dpi=dpi, facecolor='white', bbox_inches=fig.bbox_inches.padded(.18)); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout='constrained')
    dims = [(0, 1), (0, 2), (1, 2), (0, 2)]
    station = np.floor(100*(min(xyz[:, 1].max() for xyz in xyzs)-.05))/100
    sections = [wingtip_section(xyz, tri, station) for xyz in xyzs]
    for ax, dim, title in zip(axes.flat, dims, ['XY: planform', 'XZ: side', 'YZ: front', 'XZ: wingtip twist detail']):
        for j, ((label, _), xyz) in enumerate(zip(configs, xyzs)):
            if ax is axes[1, 1]:
                section = sections[j]
                ax.plot(section[:, 0], section[:, 1], color=COLORS[j], ls='--' if j==0 else '-', lw=1.4)
            else:
                rings = _silhouette_2d(xyz, tri, dim)
                _plot_silhouette_rings(ax, rings, COLORS[j], '--' if j==0 else '-', 1.2, j+1, alpha=.85)
        ax.set_title(title); ax.set_xlabel('XYZ'[dim[0]]+' [m]'); ax.set_ylabel('XYZ'[dim[1]]+' [m]')
        ax.set_aspect('equal'); ax.grid(alpha=.15)
    section_points = np.vstack(sections); minimum = section_points.min(axis=0); maximum = section_points.max(axis=0)
    padding = .14*(maximum-minimum)
    axes[1, 1].set_xlim(minimum[0]-padding[0], maximum[0]+padding[0])
    axes[1, 1].set_ylim(minimum[1]-padding[1], maximum[1]+padding[1])
    axes[1, 1].set_title('XZ: wingtip twist detail\n'+rf'Exact right-wing section at $Y={station:.2f}$ m')
    assert np.all(section_points > minimum-padding) and np.all(section_points < maximum+padding)
    handles = [plt.Line2D([], [], color=c, ls='--' if j==0 else '-', lw=1.5, label=a[0]) for j, (c, a) in enumerate(zip(COLORS, configs))]
    fig.legend(handles=handles, loc='outside lower center', ncols=4, fontsize=9)
    fig.savefig(out/'fig_ch3_rt_morph_geometry_three_view_overlay.png', dpi=dpi, facecolor='white'); plt.close(fig)
    summary = dict(status='PASSED', source_meshes=61, units='m', external_solver_calls=0,
                   kinematic_reconstruction={k: v for k, v in model.items() if k not in ['base', 'weights']},
                   configurations=[dict(label=label, parameters=x, bbox_m=np.ptp(xyz, axis=0).tolist()) for (label, x), xyz in zip(configs, xyzs)])
    if write_summary:
        (out/'morph_geometry_comparison_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dpi', type=int, default=300, help='PNG分辨率，整数且至少300。')
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.dpi < 300:
        raise ValueError('dpi至少300')
    summary = generate_geometry(dpi=args.dpi)
    print(json.dumps(summary['kinematic_reconstruction'], ensure_ascii=False))


if __name__ == '__main__':
    main()
