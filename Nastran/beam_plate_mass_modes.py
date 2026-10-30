"""Mass-aware scale estimates and physical fuselage bending observations."""

import numpy as np

from Nastran.beam_plate_geometry import rotary_tensor
from Nastran.beam_plate_lumped_mass import beam_material
from Nastran.beam_plate_concept import plotting


def mass_points(builder):
    points = []
    for eid, e in builder.model.elements.items():
        if e.Mass() <= 0:
            continue
        mass, center, inertia = beam_material(builder.model, e)
        points.append((builder.roles[eid][1], mass, center, inertia))
    owners = {g['grid']: g['component'] for g in builder.mass_groups}
    for card in builder.model.masses.values():
        if card.mass > 0:
            points.append((owners[card.nid], card.mass, builder.model.nodes[card.nid].xyz,
                           rotary_tensor(card, builder.model)))
    return points


def frequency_estimates(builder):
    data = mass_points(builder); model = builder.model; result = []
    for parts, family, panel_names in (({'l_wing', 'l_m_wing', 'l_aileron'}, 'main', ('main', 'l_m_wing')),
                                      ({'l_tail'}, 'tail', ('tails',))):
        beams = [e for eid, e in model.elements.items() if builder.roles[eid][0] == 'spar' and builder.roles[eid][1] in parts]
        xyz = np.array([model.nodes[n].xyz for e in beams for n in e.node_ids])
        root, tip = abs(xyz[:, 1]).min(), abs(xyz[:, 1]).max(); L = tip-root
        mb = mt = kb = kt = 0.
        panels = [p for p in builder.panels if p['name'] in panel_names]
        for component, mass, point, inertia in data:
            if component not in parts:
                continue
            s = float(np.clip(abs(point[1])-root, 0., L))
            phi = s*s*(3*L-s)/(2*L**3); derivative = 3*s*(2*L-s)/(2*L**3)
            mb += mass*phi**2+inertia[1, 1]*derivative**2
            row = min((r for p in panels for r in p['mesh']), key=lambda r: abs(r['y']-point[1]))
            axis = np.mean([model.nodes[builder.spar_node(row, k)].xyz for k in (1, 2)], axis=0)
            radius2 = (point[0]-axis[0])**2+(point[2]-axis[2])**2
            mt += (mass*radius2+inertia[1, 1])*np.sin(np.pi*s/(2*L))**2
        for e in beams:
            p = model.properties[e.pid]; mid = e.Centroid(); s = abs(mid[1])-root
            a, b = [model.nodes[n].xyz for n in e.node_ids]; length = e.Length(); cosine = abs(b[1]-a[1])/length
            kb += p.mid_ref.e*p.i2[0]*(3*(L-s)/L**3)**2*length*cosine**4
            kt += p.mid_ref.g*p.j[0]*(np.pi/(2*L)*np.cos(np.pi*s/(2*L)))**2*length*cosine**2
        result += [dict(family=family+'_bending', frequency_hz=float(np.sqrt(kb/mb)/(2*np.pi)), generalized_mass=mb,
                        generalized_stiffness=kb, span_m=float(L), reference='SPAR_CANTILEVER_RAYLEIGH_ALL_MASS_AND_INTRINSIC_INERTIA'),
                   dict(family=family+'_torsion', frequency_hz=float(np.sqrt(kt/mt)/(2*np.pi)), generalized_mass=mt,
                        generalized_stiffness=kt, span_m=float(L), reference='SPAR_TORSION_SINE_TRIAL_ALL_MASS_AND_INTRINSIC_INERTIA')]
    body = [e for eid, e in model.elements.items() if builder.roles[eid][1] == 'body']
    lo = min(model.nodes[n].xyz[0] for e in body for n in e.node_ids)
    hi = max(model.nodes[n].xyz[0] for e in body for n in e.node_ids); L = hi-lo
    x = np.array([(p[0]-lo)/L for _, _, p, _ in data]); weights = np.array([m for _, m, _, _ in data])
    design = np.column_stack((np.ones(len(x)), x))
    for axis, key in ((1, 'body_vertical_bending'), (2, 'body_lateral_bending')):
        own = np.array([i[axis, axis] for _, _, _, i in data])
        gram = design.T@(weights[:, None]*design); gram[1, 1] += own.sum()/L**2
        rhs = design.T@(weights*x*x); rhs[1] += np.dot(own, 2*x)/L**2
        coeff = np.linalg.solve(gram, rhs)
        phi = x*x-design@coeff; derivative = (2*x-coeff[1])/L
        mass = float(np.dot(weights, phi**2)+sum(i[axis, axis]*d*d for (_, _, _, i), d in zip(data, derivative)))
        stiffness = sum(model.properties[e.pid].mid_ref.e*getattr(model.properties[e.pid], 'i2' if axis == 1 else 'i1')[0]*
                        e.Length()*(2/L**2)**2 for e in body)
        result.append(dict(family=key, frequency_hz=float(np.sqrt(stiffness/mass)/(2*np.pi)),
            generalized_mass=mass, generalized_stiffness=stiffness, span_m=float(L),
            reference='FREE_FREE_QUADRATIC_TRIAL_RIGID_TRANSLATION_PITCH_REMOVED_ACTUAL_MASS_POINTS'))
    main = next(p for p in builder.panels if p['name'] == 'main')
    pitch = max(np.diff(main['ribs'])); width = max(r['cuts'][2]-r['cuts'][1] for r in main['mesh'])
    t = .0015; mu = 2700*t+builder.budget['equivalent_bulk_density_kg_m3']*.325
    D = 70e9*t**3/(12*(1-.33**2))
    result.append(dict(family='plate_local', frequency_hz=float(np.pi/2*np.sqrt(D/mu)*(pitch**-2+width**-2)),
        areal_mass_kg_m2=mu, span_m=float(pitch), chord_m=float(width),
        reference='EXPOSED_FIXED_WING_SIMPLY_SUPPORTED_PLATE_WITH_ADDED_MASS'))
    return result


def body_observations(builder, modes, table):
    model = builder.model
    body_elements = [e for eid, e in model.elements.items() if builder.roles[eid][1] == 'body']
    nodes = sorted({n for e in body_elements for n in e.node_ids}, key=lambda n: model.nodes[n].xyz[0])
    points = np.array([model.nodes[n].xyz for n in nodes]); origin = points.mean(0)
    length = float(np.ptp(points[:, 0])); blocks = []
    for point in points-origin:
        x, y, z = point
        blocks.append(np.block([[np.eye(3), np.array([[0., z, -y], [-z, 0., x], [y, -x, 0.]])],
                                [np.zeros((3, 3)), length*np.eye(3)]]))
    design = np.vstack(blocks)
    index = {int(n): k for k, (n, _) in enumerate(table.node_gridtype)}
    mode_index = {int(n): k for k, n in enumerate(table.modes)}
    metrics, curves = [], []
    for mode in modes:
        if mode['classification'] != 'ELASTIC':
            continue
        u = np.array(table.data[mode_index[mode['mode']], [index[n] for n in nodes]], dtype=float)
        observed = u.copy(); observed[:, 3:] *= length
        fitted = design@np.linalg.lstsq(design, observed.ravel(), rcond=None)[0]
        residual = (observed.ravel()-fitted).reshape(-1, 6); residual[:, 3:] /= length
        peak = max(float(np.linalg.norm(table.data[mode_index[mode['mode']], :, :3], axis=1).max()), 1e-30)
        energy = sum(e['fraction'] for e in mode['component_energy'] if e['component'] == 'body')
        curvature = np.gradient(residual[:, 3:], points[:, 0], axis=0)
        metrics.append(dict(mode=mode['mode'], frequency_hz=mode['frequency_hz'], body_strain_energy_fraction=energy,
            lateral_bending_displacement_per_peak=float(max(abs(residual[:, 1]))/peak),
            vertical_bending_displacement_per_peak=float(max(abs(residual[:, 2]))/peak),
            maximum_vertical_curvature=float(max(abs(curvature[:, 1]))),
            maximum_lateral_curvature=float(max(abs(curvature[:, 2]))),
            review_status=mode.get('body_bending_review', 'REQUIRES_SHAPE_REVIEW')))
        for j, n in enumerate(nodes):
            curves.append(dict(mode=mode['mode'], grid=n, x_m=float(points[j, 0]),
                lateral_displacement=float(residual[j, 1]), vertical_displacement=float(residual[j, 2]),
                lateral_per_peak=float(residual[j, 1]/peak), vertical_per_peak=float(residual[j, 2]/peak),
                rotation_y_rad=float(residual[j, 4]), rotation_z_rad=float(residual[j, 5]),
                vertical_curvature=float(curvature[j, 1]), lateral_curvature=float(curvature[j, 2])))
    return metrics, curves


def body_plots(directory, metrics, curves, selected):
    plt = plotting()
    fig, axes = plt.subplots(8, 6, figsize=(18, 17), layout='constrained')
    for ax, row in zip(axes.flat, metrics):
        values = [r for r in curves if r['mode'] == row['mode']]
        ax.plot([r['x_m'] for r in values], [r['vertical_per_peak'] for r in values], label='垂向')
        ax.plot([r['x_m'] for r in values], [r['lateral_per_peak'] for r in values], label='侧向')
        ax.set_title(f'MODE {row["mode"]}: {row["frequency_hz"]:.4g} Hz / E机身={row["body_strain_energy_fraction"]:.1%}', fontsize=8)
        ax.tick_params(labelsize=6); ax.grid(alpha=.2)
    for ax in list(axes.flat)[len(metrics):]: ax.set_visible(False)
    axes[0, 0].legend(fontsize=6)
    fig.suptitle('全部弹性阶机身弯曲观察：扣除六维刚体拟合；位移除以该阶最大平移', fontsize=13)
    fig.savefig(directory/'body_bending_overview.png', dpi=145); plt.close(fig)
    for mode in selected:
        row = next(r for r in metrics if r['mode'] == mode); values = [r for r in curves if r['mode'] == mode]
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), layout='constrained')
        for field, label in (('vertical_per_peak', '垂向/全机峰值'), ('lateral_per_peak', '侧向/全机峰值')):
            axes[0].plot([r['x_m'] for r in values], [r[field] for r in values], '-o', ms=3, label=label)
        for field, label in (('rotation_y_rad', '绕Y转角'), ('rotation_z_rad', '绕Z转角')):
            axes[1].plot([r['x_m'] for r in values], [r[field] for r in values], '-o', ms=3, label=label)
        for ax in axes: ax.legend(); ax.grid(alpha=.3); ax.set_xlabel('机身X / m')
        axes[0].set_ylabel('归一化弹性平移'); axes[1].set_ylabel('MASS模态转角 / rad')
        identity=('已确认机身弯曲参与' if row['review_status'] in ('BODY_DOMINATED_BENDING','COUPLED_BODY_BENDING')
                  else '机身参与观察候选，未确认机身模态')
        fig.suptitle(f'MODE {mode} / {row["frequency_hz"]:.6g} Hz / 机身应变能 {row["body_strain_energy_fraction"]:.1%}\n'
                     f'{identity}；六维刚体运动已扣除；不是实际响应幅值')
        fig.savefig(directory/f'body_bending_mode_{mode:02d}.png', dpi=150); plt.close(fig)
