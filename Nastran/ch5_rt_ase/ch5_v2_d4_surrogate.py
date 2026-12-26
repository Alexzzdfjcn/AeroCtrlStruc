"""Training-only RBF selection, one-time blind validation and hull-constrained D4 design.

The official grid has 41 points per axis. Predictions outside the 26-shape
training hull are rejected. Undefined physical objectives remain NaN, never zero.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay, cKDTree

from Nastran.ch5_rt_ase.ch5_v2_d4_pipeline import D4, PRECHECK, MACHS, base, guard, plan, write_json, description
from Nastran.ch5_rt_ase.config import require

METRICS = ('K_A_mach', 'J_S_D', 'J_C', 'GLA_percent', 'margin_GM_dB', 'margin_PM_deg',
           'margin_Lpk_dB', 'margin_qF', 'margin_damping', 'margin_stress', 'margin_trim_de',
           'margin_r1_quality', 'margin_min_p1')
PROFILES = tuple(itertools.product(MACHS, ('C1', 'C3', 'C5a'),
                ('T177_2024T3', 'r_E_robustness'), (0., .01)))
CHOICES = tuple(dict(kernel=k, smoothing=s, epsilon=e) for k, e in
                (('cubic', 1.), ('thin_plate_spline', 1.), ('gaussian', .5), ('gaussian', 1.), ('gaussian', 2.))
                for s in (1e-7, 1e-4))


def normalized(x, lower, span):
    return (np.asarray(x, dtype=float) - lower) / span


def predict_raw(x, y, query, choice):
    """Group equal missing-value masks; failed-plant objectives are not imputed."""
    y = np.asarray(y, dtype=float)
    output = np.full((len(query), y.shape[1]), np.nan)
    masks = {}
    for j in range(y.shape[1]):
        mask = np.isfinite(y[:, j])
        masks.setdefault(mask.tobytes(), (mask, []))[1].append(j)
    for mask, columns in masks.values():
        if mask.sum() < 5 or np.linalg.matrix_rank(np.c_[np.ones(mask.sum()), x[mask]]) < 4:
            continue
        interpolator = RBFInterpolator(x[mask], y[mask][:, columns], degree=1, **choice)
        output[:, columns] = interpolator(query)
    return output


def fit_locked(x, y, choices=CHOICES):
    """Only training coordinates and labels enter hyperparameter selection."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    require(x.ndim == 2 and x.shape[1] == 3 and len(x) == len(y), 'Require 3D training samples.')
    lower, span = x.min(axis=0), np.ptp(x, axis=0)
    require(np.all(span > 0) and np.linalg.matrix_rank(x - x.mean(axis=0)) == 3, 'Training hull must have three dimensions.')
    u = normalized(x, lower, span)
    counts = np.isfinite(y).sum(axis=0)
    mean = np.divide(np.nansum(y, axis=0), counts, out=np.zeros(y.shape[1]), where=counts > 0)
    scale = np.sqrt(np.divide(np.nansum((y - mean) ** 2, axis=0), counts, out=np.ones(y.shape[1]), where=counts > 0))
    scale = np.maximum(scale, 1e-8)
    standardized = (y - mean) / scale
    scored = []
    for choice in choices:
        predicted = np.full_like(y, np.nan)
        for i in range(len(x)):
            keep = np.arange(len(x)) != i
            predicted[i] = predict_raw(u[keep], standardized[keep], u[i:i + 1], choice)[0]
        eligible = np.isfinite(standardized) & np.isfinite(predicted)
        require(eligible.any(), 'No finite training-only LOOCV predictions.')
        score = float(np.mean((predicted[eligible] - standardized[eligible]) ** 2))
        scored.append((score, choice, predicted))
    score, choice, prediction = min(scored, key=lambda item: item[0])
    return dict(x=x, y=y, lower=lower, span=span, mean=mean, scale=scale, choice=choice,
                loocv_normalized_mse=score, loocv_prediction=prediction * scale + mean,
                finite_training_counts=counts)


def predict(model, query):
    u = normalized(np.atleast_2d(query), model['lower'], model['span'])
    train = normalized(model['x'], model['lower'], model['span'])
    require(np.all(Delaunay(train).find_simplex(u, tol=1e-12) >= 0), 'Zero extrapolation: query outside training hull.')
    return predict_raw(train, (model['y'] - model['mean']) / model['scale'], u, model['choice']) * model['scale'] + model['mean']


def hull_grid(x, size=41):
    x = np.asarray(x, float)
    lower, span = x.min(axis=0), np.ptp(x, axis=0)
    u = np.array(list(itertools.product(np.linspace(0, 1, size), repeat=3)))
    inside = Delaunay(normalized(x, lower, span)).find_simplex(u, tol=1e-12) >= 0
    return u[inside] * span + lower


def pareto_indices(objectives):
    """Three minimization objectives; Fenwick prefix minima avoid a quadratic scan."""
    values = np.asarray(objectives, float)
    require(values.ndim == 2 and values.shape[1] == 3 and np.isfinite(values).all(), 'Three finite objectives required.')
    order = np.lexsort((values[:, 2], values[:, 1], values[:, 0]))
    second = np.unique(values[:, 1])
    tree = np.full(len(second) + 1, np.inf)
    chosen = []
    for i in order:
        rank = int(np.searchsorted(second, values[i, 1])) + 1
        cursor, best = rank, np.inf
        while cursor:
            best = min(best, tree[cursor]); cursor -= cursor & -cursor
        if best <= values[i, 2]: continue
        chosen.append(i)
        cursor = rank
        while cursor < len(tree):
            tree[cursor] = min(tree[cursor], values[i, 2]); cursor += cursor & -cursor
    return np.asarray(chosen, int)


def select_candidate(points, metrics, margins, baseline=None):
    # metrics columns: K_A, J_C, J_S_D; feasibility is independent of the objectives.
    metrics, margins = np.asarray(metrics), np.asarray(margins)
    finite = np.isfinite(metrics).all(axis=1) & np.isfinite(margins)
    if not finite.any():
        require(np.isfinite(margins).any(), 'No finite feasibility margins in the training hull.')
        index = int(np.nanargmax(margins))
        return dict(index=index, x_m=points[index].tolist(), status='HIGHEST_MARGIN_UNDEFINED_OBJECTIVES_D5_REQUIRED',
                    margin_min_p1=float(margins[index]), K_A=float(metrics[index, 0]), J_C=float(metrics[index, 1]),
                    J_S_D=float(metrics[index, 2]), pareto_indices=[], non_degradation_tier='NOT_APPLICABLE')
    feasible = finite & (margins >= 0)
    pool = np.flatnonzero(feasible)
    status = 'SURROGATE_FEASIBLE_D5_REQUIRED'
    tier = 'FEASIBLE_UNCONSTRAINED_VS_M00'
    if len(pool) and baseline is not None and np.isfinite(baseline).all():
        ka, jc, jsd = np.asarray(baseline, float)
        core = feasible & (metrics[:, 0] >= ka - 1e-12) & (metrics[:, 2] <= jsd + 1e-12)
        strict = core & (metrics[:, 1] <= jc + 1e-12)
        if strict.any():
            pool = np.flatnonzero(strict)
            tier = 'STRICT_3OBJ_VS_M00'
        elif core.any():
            pool = np.flatnonzero(core)
            tier = 'CORE_KA_JSD_VS_M00'
    if not len(pool):
        status = 'LEAST_VIOLATION_D5_REQUIRED'
        tier = 'NOT_APPLICABLE'
        pool = np.flatnonzero(finite & np.isclose(margins, np.max(margins[finite]), rtol=0, atol=1e-12))
    obj = metrics[pool] * [-1., 1., 1.]
    front = pareto_indices(obj)
    pareto = obj[front]
    scaled = (pareto - pareto.min(axis=0)) / np.maximum(np.ptp(pareto, axis=0), 1e-12)
    index = int(pool[front[np.argmin(np.linalg.norm(scaled, axis=1))]])
    return dict(index=index, x_m=points[index].tolist(), status=status, margin_min_p1=float(margins[index]),
                K_A=float(metrics[index, 0]), J_C=float(metrics[index, 1]), J_S_D=float(metrics[index, 2]),
                pareto_indices=pool[front].tolist(), non_degradation_tier=tier)


def assemble_matrix(rows, geometries):
    lookup = {}
    for row in rows:
        key = (row['shape'], row['mach'], row['controller'], row['thermal_profile'], row['zeta_s'])
        require(row['command_shape'] == 'pulse' and key not in lookup, 'D4 requires unique pulse records.')
        lookup[key] = row
    require(len(lookup) == len(geometries) * len(PROFILES), 'Missing or extra D4 controller/thermal records.')
    output = []
    for geometry in geometries:
        values = []
        for profile in PROFILES:
            row = lookup[(geometry['shape'], *profile)]
            require(row['split'] == geometry['split'] and np.allclose(row['x_m'], geometry['x_m'], atol=1e-10, rtol=0), 'Evaluation geometry/split changed.')
            require(all(row.get(name) is not None and np.isfinite(row[name]) for name in METRICS[4:]),
                    'All nine continuous physical margins must be finite, including failed plants.')
            values.extend(float(row[name]) if row.get(name) is not None else np.nan for name in METRICS)
        output.append(values)
    return np.asarray(output)


def validate_blind(model, x, truth):
    # Blind points outside the training hull remain explicitly unpredicted.
    train = normalized(model['x'], model['lower'], model['span'])
    inside = Delaunay(train).find_simplex(normalized(x, model['lower'], model['span']), tol=1e-12) >= 0
    predicted = np.full_like(truth, np.nan)
    if inside.any(): predicted[inside] = predict(model, x[inside])
    errors = []
    for i in range(len(x)):
        for p, profile in enumerate(PROFILES):
            for j, metric in enumerate(METRICS):
                k = p * len(METRICS) + j
                actual, estimate = truth[i, k], predicted[i, k]
                error = estimate - actual
                errors.append(dict(blind_index=i, mach=profile[0], controller=profile[1], thermal_profile=profile[2],
                    zeta_s=profile[3], metric=metric, actual=actual, predicted=estimate, error=error,
                    normalized_error=error / model['scale'][k], relative_error=error / max(abs(actual), 1e-8),
                    status='EVALUATED' if np.isfinite(error) else 'OUTSIDE_TRAINING_HULL' if not inside[i] else 'UNDEFINED_PHYSICAL_METRIC'))
    finite = np.isfinite(truth) & np.isfinite(predicted)
    metrics = {}
    for j, name in enumerate(METRICS):
        actual = truth[:, j::len(METRICS)]
        estimate = predicted[:, j::len(METRICS)]
        valid = np.isfinite(actual) & np.isfinite(estimate)
        delta = (estimate - actual)[valid]
        metrics[name] = dict(count=int(valid.sum()), rmse=float(np.sqrt(np.mean(delta ** 2))) if len(delta) else None,
                             maximum_absolute_error=float(np.max(abs(delta))) if len(delta) else None)
    return dict(status='BLIND_ERRORS_RECORDED', inside_training_hull=inside.tolist(),
                finite_comparisons=int(finite.sum()), total_comparisons=int(truth.size), metrics=metrics), errors


def run_surrogate(config, allow_retrain=False):
    """Explicit protocol updates may relock training LOOCV before a new blind unseal."""
    root = guard(D4 / 'results_analysis')
    evaluation = base.read_json(root / 'eval.json')
    require(evaluation['complete'] and evaluation['stage'] == 'd4', 'Complete 150-condition D4 evaluation required.')
    geometries = plan(config, 'd4')
    training = [r for r in geometries if r['split'] in ('train', 'train_anchor')]
    blind = [r for r in geometries if r['split'] == 'blind']
    require(len(training) == 26 and len(blind) == 4, 'Frozen 26/4 split required.')
    train_rows = [r for r in evaluation['rows'] if r['split'] in ('train', 'train_anchor')]
    x = np.asarray([r['x_m'] for r in training], float)
    y = assemble_matrix(train_rows, training)
    signature = hashlib.sha256(x.tobytes() + y.tobytes() + Path(__file__).read_bytes()).hexdigest()
    lock = root / 'D4_surrogate_model.npz'
    model = None
    if lock.is_file():
        with np.load(lock, allow_pickle=False) as saved:
            matches = str(saved['signature'].item()) == signature
            require(matches or allow_retrain, 'Training/model changed after lock; blind validation may not be retuned.')
            if matches:
                model = {k: saved[k] for k in ('x', 'y', 'lower', 'span', 'mean', 'scale', 'loocv_prediction', 'finite_training_counts')}
                model.update(choice=json.loads(str(saved['choice'].item())), loocv_normalized_mse=float(saved['loocv_normalized_mse']))
    if model is None:
        model = fit_locked(x, y)
        root.mkdir(parents=True, exist_ok=True)
        temporary = lock.with_name(lock.stem + '.tmp.npz')
        np.savez_compressed(temporary, **{k: v for k, v in model.items() if k != 'choice'}, choice=json.dumps(model['choice']), signature=signature)
        temporary.replace(lock)
    # Model is durably locked before any blind metric matrix is constructed.
    validation_path = root / 'D4_surrogate_validation.json'
    blind_rows = [r for r in evaluation['rows'] if r['split'] == 'blind']
    blind_signature = hashlib.sha256(json.dumps(blind_rows, sort_keys=True).encode()).hexdigest()
    validation = base.read_json(validation_path) if validation_path.is_file() else None
    if validation is not None and not (allow_retrain and validation['training_signature'] != signature):
        require(validation['blind_signature'] == blind_signature and validation['training_signature'] == signature,
                'Blind labels changed after one-time unseal.')
    else:
        truth = assemble_matrix(blind_rows, blind)
        validation, errors = validate_blind(model, np.asarray([r['x_m'] for r in blind]), truth)
        for row in errors: row['shape'] = blind[row['blind_index']]['shape']
        validation.update(training_signature=signature, blind_signature=blind_signature, training_shapes=[r['shape'] for r in training],
            blind_shapes=[r['shape'] for r in blind], choice=model['choice'], loocv_normalized_mse=model['loocv_normalized_mse'],
            acceptance='Errors reported without inventing a surrogate accuracy threshold; D5 native validation is required.')
        validation['loocv_metrics'] = {}
        for j, name in enumerate(METRICS):
            error = (model['loocv_prediction'] - y)[:, j::len(METRICS)]
            finite = error[np.isfinite(error)]
            validation['loocv_metrics'][name] = dict(count=len(finite), rmse=float(np.sqrt(np.mean(finite ** 2))) if len(finite) else None)
        with guard(root / 'D4_blind_metric_errors.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, list(errors[0])); writer.writeheader(); writer.writerows(errors)
        write_json(validation_path, validation)
    points = hull_grid(x)
    values = predict(model, points).reshape(len(points), len(PROFILES), len(METRICS))
    domains = []
    for controller, layer, damping in itertools.product(('C1', 'C3', 'C5a'), ('T177_2024T3', 'r_E_robustness'), (0., .01)):
        columns = [PROFILES.index((m, controller, layer, damping)) for m in MACHS]
        margins = values[:, columns, METRICS.index('margin_min_p1')]
        usable = np.isfinite(margins) & (margins >= 0)
        domains.append(dict(controller=controller, thermal_profile=layer, zeta_s=damping,
            per_mach_fraction=usable.mean(axis=0).tolist(), all_five_mach_fraction=float(np.all(usable, axis=1).mean())))
    columns = [PROFILES.index((m, 'C5a', 'T177_2024T3', 0.)) for m in MACHS]
    nominal = values[:, columns]
    objectives = nominal[:, :, [0, 2, 1]]
    margins = nominal[:, :, -1]
    weights = np.asarray(config['objective']['w_k'], float)
    baseline_index = next(i for i, r in enumerate(training) if r.get('morph_id') == 0)
    baseline_metrics = y.reshape(len(training), len(PROFILES), len(METRICS))[baseline_index, columns]
    baseline_objectives = baseline_metrics[:, [0, 2, 1]]
    fixed = select_candidate(points, np.einsum('nmk,m->nk', objectives, weights), margins.min(axis=1),
                             baseline=weights @ baseline_objectives)
    fixed['per_mach_metrics'] = nominal[fixed['index']].tolist()
    changing = []
    for k, mach in enumerate(MACHS):
        candidate = select_candidate(points, objectives[:, k], margins[:, k], baseline=baseline_objectives[k])
        candidate.update(mach=mach, metrics=dict(zip(METRICS, nominal[candidate['index'], k].tolist())))
        changing.append(candidate)
    distance = cKDTree(normalized(x, model['lower'], model['span'])).query(normalized(points, model['lower'], model['span']))[0]
    boundary_distance = np.min(np.abs(margins), axis=1)
    eligible = np.isfinite(boundary_distance) & (distance > 1e-6)
    for index in [fixed['index'], *(r['index'] for r in changing)]: eligible[index] = False
    require(eligible.any(), 'No independent boundary validation candidate.')
    threshold = np.quantile(boundary_distance[eligible], .05)
    pool = np.flatnonzero(eligible & (boundary_distance <= threshold))
    boundary_index = int(pool[np.argmax(distance[pool])])
    boundary = dict(id='BND_01', x_m=points[boundary_index].tolist(),
        critical_mach=MACHS[int(np.argmin(abs(margins[boundary_index])))],
        metrics_by_mach=nominal[boundary_index].tolist(), distance_to_training=float(distance[boundary_index]))
    comparisons = []
    for k, row in enumerate(changing):
        selected_metrics = np.array([row['metrics'][name] for name in METRICS])
        fixed_metrics = nominal[fixed['index'], k]
        comparisons.append(dict(mach=MACHS[k], M00=dict(zip(METRICS, baseline_metrics[k].tolist())),
            fixed=dict(zip(METRICS, fixed_metrics.tolist())), per_mach=row['metrics'],
            delta_vs_fixed={name: float(selected_metrics[j] - fixed_metrics[j]) for j, name in enumerate(METRICS)},
            delta_vs_M00={name: float(selected_metrics[j] - baseline_metrics[k, j]) for j, name in enumerate(METRICS)}))
    result = dict(status='SURROGATE_CANDIDATES_D5_REQUIRED', hardware='D3_02', grid_size=41, hull_grid_count=len(points),
        denominator='grid points inside the 26-training-shape 3D convex hull', metric_names=METRICS, domains=domains,
        fixed=fixed, per_mach=changing, boundary=boundary, M00_metrics_by_mach=baseline_metrics.tolist(), comparisons=comparisons, validation=validation)
    write_json(root / 'D4_usable_domain_and_coopt.json', result)
    write_json(root / 'd5_backsub_plan.json', dict(schema='ch5_v2_d4_backsub_plan_v1', status='CANDIDATE_PLAN_ONLY', hardware='D3_02',
        x_s=base.STRUCTURES['S0_v2'], x_w_m=7.5395, nonstructural_mass_kg=4000, mass_struct_max_kg=31665.307232326591,
        command_shape='pulse', primary_controller='C5a', normalization_source='D2 frozen w_ref_m / M_ref_Nm',
        candidates=[dict(id='PF_D_star', x_m=fixed['x_m'], status=fixed['status'], non_degradation_tier=fixed['non_degradation_tier']),
                    *(dict(id='PM_D_star_Ma' + base.mach_tag(r['mach']), x_m=r['x_m'], mach=r['mach'], status=r['status'],
                           non_degradation_tier=r['non_degradation_tier']) for r in changing), boundary]))
    np.savez_compressed(guard(root / 'D4_domain_grid.npz'), x_m=points, metrics=values, profiles=np.asarray(PROFILES, dtype=str))
    render_report(config)
    return dict(status=result['status'], hull_grid_count=len(points), fixed=fixed['x_m'], blind=validation['status'])


def render_report(config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = guard(D4 / 'results_analysis')
    data = base.read_json(root / 'D4_usable_domain_and_coopt.json')
    with np.load(root / 'D4_domain_grid.npz', allow_pickle=False) as grid:
        points, values = grid['x_m'], grid['metrics']
    precheck_path = PRECHECK / 'results_analysis/D302_comparison.json'
    precheck = base.read_json(precheck_path) if precheck_path.is_file() else dict(status='PENDING_PRECHECK_EVALUATION')
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
    nominal = [r for r in data['domains'] if r['thermal_profile'] == 'T177_2024T3' and r['zeta_s'] == 0]
    for row in nominal:
        axes[0].plot(MACHS, np.asarray(row['per_mach_fraction']) * 100, 'o-', label=row['controller'])
    axes[0].set(xlabel='Mach', ylabel='Usable training-hull volume (%)', ylim=(0, 105)); axes[0].legend()
    axes[1].bar([r['controller'] for r in nominal], [r['all_five_mach_fraction'] * 100 for r in nominal], color=['#527a9b', '#d89856', '#4a9575'])
    axes[1].set(ylabel='All-five-Mach usable volume (%)', ylim=(0, 105))
    save_figure(fig, root / 'D4_usable_domain_evolution'); plt.close(fig)
    fig = plt.figure(figsize=(13, 4.5), layout='constrained')
    step = max(1, len(points) // 4000)
    for i, controller in enumerate(('C1', 'C3', 'C5a')):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        columns = [PROFILES.index((m, controller, 'T177_2024T3', 0.)) for m in MACHS]
        margins = np.min(values[:, columns, -1], axis=1)
        ax.scatter(*points[::step].T, c='#d9dee4', s=2, alpha=.2, rasterized=True)
        keep = np.flatnonzero(np.isfinite(margins) & (margins >= 0))[::step]
        if len(keep): ax.scatter(*points[keep].T, c='#347f75', s=4, alpha=.6, rasterized=True)
        ax.set(title=controller, xlabel=r'$\Gamma_o$ (deg)', ylabel=r'$\theta_{\mathrm{tw}}$ (deg)', zlabel='$h_L$ (mm)')
        ax.view_init(elev=23, azim=-55)
    save_figure(fig, root / 'D4_usable_domain_3D'); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    fixed = np.asarray(data['fixed']['per_mach_metrics']); baseline = np.asarray(data['M00_metrics_by_mach'])
    changing = np.array([[r['metrics'][k] for k in METRICS] for r in data['per_mach']])
    for ax, j, label in zip(axes, [0, 2, 1], ['$K_A$', '$J_C$', '$J_S^D$']):
        for matrix, name in ((baseline, 'M00'), (fixed, 'Fixed knee'), (changing, 'Mach-wise knee')):
            ax.plot(MACHS, matrix[:, j], 'o-', label=name)
        ax.set(xlabel='Mach', ylabel=label); ax.legend(fontsize=8)
    save_figure(fig, root / 'D4_three_objective_morph_benefits'); plt.close(fig)
    columns = [PROFILES.index((m, 'C5a', 'T177_2024T3', 0.)) for m in MACHS]
    weights = np.asarray(config.get('objective', {}).get('w_k', [.2] * 5))
    objectives = np.einsum('nmk,m->nk', values[:, columns][:, :, [0, 2, 1]], weights)
    feasible = np.all(values[:, columns, -1] >= 0, axis=1) & np.isfinite(objectives).all(axis=1)
    fig = plt.figure(figsize=(7.5, 5.5), layout='constrained'); ax = fig.add_subplot(projection='3d')
    keep = np.flatnonzero(feasible)[::step]
    if len(keep): ax.scatter(*objectives[keep].T, c='#8caabd', s=5, alpha=.3, label='Feasible hull grid', rasterized=True)
    front = data['fixed']['pareto_indices']
    if front: ax.scatter(*objectives[front].T, c='#d18b40', s=10, label='Pareto set', rasterized=True)
    chosen = objectives[data['fixed']['index']]
    if np.isfinite(chosen).all(): ax.scatter(*chosen, marker='*', s=160, c='#b44138', edgecolor='white', label='Fixed knee')
    ax.set(xlabel='$K_A$', ylabel='$J_C$', zlabel='$J_S^D$'); ax.view_init(elev=23, azim=-55)
    handles, _ = ax.get_legend_handles_labels()
    if handles: ax.legend(loc='upper left', fontsize=8)
    save_figure(fig, root / 'D4_three_objective_pareto'); plt.close(fig)
    with (root / 'D4_blind_metric_errors.csv').open(encoding='utf-8-sig') as stream: errors = list(csv.DictReader(stream))
    rms = []
    for name in METRICS:
        values = np.array([float(r['normalized_error']) for r in errors if r['metric'] == name], float)
        finite = values[np.isfinite(values)]
        rms.append(np.sqrt(np.mean(finite ** 2)) if len(finite) else np.nan)
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    ax.bar(range(len(METRICS)), rms, color='#527a9b'); ax.set_xticks(range(len(METRICS)), METRICS, rotation=45, ha='right')
    ax.set(ylabel='Blind RMSE / training standard deviation')
    save_figure(fig, root / 'D4_blind_accuracy'); plt.close(fig)
    precheck_text = {'PASS': '通过', 'WARNING_REVIEW_REQUIRED': '需要复核',
                     'PENDING_PRECHECK_EVALUATION': '尚待评价'}[precheck['status']]
    selection_text = {'SURROGATE_FEASIBLE_D5_REQUIRED': '代理可行膝点',
                      'LEAST_VIOLATION_D5_REQUIRED': '最小违约候选',
                      'HIGHEST_MARGIN_UNDEFINED_OBJECTIVES_D5_REQUIRED': '最高裕度候选，目标未定义'}
    lines = ['# 第五章 v2 方案 B 里程碑 1', '',
        f'26 个训练构型构成的三维凸包内，共有 {data["hull_grid_count"]} 个网格点用于可用域重构。'
        '逐外形公平整定的刚体闭环、无滤波弹性闭环和定向滤波闭环的差异由同一硬件下的连续物理裕度判定，'
        '固定与逐马赫变构分别以三目标膝点选取，收益由下表及图给出。', '',
        f'`D3_02` 双几何精核{precheck_text}。四个独立构型在训练选型锁定后一次解封；'
        '双盲误差逐项记录，候选构型留待 D5 原生回代确认。', '',
        '| 控制器 | 五马赫共同可用体积分数 |', '| :--- | ---: |']
    for row in nominal: lines.append(f'| `{row["controller"]}` | {row["all_five_mach_fraction"]:.3%} |')
    lines.extend(['', 'D3_02 精核采用两个几何各五马赫，低中马赫为 19-patch 铰链对齐精网格，'
        '高马赫采用外形专属的 Fluent 区域活塞标定。D4 的 30 构型则统一采用未变构标定系数和同一套修复版刚性代理，'
        '以保持训练与独立验证的一致性；其中 20 个标准训练构型和 6 个采用外形锚点只用于模型选型，4 个独立构型只用于锁定后验证。', ''])
    if 'comparison' in precheck:
        lines.extend(['| 硬件 | 几何 | 主脉冲可行工况 | 阶跃附录可行工况 |', '| :--- | :--- | ---: | ---: |'])
        for candidate, shape in itertools.product(('D3_02', 'D3_08', 'D3_12'), ('M00_ref_S', 'PF_S_star')):
            own = [r for r in precheck['comparison'] if r['candidate_id'] == candidate and r['shape'] == shape
                   and r['controller'] == 'C5a' and r['thermal_profile'] == 'T177_2024T3' and r['zeta_s'] == 0]
            counts = [sum(bool(r['pass']) for r in own if r['command_shape'] == command) for command in ('pulse', 'step')]
            lines.append(f'| `{candidate}` | `{shape}` | {counts[0]}/5 | {counts[1]}/5 |')
    lines.extend(['', '![可用域演化](D4_usable_domain_evolution.png)', '',
        '可用体积以训练凸包内网格点总数为分母，凸包外查询直接拒绝。热软化与结构阻尼敏感性分别保存于汇总 JSON，'
        '整定仅在名义热层、零结构阻尼下进行，其余工况重放同一组控制器参数。', '',
        '固定变构膝点与逐马赫膝点同时比较气动效率、控制代价和动态结构响应，优化条件为：', '',
        '$$', r'\max K_A,\qquad \min J_C,\qquad \min J_S^D', '$$', '',
        '以上述三目标同时选取膝点，并以所有 P1 连续裕度非负为硬约束。', '',
        f'固定变构 $P_F^{{D*}}$ 的坐标为 $x_m = {data["fixed"]["x_m"]}$，取{selection_text[data["fixed"]["status"]]}。', '',
        '| 马赫数 | 逐工况变构坐标 | 可用裕度 | 选择状态 |', '| ---: | :--- | ---: | :--- |'])
    for row in data['per_mach']: lines.append(f'| {row["mach"]} | $x_m = {row["x_m"]}$ | {row["margin_min_p1"]:.6g} | {selection_text[row["status"]]} |')
    for name, symbol in (('K_A_mach', '$K_A$'), ('J_C', '$J_C$'), ('J_S_D', '$J_S^D$')):
        lines.extend(['', f'{symbol} 的同工况对照：', '',
            '| 马赫数 | 未变构 | 固定膝点 | 逐马赫膝点 | 逐马赫相对固定差值 |', '| ---: | ---: | ---: | ---: | ---: |'])
        for row in data['comparisons']:
            def number(value): return f'{value:.6g}' if value is not None else '未定义'
            lines.append('| ' + ' | '.join([str(row['mach']), *(number(row[k][name]) for k in ('M00', 'fixed', 'per_mach', 'delta_vs_fixed'))]) + ' |')
    lines.extend(['', '![三目标变构收益](D4_three_objective_morph_benefits.png)', '',
        '![三目标非支配前沿](D4_three_objective_pareto.png)', '', '![三维可用域](D4_usable_domain_3D.png)', '',
        '若某工况不存在代理可行点，采用最高裕度的最小违约候选，完整十三项指标仍保留。'
        '边界验证点 `BND_01` 从接近零裕度且远离训练样本的点中选取，用于检验可用域边界。', '',
        '![双盲精度](D4_blind_accuracy.png)', '',
        '各指标的双盲误差以训练标准差归一化，训练失败工况的未定义目标不作数值填补。'
        '阵风减缓率使用同构型、同热层与同阻尼的开环弹性阵风均方根；开环非平稳时保留未定义值。', '',
        '训练选型采用留一交叉验证，独立双盲仅检验已锁定模型。候选、边界及逐工况完整裕度见 '
        '`D4_usable_domain_and_coopt.json`，后续原生回代输入见 `d5_backsub_plan.json`。', ''])
    guard(root / 'D302_and_D4_Milestone1_report.md').write_text('\n'.join(lines), encoding='utf-8')
    description('d4')
    return dict(status='REPORT_WRITTEN', report=str(root / 'D302_and_D4_Milestone1_report.md'))


def save_figure(fig, stem):
    for suffix in ('.png', '.pdf'): fig.savefig(guard(stem.with_suffix(suffix)), dpi=300, bbox_inches='tight', pad_inches=.15)
