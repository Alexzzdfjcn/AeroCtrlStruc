"""Pressure-ordered identities and elastic-lineage diagnostics, independent of rigid gaps."""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from Nastran import current_flutter as native
from Nastran import wide_mach_search as continuation
from Nastran.altitude_flutter import classify_physical


merge = continuation.merge_pressure


def tracked_rows(rows):
    tracked, _, candidates = continuation.tracking(rows)
    initial_q = min(r['dynamic_pressure_pa'] for r in tracked)
    initial = [r for r in tracked if r['dynamic_pressure_pa'] == initial_q and r.get('representative', True)]
    native.require(len(initial) == 50 and all(r.get('coefficients') is not None for r in initial),
        'All 50 initial modal-coordinate vectors are required to identify the 44 elastic lineages.')
    weights = np.array([abs(r['coefficients'][6:])**2 for r in initial]).T
    mapping = {initial[j]['matched_branch_id']: int(i+7) for i, j in zip(*linear_sum_assignment(-weights))}
    native.require(len(mapping) == 44, 'Incomplete 44-mode initial assignment.')
    for row in tracked:
        row['source_mode_id'] = mapping.get(row['matched_branch_id'])
        row['elastic_lineage'] = row['matched_branch_id'] in mapping
    gaps = []
    for branch, mode in mapping.items():
        group = sorted([r for r in tracked if r['matched_branch_id'] == branch], key=lambda r: r['dynamic_pressure_pa'])
        for low, high in zip(group, group[1:]):
            if high['match_type'].startswith('UNMATCHED') or (
                    native.resolved_sign(high) == 1 and not high['match_unique']):
                gaps.append(dict(matched_branch_id=branch, source_mode_id=mode,
                    q_lower_pa=low['dynamic_pressure_pa'], q_upper_pa=high['dynamic_pressure_pa'],
                    reason=high['match_type']))
    for candidate in candidates:
        if candidate['matched_branch_id'] in mapping and candidate['status'] != 'RESOLVED_BRACKET':
            gaps.append(dict(matched_branch_id=candidate['matched_branch_id'],
                source_mode_id=mapping[candidate['matched_branch_id']],
                q_lower_pa=candidate['lower']['dynamic_pressure_pa'],
                q_upper_pa=candidate['upper']['dynamic_pressure_pa'], reason=candidate['status']))
    return tracked, mapping, gaps, candidates


def mode_table(rows, mapping):
    levels = {r['dynamic_pressure_pa'] for r in rows}
    table = []
    for branch, mode in sorted(mapping.items(), key=lambda pair: pair[1]):
        group = [r for r in rows if r['matched_branch_id'] == branch]
        oscillatory = [r for r in group if r['root_type'] == 'oscillatory']
        positive = [r for r in oscillatory if native.resolved_sign(r) == 1]
        worst = max(oscillatory, key=lambda r: r['nastran_damping_g']) if oscillatory else None
        low_g = min((r['nastran_damping_g'] for r in oscillatory), default=None)
        high_g = max((r['nastran_damping_g'] for r in oscillatory), default=None)
        complete = {r['dynamic_pressure_pa'] for r in group} == levels
        table.append(dict(source_mode_id=mode, matched_branch_id=branch, sampled_states=len(group),
            coverage_status='COMPLETE' if complete else 'INCOMPLETE',
            initial_frequency_hz=min(group, key=lambda r: r['dynamic_pressure_pa'])['frequency_hz'],
            min_g=low_g, max_g=high_g, damping_change=high_g-low_g if oscillatory else 0.,
            raw_positive_g_records=sum(r['nastran_damping_g'] > 0 for r in oscillatory),
            resolved_positive_records=len(positive),
            near_neutral_records=sum(native.resolved_sign(r) == 0 for r in oscillatory),
            real_root_records=sum(r['root_type'] == 'real' for r in group),
            nonunique_records=sum(not r['match_unique'] for r in group),
            q_at_max_g_pa=worst['dynamic_pressure_pa'] if worst else None,
            frequency_at_max_g_hz=worst['frequency_hz'] if worst else None,
            elastic_fraction_at_max_g=worst['P_EL'] if worst else None,
            dominant_mode_at_max_g=worst['dominant_mode'] if worst else None,
            second_mode_at_max_g=worst['second_mode'] if worst else None))
    ranked = sorted(table, key=lambda r: (not bool(r['resolved_positive_records']),
        -(r['max_g'] if r['resolved_positive_records'] else r['damping_change']), r['matched_branch_id']))
    return table, [dict(r, activity_rank=i) for i, r in enumerate(ranked[:10], 1)]


def frequency_approaches(rows, mapping):
    by_branch = {b: {r['dynamic_pressure_pa']: r for r in rows if r['matched_branch_id'] == b
        and r['root_type'] == 'oscillatory'} for b in mapping}
    output = []
    for a, b in combinations(mapping, 2):
        levels = sorted(set(by_branch[a]) & set(by_branch[b]))
        if not levels:
            continue
        gaps = [abs(by_branch[a][q]['frequency_hz']-by_branch[b][q]['frequency_hz'])/
            max(by_branch[a][q]['frequency_hz'], by_branch[b][q]['frequency_hz'], 1e-30) for q in levels]
        index = int(np.argmin(gaps))
        streak = longest = 0
        for previous, current in zip(gaps, gaps[1:]):
            streak = streak+1 if current < previous else 0
            longest = max(longest, streak)
        flag = gaps[index] <= .05 and gaps[index] <= .5*gaps[0] and longest >= 3
        output.append(dict(branch_a=a, branch_b=b, source_mode_a=mapping[a], source_mode_b=mapping[b],
            initial_relative_frequency_gap=gaps[0], minimum_relative_frequency_gap=gaps[index],
            q_at_minimum_gap_pa=levels[index], max_consecutive_decreases=longest,
            approach_flag='APPROACH_REQUIRES_INSPECTION' if flag else 'NO_SIGNIFICANT_APPROACH',
            inspection_q_pa=(levels[index-1]+levels[index])/2 if flag and index else None))
    return sorted(output, key=lambda r: (r['approach_flag'] != 'APPROACH_REQUIRES_INSPECTION',
        r['minimum_relative_frequency_gap'], r['branch_a'], r['branch_b']))


def analyse_coarse(rows, jobs, result):
    """Finite identity/growth support only; never refine a critical estimate."""
    result.update(coarse_extra_points=0, growth_support_target=4, max_extra_points=8,
        boundary_refinement_status='NOT_RUN', critical_estimate_status='NOT_RUN', coarse_additions=[])
    for iteration in range(8):
        tracked, mapping, gaps, _ = tracked_rows(rows)
        levels = {r['dynamic_pressure_pa'] for r in tracked}
        requests = []
        for gap in sorted(gaps, key=lambda g: g['q_lower_pa']):
            q = (gap['q_lower_pa']+gap['q_upper_pa'])/2
            requests.append((0, gap['q_lower_pa'], q, 'IDENTITY'))
        for branch in mapping:
            group = sorted([r for r in tracked if r['matched_branch_id'] == branch],
                key=lambda r: r['dynamic_pressure_pa'])
            positive = [r for r in group if native.resolved_sign(r) == 1 and r['match_unique']]
            if not positive or len(positive) >= 4:
                continue
            first = positive[0]
            first['physical_check'] = jobs.physical(first)
            if classify_physical(first) not in ('ELASTIC', 'RIGID_ELASTIC_COUPLED'):
                continue
            intervals = []
            for low, high in zip(group, group[1:]):
                signs = [native.resolved_sign(low), native.resolved_sign(high)]
                if 1 in signs:
                    intervals.append((0 if signs == [1, 1] else 1,
                        -(high['dynamic_pressure_pa']-low['dynamic_pressure_pa']),
                        low['dynamic_pressure_pa'], high['dynamic_pressure_pa']))
            for _, _, low, high in sorted(intervals)[:4-len(positive)]:
                requests.append((1, first['dynamic_pressure_pa'], (low+high)/2, 'GROWTH_SUPPORT'))
        selected = {}
        for _, _, q, purpose in sorted(requests):
            if not any(np.isclose(q, old, rtol=1e-10) for old in levels):
                selected.setdefault(q, purpose)
            if len(selected) >= 8-result['coarse_extra_points']:
                break
        if not selected or result['coarse_extra_points'] >= 8:
            break
        qs = sorted(selected)
        rows = merge(rows, jobs.solve_many(qs, f'coarse_support_{iteration+1:02d}'))
        result['coarse_extra_points'] += len(qs)
        result['matching_extra_points'] += sum(selected[q] == 'IDENTITY' for q in qs)
        result['coarse_additions'] += [dict(q_pa=q, purpose=selected[q]) for q in qs]
    tracked, mapping, gaps, candidates = tracked_rows(rows)
    boundaries, seen = [], set()
    for candidate in candidates:
        identity = candidate['matched_branch_id']
        if identity in seen:
            continue
        seen.add(identity)
        low, high = candidate['lower'], candidate['upper']
        high['physical_check'] = jobs.physical(high)
        kind = classify_physical(high)
        ql, qh = low['dynamic_pressure_pa'], high['dynamic_pressure_pa']
        resolved = candidate['status'] == 'RESOLVED_BRACKET'
        elastic = identity in mapping and kind in ('ELASTIC', 'RIGID_ELASTIC_COUPLED')
        qe = ql+(qh-ql)*(-low['nastran_damping_g'])/(high['nastran_damping_g']-low['nastran_damping_g'])
        earlier = any(g['q_lower_pa'] < qh for g in gaps)
        boundaries.append(dict(status=('COARSE_CROSSING' if resolved else 'UNRESOLVED_CROSSING') if elastic
                else 'RIGID_CANDIDATE_NOT_REFINED', matched_branch_id=identity,
            source_mode_id=mapping.get(identity), physical_classification=kind,
            identity_status='RESOLVED' if resolved else 'UNRESOLVED',
            first_boundary_status='UNRESOLVED_EARLIER_ELASTIC_INTERVAL' if earlier else
                'RESOLVED' if resolved and elastic else 'NOT_CONFIRMED',
            q_lower_pa=ql, q_upper_pa=qh, q_estimate_pa=qe, bracket_relative_width=(qh-ql)/qe,
            lower_g=low['nastran_damping_g'], upper_g=high['nastran_damping_g'],
            lower_growth_s_inverse=low['eigenvalue_real'], upper_growth_s_inverse=high['eigenvalue_real'],
            final_case=high['source_case'], final_subcase=high['subcase'], native_op2=high['native_op2'],
            display_q_pa=qh, frequency_hz=high['frequency_hz'], velocity_m_s=high['velocity_m_s'],
            density_kg_m3=high['density_kg_m3'], altitude_m=None, native_damping_g=high['nastran_damping_g'],
            native_growth_s_inverse=high['eigenvalue_real'], P_RB=high['P_RB'], P_EL=high['P_EL'],
            estimate_type='INTERPOLATED_NOT_NATIVE', boundary_refinement_status='NOT_RUN'))
    modes, ranked = mode_table(tracked, mapping)
    approaches = frequency_approaches(tracked, mapping)
    initial_q = min(r['dynamic_pressure_pa'] for r in tracked)
    initial_kinds = set()
    growth_kinds = set()
    for row in tracked:
        if row['elastic_lineage'] and native.resolved_sign(row) == 1:
            row['physical_check'] = jobs.physical(row)
            kind = classify_physical(row)
            growth_kinds.add(kind)
            if row['dynamic_pressure_pa'] == initial_q:
                initial_kinds.add(kind)
    unresolved = bool(gaps) or any(b['status'].startswith('UNRESOLVED') for b in boundaries)
    def category(kind):
        if kind in initial_kinds:
            return 'LOWEST_POINT_ALREADY_UNSTABLE'
        if any(b['status'] == 'COARSE_CROSSING' and b['physical_classification'] == kind for b in boundaries):
            return 'COARSE_CROSSING_OBSERVED'
        if kind in growth_kinds:
            return 'GROWTH_OBSERVED_CROSSING_UNRESOLVED'
        return 'UNRESOLVED' if unresolved else 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE'
    states = dict(elastic_flutter_status=category('ELASTIC'), coupled_flutter_status=category('RIGID_ELASTIC_COUPLED'),
        elastic_lineage_count=len(mapping), elastic_lineage_coverage_status='PASS' if all(
            m['coverage_status'] == 'COMPLETE' for m in modes) else 'FAIL',
        unresolved_elastic_intervals=gaps, pressure_state_count=len({r['dynamic_pressure_pa'] for r in tracked}),
        positive_elastic_lineage_records=sum(r['elastic_lineage'] and native.resolved_sign(r) == 1 for r in tracked),
        positive_rigid_oscillatory_records=sum(not r['elastic_lineage'] and native.resolved_sign(r) == 1 for r in tracked),
        positive_real_root_records=sum(r['root_type'] == 'real' and r['eigenvalue_real'] > r['sigma_tolerance'] for r in tracked),
        scan_conclusion='UNRESOLVED' if unresolved else 'EVALUATED_COARSE_CURRENT_44_ELASTIC_MODES')
    return tracked, modes, ranked, approaches, boundaries, states


def analyse(rows, jobs, result):
    # All base states have already been solved before this continuation starts.
    for iteration in range(32):
        tracked, mapping, gaps, candidates = tracked_rows(rows)
        extra = sorted({(g['q_lower_pa']+g['q_upper_pa'])/2 for g in gaps if not any(np.isclose(
            r['dynamic_pressure_pa'], (g['q_lower_pa']+g['q_upper_pa'])/2, rtol=1e-10) for r in rows)})
        remaining = 32-result['matching_extra_points']
        if not extra or remaining <= 0:
            break
        extra = extra[:remaining]
        rows = merge(rows, jobs.solve_many(extra, f'matching_{iteration+1:02d}'))
        result['matching_extra_points'] += len(extra)
    tracked, mapping, gaps, candidates = tracked_rows(rows)
    approaches = frequency_approaches(tracked, mapping)
    extra = sorted({r['inspection_q_pa'] for r in approaches if r['inspection_q_pa'] is not None
        and not any(np.isclose(s['dynamic_pressure_pa'], r['inspection_q_pa'], rtol=1e-10) for s in rows)})
    extra = extra[:32-result['matching_extra_points']]
    if extra:
        rows = merge(rows, jobs.solve_many(extra, 'frequency_approach'))
        result['matching_extra_points'] += len(extra)
        result['frequency_approach_extra_points'] += len(extra)
        tracked, mapping, gaps, candidates = tracked_rows(rows)
    grids, seen = {}, set()
    for candidate in candidates:
        identity = candidate['matched_branch_id']
        if identity in seen:
            continue
        seen.add(identity)
        if identity not in mapping or candidate['status'] != 'RESOLVED_BRACKET':
            continue
        low, high = candidate['lower']['dynamic_pressure_pa'], candidate['upper']['dynamic_pressure_pa']
        divisions = int(np.ceil((high-low)/(.01*low)))
        if 2 <= divisions <= 17:
            values = [float(q) for q in np.linspace(low, high, divisions+1)[1:-1]
                if not any(np.isclose(r['dynamic_pressure_pa'], q, rtol=1e-10) for r in rows)]
            if values:
                grids[identity] = dict(low=low, high=high, values=values)
    extra = sorted({q for grid in grids.values() for q in grid['values']})
    for start in range(0, len(extra), 16):
        batch = extra[start:start+16]
        rows = merge(rows, jobs.solve_many(batch, f'refinement_grid_{start//16+1:02d}'))
        result['refinement_grid_points'] = result.get('refinement_grid_points', 0)+len(batch)
    if extra:
        tracked, mapping, gaps, candidates = tracked_rows(rows)
    # Hold these roots separately until their candidate is evaluated. Inserting
    # a near-neutral estimate first could change the next interpolation bracket.
    estimates, seen = [], set()
    for candidate in candidates:
        identity = candidate['matched_branch_id']
        if identity in seen:
            continue
        seen.add(identity)
        if identity not in mapping or candidate['status'] != 'RESOLVED_BRACKET':
            continue
        low, high = candidate['lower'], candidate['upper']
        ql, qh = low['dynamic_pressure_pa'], high['dynamic_pressure_pa']
        qe = ql+(qh-ql)*(-low['nastran_damping_g'])/(high['nastran_damping_g']-low['nastran_damping_g'])
        if (qh-ql)/qe <= .01:
            estimates.append(qe)
    estimates = sorted(set(estimates))
    critical_rows = []
    for start in range(0, len(estimates), 16):
        batch = estimates[start:start+16]
        critical_rows = merge(critical_rows, jobs.solve_many(batch, f'critical_estimates_{start//16+1:02d}'))
        result['critical_estimate_points'] = result.get('critical_estimate_points', 0)+len(batch)
    def solve_point(q, prefix):
        for existing in (critical_rows, rows):
            found = [r for r in existing if np.isclose(r['dynamic_pressure_pa'], q, rtol=1e-10)]
            if found:
                return found
        return jobs.solve_many([q], prefix+'_q_'+f'{q:.9f}'.replace('.', 'p'))
    boundaries, inspected = [], set()
    for candidate in candidates:
        identity = candidate['matched_branch_id']
        if identity in inspected:
            continue
        inspected.add(identity)
        if identity not in mapping:
            high = candidate['upper']
            high['physical_check'] = jobs.physical(high)
            boundaries.append(dict(status='RIGID_CANDIDATE_NOT_REFINED', matched_branch_id=identity,
                q_lower_pa=candidate['lower']['dynamic_pressure_pa'], q_upper_pa=high['dynamic_pressure_pa'],
                physical_classification=classify_physical(high), first_boundary_status='NOT_AN_ELASTIC_BOUNDARY'))
            continue
        try:
            low, high = candidate['lower']['dynamic_pressure_pa'], candidate['upper']['dynamic_pressure_pa']
            if identity in grids:
                low, high = grids[identity]['low'], grids[identity]['high']
            if candidate['status'] == 'RESOLVED_BRACKET':
                # A preceding candidate may already have supplied native roots in
                # this interval. Use its narrower bracket before requesting more.
                _, _, gaps, updated = tracked_rows(rows)
                brackets = [c for c in updated if c['matched_branch_id'] == identity
                    and c['status'] == 'RESOLVED_BRACKET' and
                    low <= c['lower']['dynamic_pressure_pa'] < c['upper']['dynamic_pressure_pa'] <= high]
                native.require(len(brackets) == 1, 'Existing native points lack a unique continuous crossing.')
                candidate = brackets[0]
                low, high = candidate['lower']['dynamic_pressure_pa'], candidate['upper']['dynamic_pressure_pa']
            record, added = continuation.refine(candidate, solve_point, jobs.physical)
            rows = merge(rows, added)
            record['matched_branch_id'] = identity
            record['source_mode_id'] = mapping[identity]
            if identity in grids:
                grid = grids[identity]
                record.update(refinement_method='BATCH_NATIVE_GRID_THEN_CRITICAL_ESTIMATE',
                    coarse_q_lower_pa=grid['low'], coarse_q_upper_pa=grid['high'],
                    refinement_grid_q_pa=grid['values'])
            earlier = any(g['q_lower_pa'] < record.get('q_upper_pa', float('inf')) for g in gaps)
            record['first_boundary_status'] = ('UNRESOLVED_EARLIER_ELASTIC_INTERVAL' if earlier else
                'RESOLVED' if record['status'] == 'BRACKETED' else 'UNRESOLVED')
            if record.get('native_op2'):
                estimate = next(r for r in added if np.isclose(r['dynamic_pressure_pa'],
                    record['q_estimate_pa'], rtol=1e-10) and r.get('representative', True)
                    and r['native_op2'] == record['native_op2'])
                record['final_subcase'] = estimate['subcase']
        except ValueError as error:
            record = dict(status='UNRESOLVED_CRITICAL_IDENTITY', error=str(error),
                matched_branch_id=identity, source_mode_id=mapping[identity], first_boundary_status='UNRESOLVED',
                q_lower_pa=candidate['lower']['dynamic_pressure_pa'], q_upper_pa=candidate['upper']['dynamic_pressure_pa'])
        boundaries.append(record)
    tracked, mapping, gaps, _ = tracked_rows(rows)
    modes, ranked = mode_table(tracked, mapping)
    approaches = frequency_approaches(tracked, mapping)
    initial_q = min(r['dynamic_pressure_pa'] for r in tracked)
    unstable_initial = [r for r in tracked if r['dynamic_pressure_pa'] == initial_q
        and r['elastic_lineage'] and native.resolved_sign(r) == 1]
    initial_kinds = set()
    for row in unstable_initial:
        row['physical_check'] = jobs.physical(row)
        initial_kinds.add(classify_physical(row))
    accepted = [b for b in boundaries if b['status'] == 'BRACKETED']
    unresolved = bool(gaps) or any(b['status'].startswith('UNRESOLVED') and b.get('source_mode_id')
        for b in boundaries) or any(m['coverage_status'] != 'COMPLETE' for m in modes)
    def category(kind):
        if kind in initial_kinds:
            return 'LOWEST_POINT_ALREADY_UNSTABLE'
        found = [b for b in accepted if b.get('physical_classification') == kind]
        if found:
            return 'BRACKETED' if any(b['first_boundary_status'] == 'RESOLVED' for b in found) else 'BRACKETED_FIRST_BOUNDARY_UNRESOLVED'
        return 'UNRESOLVED' if unresolved else 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE'
    states = dict(elastic_flutter_status=category('ELASTIC'), coupled_flutter_status=category('RIGID_ELASTIC_COUPLED'),
        elastic_lineage_count=len(mapping), elastic_lineage_coverage_status='PASS' if all(
            m['coverage_status'] == 'COMPLETE' for m in modes) else 'FAIL',
        unresolved_elastic_intervals=gaps, pressure_state_count=len({r['dynamic_pressure_pa'] for r in tracked}),
        positive_elastic_lineage_records=sum(r['elastic_lineage'] and native.resolved_sign(r) == 1 for r in tracked),
        positive_rigid_oscillatory_records=sum(not r['elastic_lineage'] and native.resolved_sign(r) == 1 for r in tracked),
        positive_real_root_records=sum(r['root_type'] == 'real' and
            r['eigenvalue_real'] > r['sigma_tolerance'] for r in tracked),
        significant_frequency_approach_pairs=sum(a['approach_flag'] == 'APPROACH_REQUIRES_INSPECTION' for a in approaches),
        scan_conclusion='UNRESOLVED' if unresolved else 'EVALUATED_CURRENT_44_ELASTIC_MODES')
    return tracked, modes, ranked, approaches, boundaries, states
