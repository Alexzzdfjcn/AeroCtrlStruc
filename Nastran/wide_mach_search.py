"""Continue branches in dynamic pressure, including isothermal equal-speed states."""

import numpy as np

from Nastran import current_flutter as native
from Nastran.altitude_flutter import classify_physical
from Nastran.flutter_diagnostics import complex_mac


def merge_pressure(rows, new):
    levels = {r['dynamic_pressure_pa'] for r in new}
    return [r for r in rows if not any(np.isclose(r['dynamic_pressure_pa'], q,
        rtol=1e-10, atol=1e-8) for q in levels)]+new


def tracking(rows):
    # Reuse the established matching/rounding policy with q as its continuation
    # coordinate. Physical speed can repeat, or decrease, along US1976 layers.
    encoded = [dict(r, physical_velocity_m_s=r['velocity_m_s'], velocity_m_s=r['dynamic_pressure_pa']) for r in rows]
    tracked, _ = native.track_speeds(encoded)
    candidates = native.crossing_brackets(tracked)
    levels = sorted({r['dynamic_pressure_pa'] for r in tracked})
    ambiguous = set()
    for row in tracked:
        if row['root_type'] != 'oscillatory' or row.get('match_unique', False):
            continue
        # A stable near-repeated subspace is usable for an envelope, although it
        # never certifies an individual critical identity. Keep other gaps open.
        suspect = row['match_type'].startswith('UNMATCHED') or native.resolved_sign(row) == 1
        i = levels.index(row['dynamic_pressure_pa'])
        if suspect and i:
            ambiguous.add((levels[i-1], levels[i]))
    for candidate in candidates:
        candidate['q_estimate_pa'] = candidate.pop('velocity_m_s')
        if candidate['status'] != 'RESOLVED_BRACKET':
            ambiguous.add((candidate['lower']['dynamic_pressure_pa'], candidate['upper']['dynamic_pressure_pa']))
    for row in tracked:
        row['velocity_m_s'] = row.pop('physical_velocity_m_s')
    return tracked, sorted(ambiguous), candidates


def associate(rows, anchor):
    scores = sorted([(complex_mac(anchor['coefficients'], r['coefficients']), r) for r in rows
        if r.get('representative', True) and r['coefficients'] is not None], key=lambda pair: pair[0], reverse=True)
    native.require(scores and scores[0][0] >= .8 and
        (len(scores) == 1 or scores[0][0]-scores[1][0] >= .02), 'Critical branch identity is unresolved.')
    native.require(scores[0][1]['root_type'] == 'oscillatory', 'Oscillatory candidate became a real root.')
    return scores[0][1]


def refine(candidate, solve, physical):
    low, high = candidate['lower'], candidate['upper']
    history, added = [], []
    if candidate['status'] != 'RESOLVED_BRACKET':
        return dict(status='UNRESOLVED_CROSSING', q_lower_pa=low['dynamic_pressure_pa'],
            q_upper_pa=high['dynamic_pressure_pa']), added
    for iteration in range(17):
        ql, qh = low['dynamic_pressure_pa'], high['dynamic_pressure_pa']
        qe = ql+(qh-ql)*(-low['nastran_damping_g'])/(high['nastran_damping_g']-low['nastran_damping_g'])
        history.append(dict(iteration=iteration, q_lower_pa=ql, q_upper_pa=qh, q_estimate_pa=qe,
            lower_g=low['nastran_damping_g'], upper_g=high['nastran_damping_g'],
            lower_growth_s_inverse=low['eigenvalue_real'], upper_growth_s_inverse=high['eigenvalue_real']))
        if (qh-ql)/qe <= .01:
            found = solve(qe, 'critical')
            added = merge_pressure(added, found)
            root = associate(found, low)
            check = physical(root)
            root['physical_check'] = check
            kind = classify_physical(root)
            slope = (high['nastran_damping_g']-low['nastran_damping_g'])/(qh-ql)
            native.require(abs(root['nastran_damping_g']) <= root['g_tolerance']+abs(slope)*(qh-ql)/2,
                'Critical native root disagrees with its bracket.')
            return dict(status='BRACKETED' if kind != 'UNRESOLVED_NEAR_RIGID' else kind,
                mach=root['mach'], matched_branch_id=candidate['matched_branch_id'],
                q_lower_pa=ql, q_upper_pa=qh, q_estimate_pa=qe, bracket_relative_width=(qh-ql)/qe,
                lower_g=low['nastran_damping_g'], upper_g=high['nastran_damping_g'],
                lower_growth_s_inverse=low['eigenvalue_real'], upper_growth_s_inverse=high['eigenvalue_real'],
                velocity_m_s=root['velocity_m_s'], density_kg_m3=root['density_kg_m3'],
                altitude_m=root.get('altitude_m'), frequency_hz=root['frequency_hz'],
                native_damping_g=root['nastran_damping_g'], native_growth_s_inverse=root['eigenvalue_real'],
                P_RB=root['P_RB'], P_EL=root['P_EL'], physical_classification=kind,
                physical_check=check, dominant_mode=root['dominant_mode'], second_mode=root['second_mode'],
                final_case=root['source_case'], native_op2=root['native_op2'], history=history), added
        if iteration == 16:
            break
        found = solve((ql+qh)/2, 'refine')
        added = merge_pressure(added, found)
        middle = associate(found, low)
        sign = native.resolved_sign(middle)
        if sign == -1:
            low = middle
        elif sign == 1:
            high = middle
        else:
            previous = (ql, qh)
            for q in ((3*ql+qh)/4, (ql+3*qh)/4):
                found = solve(q, 'neutral')
                added = merge_pressure(added, found)
                root = associate(found, low)
                sign = native.resolved_sign(root)
                if sign == -1 and root['dynamic_pressure_pa'] > low['dynamic_pressure_pa']:
                    low = root
                elif sign == 1 and root['dynamic_pressure_pa'] < high['dynamic_pressure_pa']:
                    high = root
            if previous == (low['dynamic_pressure_pa'], high['dynamic_pressure_pa']):
                return dict(status='UNRESOLVED_NEAR_NEUTRAL', history=history), added
    return dict(status='UNRESOLVED_REFINEMENT_LIMIT', history=history), added


def search_mach(rows, solve, physical, budget):
    while True:
        tracked, unresolved, candidates = tracking(rows)
        mids = sorted({(a+b)/2 for a, b in unresolved if not any(np.isclose(
            r['dynamic_pressure_pa'], (a+b)/2, rtol=1e-10) for r in rows)})
        if not mids or budget['matching_extra_points'] >= 32:
            break
        for q in mids[:32-budget['matching_extra_points']]:
            rows = merge_pressure(rows, solve(q, 'matching'))
            budget['matching_extra_points'] += 1
    boundaries, inspected = [], set()
    for candidate in candidates:
        identity = candidate['matched_branch_id']
        if identity in inspected:
            continue
        inspected.add(identity)
        try:
            record, added = refine(candidate, solve, physical)
            rows = merge_pressure(rows, added)
            if any(a < record.get('q_upper_pa', float('inf')) for a, b in unresolved):
                record.update(first_boundary_status='UNRESOLVED_EARLIER_INTERVAL')
            else:
                record.update(first_boundary_status='RESOLVED' if record['status'] == 'BRACKETED' else 'UNRESOLVED')
        except ValueError as error:
            record = dict(status='UNRESOLVED_CRITICAL_IDENTITY', error=str(error),
                q_lower_pa=candidate['lower']['dynamic_pressure_pa'], q_upper_pa=candidate['upper']['dynamic_pressure_pa'],
                first_boundary_status='UNRESOLVED')
        boundaries.append(record)
    tracked, gaps, _ = tracking(rows)
    return tracked, boundaries, sorted(set(unresolved+gaps))


def envelope(mach, rows, boundaries, unresolved, planned):
    levels = sorted({r['dynamic_pressure_pa'] for r in rows})
    maximum = [r for r in rows if r['dynamic_pressure_pa'] == levels[-1]]
    elastic = [r for r in maximum if r['root_type'] == 'oscillatory' and r['root_class'] == 'ELASTIC_COMPLEX']
    worst = max(elastic, key=lambda r: r['nastran_damping_g']) if elastic else None
    initial = [r for r in rows if r['dynamic_pressure_pa'] == levels[0] and r['root_type'] == 'oscillatory']
    accepted = [r for r in boundaries if r['status'] == 'BRACKETED' and r['first_boundary_status'] == 'RESOLVED']
    eb = [r for r in accepted if r['physical_classification'] in ('ELASTIC', 'RIGID_ELASTIC_COUPLED')]
    rb = [r for r in accepted if r['physical_classification'] == 'RIGID_DOMINATED_OSCILLATION_WITH_ELASTIC_RESPONSE']
    positive_initial_elastic = any(native.resolved_sign(r) == 1 and r['root_class'] == 'ELASTIC_COMPLEX' for r in initial)
    positive_initial_rigid = any(native.resolved_sign(r) == 1 and r['root_class'] == 'RIGID_COMPLEX' for r in initial)
    frequencies = sorted(r['frequency_hz'] for r in elastic)
    gaps = [(b-a)/max(a, b, 1e-30) for a, b in zip(frequencies, frequencies[1:])]
    status = ('LOWEST_POINT_ALREADY_UNSTABLE' if positive_initial_elastic else
        'BRACKETED' if eb else 'UNRESOLVED' if unresolved or any(r['status'].startswith('UNRESOLVED') for r in boundaries)
        else 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE')
    return dict(mach=mach, aerodynamic_method='DLM' if mach < 1 else 'ZONA51', scan_status='PASS',
        elastic_status=status, rigid_oscillation_status='LOWEST_POINT_ALREADY_UNSTABLE' if positive_initial_rigid
            else 'BRACKETED' if rb else 'UNRESOLVED' if unresolved else 'NO_CROSSING_DETECTED_IN_SEARCH_RANGE',
        q_min_pa=levels[0], q_max_pa=levels[-1], physical_state_count=len(levels),
        design_q_reachable=planned[0]['design_q_reachable'],
        q_f_elastic_pa=None if positive_initial_elastic else min((r['q_estimate_pa'] for r in eb), default=None),
        q_rigid_osc_pa=None if positive_initial_rigid else min((r['q_estimate_pa'] for r in rb), default=None),
        max_tested_q_g=worst['nastran_damping_g'] if worst else None,
        max_tested_q_frequency_hz=worst['frequency_hz'] if worst else None,
        minimum_relative_elastic_frequency_gap=min(gaps, default=None),
        positive_real_root_records=sum(r['root_type'] == 'real' and r['eigenvalue_real'] > r['sigma_tolerance'] for r in rows),
        positive_oscillatory_records=sum(native.resolved_sign(r) == 1 for r in rows),
        unresolved_intervals=len(unresolved), stability_scope='CURRENT_44_ELASTIC_MODES_UNDEFORMED_LINEAR_MODEL')


def select_anchors(envelopes, roots, boundaries):
    groups = [('SUBSONIC', [.6, .8]), ('NEAR_SONIC_LINEAR', [.9, .95]),
        ('SUPERSONIC', [1.2, 1.5, 2., 2.5, 3., 4., 5., 6.]), ('HYPERSONIC_COLD_LINEAR', [8., 10., 12.])]
    anchors = []
    for label, machs in groups:
        group = [e for e in envelopes if e['mach'] in machs and e['scan_status'] == 'PASS']
        if len(group) != len(machs):
            anchors.append(dict(group=label, status='UNRESOLVED_INCOMPLETE_GROUP', mach=None))
            continue
        criticals = [b for b in boundaries if b.get('mach') in machs and b['status'] == 'BRACKETED'
            and b.get('first_boundary_status') == 'RESOLVED' and
            b['physical_classification'] in ('ELASTIC', 'RIGID_ELASTIC_COUPLED')]
        if criticals:
            best = min(criticals, key=lambda b: b['q_estimate_pa'])
            anchors.append(dict(group=label, status='SELECTED_NATIVE_BOUNDARY', mach=best['mach'],
                dynamic_pressure_pa=best['q_estimate_pa'], final_case=best['final_case']))
            continue
        shared = set.intersection(*[{r['dynamic_pressure_pa'] for r in roots if r['mach'] == m}
            for m in machs])
        common_q = max(shared) if shared else None
        if common_q is None:
            anchors.append(dict(group=label, status='UNRESOLVED_MISSING_COMMON_Q', mach=None))
            continue
        # Highest actually shared native q; do not invent interpolated damping or
        # extra unbudgeted jobs to reach a group's different sea-level endpoints.
        choices = [r for r in roots if r['mach'] in machs and np.isclose(r['dynamic_pressure_pa'], common_q,
            rtol=1e-10) and r['root_type'] == 'oscillatory' and r['root_class'] == 'ELASTIC_COMPLEX']
        represented = {r['mach'] for r in choices}
        if represented != set(machs):
            anchors.append(dict(group=label, status='UNRESOLVED_MISSING_COMMON_Q', mach=None,
                comparison_q_pa=common_q))
            continue
        best = max(choices, key=lambda r: (r['nastran_damping_g'], -r['mach']))
        anchors.append(dict(group=label, status='SELECTED_WORST_ELASTIC_AT_COMMON_Q', mach=best['mach'],
            dynamic_pressure_pa=common_q, damping_g=best['nastran_damping_g'],
            frequency_hz=best['frequency_hz'], final_case=best['source_case'],
            boundary_status=next(e['elastic_status'] for e in group if e['mach'] == best['mach'])))
    return anchors
