"""Root clamp equations and MSC-compatible RBE3 UM serialization."""

from collections import defaultdict

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linear_sum_assignment

from Nastran.beam_shell_connections import rigid_patch_matrix
from Nastran.pynastran_adapter import write_bulk_include


def rigid_nodes(card):
    if card.type != 'RBE3':
        raise ValueError(f'Unsupported connection card {card.type}.')
    return {card.refgrid, *[n for group in card.Gijs for n in group], *card.Gmi}


def dependent_dofs(card):
    if card.Gmi:
        return {(n, int(c)) for n, cs in zip(card.Gmi, card.Cmi) for c in str(cs)}
    return {(card.refgrid, int(c)) for c in card.refc}


def rbe3_interpolation(model, card):
    if card.Gmi or any(str(c) != '123' for c in card.comps):
        raise ValueError(f'Unsupported source interpolation for root UM preparation: {card.eid}')
    ids = list(dict.fromkeys(n for group in card.Gijs for n in group))
    design, scale = rigid_patch_matrix([model.nodes[n].xyz for n in ids],
                                       np.asarray(model.nodes[card.refgrid].xyz))
    weights = {n: float(w) for w, group in zip(card.weights, card.Gijs) for n in group}
    weight = np.repeat([np.sqrt(weights[n]) for n in ids], 3)
    weighted = design*weight[:, None]
    if np.linalg.matrix_rank(weighted, tol=1e-9) != 6:
        raise ValueError(f'Rank deficient root support RBE3 {card.eid}.')
    mapping = np.linalg.pinv(weighted)*weight
    mapping[3:] /= scale
    return ids, mapping


def prepare_clamp(model, clamp_nodes):
    """Choose the coupled m-set globally; retain every interpolation equation."""
    requested = {(n, c) for n in clamp_nodes for c in range(1, 7)}
    occupied = {d for card in model.rigid_elements.values() for d in dependent_dofs(card)}
    cards = [e for e in model.rigid_elements.values() if dependent_dofs(e).intersection(requested)]
    matrices = {e.eid: rbe3_interpolation(model, e) for e in cards}
    base_fixed = requested-occupied
    variables = sorted({(n, c) for ids, _ in matrices.values() for n in ids
                        for c in (1, 2, 3)}-base_fixed)
    index = {d: i for i, d in enumerate(variables)}
    rows, labels = [], []
    for e in cards:
        ids, mapping = matrices[e.eid]
        for c in e.refc:
            if (e.refgrid, int(c)) not in requested:
                continue
            row = np.zeros(len(variables))
            for j, n in enumerate(ids):
                for k in (1, 2, 3):
                    if (n, k) in index:
                        row[index[n, k]] = mapping[int(c)-1, 3*j+k-1]
            rows.append(row); labels.append((e.refgrid, int(c)))
    implied = set()
    if rows:
        matrix = np.array(rows)
        normalized = matrix/np.maximum(np.linalg.norm(matrix, axis=1)[:, None], 1e-30)
        rank = np.linalg.matrix_rank(normalized, tol=1e-9)
        _, _, pivot = qr(normalized.T, mode='economic', pivoting=True)
        implied = {labels[i] for i in pivot[rank:]}
    fixed = requested-implied
    reassigned, condition = [], 1.
    if cards:
        old = {d for e in cards for d in dependent_dofs(e)}
        pool = sorted(({(e.refgrid, int(c)) for e in cards for c in e.refc} |
            {(n, c) for ids, _ in matrices.values() for n in ids for c in (1, 2, 3)})
            -fixed-(occupied-old))
        index = {d: i for i, d in enumerate(pool)}
        equations = []
        for e in cards:
            ids, mapping = matrices[e.eid]
            for c in e.refc:
                row = np.zeros(len(pool))
                if (e.refgrid, int(c)) in index:
                    row[index[e.refgrid, int(c)]] = 1.
                for j, n in enumerate(ids):
                    for k in (1, 2, 3):
                        if (n, k) in index:
                            row[index[n, k]] -= mapping[int(c)-1, 3*j+k-1]
                equations.append(row)
        matrix = np.array(equations)
        normalized = matrix/np.maximum(np.linalg.norm(matrix, axis=1)[:, None], 1e-30)
        if np.linalg.matrix_rank(normalized, tol=1e-9) != len(equations):
            raise ValueError('The root clamp interpolation equations are not independent.')
        _, _, pivot = qr(normalized, mode='economic', pivoting=True)
        selected = pivot[:len(equations)]
        coupled = normalized[:, selected]
        condition = float(np.linalg.cond(coupled))
        _, assignment = linear_sum_assignment(np.where(abs(coupled) > 1e-10,
            -np.log(np.maximum(abs(coupled), 1e-10)), 1e9))
        offset = 0
        for e in cards:
            count = len(e.refc)
            cols = assignment[offset:offset+count]
            if np.linalg.matrix_rank(coupled[offset:offset+count, cols], tol=1e-9) != count:
                raise ValueError(f'RBE3 {e.eid}: the globally selected UM block is singular.')
            chosen = [pool[selected[i]] for i in cols]
            groups = defaultdict(list)
            for n, c in chosen:
                groups[n].append(c)
            e.Gmi = list(groups)
            e.Cmi = [''.join(map(str, sorted(groups[n]))) for n in e.Gmi]
            reassigned.append(e.eid)
            offset += count
    for c in range(1, 7):
        ids = [n for n in clamp_nodes if (n, c) in fixed]
        if ids:
            model.add_spc1(1, str(c), ids)
    seen = set()
    for e in model.rigid_elements.values():
        dofs = dependent_dofs(e)
        if seen.intersection(dofs) or fixed.intersection(dofs):
            raise ValueError(f'Duplicate or SPC-conflicting m-set on RBE3 {e.eid}.')
        seen.update(dofs)
    return dict(clamp_nodes=list(clamp_nodes), um_reassigned=reassigned,
        implied_clamp_dofs=len(implied), fixed_dofs=len(fixed), coupled_mset_condition=condition)


def write_structure(model, path):
    """Write MSC UM rows with three complete GRID/component pairs per row."""
    from pyNastran.bdf.field_writer_16 import print_card_16
    um = {eid: e for eid, e in model.rigid_elements.items() if e.Gmi}
    suffix = []
    for e in um.values():
        raw = e.raw_fields()
        fields = raw[:raw.index('UM')]
        pairs = list(zip(e.Gmi, e.Cmi))
        for start in range(0, len(pairs), 3):
            row = ['UM' if start == 0 else None]
            for n, c in pairs[start:start+3]:
                row.extend([n, c])
            fields.extend(row+[None]*(8-len(row)))
        suffix.append(print_card_16(fields))
    try:
        for eid in um:
            del model.rigid_elements[eid]
        write_bulk_include(model, path, size=16, suffix_lines=suffix)
    finally:
        model.rigid_elements.update(um)
