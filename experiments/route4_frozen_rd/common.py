"""Pure coordinate and atomic-plan contracts for frozen Route-4 experiments."""
import math
import numpy as np


def grid(points, voxel, phase):
    points = np.asarray(points, dtype=np.float64)
    origin = np.asarray(phase, dtype=float) * float(voxel) / 2.
    q = np.rint((points - origin) / float(voxel)).astype(np.int64)
    _, index = np.unique(q, axis=0, return_index=True)
    return q[np.sort(index)], origin


def canonical(points):
    rows = np.asarray(points, dtype=np.float64)
    if not len(rows):
        return rows.reshape(0, 3)
    # Same lexicographic unique rows as np.unique(axis=0), avoiding its slow
    # structured-record comparison for million-point immutable cache keys.
    ordered = rows[np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))]
    first = np.r_[True, np.any(ordered[1:] != ordered[:-1], axis=1)]
    return ordered[first]


def compose(original, candidates, strength=1., families=('Add', 'Prune', 'Adjust'), omit=()):
    """Preserve each family's original priority prefix and atomic dependencies.

    A candidate's removals/additions are indivisible. Missing dependencies reject
    that candidate; neither random thinning nor silent extra editing is used.
    """
    if not 0 <= strength <= 1:
        raise ValueError('strength must be in [0,1]')
    original = np.asarray(original, dtype=np.int64)
    base = set(map(tuple, original.tolist()))
    occupied = set(base)
    totals = {op: sum(c['operation'] == op for c in candidates) for op in families}
    quotas = {op: int(math.floor(n * strength + 1e-9)) for op, n in totals.items()}
    seen = dict.fromkeys(families, 0)
    counts = dict.fromkeys(('Add', 'Prune', 'Adjust'), 0)
    accepted, rejected = [], []
    for index, c in enumerate(candidates):
        op = c['operation']
        if op not in families:
            continue
        seen[op] += 1
        if seen[op] > quotas[op] or index in omit:
            continue
        remove = {tuple(map(int, p)) for p in c['remove_coords']}
        add = {tuple(map(int, p)) for p in c['add_coords']}
        if not remove.issubset(occupied) or any(p in occupied and p not in remove for p in add):
            rejected.append(index)
            continue
        if op == 'Adjust':
            # The legacy plans use atomic one-source/one-target moves.
            if len(remove) != 1 or len(add) != 1:
                raise ValueError('Unexpected non-atomic Adjust; do not invent a matching')
            delta = np.array(next(iter(add))) - np.array(next(iter(remove)))
            if not 0 < abs(delta).max() <= 1:
                raise ValueError('Adjust violates existing one-voxel-per-axis bound')
        elif op == 'Add' and remove or op == 'Prune' and add:
            raise ValueError('Operation does not match atomic edit family')
        occupied.difference_update(remove)
        occupied.update(add)
        counts[op] += max(len(remove), len(add))
        accepted.append(index)
    return np.asarray(sorted(occupied), dtype=np.int64), dict(
        counts=counts, accepted_indices=accepted, dependency_rejections=rejected,
        requested_candidate_counts=quotas, candidates=len(candidates))
