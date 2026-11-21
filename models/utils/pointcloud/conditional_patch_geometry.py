"""Exact small-patch occupancy compilation, without codec or learned scores."""
from itertools import product

UNIT_NEIGHBORS = tuple(product((-1, 0, 1), repeat=3))


def compile_patch(before, after):
    """Decompose a final set into unit-distance Adjust, Prune and Add.

    Matching is only an execution encoding; it never chooses the occupancy.
    Every changed point is charged and nonlocal moves remain Prune+Add.
    """
    old, new = set(map(tuple, before)), set(map(tuple, after))
    removed, added = sorted(old - new), sorted(new - old)
    # The joint actor executes single transactions even within a large
    # reference patch. Avoid enumerating 27 neighbours for their exact match.
    if len(removed) <= 1 and len(added) <= 1:
        if removed and added and max(abs(a-b) for a,b in zip(removed[0],added[0])) <= 1:
            return dict(Add=[], Prune=[], Adjust=[(removed[0],added[0])])
        return dict(Add=added, Prune=removed, Adjust=[])
    moves = []
    remaining = set(added)
    pruned = []
    for source in removed:
        targets = [tuple(a + b for a, b in zip(source, offset)) for offset in UNIT_NEIGHBORS]
        targets = [p for p in targets if p in remaining]
        if targets:
            target = min(targets, key=lambda p: (sum((a - b) ** 2 for a, b in zip(p, source)), p))
            moves.append((source, target))
            remaining.remove(target)
        else:
            pruned.append(source)
    return dict(Add=sorted(remaining), Prune=pruned, Adjust=moves)


def apply_compiled(occupied, plan, limits, used):
    """Atomic legality/budget check. No partial, conflicting patch is applied."""
    remove = set(plan["Prune"]) | {a for a, b in plan["Adjust"]}
    add = set(plan["Add"]) | {b for a, b in plan["Adjust"]}
    if not remove <= occupied or any(p in occupied and p not in remove for p in add):
        return False
    if any(used[op] + len(plan[op]) > limits[op] for op in limits):
        return False
    if any(max(abs(a - b) for a, b in zip(s, t)) > 1 for s, t in plan["Adjust"]):
        raise ValueError("Nonlocal Adjust")
    occupied.difference_update(remove)
    occupied.update(add)
    for op in used:
        used[op] += len(plan[op])
    return True
