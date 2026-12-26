"""Realize the original atomic edit sequence with a compact occupancy array."""

import numpy as np

from experiments.route9.array_ops import unique_rows


def compose(original, candidates, strength=1., families=("Add", "Prune", "Adjust")):
    if strength != 1.:
        raise ValueError("The inherited Forward uses complete atomic edits")
    rows = np.asarray(original, np.int64)
    selected = [(i,c) for i,c in enumerate(candidates) if c["operation"] in families]
    blocks = [rows]
    lengths = []
    for _, candidate in selected:
        remove = np.asarray(candidate["remove_coords"], np.int64).reshape(-1, 3)
        add = np.asarray(candidate["add_coords"], np.int64).reshape(-1, 3)
        blocks.extend((remove, add))
        lengths.append((len(remove), len(add)))
    coords, inverse = unique_rows(np.concatenate(blocks), return_inverse=True)
    occupied = np.zeros(len(coords), dtype=bool)
    occupied[inverse[:len(rows)]] = True
    offset = len(rows)
    counts = dict.fromkeys(("Add", "Prune", "Adjust"), 0)
    accepted, rejected = [], []
    for (index, candidate), (nr, na) in zip(selected, lengths):
        remove = np.unique(inverse[offset:offset+nr])
        add = np.unique(inverse[offset+nr:offset+nr+na])
        offset += nr+na
        operation = candidate["operation"]
        if not occupied[remove].all() or occupied[np.setdiff1d(add, remove)].any():
            rejected.append(index)
            continue
        if operation == "Adjust":
            if len(remove) != 1 or len(add) != 1:
                raise ValueError("Unexpected non-atomic Adjust")
            distance = np.abs(coords[add[0]]-coords[remove[0]]).max()
            if not 0 < distance <= 1:
                raise ValueError("Adjust exceeds the inherited one-voxel bound")
        elif (operation == "Add" and len(remove)) or (operation == "Prune" and len(add)):
            raise ValueError("The operation does not match its atomic edit")
        occupied[remove] = False
        occupied[add] = True
        counts[operation] += max(len(remove), len(add))
        accepted.append(index)
    return coords[occupied], dict(
        counts=counts, accepted_indices=accepted, dependency_rejections=rejected,
        requested_candidate_counts={op:sum(c["operation"]==op for c in candidates)
                                    for op in families},
        candidates=len(candidates))
