"""同一X0費用で階層・移送先・編集量を変える合法な候補。"""

from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows
from experiments.route9_cascade.propose import paired
from experiments.route9_patch_rd.patch import Move, Patches, apply
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

CHILDREN = np.asarray(list(product(range(2), repeat=3)), dtype=np.int64)


def pool(points, root, context, origin, seed):
    """親の単一X2子を入口にし、近隣の受け皿を同じ移送元から構築する。"""
    p = Patches(points, root, *context, origin)
    keys, counts = p.cells.keys, p.cells.counts
    half = unique_rows(points // 2)
    have = RowIndex(half)
    source_pos = keys * 4.0 + 1.5
    xyz = p.root.xyz
    root_tree = cKDTree(xyz)
    tree = cKDTree(keys)
    absent = (p.parents.keys[:, None, :] * 2 + CHILDREN).reshape(-1, 3)
    absent = absent[p.cells.index.find(absent) < 0]
    # 元のRootにも支持がない空きX2を初期探索から除く。
    absent = absent[p.root.index.find(absent) >= 0]
    open_tree = cKDTree(absent) if len(absent) else None
    rng = np.random.default_rng(seed)
    lo, hi = p.box
    move_by_level = {}
    for level in (3, 4, 5, 6):
        scale = 2 ** (level - 2)
        _, ids, masses = unique_rows(
            keys // scale, return_inverse=True, return_counts=True
        )
        sources = np.flatnonzero((masses[ids] == 1) & (counts <= 8))
        if not len(sources):
            continue
        # 少数点の親だけに固定せず、軽い側とサンプル側の両方を残す。
        ordered = sources[np.argsort(counts[sources], kind="stable")]
        sources = np.unique(np.r_[ordered[:36], rng.permutation(ordered)[:76]])
        candidates_by_family = {"merge": [], "restore": []}
        for i in sources:
            src = keys[i]
            removed = p.cells[i]
            if np.any((removed == lo) | (removed == hi)):
                continue
            _, stable_ids = tree.query(src, k=min(24, len(keys)))
            destinations = [("merge", keys[np.atleast_1d(stable_ids)])]
            if open_tree is not None:
                _, support_ids = open_tree.query(src, k=min(20, len(absent)))
                destinations.append(("restore", absent[np.atleast_1d(support_ids)]))
            for family, arr in destinations:
                eligible = np.any(arr // scale != src // scale, axis=1)
                eligible &= np.max(np.abs(arr - src), axis=1) <= min(2 * scale, 16)
                arr = arr[eligible]
                if not len(arr):
                    continue
                translated = removed + (arr[:, None] - src) * 4
                valid = np.all((translated >= lo) & (translated <= hi), axis=(1, 2))
                valid &= (
                    have.find((translated // 2).reshape(-1, 3)).reshape(len(arr), -1)
                    < 0
                ).all(axis=1)
                arr, translated = arr[valid], translated[valid]
                if not len(arr):
                    continue
                delta = arr - src
                # 移送元のRoot点にも近傍の代替被覆があるかを見る。
                root_id = p.root.index.find(src[None])[0]
                witness = removed if root_id < 0 else p.root[root_id]
                _, neighbours = tree.query(src, k=min(16, len(keys)))
                neighbour_ids = np.atleast_1d(neighbours)
                neighbour_ids = neighbour_ids[neighbour_ids != i]
                base_hole = (
                    np.square(
                        cKDTree(source_pos[neighbour_ids]).query(witness)[0]
                    ).mean()
                    if len(neighbour_ids)
                    else 64.0
                )
                off_surface = np.square(
                    root_tree.query(translated.reshape(-1, 3))[0].reshape(len(arr), -1)
                ).mean(axis=1)
                cover = np.minimum(
                    base_hole,
                    np.square(witness[None, :, None] - translated[:, None, :])
                    .sum(-1)
                    .min(2)
                    .mean(1),
                )
                spatial_cost = 0.07 * np.square(delta).sum(1)
                scores = (0.60 * cover + 0.65 * off_surface + spatial_cost) / 16
                for j in np.argsort(scores, kind="stable")[:2]:
                    move = Move(
                        src,
                        arr[j],
                        removed,
                        translated[j],
                        0.0,
                        family,
                        float(scores[j]),
                    )
                    candidates_by_family[family].append(move)
        move_by_level[level] = candidates_by_family
    return p, move_by_level


def assemble(moves, level, max_cost, count, start=0):
    """親をまたぐ衝突を防ぎつつ合計編集費用の上限で組む。"""
    taken, used, removed, receives = [], set(), set(), set()
    scale = 2 ** (level - 2)
    cost = 0
    order = sorted(
        moves,
        key=lambda m: (m.coverage, len(m.remove), tuple(m.source), tuple(m.target)),
    )
    for move in order[start:]:
        c = len(move.remove) * 2
        src, dst = tuple(move.source // scale), tuple(move.target // scale)
        if (
            move.parents & used
            or src in receives
            or dst in removed
            or cost + c > max_cost
        ):
            continue
        taken.append(move)
        used |= move.parents
        removed.add(src)
        receives.add(dst)
        cost += c
        if len(taken) == count:
            break
    return taken


def simple(points, root, context, origin, q, dataset):
    if q < 1.75:
        return []
    p = Patches(points, root, *context, origin)
    unit = 2 if dataset == "8i" else 1
    for depth in (5, 4, 3):
        actions = paired(p, depth, unit, 2, 247, False)
        if actions:
            return actions["cover"]
    return []


def features(points, edited, moves, level, q, bits, mode):
    groups = [len(unique_rows(points // (2 ** l))) for l in (2, 3, 4, 5, 6)]
    changes = [
        a - len(unique_rows(edited // (2 ** l)))
        for a, l in zip(groups, (2, 3, 4, 5, 6))
    ]
    cost = sum(2 * len(m.remove) for m in moves)
    distance = [np.linalg.norm(m.target - m.source) for m in moves]
    return [
        np.log(q),
        np.log1p(bits) / 12,
        np.log1p(groups[0]) / 12,
        level / 6,
        float(mode == "restore"),
        float(mode == "joint"),
        np.log1p(cost) / 4,
        np.log1p(len(moves)) / 3,
        max(changes[0], 0) / max(1, len(moves)),
        changes[1] / max(1, len(moves)),
        sum(changes[2:]) / max(1, len(moves)),
        float(np.mean(distance)) / 8,
        float(np.mean([m.coverage for m in moves])),
        float(np.max([m.coverage for m in moves])),
    ]


def materialize(p, q, bits, name, moves, level, mode):
    x = apply(p.x0, moves)
    cost = sum(2 * len(m.remove) for m in moves)
    return (
        x,
        dict(
            name=name,
            level=level,
            family=mode,
            amount=len(moves),
            cost=cost,
            sources=[m.source.tolist() for m in moves],
            destinations=[m.target.tolist() for m in moves],
            features=features(p.x0, x, moves, level, q, bits, mode),
        ),
    )


def local_count(p, edited, moves):
    """復活X2付近の既存X1内にだけRoot点を戻し、N0のみを微調整する。"""
    keys = unique_rows(edited // 2)
    allowed = RowIndex(keys).find(p.root.xyz // 2) >= 0
    missing = RowIndex(edited).find(p.root.xyz) < 0
    xyz = p.root.xyz[allowed & missing]
    if not len(xyz):
        return None
    tree = cKDTree(np.asarray([m.target for m in moves]) * 4 + 1.5)
    d = tree.query(xyz)[0]
    add = xyz[np.argsort(d, kind="stable")[: min(4, len(moves))]]
    add = add[tree.query(add)[0] <= 8.0]
    return unique_rows(np.r_[edited, add]) if len(add) else None
