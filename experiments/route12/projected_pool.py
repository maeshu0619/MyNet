"""Exact old pool algorithm; only data access is changed to sparse Plan views."""
import numpy as np
from scipy.spatial import cKDTree
from experiments.route9.array_ops import unique_rows
from experiments.route9_patch_rd.patch import Move
from experiments.route9_allseries.actions import CHILDREN
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

def pool(p, root_tree, half, seed):
    """親の単一X2子を入口にし、近隣の受け皿を同じ移送元から構築する。"""
    keys, counts = p.cells.keys, p.cells.counts
    have = RowIndex(half)
    source_pos = keys * 4.0 + 1.5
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
