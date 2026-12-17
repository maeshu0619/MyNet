"""同じX3内でX2を置き換え、点数と編集費用を揃える。"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

CHILD = np.array(list(product(range(2), repeat=3)))
NEAR = np.array(list(product((-1, 0, 1), repeat=3)))
MODES = ("random", "sopa", "coverage", "joint", "mask")
LOGIT_LIMIT = 1e-6


class Groups:
    def __init__(self, points, size):
        self.xyz = points
        self.keys, inverse, self.counts = unique_rows(
            points // size, return_inverse=True, return_counts=True
        )
        self.order = np.argsort(inverse, kind="stable")
        self.offset = np.r_[0, np.cumsum(self.counts)]
        self.index = RowIndex(self.keys)

    def __getitem__(self, index):
        return self.xyz[self.order[self.offset[index] : self.offset[index + 1]]]


@dataclass
class Swap:
    src: tuple
    dst: tuple
    remove: np.ndarray
    add: np.ndarray
    # 選択指標は基準点群だけを使う。True Actual測定値は格納しない。
    rate: float
    coverage: float
    mask: float

    def audit(self):
        return dict(
            src=self.src,
            dst=self.dst,
            x0=len(self.remove),
            frozen_nll_delta=self.rate,
            proxy_coverage_delta=self.coverage,
            neighboring_mask_delta=self.mask,
        )


def weighted_mse(ref, support):
    return float(np.square(cKDTree(support).query(ref, workers=1)[0]).sum())


def options(
    anchor, root, context_xyz, probabilities, origin, seed, max_parents, collapse=False
):
    """基準Rootで観測された兄弟セルを復活させる置換候補を作る。"""
    rng = np.random.default_rng(seed)
    cells, reference = Groups(anchor, 4), Groups(root, 4)
    parents = Groups(cells.keys, 2)
    ref_parents = Groups(root, 8)
    low, high = anchor.min(0), anchor.max(0)
    # Native ContextはX0原点を引いた格子上にある。
    if np.any(origin % 4):
        raise ValueError("X2の原点が4の倍数でない")
    rate_index = RowIndex(context_xyz + origin // 4)
    p = np.clip(probabilities, LOGIT_LIMIT, 1 - LOGIT_LIMIT)
    logits = np.log2(p / (1 - p))
    pool = []
    # 元のX2配置と異なる親だけ調べ、領域をseedで散らす。
    missing = reference.keys[cells.index.find(reference.keys) < 0]
    parent_ids = (
        np.flatnonzero(parents.counts >= 2)
        if collapse
        else parents.index.find(unique_rows(missing // 2))
    )
    parent_ids = rng.permutation(parent_ids[parent_ids >= 0])[:max_parents]
    for i in parent_ids:
        parent = parents.keys[i]
        child = parent * 2 + CHILD
        cids = cells.index.find(child)
        rids = reference.index.find(child)
        src_ids = np.flatnonzero(cids >= 0)
        dst_ids = src_ids if collapse else np.flatnonzero((cids < 0) & (rids >= 0))
        loc = ref_parents.index.find(parent[None])[0]
        if loc < 0:
            continue
        ref = ref_parents[loc]
        # 交換影響の近似に隣接親の点を含め、境界だけの点数差を避ける。
        neighbor_ids = parents.index.find(parent + NEAR)
        neighbor_ids = neighbor_ids[(neighbor_ids >= 0) & (neighbor_ids != i)]
        neighbor_cells = (
            np.concatenate([parents[j] for j in neighbor_ids])
            if len(neighbor_ids)
            else np.empty((0, 3), dtype=np.int64)
        )
        old = np.concatenate([cells[j] for j in cids[src_ids]])
        halo = [cells[j] for j in cells.index.find(neighbor_cells)]
        old_loss = weighted_mse(ref, np.concatenate([old, *halo]))
        sibling_masks = (
            cells.index.find(
                (parents.keys[neighbor_ids, None, :] * 2 + CHILD).reshape(-1, 3)
            ).reshape(-1, 8)
            >= 0
        )
        context = rate_index.find(child)
        for source in src_ids:
            remove = cells[cids[source]]
            # 費用と境界を固定した対照なので、境界保持を別の変更に頼らない。
            if np.any((remove == low) | (remove == high)):
                continue
            other = old[np.any(old // 4 != child[source], axis=1)]
            for dest in dst_ids:
                if source == dest:
                    continue
                if min(context[source], context[dest]) < 0:
                    continue
                add = remove + 4 * (child[dest] - child[source])
                if np.any(add < low) or np.any(add > high):
                    continue
                if collapse and np.any(
                    RowIndex(unique_rows(cells[cids[dest]] // 2)).find(add // 2) >= 0
                ):
                    continue
                new = np.concatenate([other, add, *halo])
                coverage = (weighted_mse(ref, new) - old_loss) / len(remove)
                # 隣接X3との子maskの整合はSOPAを呼ばずに計算できる。
                mask = 0.0
                if len(sibling_masks):
                    mask = 2 * float(np.mean(sibling_masks[:, source])) - 1
                    if not collapse:
                        mask += 1 - 2 * float(np.mean(sibling_masks[:, dest]))
                rate = float(logits[context[source]])
                if not collapse:
                    rate -= float(logits[context[dest]])
                pool.append(
                    Swap(
                        tuple(map(int, child[source])),
                        tuple(map(int, child[dest])),
                        remove,
                        add,
                        rate,
                        coverage,
                        mask,
                    )
                )
    return pool


def proposals(pool, seed, actions):
    """全方式で同じセル当たりX0費用と同じ交換回数を使う。"""
    rng = np.random.default_rng(seed)
    candidates = {}
    for swap in pool:
        candidates.setdefault(len(swap.remove), []).append(swap)
    possible = {
        cost: block
        for cost, block in candidates.items()
        if len({tuple(x // 2 for x in row.src) for row in block}) >= 2 * actions
    }
    if not possible:
        return {}, None
    # 診断条件間で費用が変わる。各条件内の比較は厳密な同額。
    unit = max(possible, key=lambda k: (len(possible[k]), k))
    block = possible[unit]
    rate = np.asarray([r.rate for r in block])
    geom = np.asarray([r.coverage for r in block])
    masks = np.asarray([r.mask for r in block])
    normalize = lambda x: (x - np.median(x)) / max(float(np.std(x)), 1e-8)
    scores = dict(
        random=rng.random(len(block)),
        sopa=rate,
        coverage=geom,
        joint=normalize(rate) + normalize(geom),
        mask=normalize(masks) + normalize(geom),
    )
    result = {}
    for mode, score in scores.items():
        used, chosen = set(), []
        for j in np.argsort(score, kind="stable"):
            row = block[j]
            parent = tuple(x // 2 for x in row.src)
            if parent in used:
                continue
            used.add(parent)
            chosen.append(row)
            if len(chosen) == actions:
                break
        result[mode] = chosen
    return result, unit * actions * 2


def apply(anchor, swaps, collapse=False):
    remove = np.concatenate([s.remove for s in swaps])
    add = np.concatenate([s.add for s in swaps])
    lookup = RowIndex(anchor)
    r, a = lookup.find(remove), lookup.find(add)
    if np.any(r < 0) or np.any(a >= 0):
        raise ValueError("合法編集との対応が不一致")
    if len(set(r)) != len(r) or len(unique_rows(add)) != len(add):
        raise ValueError("実編集の重複")
    keep = np.ones(len(anchor), dtype=bool)
    keep[r] = False
    edited = unique_rows(np.concatenate((anchor[keep], add)))
    if len(edited) != len(anchor) or any(
        not np.array_equal(end(edited, axis=0), end(anchor, axis=0))
        for end in (np.min, np.max)
    ):
        raise ValueError("N0または座標範囲が変化")
    if len(unique_rows(anchor // 2)) != len(unique_rows(edited // 2)):
        raise ValueError("N1が変化")
    expected_n2 = len(unique_rows(anchor // 4)) - (len(swaps) if collapse else 0)
    if len(unique_rows(edited // 4)) != expected_n2:
        raise ValueError("N2が要求値と不一致")
    if not np.array_equal(unique_rows(anchor // 8), unique_rows(edited // 8)):
        raise ValueError("X3親が変化")
    return edited
