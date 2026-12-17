"""X3境界をまたぐ合法編集を、同一X0費用で組み立てる。"""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows
from experiments.route9_rd_explore.swaps import Groups, NEAR
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

FACES = np.r_[np.eye(3, dtype=int), -np.eye(3, dtype=int)]


@dataclass
class Move:
    source: np.ndarray
    target: np.ndarray
    remove: np.ndarray
    add: np.ndarray
    rate: float
    kind: str
    coverage: float = 0.0

    @property
    def parents(self):
        return {tuple(self.source // 2), tuple(self.target // 2)}


class Patches:
    def __init__(self, x0, root, coords, probabilities, origin):
        self.x0 = x0
        self.cells = Groups(x0, 4)
        self.parents = Groups(self.cells.keys, 2)
        self.root = Groups(root, 4)
        self.box = (x0.min(axis=0), x0.max(axis=0))
        if np.any(origin % 4):
            raise ValueError("X2原点が4格子に整合しない")
        self.context = RowIndex(coords + origin // 4)
        p = np.clip(probabilities.astype(float), 1e-6, 1 - 1e-6)
        self.logit = np.log2(p / (1 - p))

    def options(self, unit, parent_drop, seed=247):
        x, root = self.cells, self.root
        low, high = self.box
        ids = np.flatnonzero(x.counts == unit)
        parent_ids = self.parents.index.find(x.keys[ids] // 2)
        ids = ids[(self.parents.counts[parent_ids] == 1) == parent_drop]
        ctx = self.context.find(x.keys[ids])
        rng = np.random.default_rng(seed)
        order = np.argsort(np.where(ctx >= 0, self.logit[ctx], np.inf), kind="stable")
        order = np.r_[order[:80], rng.permutation(order[80:])[:80]]
        all_moves = []
        for i in ids[order]:
            src = x.keys[i]
            source_parent = self.parents.index.find((src // 2)[None])[0]
            if (self.parents.counts[source_parent] == 1) != parent_drop:
                continue
            rem = x[i]
            if np.any((rem == low) | (rem == high)):
                continue
            around = src // 2 + FACES
            parent_idx = self.parents.index.find(around)
            groups = [self.parents[j] for j in parent_idx if j >= 0]
            if not groups:
                continue
            current = np.concatenate(groups)
            # 分散案ではRootにあった空き子を候補に加える。
            siblings = (
                around[:, None, :] * 2 + np.array(list(product(range(2), repeat=3)))
            ).reshape(-1, 3)
            former = siblings[
                (root.index.find(siblings) >= 0) & (x.index.find(siblings) < 0)
            ]
            destinations = current if parent_drop else np.r_[current, former]
            dest_ids = x.index.find(destinations)
            bins = self.context.find(np.r_[src[None], destinations])
            if bins[0] < 0:
                continue
            logits = self.logit[bins[0]]
            for dst, dest_id, k in zip(destinations, dest_ids, bins[1:]):
                if k < 0:
                    continue
                add = rem + 4 * (dst - src)
                if np.any((add < low) | (add > high)):
                    continue
                if dest_id >= 0:
                    have = RowIndex(unique_rows(x[dest_id] // 2))
                    if np.any(have.find(add // 2) >= 0):
                        continue
                    family, rate = "drop" if parent_drop else "merge", logits
                else:
                    family, rate = "replace", logits - self.logit[k]
                # 初期の局所順位はRoot支持点数のみ。SR後Actualの値は使わない。
                ri = root.index.find(np.stack([src, dst]))
                mass = [root.counts[a] if a >= 0 else 0 for a in ri]
                hint = (mass[0] - mass[1]) / max(1, unit)
                all_moves.append(
                    Move(src, dst, rem, add, float(rate), family, float(hint))
                )
        return all_moves

    def geometry(self, move):
        # 編集の両端と1 X2セルの周辺だけをRoot被覆の代理に使う。
        keys = unique_rows(
            (np.stack([move.source, move.target])[:, None, :] + NEAR).reshape(-1, 3)
        )
        ids, truth = self.cells.index.find(keys), self.root.index.find(keys)
        old = np.concatenate([self.cells[j] for j in ids if j >= 0])
        valid = [self.root[j] for j in truth if j >= 0]
        if not valid:
            return 0.0
        ref = np.concatenate(valid)
        modified = np.r_[old[np.any(old // 4 != move.source, axis=1)], move.add]
        from_ref = sum(
            (cKDTree(modified).query(ref)[0] ** 2 - cKDTree(old).query(ref)[0] ** 2)
        )
        tree = cKDTree(ref)
        out = sum(tree.query(move.add)[0] ** 2 - tree.query(move.remove)[0] ** 2)
        return float((from_ref + out) / len(move.remove))

    def replacements(self, unit, seed=247):
        """空きセル側から逆引きし、分散Addの候補被覆を確保する。"""
        x = self.cells
        low, high = self.box
        empty = self.root.keys[x.index.find(self.root.keys) < 0]
        ok = (self.parents.index.find(empty // 2) >= 0) & (
            self.context.find(empty) >= 0
        )
        targets = np.random.default_rng(seed).permutation(empty[ok])[:128]
        moves = []
        for dst in targets:
            near = dst + NEAR
            ids = x.index.find(near)
            ctx = self.context.find(near)
            for src, i, k in zip(near, ids, ctx):
                if i < 0 or k < 0 or x.counts[i] != unit:
                    continue
                parent = self.parents.index.find((src // 2)[None])[0]
                if self.parents.counts[parent] < 2:
                    continue
                rem = x[i]
                add = rem + 4 * (dst - src)
                if np.any((rem == low) | (rem == high)) or np.any(
                    (add < low) | (add > high)
                ):
                    continue
                rate = self.logit[k] - self.logit[self.context.find(dst[None])[0]]
                moves.append(Move(src, dst, rem, add, float(rate), "replace"))
        return moves

    def rank(self, moves):
        if not moves:
            return {}
        rate_sorted = sorted(moves, key=lambda a: a.rate)
        hint_sorted = sorted(moves, key=lambda a: a.coverage)
        union = {id(m): m for m in rate_sorted[:180] + hint_sorted[:180]}
        rows = list(union.values())
        rate = np.array([m.rate for m in rows])
        geom = np.array([self.geometry(m) for m in rows])
        # 固定規模の診断 proposal。Actualと採択教師は別工程。
        score = rate / max(1.0, rate.std()) + geom / max(1.0, geom.std())
        return {
            "rate": rate_sorted,
            "coverage": [rows[i] for i in np.argsort(score, kind="stable")],
        }


def bundle(ordered, counts, dispersed=False, prior=()):
    chosen = list(prior)
    used = set().union(*(m.parents for m in chosen))
    regions = [m.source // 2 for m in chosen]
    for family, n in counts:
        if n <= 0:
            continue
        added = 0
        for move in ordered:
            if move.kind != family or used & move.parents:
                continue
            if dispersed and any(
                np.max(np.abs(r - move.source // 2)) < 3 for r in regions
            ):
                continue
            chosen.append(move)
            used.update(move.parents)
            regions.append(move.source // 2)
            added += 1
            if added == n:
                break
        if added < n:
            return None
    return chosen


def apply(x0, moves):
    rem, add = [
        np.concatenate([getattr(m, k) for m in moves]) for k in ("remove", "add")
    ]
    lookup = RowIndex(x0)
    idx = lookup.find(rem)
    if (
        np.any(idx < 0)
        or np.any(lookup.find(add) >= 0)
        or len(np.unique(idx)) != len(idx)
        or len(unique_rows(add)) != len(add)
    ):
        raise ValueError("X0重複または不合法な配置")
    keep = np.ones(len(x0), dtype=bool)
    keep[idx] = False
    return unique_rows(np.r_[x0[keep], add])


def check(before, after):
    if not np.array_equal(before.min(axis=0), after.min(axis=0)) or not np.array_equal(
        before.max(axis=0), after.max(axis=0)
    ):
        raise ValueError("座標境界が変化")
    report = {}
    for i in range(4):
        a, b = [unique_rows(x // (2 ** i)) for x in (before, after)]
        add = int((RowIndex(a).find(b) < 0).sum())
        prune = int((RowIndex(b).find(a) < 0).sum())
        if len(b) != len(a) + add - prune:
            raise ValueError("占有集合の差分が不整合")
        report[f"x{i}"] = dict(
            before=len(a), after=len(b), add=add, prune=prune, same=add == prune == 0
        )
    return report
