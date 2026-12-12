"""再符号化を使わず、保護済みPlanの周囲を探索する。"""
import numpy as np
import torch

from experiments.route9_precision.edits import Edits, OFFSETS, cells_of, identity
from experiments.route9_precision.learner import select

DIM = 52
MARGIN = 0.10


class CandidateSet:
    def __init__(self, env, budget, old, protected):
        self.edits = Edits(env, budget, old)
        self.protected = protected
        selected, self.anchor_audit = select(protected, self.edits, "fine_plus", MARGIN)
        self.anchor = dict(selected, variant=selected.get("variant", "anchor"))
        self.rows = []
        self.geometry = {}
        self._backup = None

    def add(self, row, kind, label=None):
        if row is not None:
            row = dict(
                row, proposer=kind, change=label or row.get("variant", row["family"])
            )
            key = identity(row)
            if key not in self.seen:
                self.seen.add(key)
                self.rows.append(row)

    def objective(self, rows):
        x = torch.from_numpy(self.edits.encode(rows))
        with torch.no_grad():
            value = self.protected.head(x).numpy()
        for i, row in enumerate(rows):
            if row.get("variant") == "anchor":
                value[i] = 0.0
        return value

    def backup_geometry(self):
        if self._backup is not None:
            return self._backup
        e = self.edits
        pools = set(e.positions) | cells_of(self.anchor)
        if not pools:
            self._backup = []
            return self._backup
        cells = sorted(pools)
        coords = np.asarray(cells, dtype=np.int64)
        near = coords[:, None, :] + np.asarray(OFFSETS)
        lookup = e.state.occupied
        mask = np.array([tuple(c) in lookup for c in near.reshape(-1, 3)]).reshape(
            near.shape[:2]
        )
        default_mass = (0, None)
        centers = []
        masses = []
        for c in cells:
            mass, centroid = e.coverage.cells.get(c, default_mass)
            centers.append(
                np.asarray(centroid) if centroid is not None else np.array(c) * 4 + 1.5
            )
            masses.append(mass)
        # 次に残るセルとの距離・局所平面の法線方向変位を、GT/MPEG品質値を使わず近似。
        centers = np.asarray(centers)[:, None, :]
        lo = 4 * near
        delta = centers - np.clip(centers, lo, lo + 3)
        sq = (delta ** 2).sum(2)
        sq[~mask] = np.inf
        nearest = sq.argmin(1)
        diff = delta[np.arange(len(cells)), nearest]
        shifts = np.asarray(OFFSETS, dtype=float)
        divisor = np.maximum(mask.sum(1), 1)
        mean = mask @ shifts / divisor[:, None]
        centered = shifts[None, :, :] - mean[:, None, :]
        cov = (
            np.einsum("nij,nik,ni->njk", centered, centered, mask)
            / divisor[:, None, None]
        )
        _, basis = np.linalg.eigh(cov)
        d1 = np.where(mask.any(1), (diff ** 2).sum(1), 32.0) / 16
        d2 = (
            np.where(
                mask.any(1), np.square(np.sum(diff * basis[:, :, 0], axis=1)), 32.0
            )
            / 16
        )
        for i, c in enumerate(cells):
            prob = float(np.clip(e.env.native.get(c, 0.5), 2 ** -16, 1.0))
            mass = np.log1p(masses[i])
            self.geometry[c] = (
                float(d1[i]),
                float(d2[i]),
                float(mass),
                float(-np.log(prob)),
            )
        # 推定符号化コストだけでなく、近隣の残存セルが支えられる形状を優先する。
        self._backup = sorted(cells, key=lambda c: (-self.cover_gain(c), c))
        return self._backup

    def cover_gain(self, c):
        d1, d2, mass, cost = self.geometry[c]
        return (0.2 + cost) / (1 + mass * (0.1 + 0.6 * d1 + 1.1 * d2))

    def parent_replacements(self, origin, order):
        e = self.edits
        allowed = set(map(tuple, e.state.leaves["Prune"]))
        preference = {c: i for i, c in enumerate(order)}
        locations = set(origin)
        candidates = []
        removed = 0
        # 同じ親の中で、同じX0占有数を持つ子に削除位置を移す。
        for c in sorted(origin, key=lambda k: self.cover_gain(k)):
            parent = np.asarray(c) // 2
            siblings = (2 * parent + np.array(list(np.ndindex(2, 2, 2)))).tolist()
            local = [
                tuple(k)
                for k in siblings
                if tuple(k) in allowed
                and tuple(k) not in origin
                and e.state.cell_count[tuple(k)] == e.state.cell_count[c]
            ]
            remaining = locations - {c}
            forbidden = set()
            for k in remaining:
                e.block(forbidden, k)
            possible = sorted(
                (k for k in local if k not in forbidden),
                key=lambda k: (preference.get(k, len(order)), k),
            )
            if not possible:
                continue
            locations = remaining | {possible[0]}
            removed += 1
            if removed in (1, 2, 4, 8):
                candidates.append(e.make(locations, "where"))
            if removed >= 8:
                break
        return candidates

    def generate(self, richer=True, parent_moves=False):
        e = self.edits
        self.rows = []
        self.seen = set()
        self.add(self.anchor, "anchor", "anchor")
        if not 1.25 <= e.env.v <= 1.75 or not e.positions:
            return self.rows
        self.add(dict(family="Stop", variant="stop"), "existing")
        origin = cells_of(self.anchor)
        for a in e.generate("fine_plus", around=self.anchor):
            self.add(a, "existing")
        if not richer:
            return self.rows
        order = self.backup_geometry()
        # 量を増やす案は残すが、他配置・小さい量・Stopも同時に採点する。
        amount = len(origin) or 64
        if not parent_moves:
            for size in sorted(
                {64, 96, 128, 160, min(amount + 16, 224), max(amount - 16, 16), amount}
            ):
                plan = e.extend(set(), size, order)
                self.add(e.make(plan, "amount"), "cover_grid")
        if origin:
            weak = sorted(origin, key=lambda c: (self.cover_gain(c), c))
            for n in (1, 2, 4, 8, 16):
                if len(origin) > n:
                    self.add(e.make(origin - set(weak[:n]), "amount"), "cover_less")
                self.add(e.make(e.extend(origin, n, order), "amount"), "cover_more")
            for n in (1, 2, 4):
                if len(origin) <= n:
                    continue
                restore = weak[:n]
                take = [e.state.cell_count[c] for c in restore]
                new = e.extend(origin - set(restore), n, order, restore, take)
                self.add(e.make(new, "where"), "matching_x0")
            self.add(e.add_repair(self.anchor), "repair")
            if parent_moves:
                for a in self.parent_replacements(origin, order):
                    self.add(a, "parent_where")
        return self.rows

    def stats(self, row):
        cells = cells_of(row)
        if not cells or not self.geometry:
            return np.zeros(6, dtype=np.float32)
        rows = np.asarray(
            [self.geometry.get(c, (0.0, 0.0, 0.0, 0.69)) for c in sorted(cells)]
        )
        return np.asarray(
            [
                rows[:, 0].mean(),
                rows[:, 1].mean(),
                rows[:, 2].mean() / 4,
                rows[:, 3].mean() / 8,
                (rows[:, 1] * rows[:, 2]).mean(),
                rows[:, 1].max(),
            ],
            dtype=np.float32,
        )

    def encode(self, rows):
        if not rows:
            return np.empty((0, DIM), dtype=np.float32)
        baseline = np.asarray(self.edits.encode([self.anchor])[0])
        x = self.edits.encode(rows) - baseline
        rough = self.objective(rows) - self.objective([self.anchor])
        s0 = self.stats(self.anchor)
        stats = np.asarray([self.stats(a) - s0 for a in rows])
        # 元Planとの差分だけでなく、同じ修正を別幅に適用する際の量子化条件を保持。
        q = np.full((len(rows), 1), self.edits.env.v - 1.5, dtype=np.float32)
        return np.concatenate((x, rough, stats, q), axis=1).astype(np.float32)
