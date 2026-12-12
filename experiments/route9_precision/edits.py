"""同じRootに対して整数X0の合法な候補を少数生成する。"""
from itertools import product

import numpy as np
import torch

from experiments.route9.geometry import SparseState
from experiments.route9_joint.value import features, restore_counts
from experiments.route9_refine.coverage import LocalCoverage, dispersed_prune
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from .plan import NOMINAL_FINE

OFFSETS = tuple(p for p in product((-1, 0, 1), repeat=3) if any(p))
FACE = [p for p in OFFSETS if sum(map(abs, p)) == 1]
CLAUSES = ("amount", "where", "wide", "risk", "add", "count", "stop")
WIDTH = 24 + 12 + len(CLAUSES)


def active_width(family, q):
    return (
        q >= 2
        or (family == "fine" and q >= NOMINAL_FINE)
        or (family == "fine_plus" and q >= 1.25)
    )


def cells_of(row):
    return frozenset(tuple(p) for p in row.get("removed", ()))


def identity(row):
    return (
        tuple(sorted(map(tuple, row.get("remove", ())))),
        tuple(sorted(map(tuple, row.get("add", ())))),
    )


class Edits:
    def __init__(self, env, budget, protected):
        self.env = env
        self.state = SparseState(env, budget)
        self.coverage = LocalCoverage(env.grid)
        old = [{"family": "Stop"}] + dispersed_prune(
            self.state, self.coverage, [4, 16, 64]
        )
        # 旧モデルと同じ順序・重複除去・argmaxを使う。
        seen = set()
        self.old = [old[0]]
        for row in old[1:]:
            key = cells_of(row)
            if key not in seen:
                self.old.append(row)
                seen.add(key)
        with torch.no_grad():
            x = torch.tensor(
                [np.zeros(24).tolist()]
                + [features(env, self.state, self.coverage, r) for r in self.old[1:]],
                dtype=torch.float32,
            )
            j = int(protected.scores(x).argmax()) if env.v >= 2 else 0
        self.anchor = self.old[j]
        self.anchor_cells = cells_of(self.anchor)
        self.rows = []
        self.keys = set()
        self.vector_cache = {}

        leaves = self.state.leaves["Prune"]
        self.priority = {}
        self.risk = {}
        self.face = {}
        self.neighbor = {}
        self.positions = []
        if not len(leaves):
            return
        prior = np.asarray([env.native.get(tuple(c), 0.5) for c in leaves])
        weights = np.asarray(
            [self.coverage.cells.get(tuple(c), (0, None))[0] for c in leaves]
        )
        protection = 1 + np.log1p(weights)
        # 最良SF確率はCodecで測る。ここでは異なる候補表現を生成する。
        old_priority = (1 - prior) / protection
        estimated_cost = -np.log(np.clip(prior, 2 ** -16, 1)) / protection
        pool = np.unique(
            np.concatenate(
                [
                    np.argsort(-v, kind="stable")[:2048]
                    for v in (old_priority, estimated_cost)
                ]
            )
        )
        selected = leaves[pool]
        idx = RowIndex(self.state.cells)
        f = (
            (idx.find((selected[:, None, :] + FACE).reshape(-1, 3)) >= 0)
            .reshape(-1, len(FACE))
            .sum(1)
        )
        n = (
            (idx.find((selected[:, None, :] + OFFSETS).reshape(-1, 3)) >= 0)
            .reshape(-1, len(OFFSETS))
            .sum(1)
        )
        for c, old_score, cost, faces, neighbors in zip(
            map(tuple, selected), old_priority[pool], estimated_cost[pool], f, n
        ):
            self.priority[c] = float(old_score)
            self.face[c] = int(faces)
            self.neighbor[c] = int(neighbors)
            self.risk[c] = float(cost) * (0.45 + 0.55 * min(int(neighbors) / 10, 1.0))
        self.positions = sorted(self.priority, key=lambda c: (-self.priority[c], c))
        self.risk_order = sorted(self.risk, key=lambda c: (-self.risk[c], c))

    def make(self, cells, label, add=()):
        if not cells:
            return None
        cells = sorted(cells)
        x = np.concatenate([self.state.group(c) for c in cells])
        row = self.state.row("Prune", remove=x, add=add, src=cells[0], dst=cells[-1])
        if row:
            row.update(scope=len(cells), layout="dispersed", variant=label)
        return row

    def append(self, row, label):
        if row is None:
            return
        key = identity(row)
        if key not in self.keys:
            self.keys.add(key)
            self.rows.append(dict(row, variant=label))

    @staticmethod
    def block(blocked, cell):
        blocked.add(cell)
        blocked.update(tuple(a + b for a, b in zip(cell, off)) for off in OFFSETS)

    def extend(self, cells, count, order, restored=(), masses=None):
        # Chebyshev間隔2以上を保つ。同予算Whereでは各置換で実X0数を厳密照合。
        blocked = set(restored)
        selected = set(cells)
        for c in cells:
            self.block(blocked, c)
        if count <= 0:
            return selected
        for c in order:
            if c in blocked:
                continue
            if masses is not None and self.state.cell_count[c] not in masses:
                continue
            selected.add(c)
            self.block(blocked, c)
            count -= 1
            if masses is not None:
                masses.remove(self.state.cell_count[c])
            if count == 0:
                return selected
        return None

    def add_repair(self, row):
        deleted = cells_of(row)
        near = {
            tuple(a + b for a, b in zip(c, off)) for c in deleted for off in OFFSETS
        }
        # GTが支持する空セルだけに少数追加し、削除位置を復活させない。
        empty = near & self.state.empty_set & self.coverage.cells.keys()
        choices = sorted(empty, key=lambda c: (-self.coverage.cells[c][0], c))
        selected = self.extend(set(), min(4, len(choices)), choices, deleted)
        if not selected:
            return None
        added = []
        for c, p in ((c, self.coverage.cells[c][1]) for c in sorted(selected)):
            c = np.asarray(c)
            added.append(
                np.clip(
                    np.clip(np.rint(p).astype(int), 4 * c, 4 * c + 3),
                    self.state.lower,
                    self.state.upper,
                )
            )
        return self.make(deleted, "add", added)

    def local(self, start, include_repairs=False):
        if not start or not self.positions:
            return
        weak = sorted(start, key=lambda c: (self.risk.get(c, 0.0), c))
        for n in (1, 2, 4, 8):
            if len(weak) > n:
                self.append(self.make(start - set(weak[:n]), "amount"), "amount")
            better = self.extend(start, n, self.risk_order)
            self.append(self.make(better, "amount"), "amount")
        for n in (1, 2, 4):
            if len(weak) < n:
                continue
            removed = weak[:n]
            replacement = self.extend(
                start - set(removed),
                n,
                self.risk_order,
                removed,
                [self.state.cell_count[c] for c in removed],
            )
            self.append(self.make(replacement, "where"), "where")
        if include_repairs:
            row = self.make(start, "add")
            if row:
                self.append(self.add_repair(row), "add")
                self.append(restore_counts(self.state, row, self.coverage), "count")

    def generate(self, family, around=None):
        self.rows = []
        self.keys = set()
        self.append(self.anchor, "anchor")
        if not self.positions or not active_width(family, self.env.v):
            return self.rows
        self.append({"family": "Stop"}, "stop")
        sizes = (8, 16, 32, 48, 64) if self.env.v < 2 else (16, 32, 48, 64, 80, 96)
        if self.env.v < 2 and family == "fine_plus":
            sizes += (80, 96, 128)
        if family in ("wide", "all"):
            sizes += (128, 160, 224, 320)
        chain = set()
        for size in sizes:
            chain = self.extend(chain, size - len(chain), self.positions)
            if not chain:
                break
            self.append(self.make(chain, "wide"), "wide")
        for size in (32, 64, 96, 160, 224):
            if size > max(sizes):
                continue
            chain = self.extend(set(), size, self.risk_order)
            self.append(self.make(chain, "risk"), "risk")
        baseline = (
            cells_of(around) if around and cells_of(around) else self.anchor_cells
        )
        if not baseline:
            baseline = self.extend(set(), 32 if self.env.v < 2 else 64, self.positions)
        self.local(baseline, include_repairs=family in ("all", "add"))
        return self.rows

    def encode(self, rows):
        base = self.anchor_cells
        x = []
        for row in rows:
            cache_key = (identity(row), row["variant"])
            if cache_key in self.vector_cache:
                x.append(self.vector_cache[cache_key])
                continue
            cs = cells_of(row)
            edited = cs - base
            restored = base - cs
            ps = sorted(cs)
            if ps:
                masses = np.array([self.state.cell_count[c] for c in ps])
                coords = (np.asarray(ps) - self.state.cell_min) / self.state.extent
                summary = [
                    masses.mean() / 16,
                    masses.max() / 64,
                    *coords.mean(axis=0),
                    np.mean([self.face.get(c, 0) for c in ps]) / 6,
                    np.mean([self.neighbor.get(c, 0) for c in ps]) / 26,
                    np.mean([self.risk.get(c, 0.0) for c in ps]) / 8,
                ]
                current = features(self.env, self.state, self.coverage, row)
            else:
                summary = [0.0] * 8
                current = [0.0] * 24
                current[19] = np.log(self.env.v / self.env.entry["nearest_median"])
                current[20] = np.log1p(self.env.current["bits"]) / 12
            proposal = [
                (len(cs) - len(base)) / 64,
                len(edited) / 64,
                len(restored) / 64,
                (row.get("cost", 0) - self.anchor.get("cost", 0)) / 256,
            ]
            vector = [
                *current,
                *summary,
                *proposal,
                *[float(row["variant"] == c) for c in CLAUSES],
            ]
            self.vector_cache[cache_key] = vector
            x.append(vector)
        return np.asarray(x, dtype=np.float32).reshape(-1, WIDTH)
