"""Conditional integer edits starting from the unedited quantized geometry."""

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from experiments.route9.array_ops import unique_rows
from experiments.route9_patch_rd.patch import Move, apply
from experiments.route9_rd_explore.swaps import Groups
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

from .proposal import Space


FAMILIES = ("stop", "merge", "restore", "swap", "add", "prune", "spread", "count")
SLOTS = np.asarray(tuple(product(range(2), repeat=3)))
NEIGHBORS = np.asarray(tuple(product(range(-1, 2), repeat=3)))
EMPTY = np.empty((0, 3), dtype=np.int64)


def coordinate_key(x):
    return tuple(map(tuple, x))


@dataclass
class Plan:
    moves: list
    trace: list
    logp: torch.Tensor
    entropy: torch.Tensor
    vector: np.ndarray

    def apply(self, grid):
        return apply(grid, self.moves) if self.moves else grid


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(19 + len(FAMILIES), 24), nn.Tanh())
        self.head = nn.Linear(24, 6)
        # Selector receives two rate/coverage components and four direct-SR features.
        self.scorer = nn.Sequential(nn.Linear(25, 24), nn.Tanh(), nn.Linear(24, 1))
        nn.init.zeros_(self.scorer[-1].weight)
        nn.init.zeros_(self.scorer[-1].bias)

    def inherit(self, legacy):
        with torch.no_grad():
            self.trunk[0].weight[:, :19].copy_(legacy["trunk.0.weight"])
            self.trunk[0].weight[:, 19:].zero_()
            self.trunk[0].bias.copy_(legacy["trunk.0.bias"])
        self.head.load_state_dict({k.split(".", 1)[1]: v for k, v in legacy.items()
                                   if k.startswith("head.")})

    def option(self, vectors, families, head):
        features = torch.as_tensor(np.asarray(vectors), dtype=torch.float32)
        ids = torch.tensor([FAMILIES.index(f) for f in families])
        x = torch.column_stack((features, nn.functional.one_hot(ids, len(FAMILIES))))
        return self.head(self.trunk(x))[:, head]

    def priorities(self, features, rate, geometry):
        body = torch.as_tensor(np.column_stack((features, rate, geometry,
                                                np.abs(geometry).mean(axis=1))),
                               dtype=torch.float32)
        return self.scorer(body).ravel() - body[:, 19]


class Decisions:
    def __init__(self, policy, generator, epsilon, temperature, focus=None, greedy=False):
        self.policy, self.generator = policy, generator
        self.epsilon, self.temperature, self.focus, self.greedy = epsilon, temperature, focus, greedy
        self.logps, self.entropies = [], []

    def pick(self, head, entries):
        logits = self.policy.option([row[0] for row in entries], [row[1] for row in entries], head)
        if self.focus is not None and head in (0, 1, 2, 3):
            feature, family = self.focus
            prior = [
                0.5 * np.exp(-6 * np.linalg.norm(np.asarray(x)[5:11] - feature[5:11]))
                if f == family else 0.0
                for x, f, _ in entries
            ]
            logits = logits + logits.new_tensor(prior)
        probs = (1 - self.epsilon) * (logits / self.temperature).softmax(0) + self.epsilon / len(entries)
        idx = int(probs.argmax() if self.greedy else torch.multinomial(probs, 1, generator=self.generator))
        self.logps.append(probs[idx].log())
        self.entropies.append(-(probs * probs.log()).sum())
        return entries[idx][2]


def touched(move):
    return set(coordinate_key(move.remove // 4)) | set(coordinate_key(move.add // 4))


class EditSpace:
    """Legal local primitives, with complete plans assembled by the policy."""

    def __init__(self, grid, context, origin, q, bits, seed, global_count=False, balanced_count=False):
        self.grid = grid
        self.balanced_count = balanced_count
        self.space = Space(grid, grid, context, origin, q, bits, seed, expanded=True)
        self.groups = self.space.patches.cells
        self.lo, self.hi = self.space.patches.box
        self.index = RowIndex(grid)
        self.count_moves, self.adds, self.swaps, self.restores = [], [], [], []
        self.moves = {}
        shuffle = np.random.default_rng(seed)
        for level, families in self.space.by_level.items():
            self.moves[("merge", level)] = families["merge"]
        # Same X0/X1 legality used by the count-preserving coarse migration.
        for level in range(2, 8):
            layer = Groups(grid, 2 ** level)
            valid = np.flatnonzero(layer.counts <= (16 if level <= 3 else 8))
            sources = shuffle.permutation(valid)[:220]
            prunes = []
            for i in sources:
                removed = layer[i]
                if np.any((removed == self.lo) | (removed == self.hi)):
                    continue
                cell = removed[0] // 4
                prunes.append(Move(cell, cell, removed, EMPTY, 0.0, "prune", 0.0))
            self.moves[("prune", level)] = prunes
            if level <= 3:
                self.moves[("spread", level)] = prunes
        self.local(shuffle)
        self.moves.update({
            ("count", 0): self.count_moves,
            ("add", 0): self.adds,
            ("swap", 0): self.swaps,
            ("restore", 2): self.restores,
        })
        if global_count:
            self.moves[("count", 1)] = self.global_counts(shuffle, balanced_count)
        self.move_cells = {id(m): touched(m) for moves in self.moves.values() for m in moves}

    def global_counts(self, shuffle, balanced=False):
        """Count reductions preserve one X1 per X2 and all bounding-box extrema."""
        parents = Groups(self.grid, 2)
        _, keep = unique_rows(parents.keys // 2, return_index=True)
        eligible = np.ones(len(parents.keys), dtype=bool)
        eligible[keep] = False
        boundary = np.any((self.grid == self.lo) | (self.grid == self.hi), axis=1)
        eligible[parents.index.find(self.grid[boundary] // 2)] = False
        tie_order = shuffle.permutation(np.flatnonzero(eligible))
        compact = tie_order[np.argsort(parents.counts[tie_order], kind="stable")]
        moves = []
        ids = parents.index.find(self.grid // 2)
        if balanced:
            # Fill only within the retained X1 set. This changes N0 independently
            # of N1, and leaves the sets of occupied X2 and coarser cells intact.
            dest_ids = shuffle.permutation(keep)
            fill = (2 * parents.keys[dest_ids, None] + SLOTS).reshape(-1, 3)
            legal = np.all((fill >= self.lo) & (fill <= self.hi), axis=1)
            fill = fill[legal & (self.index.find(fill) < 0)]
        for order in (tie_order, compact):
            ratios = (0.01, 0.03, 0.06, 0.12, 0.15) if balanced else (0.01, 0.03, 0.06, 0.12)
            for ratio in ratios:
                n = min(len(order), round(ratio * len(parents.keys)))
                if n:
                    removed = self.grid[np.isin(ids, order[:n])]
                    if len(removed):
                        c = removed[0] // 4
                        moves.append(Move(c, c, removed, EMPTY, 0.0, "count", 0.0))
                        if balanced and ratio >= .06:
                            # The requested relative change is itself a legal Amount option.
                            for delta in (0, .04):
                                count = min(len(fill), len(removed) + round(delta * len(self.grid)))
                                if count:
                                    target = fill[0] // 4
                                    moves.append(Move(c, target, removed, fill[:count], 0.0, "count", 0.0))
        return moves

    def local(self, shuffle):
        parents = Groups(self.grid, 2)
        x2parents = Groups(parents.keys, 2)
        for i in shuffle.permutation(len(parents.keys))[:512]:
            p = parents[i]
            p1 = parents.keys[i]
            c = p1 // 2
            targets = 2 * p1 + SLOTS
            free = targets[(self.index.find(targets) < 0) &
                           np.all((targets >= self.lo) & (targets <= self.hi), axis=1)]
            j = x2parents.index.find(c[None])[0]
            for v in free[:3]:
                self.adds.append(Move(c, c, EMPTY, v[None], 0.0, "add", 0.0))
            if len(free):
                self.count_moves.append(Move(c, c, EMPTY, free[:1], 0.0, "count", 0.0))
            if np.any((p == self.lo) | (p == self.hi)):
                continue
            if len(p) >= 2:
                self.count_moves.append(Move(c, c, p[:1], EMPTY, 0.0, "count", 0.0))
                for v in free[:3]:
                    self.swaps.append(Move(c, c, p[:1], v[None], 0.0, "swap", 0.0))
            if x2parents.counts[j] > 1:
                self.count_moves.append(Move(c, c, p, EMPTY, 0.0, "count", 0.0))
            slots = 2 * c + SLOTS
            for target in slots[parents.index.find(slots) < 0][:2]:
                new = 2 * target + SLOTS
                new = new[np.all((new >= self.lo) & (new <= self.hi), axis=1)]
                if len(new):
                    self.count_moves.append(Move(c, c, EMPTY, new[:1], 0.0, "count", 0.0))

        index = self.groups.index
        tree = cKDTree(self.groups.keys)
        sparse = np.flatnonzero(self.groups.counts <= 8)
        for i in shuffle.permutation(sparse)[:60]:
            source = self.groups.keys[i]
            removed = self.groups[i]
            if np.any((removed == self.lo) | (removed == self.hi)):
                continue
            targets = source + NEIGHBORS
            absent = targets[index.find(targets) < 0]
            if not len(absent):
                continue
            distance = tree.query(absent, k=3)[0]
            for dest in absent[distance[:, -1] <= 2.0][:4]:
                added = removed + (dest - source) * 4
                if np.all((added >= self.lo) & (added <= self.hi)):
                    self.restores.append(Move(source, dest, removed, added, 0.0, "restore",
                                              float(np.square(dest - source).sum()) / 16))

    def feature(self, move, family, level, depth, amount=1, placement=0):
        return self.space.vector(move, level, family, amount, depth, placement)

    def build(self, decision, rounds=2, excluded=None, nonempty=False):
        used, actions, trace, vectors = set(), [], [], []
        stop = self.space.vector(family="Keep")
        blocked = {(a["family"], a["scale"], tuple(a["source"])) for a in (excluded or ())}
        for depth in range(rounds):
            eligible = {
                (family, level): [
                    m for m in moves if not (self.move_cells[id(m)] & used)
                    and not (depth == 0 and (family, level, tuple(m.source)) in blocked)
                ]
                for (family, level), moves in self.moves.items()
            }
            eligible = {key: moves for key, moves in eligible.items() if moves}
            families = {}
            for (f, level), moves in eligible.items():
                families.setdefault(f, (level, moves[0]))
            can_stop = depth or not nonempty or not families
            f = decision.pick(0, ([(stop, "stop", "stop")] if can_stop else []) + [
                (self.feature(m, f, l, depth), f, f) for f, (l, m) in families.items()
            ])
            if f == "stop":
                break
            levels = [(l, moves) for (kind, l), moves in eligible.items() if kind == f]
            level = decision.pick(1, [(self.feature(m[0], f, l, depth), f, l) for l, m in levels])
            pool = eligible[f, level]
            if f == "count" and level == 1:
                rows = []
                for i, move in enumerate(pool):
                    vec = self.feature(move, f, level, depth)
                    vec[4], vec[17] = len(move.remove) / len(self.grid), np.log1p(len(move.remove)) / 10
                    if self.balanced_count:
                        vec[18] = (len(move.add) - len(move.remove)) / len(self.grid)
                    rows.append((vec, f, (i, move, vec)))
                i, move, vec = decision.pick(4, rows)
                actions.append(move)
                used |= self.move_cells[id(move)]
                vectors.append(vec)
                change = (dict(destination=move.target.tolist(), added=len(move.add), removed=len(move.remove))
                          if len(move.add) else dict(destination=None))
                trace.append(dict(family=f, scale=level, source=move.source.tolist(),
                                  requested=len(move.remove), amount=len(move.remove) + len(move.add),
                                  placement=i, **change))
                continue
            sources = {}
            for m in pool:
                sources.setdefault(tuple(m.source), []).append(m)
            src = decision.pick(2, [(self.feature(ms[0], f, level, depth), f, key)
                                    for key, ms in sources.items()])
            destinations = {}
            for m in sources[src]:
                destinations.setdefault(tuple(m.target), []).append(m)
            dst = decision.pick(3, [(self.feature(ms[0], f, level, depth), f, key)
                                    for key, ms in destinations.items()])
            options = destinations[dst]
            first = options[0]
            max_amount = 64 if f in ("spread", "count", "prune") else 4
            available = max_amount if len(pool) >= max_amount else len(pool)
            amount = decision.pick(4, [(self.feature(first, f, level, depth, n), f, n)
                                       for n in (1, 2, 4, 8, 16, 32, 64) if n <= available])
            if f == "merge":
                layouts = [m for _, m in self.space.layouts(first) if not touched(m) & used]
            else:
                layouts = options
            placement, move = decision.pick(5, [
                (self.feature(m, f, level, depth, amount, j), f, (j, m))
                for j, m in enumerate(layouts)
            ])
            chosen = [move]
            used |= touched(move)
            if amount > 1:
                # The action is the requested size and its seeded layout, not a list of
                # unlogged random draws. No Actual quality is used to fill the bundle.
                tails = sorted(pool, key=lambda m: np.sum(np.abs(m.source - move.source)),
                               reverse=f == "spread")
                for other in tails:
                    if len(chosen) >= amount:
                        break
                    cells = self.move_cells[id(other)]
                    if not cells & used:
                        chosen.append(other)
                        used |= cells
            actions.extend(chosen)
            vectors.append(self.feature(move, f, level, depth, len(chosen), placement))
            trace.append(dict(family=f, scale=level, source=first.source.tolist(), destination=move.target.tolist(),
                              requested=amount, amount=len(chosen), placement=placement))
        return Plan(actions, trace, torch.stack(decision.logps).sum(),
                    torch.stack(decision.entropies).mean(),
                    np.mean(vectors, axis=0) if vectors else np.asarray(stop))
