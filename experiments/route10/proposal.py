"""合法な移送を逐次組み立てる方策。各決定の分布を保存する。"""

from collections import Counter
from dataclasses import replace
from itertools import groupby

import numpy as np
import torch
from torch import nn

from experiments.route9_allseries.actions import CHILDREN, pool
from experiments.route9_allseries.measure import key
from experiments.route9.array_ops import unique_rows
from experiments.route9_patch_rd.patch import apply
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

from .expanded import expanded_pool

FEATURES = 19
HEADS = ("family", "scale", "source", "destination", "amount", "placement")


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(FEATURES, 24), nn.Tanh())
        self.head = nn.Linear(24, len(HEADS))
        nn.init.normal_(self.head.weight, std=0.035)
        nn.init.zeros_(self.head.bias)

    def distribution(
        self, head, features, epsilon=0.0, temperature=1.0, exploration=None
    ):
        x = torch.as_tensor(features, dtype=torch.float32)
        logits = self.head(self.trunk(x))[:, head]
        prior = 0.18 * x[:, 0] - 0.25 * x[:, 2] - 0.12 * x[:, 3] - 0.6 * x[:, 13]
        p = torch.softmax((logits + prior + 0.8 * x[:, 18]) / temperature, 0)
        if exploration is None:
            return (1 - epsilon) * p + epsilon / len(p)
        weights = torch.as_tensor(exploration, dtype=p.dtype, device=p.device)
        return (1 - epsilon) * p + epsilon * (weights / weights.sum())

    def replay(self, trace):
        # 順位学習の再評価。過去の標本を方策勾配へ流用しない。
        return torch.stack(
            [
                self.distribution(h, [v[:18] + [0.0] for v in x])[i]
                .clamp_min(1e-12)
                .log()
                for h, x, i in trace
            ]
        ).mean()


class Decision:
    def __init__(
        self, actor, rng, epsilon, temperature, greedy=False, visits=None, source_bins=0
    ):
        self.actor, self.rng = actor, rng
        self.epsilon, self.temperature, self.greedy = epsilon, temperature, greedy
        self.visits = visits
        self.source_bins = source_bins
        self.trace, self.logp, self.entropy = [], [], []

    def pick(self, head, features):
        index = HEADS.index(head)
        weights = None
        if head == "source" and self.visits is not None:
            # 階層・操作種別・移送元を同じ形状と幅の中で数える。
            if self.source_bins:
                # 候補が密集する領域に、候補数に比例した探索確率を割り当てない。
                keys = [
                    tuple(row[:2])
                    + tuple(
                        min(self.source_bins - 1, int(v * self.source_bins))
                        for v in row[5:8]
                    )
                    for row in features
                ]
                sizes = Counter(keys)
                weights = [
                    (1 + self.visits.get(key, 0)) ** -0.5 / sizes[key] for key in keys
                ]
            else:
                keys = [tuple(row[:2]) + tuple(row[5:8]) for row in features]
                weights = [(1 + self.visits.get(key, 0)) ** -0.5 for key in keys]
        p = self.actor.distribution(
            index, features, self.epsilon, self.temperature, weights
        )
        ix = (
            int(p.argmax())
            if self.greedy
            else int(torch.multinomial(p.detach(), 1, generator=self.rng))
        )
        if weights is not None:
            key = keys[ix]
            self.visits[key] = self.visits.get(key, 0) + 1
        self.trace.append((index, [list(f) for f in features], ix))
        self.logp.append(p[ix].clamp_min(1e-12).log())
        self.entropy.append(-(p * p.clamp_min(1e-12).log()).sum())
        return ix


class Space:
    def __init__(
        self, points, reference, context, origin, width, bits, seed, *, expanded=False
    ):
        table = expanded_pool if expanded else pool
        self.patches, self.by_level = table(points, reference, context, origin, seed)
        self.points, self.origin = points, origin
        self.width, self.bits = width, bits
        low, high = self.patches.box
        self.low, self.extent = low, np.maximum(high - low, 1)
        self.occupied = RowIndex(unique_rows(points // 2))
        from scipy.spatial import cKDTree

        self.reference = cKDTree(reference)
        self.base_key = key(points, origin)

    def vector(self, move=None, level=0, family="", amount=0, depth=0, placement=0):
        v = np.zeros(FEATURES, dtype=np.float32)
        v[0] = level / 6
        v[1] = family == "restore"
        v[4] = amount / 4
        v[11:16] = (
            np.log(self.width),
            np.log1p(self.bits) / 12,
            family == "Keep",
            depth / 4,
            placement / 3,
        )
        v[16] = np.log1p(len(self.points)) / 14
        if move is not None:
            v[2] = np.log1p(max(0.0, move.coverage))
            v[3] = np.linalg.norm(move.target - move.source) / 16
            v[5:8] = (4 * move.source - self.low) / self.extent
            v[8:11] = (4 * move.target - self.low) / self.extent
            v[17] = len(move.remove) / 8
        return v.tolist()

    def layouts(self, move):
        # 同じ受け皿X3内でもNativeのX2占有が変わる場合だけPlacementの選択肢にする。
        variants = [(0, move)]
        cells = self.patches.cells
        lo, hi = self.patches.box
        for index, target in enumerate(2 * (move.target // 2) + CHILDREN, 1):
            if np.array_equal(target, move.target):
                continue
            occupied = cells.index.find(target[None])[0] >= 0
            if occupied != (move.kind == "merge"):
                continue
            if not occupied and self.patches.root.index.find(target[None])[0] < 0:
                continue
            add = move.remove + 4 * (target - move.source)
            if np.any((add < lo) | (add > hi)) or np.any(
                self.occupied.find(add // 2) >= 0
            ):
                continue
            prior = float(np.square(self.reference.query(add)[0]).mean()) / 16
            variants.append(
                (
                    index,
                    replace(
                        move,
                        target=target,
                        add=add,
                        coverage=0.5 * (move.coverage + prior),
                    ),
                )
            )
        return variants

    @staticmethod
    def compatible(move, moves, level):
        scale = 2 ** (level - 2)
        return all(
            not (m.parents & move.parents)
            and not np.array_equal(m.source // scale, move.target // scale)
            and not np.array_equal(m.target // scale, move.source // scale)
            for m in moves
        )

    def propose(self, decision, banned=(), preferred=(), allow_keep=True):
        eligible = {
            (family, level): [m for m in moves if tuple(m.source) not in banned]
            for level, families in self.by_level.items()
            for family, moves in families.items()
            if moves
        }
        eligible = {k: v for k, v in eligible.items() if v}
        families = sorted({f for f, l in eligible})
        if allow_keep:
            families.append("Keep")
        if not families:
            return None
        exemplars = {
            name: min(
                (
                    (m, l)
                    for (f, l), moves in eligible.items()
                    if f == name
                    for m in moves
                ),
                key=lambda x: x[0].coverage,
            )
            for name in families
            if name != "Keep"
        }
        f = families[
            decision.pick(
                "family",
                [self.vector(*exemplars.get(v, (None, 0)), family=v) for v in families],
            )
        ]
        if f == "Keep":
            return None
        levels = sorted(l for family, l in eligible if family == f)
        l = levels[
            decision.pick("scale", [self.vector(level=v, family=f) for v in levels])
        ]
        available = eligible[f, l]
        moves, placements, target = [], [], 1
        while len(moves) < target:
            legal = [m for m in available if self.compatible(m, moves, l)]
            if not legal:
                break
            groups = [
                list(g)
                for _, g in groupby(
                    sorted(legal, key=lambda m: tuple(m.source)),
                    key=lambda m: tuple(m.source),
                )
            ]
            source_features = []
            for group in groups:
                candidate = min(group, key=lambda m: m.coverage)
                vector = self.vector(candidate, l, f, depth=len(moves))
                if preferred:
                    distance = np.linalg.norm(
                        np.asarray(preferred) - candidate.source, axis=1
                    ).min()
                    vector[18] = float(np.exp(-distance / 4))
                source_features.append(vector)
            ix = decision.pick("source", source_features)
            variants = groups[ix]
            ix = decision.pick(
                "destination",
                [self.vector(m, l, f, depth=len(moves)) for m in variants],
            )
            move = variants[ix]
            if not moves:
                feasible = len(
                    {
                        tuple(m.source)
                        for m in available
                        if self.compatible(m, [move], l)
                    }
                )
                amounts = [n for n in (1, 2, 4) if feasible >= n - 1]
                target = amounts[
                    decision.pick(
                        "amount", [self.vector(move, l, f, n) for n in amounts]
                    )
                ]
            layouts = self.layouts(move)
            ix = decision.pick(
                "placement",
                [self.vector(m, l, f, target, len(moves), j) for j, m in layouts],
            )
            j, chosen = layouts[ix]
            moves.append(chosen)
            placements.append(j)
        points = apply(self.points, moves)
        if key(points, self.origin) == self.base_key:
            return None
        cost = sum(2 * len(m.remove) for m in moves)
        feature = np.mean(
            [
                self.vector(m, l, f, len(moves), placement=j)
                for m, j in zip(moves, placements)
            ],
            axis=0,
        ).tolist()
        plan = dict(
            family=f,
            level=l,
            source=[m.source.tolist() for m in moves],
            destination=[m.target.tolist() for m in moves],
            requested_amount=target,
            amount=len(moves),
            placement=placements,
            cost=cost,
        )
        return points, plan, feature
