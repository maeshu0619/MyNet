"""完成PlanのActual順位と両軸利得を学習する試験方策。"""

from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.route9_patch_rd.patch import apply

from .proposal import FEATURES, Space


@dataclass
class Plan:
    family: str
    level: int
    moves: tuple
    locations: tuple
    vector: list

    @property
    def identity(self):
        if self.family in ("add", "prune"):
            return (
                self.family,
                tuple(
                    sorted(
                        tuple(m.target if self.family == "add" else m.source)
                        for m in self.moves
                    )
                ),
            )
        return (
            tuple(sorted(tuple(m.source) for m in self.moves)),
            tuple(sorted(tuple(m.target) for m in self.moves))
            if self.family == "restore"
            else (),
        )

    def row(self):
        return dict(
            family=self.family,
            level=self.level,
            source=[m.source.tolist() for m in self.moves if len(m.remove)],
            destination=[m.target.tolist() for m in self.moves if len(m.add)],
            amount=len(self.moves),
            placement=list(self.locations),
            cost=sum(len(m.remove) + len(m.add) for m in self.moves),
        )


def make_bank(space, seed, *, standalone=False):
    rng = np.random.default_rng(seed)
    plans = [Plan("Keep", 0, (), (), space.vector(family="Keep"))]
    seen = {plans[0].identity}
    for level, families in space.by_level.items():
        for family, candidates in families.items():
            if not candidates:
                continue
            # 空間セルごとに1件確保し、疎な領域を密な領域で押し出さない。
            by_region = {}
            for index in rng.permutation(len(candidates)):
                move = candidates[index]
                region = tuple(
                    np.clip(
                        (4 * (4 * move.source - space.low) / space.extent).astype(int),
                        0,
                        3,
                    )
                )
                by_region.setdefault(region, move)
            starts = list(by_region.values())[:8]
            prior = min(candidates, key=lambda m: m.coverage)
            for start_index, first in enumerate([prior, *starts]):
                for amount in (1, 2, 4):
                    layout = space.layouts(first)
                    j, first_move = layout[
                        0 if start_index == 0 else int(rng.integers(len(layout)))
                    ]
                    chosen, placements = [first_move], [j]
                    for attempt in rng.permutation(len(candidates))[:32]:
                        if len(chosen) == amount:
                            break
                        if space.compatible(candidates[attempt], chosen, level):
                            variants = space.layouts(candidates[attempt])
                            j, move = variants[int(rng.integers(len(variants)))]
                            if space.compatible(move, chosen, level):
                                chosen.append(move)
                                placements.append(j)
                    if len(chosen) != amount:
                        continue
                    features = np.mean(
                        [
                            space.vector(m, level, family, amount, placement=k)
                            for m, k in zip(chosen, placements)
                        ],
                        axis=0,
                    ).tolist()
                    plan = Plan(
                        family, level, tuple(chosen), tuple(placements), features
                    )
                    if plan.identity not in seen:
                        seen.add(plan.identity)
                        plans.append(plan)
            if standalone:
                # Countが変わる純Add／Pruneは別枠。端点を失わない合法候補を再利用する。
                for original in starts[:4]:
                    empty = np.empty((0, 3), dtype=original.remove.dtype)
                    parts = {"prune": replace(original, add=empty)}
                    if family == "restore":
                        parts["add"] = replace(original, remove=empty)
                    for mode, move in parts.items():
                        features = space.vector(original, level, family, 1)
                        features[18] = 1.0 if mode == "add" else -1.0
                        plan = Plan(mode, level, (move,), (0,), features)
                        if plan.identity not in seen:
                            seen.add(plan.identity)
                            plans.append(plan)
    return plans


def explore_weights(plans):
    motifs = [(p.family, p.level) for p in plans]
    frequency = Counter(motifs)
    mass = torch.tensor([1 / frequency[m] for m in motifs])
    return mass / mass.sum()


def schedule(step, horizon, initial):
    return float(
        np.interp(
            step / horizon,
            (0, 0.2, 0.5, 1),
            (initial, initial * 0.8, initial * 0.45, 0.08),
        )
    )


class PlanNet(nn.Module):
    def __init__(self, *, reference_gain=False, exact_rate=False):
        super().__init__()
        self.reference_gain = reference_gain
        self.exact_rate = exact_rate
        self.actor = nn.Sequential(nn.Linear(FEATURES, 24), nn.Tanh(), nn.Linear(24, 1))
        self.scorer = nn.Sequential(
            nn.Linear(FEATURES + int(exact_rate), 24), nn.Tanh(), nn.Linear(24, 2)
        )
        if exact_rate:
            nn.init.zeros_(self.scorer[-1].weight)
            nn.init.zeros_(self.scorer[-1].bias)

    def forward(self, features, rate=None):
        if self.exact_rate:
            if rate is None:
                rate = features.new_zeros(len(features))
            quality = self.scorer(torch.column_stack((features, rate)))
        else:
            quality = self.scorer(features)
        if self.reference_gain:
            # 入力集合の先頭はKeep。各軸をその場の無編集に対する利得として学習する。
            quality = quality - quality[:1]
        if self.exact_rate:
            quality = quality - rate[:, None]
        return self.actor(features).squeeze(-1), quality


def measured_losses(model, rows, objective):
    """1状態の順位損失と二軸回帰。同一条件で測った候補だけを比較する。"""
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float32)
    y = torch.tensor([r["gain"] for r in rows], dtype=torch.float32)
    rate = (
        x.new_tensor([r.get("rate", 0.0) for r in rows]) if model.exact_rate else None
    )
    logits, quality = model(x, rate)
    reward = y.min(dim=1).values
    if objective == "plan_pair":
        diff = reward[:, None] - reward
        i, j = (diff > 1e-6).nonzero(as_tuple=True)
        rank = (
            (diff[i, j] * F.softplus(logits[j] - logits[i])).sum() / diff[i, j].sum()
            if len(i)
            else logits.sum() * 0
        )
    else:
        log_target = F.log_softmax(reward / 0.5, dim=0)
        rank = F.kl_div(
            F.log_softmax(logits, dim=0), log_target, log_target=True, reduction="sum"
        )
    pred = F.smooth_l1_loss(quality, y)
    return rank, pred


def choose(model, plans, rates=None):
    with torch.no_grad():
        features = torch.tensor([p.vector for p in plans], dtype=torch.float32)
        logits = model.actor(features).squeeze(-1)
        ids = torch.from_numpy(np.argsort(-logits[1:].numpy(), kind="stable")[:2] + 1)
        rate = None if rates is None else features.new_tensor(rates(ids.tolist()))
        _, predicted = model(features, rate)
        worst = predicted.min(dim=1).values
        if len(ids):
            index = int(ids[worst[ids].argmax()])
            if float(worst[index]) > 0:
                return index, ids.tolist(), predicted.tolist()
        return 0, ids.tolist(), predicted.tolist()
