"""実X0編集を確定させてから、WhereとAmountを一つの離散行動として選ぶ。"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from experiments.route9_integrated.learning import key, local
from experiments.route9_online.proposal import FAMILIES, tagged
from experiments.route9_precision.edits import OFFSETS, cells_of
from experiments.route9_selector.candidates import WIDTH_BASE, WIDTH_LOCAL, ViewFeatures
from experiments.route9_selector.train import MARGIN


@dataclass(frozen=True)
class Action:
    plan: dict
    family: str
    pruned: tuple
    restored: tuple
    added: tuple
    removed_additions: tuple
    x0_changed: int
    fingerprint: str

    @property
    def amount(self):
        return tuple(map(len, (self.pruned, self.restored, self.added, self.removed_additions)))

    @property
    def where(self):
        return tuple(sorted(set(self.pruned + self.restored + self.added + self.removed_additions)))


def points(row, field):
    return {tuple(p) for p in row.get(field, ())}


def action(start, plan, family=None):
    old, new = cells_of(start), cells_of(plan)
    added, removed = points(plan, "add") - points(start, "add"), points(start, "add") - points(plan, "add")
    return Action(
        plan, family or plan.get("proposal", "stop"), tuple(sorted(new - old)),
        tuple(sorted(old - new)), tuple(sorted({tuple(k // 4 for k in c) for c in added})),
        tuple(sorted({tuple(k // 4 for k in c) for c in removed})),
        len(points(start, "remove") ^ points(plan, "remove")) + len(added) + len(removed),
        key(plan),
    )


def feasible(view, start, width, phase):
    """離れた複数の領域から具体案を作り、実現に失敗した案は分布へ入れない。"""
    edit, state = view.edits, view.state
    old = cells_of(start)
    add = sorted(points(start, "add"))
    add_cells = {tuple(v // 4 for v in p) for p in add}
    axes = list(range(3))
    # GT被覆・SOPAに基づく順序と空間方向の順序の双方を持つ。
    ranked = list(dict.fromkeys(view.prunable))
    risk = sorted(ranked, key=lambda c: (-edit.risk.get(c, 0.0), c))
    spatial = [sorted(ranked, key=lambda c: (c[j], c), reverse=j % 2) for j in axes]
    orders = [ranked, risk, *spatial]
    trims = [sorted(old), sorted(old, key=lambda c: (edit.risk.get(c, 0.0), c))]
    repair = [c for c in view.repair if c not in add_cells]
    near = {tuple(a + b for a, b in zip(c, off)) for c in old for off in OFFSETS}
    out = {}
    start_key = key(start)

    def make(family, removed, new_add=add):
        if removed:
            plan = edit.make(removed, "where" if family == "exchange" else "amount", new_add)
        elif new_add:
            plan = state.row("Add", add=new_add, src=np.asarray(new_add[0]) // 4)
        else:
            plan = {"family": "Stop"}
        if plan is None:
            return
        plan = tagged(plan, family)
        item = action(start, plan)
        if item.fingerprint == start_key or not local(view, plan):
            return
        if not item.where or not item.x0_changed:
            return
        out.setdefault(item.fingerprint, item)

    for i, order in enumerate(orders):
        for amount in (1, 2, 4) if phase != 1 else (1, 2, 4, 8):
            grown = edit.extend(old, amount, order, add_cells)
            if grown is not None:
                make("grow", grown)
            drop = trims[i % len(trims)][:amount]
            if drop and len(drop) == amount:
                make("trim", old - set(drop))
                if amount <= 2:
                    replacement = edit.extend(old - set(drop), amount, order, (*drop, *add_cells),
                                              [state.cell_count[c] for c in drop])
                    if replacement is not None:
                        make("exchange", replacement)

    # 量・位置は生成後の実効編集を読む。固定方向からの置換は発生しない。
    for family, cells in (("add", repair), ("repair", [c for c in repair if c in near])):
        views = (cells, *[sorted(cells, key=lambda c: (c[j], c), reverse=j % 2) for j in axes])
        for order in views:
            for amount in (1, 2):
                picks = edit.extend(set(), amount, order, old | add_cells)
                if picks is None:
                    continue
                added = []
                for c in sorted(picks):
                    xyz = np.asarray(c) * 4
                    p = np.clip(np.rint(edit.coverage.cells[c][1]), xyz, xyz + 3)
                    p = tuple(np.clip(p, state.lower, state.upper).astype(int))
                    if tuple(v // 4 for v in p) == c:
                        added.append(p)
                if len(added) == amount:
                    make(family, old, add + added)

    return list(out.values())[:width]


WIDTH = WIDTH_BASE + WIDTH_LOCAL + 2 * 12 + len(FAMILIES) + 8


def features(view, start, actions):
    if not actions:
        return torch.empty((0, WIDTH))
    old = cells_of(start)
    extra = []
    for a in actions:
        xyz = view.cell_tensor(a.where, old)
        family = [float(a.family == f) for f in FAMILIES]
        state = view.state
        extra.append(torch.cat((
            xyz.mean(0), xyz.amax(0), torch.tensor(family, dtype=torch.float32),
            torch.tensor([
                *(n / 8 for n in a.amount), a.x0_changed / 256,
                (a.plan.get("n0", state.n0) - start.get("n0", state.n0)) / 256,
                (a.plan.get("n1", state.n1) - start.get("n1", state.n1)) / 128,
                len({tuple(k // 2 for k in c) for c in a.where}) / 8,
            ], dtype=torch.float32),
        )))
    return torch.cat((view.vectors([a.plan for a in actions]), torch.stack(extra)), 1)


class LegalActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(WIDTH, 32), nn.SiLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, x, prior):
        return prior + self.network(x.clamp(-8, 8)).squeeze(1)


def distribution(logits, epsilon, temperature=0.13):
    if not len(logits):
        raise ValueError("行動候補がありません")
    p = (logits / temperature).softmax(0)
    return Categorical(probs=(1 - epsilon) * p + epsilon / len(p))


def log_parts(dist, pool, j):
    chosen = pool[int(j)]
    probs = dist.probs
    family = [i for i, a in enumerate(pool) if a.family == chosen.family]
    amount = [i for i in family if pool[i].amount == chosen.amount]
    a, b, c = probs[family].sum().log(), probs[amount].sum().log(), dist.log_prob(j)
    return dict(family=a, amount=b-a, where=c-b)


def dominates_or_equal(candidate, incumbent):
    return bool(torch.all(candidate <= incumbent))


def rank_indices(scores):
    values = scores.detach().tolist()
    return sorted(range(len(values)), key=values.__getitem__, reverse=True)


class Planner:
    def __init__(self, actor, reference, model, offsets, cfg, updates):
        self.actor, self.reference, self.model = actor, reference, model
        self.offsets, self.cfg, self.updates = offsets, cfg, updates

    def values(self, x):
        axes, _ = self.model(x)
        gains = -(axes + axes.new_tensor(self.offsets)).amax(1)
        if not torch.isfinite(gains).all():
            raise FloatingPointError("採点器の利得が非有限")
        return axes, gains

    def reference_rows(self, view):
        slate = view.shortlist(self.reference)
        fixed = [r for r in slate if r.get("proposal") == "fixed"]
        proposed = [r for r in slate if r.get("proposal") != "fixed"]
        return slate, fixed, proposed

    def pool(self, view, start, proposed, phase):
        actions = {a.fingerprint: a for a in feasible(view, start, self.cfg["catalog"], phase)}
        for plan in proposed:
            item = action(start, plan)
            if item.where:
                actions[item.fingerprint] = item
        items = list(actions.values())
        x = features(view, start, items)
        if not len(items):
            return items, x, x.new_empty(0)
        with torch.no_grad():
            _, prior = self.values(x[:, :WIDTH_BASE+WIDTH_LOCAL])
        return items, x, self.actor(x, prior)

    def shortlist(self, view):
        slate, fixed, proposed = self.reference_rows(view)
        if self.updates == 0:
            return slate
        keep = []
        if proposed and self.cfg["keep_reference"]:
            _, gains = self.values(view.vectors(slate))
            positions = [i for i, r in enumerate(slate) if r.get("proposal") != "fixed"]
            keep.append(slate[max(positions, key=lambda i: float(gains[i]))])
        items, _, scores = self.pool(view, view.anchor, proposed, 3)
        keys = {key(r) for r in (*fixed, *keep)}
        chosen = list(keep)
        for i in rank_indices(scores):
            a = items[i]
            if a.fingerprint not in keys:
                chosen.append(a.plan)
                keys.add(a.fingerprint)
                if len(chosen) == 2:
                    break
        combined = fixed + chosen
        if self.cfg.get("pareto_gate") and slate and combined:
            old_axes, old_gains = self.values(view.vectors(slate))
            new_axes, new_gains = self.values(view.vectors(combined))
            i, j = int(old_gains.argmax()), int(new_gains.argmax())
            if float(new_gains[j]) > MARGIN and key(combined[j]) != key(slate[i]):
                old = old_axes[i] if float(old_gains[i]) > MARGIN else old_axes.new_zeros(2)
                if not dominates_or_equal(new_axes[j], old):
                    return slate
        return combined

    @torch.no_grad()
    def choose(self, pool, anchor):
        view = ViewFeatures(pool, anchor)
        try:
            rows = self.shortlist(view)
            if not rows:
                return anchor, dict(choices=0, margin=MARGIN)
            prediction, gains = self.values(view.vectors(rows))
            j = int(gains.argmax())
            selected = j if float(gains[j]) > MARGIN else None
            return (rows[j] if selected is not None else anchor), dict(
                choices=len(rows), index=selected, margin=MARGIN, offsets=self.offsets,
                best_prediction=float(gains[j]), predicted_axes=prediction.tolist(),
                kinds=[r.get("proposal") for r in rows],
            )
        finally:
            view.close()
