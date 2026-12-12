"""分散配置候補の学習と、整数X0編集・構造特徴への変換。"""

from bisect import bisect_left
from functools import lru_cache

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal

from experiments.route9_precision.edits import OFFSETS, WIDTH, cells_of, identity

FAMILIES = ("stop", "grow", "trim", "exchange", "repair", "spread", "add")
CELL = 12
CONTEXT = 8
STRUCTURE = 29


def selected_key(row):
    return identity(row)


def tagged(row, name):
    value = dict(row, proposal=name, variant=row.get("variant", name))
    for key in ("activated", "removed"):
        if key in value:
            value[key] = [tuple(map(int, p)) for p in value[key]]
    return value


def categorical(logits, epsilon):
    p = logits.softmax(0)
    return Categorical(probs=(1 - epsilon) * p + epsilon / len(p))


class Proposer(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(nn.Linear(CONTEXT, 24), nn.SiLU())
        self.families = nn.Linear(24, len(FAMILIES))
        self.amount = nn.Sequential(
            nn.Linear(25 + len(FAMILIES), 20), nn.SiLU(), nn.Linear(20, 1)
        )
        self.where = nn.Sequential(
            nn.Linear(CELL + 25 + len(FAMILIES), 24), nn.SiLU(), nn.Linear(24, 1)
        )
        self.layout = nn.Linear(25 + len(FAMILIES) + CELL, CELL)

    def propose(self, view, start, settings, greedy_rank=None):
        context = self.context(view.context(start))
        names = view.available(start)
        ids = [FAMILIES.index(n) for n in names]
        dist = categorical(
            self.families(context)[ids] / settings["temperature"], settings["epsilon"]
        )
        greedy = greedy_rank is not None
        if greedy and greedy_rank >= len(ids):
            return start, None, {"family": "stop", "no_candidate": True}
        j = (
            dist.probs.argsort(descending=True)[greedy_rank]
            if greedy
            else dist.sample()
        )
        family = names[int(j)]
        family_prob = float(dist.probs[j].detach())
        logp = dist.log_prob(j)
        if family == "stop":
            return start, logp, {"family": family, "p_family": family_prob, "amount": 0}
        family_tensor = context.new_zeros(len(FAMILIES))
        family_tensor[FAMILIES.index(family)] = 1
        cond = torch.cat((context, family_tensor))
        old = cells_of(start)
        amount = view.amounts(family, old, settings["phase"])
        amounts = torch.tensor(amount, dtype=torch.float32).log1p().unsqueeze(1) / 5
        dist = categorical(
            self.amount(torch.cat((cond.expand(len(amount), -1), amounts), 1)).squeeze(
                1
            )
            / settings["temperature"],
            settings["epsilon"],
        )
        i = dist.probs.argmax() if greedy else dist.sample()
        logp = logp + dist.log_prob(i)
        size = amount[int(i)]
        cond = torch.cat((cond, amounts[i]))
        cells = view.positions(family, old)
        x = view.cell_tensor(cells, old)
        logits = self.where(torch.cat((x, cond.expand(len(cells), -1)), 1)).squeeze(1)
        dist = categorical(logits / settings["temperature"], settings["epsilon"])
        k = dist.probs.argmax() if greedy else dist.sample()
        logp = logp + dist.log_prob(k)
        center = cells[int(k)]
        # 1回の潜在変数sampleで全セルの配置順を変え、逐次Voxel数ぶんの勾配を避ける。
        mu = self.layout(torch.cat((cond, x[k]))).tanh()
        normal = Normal(mu, settings["sigma"])
        layout = mu.detach() if greedy else normal.sample()
        if not greedy:
            logp = logp + normal.log_prob(layout).sum()
        action = view.materialize(start, family, size, center, layout.detach().numpy())
        audit = {
            "family": family,
            "amount": size,
            "where": tuple(map(int, center)),
            "p_family": family_prob,
            "p_where": float(dist.probs[k].detach()),
            "realized": action is not None,
        }
        return start if action is None else action, logp, audit


class View:
    def __init__(self, pool, anchor):
        self.edits = pool.edits
        self.env = self.edits.env
        self.state = self.edits.state
        self.anchor = tagged(anchor, "protected")
        self.base = cells_of(anchor)
        self.order = list(map(tuple, self.state.cells))
        prunable = self.state.leaves["Prune"]
        spread = np.linspace(0, len(prunable) - 1, min(640, len(prunable)), dtype=int)
        first = self.edits.positions[:384]
        self.prunable = tuple(dict.fromkeys(first + list(map(tuple, prunable[spread]))))
        supported = self.state.empty_set & self.edits.coverage.cells.keys()
        self.repair = tuple(
            sorted(supported, key=lambda c: (-self.edits.coverage.cells[c][0], c))[:512]
        )

    def context(self, start):
        return torch.tensor(
            [
                np.log(self.env.v),
                len(cells_of(start)) / 160,
                start.get("cost", 0) / max(1, self.state.budget),
                np.log1p(self.state.n0) / 15,
                np.log1p(self.state.n1) / 15,
                np.log1p(self.state.n2) / 15,
                np.log(max(self.env.entry["nearest_median"], 1e-8)),
                len(start.get("add", ())) / 16,
            ],
            dtype=torch.float32,
        )

    def available(self, start):
        old = cells_of(start)
        result = ["stop"]
        if self.prunable:
            result += ["grow", "spread"]
        if old:
            result.append("trim")
            if self.prunable:
                result.append("exchange")
            if self.repair:
                result.append("repair")
        if self.repair:
            result.append("add")
        return result

    def amounts(self, family, old, phase):
        if family in ("add", "repair"):
            values = (1, 2, 4, 8) if phase != 1 else (1, 4, 8, 16)
        elif family == "spread":
            values = (16, 32, 64, 96, 128) if phase != 3 else (32, 64, 96, 128)
        else:
            values = {1: (1, 4, 8, 16, 32), 2: (1, 2, 4, 8, 16), 3: (1, 2, 4, 8)}[phase]
        if family == "trim":
            values = tuple(n for n in values if n <= len(old))
        elif family == "exchange":
            values = tuple(
                n for n in values if n <= len(old) and (phase != 3 or n <= 4)
            )
        return values

    def positions(self, family, old):
        if family in ("add", "repair"):
            return self.repair
        if family == "trim":
            return tuple(sorted(old))
        return self.prunable

    @lru_cache(maxsize=16384)
    def cell(self, c):
        e, state = self.edits, self.state
        mass, _ = e.coverage.cells.get(c, (0, None))
        ns = sum(tuple(a + b for a, b in zip(c, d)) in state.occupied for d in OFFSETS)
        parent = np.asarray(c) // 2 * 2
        siblings = sum(tuple(parent + p) in state.occupied for p in np.ndindex(2, 2, 2))
        return (
            *((np.asarray(c) - state.cell_min) / state.extent),
            state.cell_count.get(c, 0) / 32,
            np.log1p(mass) / 7,
            -np.log(max(2 ** -16, self.env.native.get(c, 0.5))) / 8,
            ns / 26,
            siblings / 8,
            bisect_left(self.order, c) / max(1, len(self.order)),
            e.risk.get(c, 0.0),
            float(c in self.base),
        )

    def cell_tensor(self, cells, old):
        return torch.tensor(
            [(*self.cell(c), float(c in old)) for c in cells], dtype=torch.float32
        )

    def rank(self, positions, old, center, weights):
        x = self.cell_tensor(positions, old).numpy()
        distance = np.linalg.norm(
            x[:, :3] - (np.asarray(center) - self.state.cell_min) / self.state.extent,
            axis=1,
        )
        priority = x @ weights - distance * 0.65
        return [positions[i] for i in np.argsort(-priority, kind="stable")]

    def materialize(self, start, family, size, center, weights):
        old = cells_of(start)
        positions = self.positions(family, old)
        ranked = self.rank(positions, old, center, weights)
        new, added = old, list(map(tuple, start.get("add", ())))
        protected_add = {tuple(np.asarray(p) // 4) for p in added}
        if family == "spread":
            new = self.edits.extend(set(), size, ranked, protected_add)
        elif family == "grow":
            new = self.edits.extend(old, size, ranked, protected_add)
        elif family == "trim":
            new = old - set(ranked[:size])
        elif family == "exchange":
            drop = self.rank(tuple(sorted(old)), old, center, -weights)[:size]
            masses = [self.state.cell_count[c] for c in drop]
            new = self.edits.extend(
                old - set(drop), size, ranked, (*drop, *protected_add), masses
            )
        elif family in ("add", "repair"):
            # 検証用GT品質を使わず、元の格子で支持された空セルから追加する。
            if family == "repair":
                ranked = [
                    c
                    for c in ranked
                    if any(tuple(a + b for a, b in zip(c, d)) in old for d in OFFSETS)
                ]
            ranked = [c for c in ranked if c not in protected_add]
            picks = self.edits.extend(set(), min(size, len(ranked)), ranked, old)
            if not picks:
                return None
            for c in sorted(picks):
                center_gt = self.edits.coverage.cells[c][1]
                q = np.asarray(c)
                p = np.clip(
                    np.clip(np.rint(center_gt), q * 4, q * 4 + 3),
                    self.state.lower,
                    self.state.upper,
                )
                added.append(tuple(p.astype(int)))
        if new is None:
            return None
        if new:
            row = self.edits.make(
                new, "where" if family == "exchange" else "amount", added
            )
        elif added:
            row = self.state.row("Add", add=added, src=np.asarray(added[0]) // 4)
        else:
            row = {"family": "Stop"}
        return tagged(row, family) if row is not None else None

    def fixed(self, start, limit):
        rows = [
            tagged(r, "fixed") for r in self.edits.generate("fine_plus", around=start)
        ]
        rows = [r for r in rows if selected_key(r) != selected_key(self.anchor)]
        # 同じ対照候補集合から、量と位置の両方を含む少数案を使う。
        return sorted(
            rows,
            key=lambda r: (
                r["variant"] not in ("where", "amount"),
                abs(len(cells_of(r)) - len(cells_of(start))),
            ),
        )[:limit]

    def apply_masks(self, parent, gone, added):
        origin = np.asarray(parent) * 2
        siblings = [tuple(origin + p) for p in np.ndindex(2, 2, 2)]
        return np.asarray(
            [
                c in added or (c in self.state.occupied and c not in gone)
                for c in siblings
            ]
        )

    def structure(self, row):
        gone = cells_of(row)
        activated = set(map(tuple, row.get("activated", ())))
        base_new = set(map(tuple, self.anchor.get("activated", ())))
        changed = (gone ^ self.base) | (activated ^ base_new)
        parents = {tuple(np.asarray(c) // 2) for c in changed}
        masks = [
            (
                self.apply_masks(p, self.base, base_new),
                self.apply_masks(p, gone, activated),
            )
            for p in sorted(parents)
        ]
        if masks:
            before, after = np.asarray(masks).transpose(1, 0, 2)
            changed_bits = np.mean(before != after)
            means = np.r_[before.mean(0), after.mean(0)]
        else:
            means, changed_bits = np.zeros(16), 0
        v = np.asarray([self.cell(c) for c in sorted(changed)]).reshape(-1, CELL - 1)
        ranks = np.sort(v[:, 8])
        return [
            *means,
            changed_bits,
            len(parents) / 160,
            len({tuple(np.asarray(p) // 2) for p in parents}) / 160,
            len(changed) / 160,
            (len(activated) - len(base_new)) / 32,
            (row.get("cost", 0) - self.anchor.get("cost", 0)) / 256,
            (row.get("n0", self.state.n0) - self.anchor.get("n0", self.state.n0)) / 256,
            (row.get("n1", self.state.n1) - self.anchor.get("n1", self.state.n1)) / 128,
            *(v[:, [4, 5, 6, 7]].mean(0) if len(v) else np.zeros(4)),
            float(np.diff(ranks).max()) if len(ranks) > 1 else 0.0,
        ]

    def candidates_x(self, rows, representation):
        x = self.edits.encode(rows) - self.edits.encode([self.anchor])[0]
        if not representation:
            return torch.from_numpy(x)
        extra = np.asarray([self.structure(r) for r in rows], dtype=np.float32).reshape(
            -1, STRUCTURE
        )
        return torch.from_numpy(np.concatenate((x, extra), axis=1))

    def close(self):
        self.cell.cache_clear()


class Outcome(nn.Module):
    def __init__(self, structure):
        super().__init__()
        self.structure = structure
        self.model = nn.Sequential(
            nn.Linear(WIDTH + STRUCTURE * structure, 32), nn.SiLU(), nn.Linear(32, 2)
        )
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)

    def forward(self, view, rows):
        return self.model(view.candidates_x(rows, self.structure))
