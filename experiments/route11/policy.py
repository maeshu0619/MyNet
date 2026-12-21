"""Hierarchical voxel edits with vectorized Count and lazy plan construction."""

from dataclasses import dataclass
from itertools import product
import math

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from experiments.route9.array_ops import unique_rows
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

SLOTS = np.asarray(tuple(product(range(2), repeat=3)), dtype=np.int64)
FAMILIES = ("Stop", "Prune", "Spread", "Count", "Merge", "Restore", "Add", "FinePrune")
FEATURES = 31
PRUNE_FRACTIONS = (.004, .008, .012, .018, .026, .04)
N0_DELTAS = (-.08, -.04, 0., .025, .055, .10)
N1_DELTAS = (-.20, -.15, -.12, -.085, -.045, 0., .04)


def group(points, level):
    cells, index, count = unique_rows(points // (2 ** level), return_inverse=True, return_counts=True)
    return cells, index, count


class Policy(nn.Module):
    def __init__(self, pareto=False):
        super().__init__()
        self.pareto = pareto
        self.actor = nn.Sequential(nn.Linear(FEATURES, 48), nn.SiLU(), nn.Linear(48, 8))
        self.scorer = nn.Sequential(nn.Linear(FEATURES, 32), nn.SiLU(), nn.Linear(32, 1))
        if pareto:
            self.scorer[-1] = nn.Linear(32, 2)

    def raw_scores(self, features):
        t = torch.as_tensor(np.stack(features), dtype=torch.float32)
        return self.scorer(t)

    def relative_axes(self, features):
        raw = self.raw_scores(features)
        return raw - raw[:1]

    def score(self, features):
        if self.pareto:
            return -self.relative_axes(features).amax(dim=1)
        return self.raw_scores(features).flatten()


class Draw:
    def __init__(self, model, rng, exploration=0, temperature=1, greedy=False, focus=None,
                 neighborhood=0.):
        self.model, self.rng = model, rng
        self.epsilon, self.temp, self.greedy, self.focus = exploration, temperature, greedy, focus
        self.logs, self.entropies = [], []
        self.choices = {}
        self.neighborhood = neighborhood

    def pick(self, head, features, forced=None):
        x = torch.as_tensor(np.stack(features), dtype=torch.float32)
        scores = self.model.actor(x)[:, head]
        key = f"{head}/{round(4 * float(x[0, 8]))}"
        hint = self.focus.get(key, self.focus.get(str(head))) if isinstance(self.focus, dict) else self.focus
        policy = (scores / self.temp).softmax(0)
        if hint is not None:
            hint = torch.as_tensor(hint, dtype=x.dtype)
            distance = (x - hint).abs().sum(dim=1)
            policy = ((scores + .4 * torch.exp(-4*distance)) / self.temp).softmax(0)
            # Keep the base proposal and uniform exploration in the support.
            # The executed mixture, including the archive branch, is differentiated.
            if self.neighborhood:
                weight = self.neighborhood * float(torch.exp(-2*distance.min()))
                policy = (1-weight)*policy + weight*(-16*distance).softmax(0)
        probs = (1 - self.epsilon) * policy + self.epsilon / len(x)
        chosen = (int(probs.argmax() if self.greedy else torch.multinomial(probs.detach(), 1, generator=self.rng))
                  if forced is None else forced)
        self.logs.append(probs[chosen].clamp_min(1e-30).log())
        self.entropies.append(-(probs * probs.clamp_min(1e-30).log()).sum())
        self.choices.setdefault(key, x[chosen].tolist())
        return chosen


@dataclass
class Plan:
    points: np.ndarray
    trace: list
    features: np.ndarray
    logp: torch.Tensor
    entropy: torch.Tensor
    choices: dict


class Occupancy:
    """Group indices and cover features computed once for each edited prefix."""
    def __init__(self, points, lo, hi):
        self.points, self.lo, self.hi = points, lo, hi
        self.x2, self.i2, self.mass = group(points, 2)
        self.x1, self.i1, self.mass1 = group(points, 1)
        self.edge = np.any((points == lo) | (points == hi), axis=1)
        self.protected = np.bincount(self.i2, weights=self.edge, minlength=len(self.x2)) > 0
        self.index = RowIndex(self.x2)
        self.support = None

    def coverage(self):
        if self.support is None:
            distance, _ = cKDTree(self.x2).query(self.x2, k=min(5, len(self.x2)), workers=2)
            self.support = distance[:, -1] if distance.ndim == 2 else np.ones(len(self.x2))
        return self.support


def ordered(ids, mode, mass, coords, target=None):
    order = ids
    if mode == 1:
        order = ids[np.argsort(mass[ids], kind="stable")]
    elif mode == 2:
        order = ids[np.argsort((coords[ids] * (73856093, 19349663, 83492791)).sum(axis=1),
                               kind="stable")]
    elif mode == 3:
        order = ids[np.argsort(np.abs(coords[ids] - target).sum(axis=1), kind="stable")]
    return order


def resize_counts(state, target0, target1, layout):
    """Realize counts inside surviving X2 and preserve all bounding-box extrema."""
    x, parents = state.points, state.x1
    if target1 < len(state.x2) or target0 < target1:
        return None
    if target1 < len(parents):
        _, keeper = unique_rows(parents // 2, return_index=True)
        protect = np.bincount(state.i1, weights=state.edge, minlength=len(parents)) > 0
        protect[keeper] = True
        options = ordered(np.flatnonzero(~protect), layout, state.mass1, parents, parents.mean(0))
        count = len(parents) - target1
        if len(options) < count:
            return None
        mask = np.ones(len(parents), dtype=bool)
        mask[options[:count]] = False
        x = x[mask[state.i1]]
        parents = parents[mask]
    elif target1 > len(parents):
        empty = (2 * state.x2[:, None] + SLOTS).reshape(-1, 3)
        empty = empty[RowIndex(parents).find(empty) < 0]
        representative = np.maximum(2 * empty, state.lo)
        valid = np.all(representative <= np.minimum(2 * empty + 1, state.hi), axis=1)
        empty, representative = empty[valid], representative[valid]
        count = target1 - len(parents)
        if count > len(empty):
            return None
        order = ordered(np.arange(len(empty)), layout, np.ones(len(empty)), empty, parents.mean(0))
        parents = np.r_[parents, empty[order[:count]]]
        x = np.r_[x, representative[order[:count]]]
    if target0 > len(x):
        fill = (2 * parents[:, None] + SLOTS).reshape(-1, 3)
        valid = np.all((fill >= state.lo) & (fill <= state.hi), axis=1)
        fill = fill[valid & (RowIndex(x).find(fill) < 0)]
        count = target0 - len(x)
        if count > len(fill):
            return None
        order = ordered(np.arange(len(fill)), layout, np.ones(len(fill)), fill, x.mean(0))
        x = np.r_[x, fill[order[:count]]]
    elif target0 < len(x):
        _, keeper = unique_rows(x // 2, return_index=True)
        protect = np.any((x == state.lo) | (x == state.hi), axis=1)
        protect[keeper] = True
        options = ordered(np.flatnonzero(~protect), layout, np.ones(len(x)), x, x.mean(0))
        count = len(x) - target0
        if count > len(options):
            return None
        mask = np.ones(len(x), dtype=bool)
        mask[options[:count]] = False
        x = x[mask]
    return unique_rows(x)


class Editor:
    def __init__(self, source, q, bits, context, occupancy_context=False):
        self.source = unique_rows(source)
        self.lo, self.hi = self.source.min(0), self.source.max(0)
        self.initial = Occupancy(self.source, self.lo, self.hi)
        self.q, self.bits = q, bits
        self.extent = np.maximum(self.hi - self.lo, 1)
        self.context = None if context is None else (RowIndex(context[0]), context[1])
        self.layouts = (0, 1, 2, 3)
        self.population = None
        if occupancy_context:
            self.population = (
                len(self.source) / (8 * len(self.initial.x1)),
                len(self.initial.x1) / (8 * len(self.initial.x2)),
                float(np.mean(self.probabilities(self.initial.x2) < .25)),
            )

    def feature(self, family="Stop", depth=0, scale=2, region=0, amount=0., layout=0,
                source=None, dest=None, d0=0., d1=0., d2=0., rate=0., p=.5, cover=0.):
        x = np.zeros(FEATURES, dtype=np.float32)
        if family == "Joint":
            x[-1] = 1
        else:
            x[FAMILIES.index(family)] = 1
        x[8:16] = (depth / 4, scale / 7, region / 8, amount, layout / 9,
                   math.log(self.q), math.log1p(self.bits) / 12, math.log1p(len(self.source)) / 14)
        if source is not None:
            x[16:19] = (4 * source - self.lo) / self.extent
        if dest is not None:
            x[19:22] = (4 * dest - self.lo) / self.extent
        x[22:28] = (d0, d1, d2, rate, p, cover)
        if self.population is not None:
            x[28:31] = self.population
            if family == "Joint":
                x[30] += 1
        return x

    def probabilities(self, cells):
        if self.context is None:
            return np.full(len(cells), .5)
        index, p = self.context
        keys = index.find(cells)
        return np.where(keys >= 0, p[np.maximum(0, keys)], .5)

    def structural(self, state, draw, family, depth, forced):
        def pick(head, options, feature, key):
            index = options.index(forced[key]) if forced and key in forced else None
            return options[draw.pick(head, [feature(v) for v in options], index)]

        use_scales = [2, 3, 4, 5, 6, 7] if family == "Prune" else [2]
        scales = [scale for scale in use_scales if np.any(self.extent >= (2 ** scale))]
        feature = lambda **kw: self.feature(family, depth, **kw)
        level = pick(1, scales or [2], lambda v: feature(scale=v), "scale")
        ids = np.flatnonzero(~state.protected)
        if not len(ids):
            return None, {}
        p = self.probabilities(state.x2[ids])
        cover = state.coverage()[ids]
        mass = state.mass[ids]
        regions = ((state.x2[ids] * 4 >= (self.hi + self.lo) / 2) @ np.array([1, 2, 4])) + 1
        choices = [0] + sorted(set(regions.tolist()))
        region = pick(2, choices, lambda r: feature(scale=level, region=r,
                      p=float(p[regions == r].mean() if r else p.mean())), "region")
        layout_options = list(range(10)) if family == "Spread" else [0, 1, 2, 3]
        layout = pick(5, layout_options, lambda j: feature(scale=level, region=region, layout=j), "layout")
        rank = (-np.log(p.clip(1e-5, 1)) / (1 + .35 * cover + .05 * mass)
                if layout != 1 else -np.log(p.clip(1e-5, 1)))
        if layout == 2:
            rank = -cover - .1 * mass
        if layout == 3 and family != "Spread":
            rank = -mass + (1 - p) / 2
        mask = (regions == region) if region else np.ones(len(ids), dtype=bool)
        if family == "Spread" and layout >= 2:
            mask &= ((state.x2[ids] % 2) @ np.array([1, 2, 4])) == layout - 2
        order = ids[np.flatnonzero(mask)[np.argsort(-rank[mask], kind="stable")]]
        if not len(order):
            return None, {}
        if family in ("Prune", "Spread"):
            n = len(state.x2)
            if level == 2:
                amounts = (list(PRUNE_FRACTIONS) + [.06] if family == "Prune"
                           else list(PRUNE_FRACTIONS) + [16, 32, 64, 128, 192, 256])
                amount = pick(4, amounts, lambda a: feature(scale=level, region=region,
                              amount=a if a < 1 else a/n, layout=layout), "amount")
                count = min(len(order), max(1, round(amount*n) if amount < 1 else int(amount)))
                removed = order[:count]
            else:
                ancestor, mapping, sizes = group(state.x2, level - 2)
                blocked = np.bincount(mapping, weights=state.protected, minlength=len(ancestor)) > 0
                # Whole-parent candidates omit parents with an expensive occupied subtree.
                parent = mapping[order]
                parent = parent[(~blocked[parent]) & (sizes[parent] <= 16)]
                parent = parent[np.sort(np.unique(parent, return_index=True)[1])]
                if not len(parent):
                    return None, {}
                sizes_available = [a for a in (1, 4, 16, 32, 64) if a <= len(parent)]
                amount = pick(4, sizes_available, lambda a: feature(scale=level, region=region,
                              amount=a/n, layout=layout), "amount")
                removed = np.flatnonzero(np.isin(mapping, parent[:amount]))
            x = state.points[~np.isin(state.i2, removed)]
            return x, dict(scale=level, region=region, layout=layout, amount=amount,
                           x2_removed=len(removed), source=state.x2[removed[0]].tolist())
        if family == "FinePrune":
            indices = np.flatnonzero((state.i2 == order[0]) & (state.mass1[state.i1] > 1) & ~state.edge)
            if not len(indices):
                return None, {}
            where = draw.pick(4, [feature(region=region, amount=i / len(indices)) for i in range(len(indices))])
            return np.delete(state.points, indices[where], axis=0), dict(source=state.x2[order[0]].tolist(), region=region)
        return self.transfer(state, draw, family, depth, order, region, layout, forced)

    def transfer(self, state, draw, family, depth, order, region, layout, forced):
        candidates = list(map(int, order[:24]))
        allow = [self.feature(family, depth, 2, region, source=state.x2[i],
                              cover=float(state.coverage()[i])) for i in candidates]
        index = draw.pick(6, allow)
        i = candidates[index]
        src = state.x2[i]
        parent = src // 2
        targets = 2 * parent + SLOTS
        if family == "Merge":
            _, near = cKDTree(state.x2).query(src, k=min(25, len(state.x2)))
            targets = state.x2[np.atleast_1d(near)]
            targets = targets[np.any(targets != src, axis=1)]
        else:
            targets = targets[state.index.find(targets) < 0]
        here = state.points[state.i2 == i]
        if family == "Add":
            here = here[:1]
        placements = []
        x1_lookup = RowIndex(state.x1)
        for dst in targets:
            for offset in (np.zeros(3, dtype=int), *SLOTS[1:]):
                moved = here + (dst - src)*4 + offset
                if (np.all(moved >= state.lo) and np.all(moved <= state.hi)
                        and np.all(moved//4 == dst) and np.all(x1_lookup.find(moved//2) < 0)):
                    placements.append((dst, moved, offset))
        if not placements:
            return None, {}
        dsts = list(dict.fromkeys(tuple(z[0]) for z in placements))
        dst = dsts[draw.pick(3, [self.feature(family, depth, 2, region, source=src,
                                              dest=np.asarray(c)) for c in dsts])]
        options = [v for v in placements if tuple(v[0]) == dst]
        j = draw.pick(7, [self.feature(family, depth, 2, region, layout=k, source=src,
                                      dest=v[0]) for k, v in enumerate(options)])
        result = state.points if family == "Add" else state.points[state.i2 != i]
        return unique_rows(np.r_[result, options[j][1]]), dict(source=src.tolist(), destination=list(map(int, dst)),
                                                                layout=j, region=region)

    def count_action(self, state, draw, depth, directive):
        deltas0, deltas1 = list(N0_DELTAS), list(N1_DELTAS)
        family = "Count"
        i = draw.pick(3, [self.feature(family, depth, d1=a) for a in deltas1],
                      deltas1.index(directive["d1"]) if directive else None)
        d1 = deltas1[i]
        j = draw.pick(4, [self.feature(family, depth, d0=a, d1=d1) for a in deltas0],
                      deltas0.index(directive["d0"]) if directive else None)
        d0 = deltas0[j]
        layout = draw.pick(5, [self.feature(family, depth, layout=k, d0=d0, d1=d1)
                               for k in self.layouts], directive["layout"] if directive else None)
        x = resize_counts(state, round(len(self.source)*(1+d0)),
                          round(len(self.initial.x1)*(1+d1)), layout)
        return x, dict(d0=d0, d1=d1, layout=layout)

    def build(self, draw, stages=3, forced=(), local_only=False, banned=None, joint=False):
        state, trace = self.initial, []
        for depth in range(stages):
            legal = list(FAMILIES)
            if local_only:
                legal.remove("Spread")
                legal.remove("Count")
            elif joint:
                legal.append("Joint")
            if depth == 0 and banned in legal:
                legal.remove(banned)
            directive = forced[depth] if depth < len(forced) else None
            family = legal[draw.pick(0, [self.feature(f, depth) for f in legal],
                                     legal.index(directive["family"]) if directive else None)]
            if family == "Stop":
                break
            if family == "Count":
                x, row = self.count_action(state, draw, depth, directive)
            elif family == "Joint":
                families = ("Prune", "Spread")
                branch = draw.pick(6, [self.feature(f, depth) for f in families],
                                   families.index(directive["structure"]) if directive else None)
                name = families[branch]
                x, edit = self.structural(state, draw, name, depth, directive.get("edit") if directive else None)
                detail = {}
                if x is not None:
                    interim = Occupancy(x, self.lo, self.hi)
                    amended, detail = self.count_action(interim, draw, depth,
                                                        directive.get("counts") if directive else None)
                    if amended is not None:
                        x = amended
                row = dict(structure=name, edit=edit, counts=detail)
            else:
                x, row = self.structural(state, draw, family, depth, directive)
            if x is None or np.array_equal(x, state.points):
                trace.append(dict(family=family, applied=False, **row))
                continue
            before = state
            state = Occupancy(x, self.lo, self.hi)
            trace.append(dict(family=family, applied=True, delta_n=[len(state.points)-len(before.points),
                        len(state.x1)-len(before.x1), len(state.x2)-len(before.x2)], **row))
        feature = self.plan_features(state, trace)
        return Plan(state.points, trace, feature, torch.stack(draw.logs).sum(),
                    torch.stack(draw.entropies).mean(), draw.choices)

    def plan_features(self, state, trace):
        family = next((r["family"] for r in trace if r["applied"]), "Stop")
        changed = RowIndex(state.x2).find(self.initial.x2) < 0
        added = RowIndex(self.initial.x2).find(state.x2) < 0
        p = self.probabilities(self.initial.x2[changed])
        support = self.initial.coverage()[changed] if changed.any() else np.empty(0)
        z = self.feature(family, len(trace), d0=len(state.points)/len(self.source)-1,
                         d1=len(state.x1)/len(self.initial.x1)-1,
                         d2=len(state.x2)/len(self.initial.x2)-1,
                         rate=(np.log(p.clip(1e-5,1)).sum()) / max(1, self.bits*np.log(2)),
                         p=float(p.mean()) if len(p) else .5,
                         cover=float(support.mean()) if len(support) else 0.)
        z[28:31] = (changed.mean(), added.sum()/len(self.initial.x2),
                    sum(r["applied"] for r in trace)/4 + .5*(family == "Joint"))
        if self.population is not None:
            z[16:19] = self.population
        return z
