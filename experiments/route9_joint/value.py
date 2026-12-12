"""学習済みRootを共有し、実測D1/D2から候補の価値を学習する。"""
from itertools import product

import numpy as np
import torch
from torch import nn

from experiments.route9.geometry import SparseState
from experiments.route9.sampling import choose as choose_root
from experiments.route9_refine.coverage import LocalCoverage, dispersed_prune
from experiments.route9_refine.rollout import choose as choose_follow
from .common import SETTINGS


NEAR = np.array(list(product((-1, 0, 1), repeat=3)))
SLOTS = np.array(list(product(range(4), repeat=3)))
N_FEATURES = 24


class ValuePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(
            nn.Linear(N_FEATURES, 24), nn.Tanh(), nn.Linear(24, 2)
        )
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def forward(self, features):
        return self.predict(features)

    def scores(self, features):
        # 0番の保護済み後続行動を厳密な比較原点として扱う。
        return torch.cat((features.new_zeros(1), -self(features[1:]).amax(dim=1)))


def initial_state(env, reference, settings, voxel):
    env.prepare(voxel)
    with torch.no_grad():
        action, _, audit = choose_root(
            reference, env, 0, settings, SETTINGS, settings["structural_budget"], True
        )
    row, done = env.transition(action, root=True)
    return row, done, audit


def restore_counts(state, action, coverage):
    # 削除X2を復活させず、近くの存続X2の中だけでN0/N1を戻す。
    missing0, missing1 = state.n0 - action["n0"], state.n1 - action["n1"]
    removed = set(map(tuple, action["removed"]))
    near = {
        tuple(c)
        for c in (np.asarray(action["removed"])[:, None, :] + NEAR).reshape(-1, 3)
    }
    cells = [c for c in sorted(near - removed) if c in state.occupied]
    if missing0 <= 0 or not cells or action["cost"] + missing0 > state.budget:
        return None
    occupied = set(tuple(p) for cell in cells for p in state.group(cell))
    candidates = np.concatenate([4 * np.asarray(cell) + SLOTS for cell in cells])
    valid = np.all((candidates >= state.lower) & (candidates <= state.upper), axis=1)
    points = [tuple(p) for p in candidates[valid] if tuple(p) not in occupied]

    def priority(point):
        p = np.asarray(point)
        cell = tuple(p // 4)
        count, center = coverage.cells.get(cell, (0, p))
        return -count, float(np.square(p - center).sum()), point

    points.sort(key=priority)
    selected, new_parents = set(), set()
    for point in points:
        if len(new_parents) == missing1:
            break
        parent = tuple(x // 2 for x in point)
        if parent not in state.parents and parent not in new_parents:
            selected.add(point)
            new_parents.add(parent)
    if len(new_parents) != missing1:
        return None
    for point in points:
        if len(selected) == missing0:
            break
        parent = tuple(x // 2 for x in point)
        if parent in state.parents or parent in new_parents:
            selected.add(point)
    if len(selected) != missing0:
        return None
    row = state.row(
        "Prune",
        remove=action["remove"],
        add=sorted(selected),
        src=action["src"],
        dst=action["dst"],
    )
    if (
        row is None
        or row["n0"] != state.n0
        or row["n1"] != state.n1
        or set(map(tuple, row["removed"])) != removed
        or row["activated"]
    ):
        return None
    return dict(row, scope=action["scope"], layout="dispersed_compensated")


def features(env, state, coverage, action):
    positions = np.asarray(action.get("removed", [])).reshape(-1, 3)
    count = len(positions)
    result = list(coverage.features(state, action))
    masses = [state.cell_count[tuple(p)] for p in positions]
    priors = [env.native.get(tuple(p), 0.5) for p in positions]
    center = positions.mean(axis=0) if count else np.zeros(3)
    # すべての削除セルについて分布、サイズ、局所占有のばらつきを観測する。
    result.extend(
        [
            np.log1p(count) / 5,
            np.log1p(sum(masses)) / 8 if count else 0.0,
            float(np.mean(np.equal(masses, 1))) if count else 0.0,
            float(np.mean(priors)) if count else 0.0,
            float(np.std(priors)) if count else 0.0,
            np.sqrt(((positions - center) ** 2).mean()) / max(np.mean(state.extent), 1)
            if count
            else 0.0,
            len({tuple(p // 2) for p in positions}) / max(count, 1),
            np.log(env.v / env.entry["nearest_median"]),
            np.log1p(env.current["bits"]) / 12,
            len(action.get("add", [])) / max(action.get("cost", 1), 1),
            float(action.get("layout") == "dispersed"),
            float(action.get("layout") == "dispersed_compensated"),
        ]
    )
    return result


def candidates(env, reference, config, compound, root_anchor=False):
    # 退避候補は現行Amount版の単独推論で選ばれる行動そのもの。
    baseline = dict(family="Stop")
    if not root_anchor:
        with torch.no_grad():
            baseline, _, _ = choose_follow(
                reference, env, 1, config, SETTINGS, config["structural_budget"], True
            )
    state = SparseState(env, config["structural_budget"])
    coverage = LocalCoverage(env.grid)
    rows = [baseline]
    seen = set()
    for proposal in dispersed_prune(state, coverage, [4, 16, 64]):
        signature = frozenset(map(tuple, proposal["remove"]))
        if signature in seen:
            continue
        seen.add(signature)
        rows.append(proposal)
        if compound:
            revised = restore_counts(state, proposal, coverage)
            if revised is not None:
                rows.append(revised)
    values = [np.zeros(N_FEATURES)] + [
        features(env, state, coverage, row) for row in rows[1:]
    ]
    return rows, torch.tensor(np.asarray(values), dtype=torch.float32)


@torch.no_grad()
def select_follow(policy, env, reference, config, compound, root_anchor, min_voxel):
    if env.v < min_voxel:
        return dict(family="Stop"), [], 1.0
    rows, x = candidates(env, reference, config, compound, root_anchor)
    score = policy.scores(x)
    j = int(score.argmax())
    return rows[j], score.tolist(), float((score / 0.4).softmax(0)[j])
