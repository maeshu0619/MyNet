"""Use the original conditional policy with optional surface-supported open cells."""
from itertools import groupby
import numpy as np
from experiments.route9_patch_rd.patch import apply
from scipy.spatial import cKDTree
from experiments.route10.proposal import Space as BaseSpace
from experiments.route9.array_ops import unique_rows
from experiments.route9_allseries.measure import key
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from .expanded import expanded_pool


class Space(BaseSpace):
    def __init__(self, points, reference, context, origin, width, bits, seed, *, expanded=False, amounts=(1, 2, 4), restore_radius=3.):
        self.amounts = tuple(amounts)
        if not expanded:
            super().__init__(points,reference,context,origin,width,bits,seed)
            return
        self.patches,self.by_level=expanded_pool(points,reference,context,origin,seed,restore_radius=restore_radius)
        self.points,self.origin=points,origin
        self.width,self.bits=width,bits
        low,high=self.patches.box
        self.low,self.extent=low,np.maximum(high-low,1)
        self.occupied=RowIndex(unique_rows(points//2))
        self.reference=cKDTree(reference)
        self.base_key=key(points,origin)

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
                amounts = [n for n in self.amounts if feasible >= n - 1]
                if not amounts:
                    return None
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
