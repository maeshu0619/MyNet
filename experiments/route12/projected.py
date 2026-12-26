"""Exact second-stage structural inputs from original X0 and sparse Plans.

Does not infer CNN probabilities or SR outputs from local occupancy. Those
nonlocal observations remain explicit inputs from the unchanged Codec.
"""
from types import SimpleNamespace
from itertools import groupby
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from experiments.route9_rd_explore.swaps import Groups
from experiments.route9.array_ops import unique_rows
from experiments.route9_allseries.measure import key
from experiments.route10.proposal import Space as BaseSpace
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from .plan import Plan,Hierarchy,rows,subtract
from .projected_pool import pool


class OverlayTree:
    """Exact nearest distance after sparse deletion/addition; no edited full tree."""
    def __init__(self,original,plan,tree=None):
        self.original,self.plan=original,plan
        self.base=tree or cKDTree(original)
        self.removed=RowIndex(plan.remove)
        self.added=cKDTree(plan.add) if len(plan.add) else None
        self.materialized_reference_points=0
        # Large deleted regions make repeated nearest-neighbor expansion costly.
        # Keep additions separate; construct only a survivor reference index,
        # never a combined edited point cloud. This fallback is explicit.
        if len(plan.remove)>len(original)//10:
            survivors=original[self.removed.find(original)<0]
            if len(survivors):
                self.base=cKDTree(survivors);self.original=survivors
                self.removed=RowIndex(np.empty((0,3),dtype=np.int64))
                self.materialized_reference_points=len(survivors)

    def query(self,query,k=1):
        if k!=1:raise ValueError('Only exact nearest distances are used by old proposal features')
        shape=np.asarray(query).shape[:-1]
        query=np.asarray(query,dtype=float).reshape(-1,3)
        additions=self.added.query(query)[0] if self.added is not None else np.full(len(query),np.inf)
        answer=np.array(additions,copy=True)
        pending=np.arange(len(query));n=1
        while len(pending):
            distances,indices=self.base.query(query[pending],k=n)
            distances=np.asarray(distances).reshape(len(pending),n).copy()
            lower_bound=distances[:,-1].copy()
            indices=np.asarray(indices).reshape(len(pending),n)
            bad=self.removed.find(self.original[indices.reshape(-1)]).reshape(indices.shape)>=0
            distances[bad]=np.inf
            best=distances.min(1)
            good=np.isfinite(best)|(lower_bound>=additions[pending])
            answer[pending[good]]=np.minimum(best[good],additions[pending[good]])
            pending=pending[~good]
            if n==len(self.original):break
            n=min(len(self.original),n*2)
        return answer.reshape(shape),np.full(shape,-1,dtype=int)


class OverlayGroups:
    def __init__(self,base,plan,keys,counts,size=4):
        self.base,self.plan=base,plan
        self.keys,self.counts=keys,counts
        self.index=RowIndex(keys)
        self.deleted=Groups(plan.remove,size) if len(plan.remove) else None
        self.added=Groups(plan.add,size) if len(plan.add) else None

    def __getitem__(self,index):
        cell=self.keys[index:index+1]
        j=self.base.index.find(cell)[0]
        original=self.base[j] if j>=0 else np.empty((0,3),dtype=np.int64)
        remove,add=np.empty((0,3),dtype=np.int64),np.empty((0,3),dtype=np.int64)
        if self.deleted is not None:
            j=self.deleted.index.find(cell)[0]
            if j>=0:remove=self.deleted[j]
        if self.added is not None:
            j=self.added.index.find(cell)[0]
            if j>=0:add=self.added[j]
        return rows(np.r_[subtract(original,remove),add])


def bounds(original,plan,orders=None):
    index=RowIndex(plan.remove);result=[]
    for axis in range(3):
        order=orders[axis] if orders is not None else np.argsort(original[:,axis],kind='stable')
        values=[]
        for ids in (order,order[::-1]):
            value=None
            for j in ids:
                if index.find(original[j:j+1])[0]<0:
                    value=original[j,axis];break
            values.append(value)
        if len(plan.add):
            values[0]=min(values[0],plan.add[:,axis].min()) if values[0] is not None else plan.add[:,axis].min()
            values[1]=max(values[1],plan.add[:,axis].max()) if values[1] is not None else plan.add[:,axis].max()
        if values[0] is None:raise ValueError('Empty projected geometry')
        result.append(values)
    return np.array(result)[:,0],np.array(result)[:,1]


class OriginalGeometry:
    """Weight-independent primitives for an exactly hashed unedited integer input."""
    def __init__(self,original):
        self.hierarchy=Hierarchy(original,range(1,3))
        self.groups=Groups(original,4)
        self.tree=cKDTree(original)
        self.orders=[np.argsort(original[:,axis],kind='stable') for axis in range(3)]


class Space(BaseSpace):
    def __init__(self,original,first_plan,root_plan,context,origin,width,bits,seed,base=None):
        self.original,self.first_plan=original,first_plan
        self.compiled={}
        base=base or OriginalGeometry(original)
        h,base_groups=base.hierarchy,base.groups
        keys,counts=h.update(first_plan,2);root_keys,root_counts=h.update(root_plan,2)
        self.half=h.update(first_plan,1)[0]
        original_tree=base.tree
        self.reference=OverlayTree(original,root_plan,original_tree)
        p=SimpleNamespace(cells=OverlayGroups(base_groups,first_plan,keys,counts),
                          root=OverlayGroups(base_groups,root_plan,root_keys,root_counts),
                          parents=Groups(keys,2),box=bounds(original,first_plan,base.orders))
        coords,probabilities=context
        p.context=RowIndex(coords+origin//4)
        probability=np.clip(probabilities.astype(float),1e-6,1-1e-6)
        p.logit=np.log2(probability/(1-probability))
        self.patches,self.by_level=pool(p,self.reference,self.half,seed)
        self.points=range(h.n0(first_plan))  # Only len() is used by the old 19-D vector.
        self.origin,self.width,self.bits=origin,width,bits
        low,high=p.box;self.low,self.extent=low,np.maximum(high-low,1)
        self.occupied=RowIndex(self.half)
        self.base_key=(keys.tobytes(),np.array([len(self.points),len(self.half)],dtype=np.int64).tobytes(),tuple(origin))

    def finish(self,moves):
        extra=Plan(np.concatenate([m.remove for m in moves]),np.concatenate([m.add for m in moves]))
        # Actual whole-X0 materialization is delayed until a completed candidate
        # is needed for the explicitly permitted Codec preview.
        compiled=self.first_plan.then(extra,self.original)
        points=compiled.apply(self.original)
        self.compiled[hashlib.sha256(points.tobytes()).hexdigest()]=compiled
        return points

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
        points = self.finish(moves)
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
