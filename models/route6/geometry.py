"""GT固定KD-treeとMPEG規約に近い幾何評価。Codecの微分は行わない。"""
import time
import numpy as np
from scipy.spatial import cKDTree


def tie_edges(query, target, tree=None, tolerance=0.):
    """MPEGと同じ最大30近傍。上限に達した同距離点は曖昧として通知する。"""
    tree = tree or cKDTree(target)
    sources, targets = [], []
    ambiguous = False
    for start in range(0, len(query), 32768):
        q = query[start:start+32768]
        k = min(2, len(target))
        dist, ids = tree.query(q, k=k, workers=2)
        if k == 1:
            sources.append(np.arange(start, start+len(q))); targets.append(ids)
            continue
        tied = abs(dist[:, 1]**2 - dist[:, 0]**2) <= tolerance
        one = np.flatnonzero(~tied)
        sources.append(start+one); targets.append(ids[one, 0])
        if tied.any():
            rows = np.flatnonzero(tied)
            d, j = tree.query(q[rows], k=min(30, len(target)), workers=2)
            mask = abs(d**2-d[:, :1]**2) <= tolerance
            ambiguous |= bool(len(target) > 30 and mask[:, -1].any())
            a, b = np.nonzero(mask)
            sources.append(start+rows[a]); targets.append(j[a, b])
    return np.concatenate(sources), np.concatenate(targets), ambiguous


class GeometryReference:
    def __init__(self, gt, normals, base):
        self.gt = np.asarray(gt, dtype=np.float64)
        self.normals = np.asarray(normals, dtype=np.float64)
        self.base = np.asarray(base, dtype=np.float64)
        if self.normals.shape != self.gt.shape or not np.isfinite(self.normals).all():
            raise ValueError('GT法線が不足/不正。代替D2を生成しない')
        self.gt_tree = cKDTree(self.gt)
        self.forward_distance, self.forward_index = cKDTree(self.base).query(self.gt, workers=2)
        self.reverse_distance = self.gt_tree.query(self.base, workers=2)[0]

    def d1(self, mine, incremental=True):
        started = time.perf_counter()
        mine = np.asarray(mine, dtype=np.float64)
        if not len(mine): raise ValueError('空点群')
        # 座標byteの一致で、量子化済み集合の合法Add/Pruneを特定する。
        def key(x): return np.ascontiguousarray(x).view(np.dtype((np.void, 24))).ravel()
        bk, mk = key(self.base), key(mine)
        _, bi, mi = np.intersect1d(bk, mk, assume_unique=True, return_indices=True)
        removed = np.ones(len(bk), bool); removed[bi] = False
        added = np.ones(len(mk), bool); added[mi] = False
        fallback = not incremental or removed.sum()+added.sum() > .05*len(bk)
        affected = removed[self.forward_index].copy()
        if not fallback and added.any():
            radius = float(self.forward_distance.max())+1e-10
            for near in self.gt_tree.query_ball_point(mine[added], radius, workers=2):
                affected[near] = True
            fallback = affected.mean() > .5
        tree = cKDTree(mine)
        if fallback:
            f = tree.query(self.gt, workers=2)[0]**2
            r = self.gt_tree.query(mine, workers=2)[0]**2
        else:
            f = self.forward_distance**2
            f[affected] = tree.query(self.gt[affected], workers=2)[0]**2
            r = np.empty(len(mine)); r[mi] = self.reverse_distance[bi]**2
            if added.any(): r[added] = self.gt_tree.query(mine[added], workers=2)[0]**2
        return dict(d1_mse=float(max(f.mean(), r.mean())), CD=float(f.mean()+r.mean()),
                    max_distance=float(np.sqrt(max(f.max(), r.max()))), affected_GT=int(affected.sum()),
                    fallback_full=bool(fallback), seconds=time.perf_counter()-started)

    def full(self, mine):
        """GT→MINEで法線転送後、両方向の同距離投影誤差を平均する。"""
        started = time.perf_counter()
        mine = np.asarray(mine, dtype=np.float64)
        tree = cKDTree(mine)
        src, dst, ambiguity = tie_edges(self.gt, mine, tree, 0.)
        sums = np.zeros_like(mine); count = np.bincount(dst, minlength=len(mine))
        np.add.at(sums, dst, self.normals[src])
        n = sums / count.clip(1)[:, None]
        missing = np.flatnonzero(count == 0)
        if len(missing):
            a, b, bad = tie_edges(mine[missing], self.gt, self.gt_tree, 0.)
            sums = np.zeros((len(missing), 3)); np.add.at(sums, a, self.normals[b])
            n[missing] = sums / np.bincount(a, minlength=len(missing))[:, None]
            ambiguity |= bad
        values = []
        for x, y, normal, kd in [(self.gt, mine, n, tree), (mine, self.gt, self.normals, self.gt_tree)]:
            a, b, bad = tie_edges(x, y, kd, 1e-8)
            projection = ((x[a]-y[b])*normal[b]).sum(1)**2
            per = np.bincount(a, weights=projection, minlength=len(x))/np.bincount(a, minlength=len(x))
            values.append(float(per.mean())); ambiguity |= bad
        result = self.d1(mine, incremental=False)
        result.update(d2_mse=max(values), D2_requires_native=ambiguity, d2_delta_method='full normal transfer; no unsafe local approximation', full_seconds=time.perf_counter()-started)
        return result
