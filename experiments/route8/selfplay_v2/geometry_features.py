"""現在のNative活性座標と入力GT占有の対応。候補PSNRや報酬は読まない。"""
from functools import lru_cache
import numpy as np
from scipy.spatial import cKDTree
from utils.bdrate.io import read_vertices
from experiments.native_rd_search.pilot import header


@lru_cache(maxsize=2)
def ground(path):
    x = np.unique(np.rint(read_vertices(path)[0]).astype(np.int64), axis=0)
    cells, count = np.unique(x//4, axis=0, return_counts=True)
    parents = np.unique(x//2, axis=0);pc, pn = np.unique(parents//2, axis=0, return_counts=True)
    return cKDTree(x), dict(zip(map(tuple, cells), count/64.)), dict(zip(map(tuple, pc), pn/8.))


@lru_cache(maxsize=4)
def activation(path, origin=(0, 0, 0)):
    c = np.load(path)
    logits = c['logits'].reshape(-1).astype(np.float64)
    p = 1/(1+np.exp(-np.clip(logits, -30, 30)))
    xyz = c['coordinates'][:, -3:].astype(np.int64)+np.asarray(origin, np.int64)
    cells, inverse, sizes = np.unique(xyz//4, axis=0, return_inverse=True, return_counts=True)
    index = dict(zip(map(tuple, cells), range(len(cells))))
    order = np.argsort(inverse, kind='stable');offset = np.r_[0, np.cumsum(sizes)]
    return xyz, p, index, order, offset


def observe(inp, entry):
    tree, density, parents = ground(inp['grid'])
    # 物理原点を取り除き、GT整数格子とNative内部格子を対応させる。
    physical = np.asarray(header(inp['prune']['actual']['streams'][1])['origin'])
    origin = physical-np.asarray(entry['origin'])/inp['baseline']['voxel_size']
    if not np.allclose(origin, np.rint(origin), atol=1e-6, rtol=0):
        raise ValueError('NativeとGT占有の原点対応が整数格子でない')
    origin = np.rint(origin).astype(np.int64)
    xyz, p, lookup, order, offset = activation(inp['logits'], tuple(origin))
    ids = np.linspace(0, len(xyz)-1, min(len(xyz), 4096)).astype(int)
    distance = tree.query(xyz[ids], k=1, workers=2)[0]
    ordered = np.argsort(p[ids], kind='stable')
    # 現在のclassifierの6つの確率順位帯。候補別の復号やMPEG測定ではない。
    global_features = []
    for group in np.array_split(ordered, 6):
        d = distance[group]
        global_features.extend([float(np.mean(d == 0)) if len(d) else 0.,
                                float(np.minimum(d, 2.).mean()/2) if len(d) else 0.])
    def local(src, dst):
        values = []
        for cell in (src, dst):
            k = tuple(cell);i = lookup.get(k)
            if i is None:
                values.extend([density.get(k, 0.), parents.get(k, 0.), 0., 0., 0., 1.]);continue
            ids = order[offset[i]:offset[i+1]]
            d = tree.query(xyz[ids], k=1, workers=2)[0]
            values.extend([density.get(k, 0.), parents.get(k, 0.), float(p[ids].mean()), float(p[ids].std()),
                           float(np.mean(d == 0)), float(np.minimum(d, 2.).mean()/2)])
        return np.asarray(values, np.float32)
    return np.asarray(global_features, np.float32), local
