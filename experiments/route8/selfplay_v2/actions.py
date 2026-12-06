"""疎な実座標候補、Native実証済み等価候補、推論で取得できる特徴。"""
import hashlib
import json
import numpy as np
import torch
from scipy.spatial import cKDTree
from experiments.route8.selfplay.actions import canonical, counts, FAMILIES, SLOTS
from models.route7.features import action_features
from models.route8.features import context_extra, encode_extra


def roots(inp):
    from experiments.native_rd_search.pilot import header
    n0, n1 = header(inp['baseline']['actual']['streams'][1])['counts']
    rows = [dict(kind='NoEdit', family='Stop', n0=0, n1=0, ratio0=1., ratio1=1.),
            dict(kind='NoEdit', family='StartGT', n0=n0, n1=n1,
                 ratio0=n0/inp['n0'], ratio1=n1/inp['n1'])]
    # 教師の選択ラベルは使用せず、実現可能性を満たす共通count範囲を被覆する。
    for r1 in (.85, .90, .95, 1., 1.025, 1.05, 1.10):
        for r0 in (.90, .925, .95, .975, 1., 1.025, 1.05, 1.075, 1.10):
            a, b = round(inp['n0']*r0), round(inp['n1']*r1)
            if not inp['n2'] <= b <= 8*inp['n2'] or not b <= a <= 8*b:
                continue
            same = (a, b) == (inp['n0'], inp['n1'])
            rows.append(dict(kind='Prune100' if same else 'Count',
                family='StartPrune' if same else 'Count', n0=a, n1=b,
                ratio0=a/inp['n0'], ratio1=b/inp['n1']))
    return rows


def key(action):
    return hashlib.sha256(json.dumps(action, sort_keys=True).encode()).hexdigest()


def proposals(points, inp, native, seed, width=.01, limit=24):
    x = canonical(points)
    cells, inverse, sizes = np.unique(x//4, axis=0, return_inverse=True, return_counts=True)
    lower, upper = x.min(0), x.max(0)
    occupied = set(map(tuple, cells))
    parent, pc = np.unique(x//2, axis=0, return_counts=True)
    parent_count = dict(zip(map(tuple, parent), map(int, pc)))
    rng = np.random.RandomState(seed)
    # 位置の探索乱数は方策sampleとは別記録。Native確率による採択はしない。
    selected = rng.choice(len(cells), min(limit, len(cells)), replace=False)
    rows = [dict(kind='Count', family='Stop', n0=inp['n0'], n1=inp['n1'], ratio0=1., ratio1=1.)]
    for d0, d1 in ((-width, 0), (width, 0), (0, -2*width), (0, 2*width),
                   (-width, -2*width), (width, 2*width), (-width/2, 0), (width/2, 0)):
        a, b = round(inp['n0']*(1+d0)), round(inp['n1']*(1+d1))
        if inp['n2'] <= b <= 8*inp['n2'] and b <= a <= 8*b:
            rows.append(dict(kind='Count', family='Count', n0=a, n1=b,
                ratio0=a/inp['n0'], ratio1=b/inp['n1']))
    def add(family, remove, insert, src, dst):
        remove, insert = canonical(remove), canonical(insert)
        changes = {}
        for p in remove:
            q = tuple(p//2); changes[q] = changes.get(q, 0)-1
        for p in insert:
            q = tuple(p//2); changes[q] = changes.get(q, 0)+1
        n0 = inp['n0']+len(insert)-len(remove)
        n1 = inp['n1']+sum(int(parent_count.get(p, 0)+d > 0)-int(parent_count.get(p, 0) > 0) for p, d in changes.items())
        rows.append(dict(kind='Count', family=family, remove=remove.tolist(), add=insert.tolist(),
            src=src.tolist(), dst=dst.tolist(), n0=n0, n1=n1,
            ratio0=n0/inp['n0'], ratio1=n1/inp['n1']))
    order = np.argsort(inverse, kind='stable');offset = np.r_[0, np.cumsum(sizes)]
    tree = cKDTree(x); seen_empty = set()
    for i in selected:
        c = cells[i]; group = x[order[offset[i]:offset[i+1]]]
        empty = [c//2*2+s for s in SLOTS if tuple(c//2*2+s) not in occupied]
        rng.shuffle(empty)
        legal_empty = []
        for dst in empty[:2]:
            near = x[int(tree.query(dst*4+1.5)[1])]
            p = np.minimum(np.maximum(near, dst*4), dst*4+3)
            p = np.minimum(np.maximum(p, lower), upper)
            if tuple(p//4) != tuple(dst):
                continue
            legal_empty.append(dst)
            if tuple(dst) not in seen_empty:
                add('Add', [], [p], dst, dst); seen_empty.add(tuple(dst))
        # bboxを保持できる候補だけを生成する。
        if np.any(group == lower) or np.any(group == upper):
            continue
        add('Prune', group, [], c, c)
        for dst in legal_empty[:2]:
            moved = group+(dst-c)*4
            if np.all(moved >= lower) and np.all(moved <= upper):
                add('Swap', group, moved, c, dst)
        p = group[rng.randint(len(group))]
        if parent_count[tuple(p//2)] > 1:
            add('FinePrune', [p], [], c, c)
        near = canonical(np.r_[p+np.eye(3, dtype=np.int64), p-np.eye(3, dtype=np.int64)])
        have = set(map(tuple, group));rng.shuffle(near)
        legal = [v for v in near if tuple(v//4) == tuple(c) and tuple(v) not in have
                 and np.all(v >= lower) and np.all(v <= upper)]
        for pnew in legal[:2]:
            add('FineAdd', [], [pnew], c, c)
    # 完全に同一の操作だけはNative未確認でも安全に統合できる。
    unique = {}; result = []
    for a in rows:
        signature = json.dumps({k: a[k] for k in ('family', 'n0', 'n1', 'remove', 'add') if k in a}, sort_keys=True)
        if signature not in unique:
            unique[signature] = True; result.append(a)
    return result


def features(inp, entry, rows, points=None, native=None, phase=0, mode='A'):
    context, quantiles = context_extra(inp, entry)
    extra = encode_extra(context, quantiles, rows)
    s = np.zeros((len(rows), 41), np.float32)
    b = np.zeros((len(rows), 32), np.float32)
    cells = canonical(points//4) if points is not None else np.empty((0, 3), np.int64)
    occupied = set(map(tuple, cells)); native = native or {}
    if len(cells):
        minimum = cells.min(0); extent = np.maximum(np.ptp(cells, 0), 1)
    if mode in ('B', 'C', 'D'):
        # Nativeの活性座標とclassifier特徴。品質測定値を読み込まない。
        cache = np.load(inp['logits']);p = 1/(1+np.exp(-np.clip(cache['logits'].reshape(-1), -30, 30)))
        b[:, :8] = np.quantile(p, np.linspace(0, 1, 8))
        low = np.load(inp['low']);low = low[:, -3:]
        b[:, 8:11] = np.log1p(np.ptp(low, 0))/10
        b[:, 11:14] = [inp['n0']/max(inp['n1'], 1)/8, inp['n1']/max(inp['n2'], 1)/8,
                       len(low)/max(float(np.prod(np.ptp(low, 0)+1)), 1)]
    # 残り行動数とRoot/継続を明示。A/B/C全てに必要な状態情報。
    b[:, 30:] = [phase/2, (2-phase)/2]
    local_geometry = None
    if mode in ('C', 'D'):
        from experiments.route8.selfplay_v2.geometry_features import observe
        global_geometry, local_geometry = observe(inp, entry)
        b[:, 18:30] = global_geometry
    for i, a in enumerate(rows):
        s[i, FAMILIES.index(a['family'])] = 1
        b[i, 14:18] = [a['ratio0']-1, a['ratio1']-1,
                       np.log(max(a['n0'], 1)/max(inp['n0'], 1)),
                       np.log(max(a['n1'], 1)/max(inp['n1'], 1))]
        if mode == 'D':
            # 状態とCountを明示的に交差させる。単なる共通biasでは量選択へ効きにくい。
            # 0.1は相対count変化10%の単位であり、勾配ノルムの強制調整ではない。
            b[i, 18:24] = global_geometry[::2]*(a['ratio0']-1)/.1
            b[i, 24:30] = (1-global_geometry[1::2])*(a['ratio1']-1)/.1
        if 'src' not in a:
            continue
        src, dst = np.array(a['src']), np.array(a['dst'])
        before = src//2*2+SLOTS
        flags = np.array([tuple(p) in occupied for p in before], np.float32); after = flags.copy()
        if a['family'] in ('Prune', 'Swap'):
            after[np.all(before == src, 1)] = 0
        if a['family'] in ('Add', 'Swap'):
            after[np.all(before == dst, 1)] = 1
        delta2 = int(a['family'] == 'Add')-int(a['family'] == 'Prune')
        s[i, 9:17], s[i, 17:25] = flags, after
        s[i, 25:29] = [(len(a['add'])-len(a['remove']))/max(inp['n0'], 1),
                       a['ratio1']-1, delta2/max(len(cells), 1), float(not np.array_equal(src//2, dst//2))]
        s[i, 29:32], s[i, 32:35] = (src-minimum)/extent, (dst-minimum)/extent
        s[i, 35:37] = [native.get(tuple(src), .5), native.get(tuple(dst), .5)]
        for j, c in enumerate((src, dst)):
            s[i, 37+j*2] = sum(tuple(c+v) in occupied for v in np.r_[np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)])/6
            s[i, 38+j*2] = sum(tuple(c+np.array(v)-1) in occupied for v in np.ndindex(3, 3, 3) if v != (1, 1, 1))/26
        if mode in ('C', 'D'):
            # 局所親子差分は既存41次元に保持し、重複欄はNative/GT被覆へ使う。
            b[i, 18:30] = local_geometry(src, dst)
    if mode == 'A':
        b[:, :30] = 0
    return tuple(torch.from_numpy(v) for v in (inp['context'], action_features(rows), extra, s, b))
