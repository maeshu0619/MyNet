"""整数GTの局所被覆と実編集量で、疎な合法候補を比較する。"""
import math
import time
from collections import defaultdict
from itertools import product

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows
from experiments.route9.geometry import SparseState
from experiments.route9.sampling import categorical, pick


OFFSETS = np.array(list(product(range(-1, 2), repeat=3)))
FEATURES = 12
FAMILIES = ('Stop', 'Count', 'Add', 'Prune', 'Swap', 'FineAdd', 'FinePrune')


class LocalCoverage:
    def __init__(self, grid):
        # GT量子化格子は状態遷移で変わらない。X2ごとにGT質量と重心を保存する。
        cells, inverse, counts = unique_rows(grid // 4, return_inverse=True, return_counts=True)
        centroids = np.stack([np.bincount(inverse, weights=grid[:, axis]) for axis in range(3)], axis=1)
        self.cells = {tuple(c): (int(n), x / n) for c, n, x in zip(cells, counts, centroids)}

    def features(self, state, action):
        activated = set(map(tuple, action.get('activated', [])))
        removed = set(map(tuple, action.get('removed', [])))
        touched = activated | removed
        features = np.zeros(FEATURES, dtype=np.float32)
        features[8:] = [math.log1p(action.get('cost', 0))/math.log(1025),
                        math.log1p(len(touched))/math.log(65),
                        action['ratio0'] - 1, action['ratio1'] - 1]
        if not touched:
            return features
        near = {tuple(c) for c in (np.array(list(touched))[:, None, :] + OFFSETS).reshape(-1, 3)}
        # 全変更を同時適用して近傍を評価する。消えるセル同士を代替と数えない。
        gt = [(c, self.cells[c]) for c in sorted(near) if c in self.cells]
        if not gt:
            features[7] = 1
            return features
        centers = np.array([centroid for _, (_, centroid) in gt])
        weights = np.array([n for _, (n, _) in gt], dtype=float)
        before = sorted(c for c in near if c in state.occupied)
        after = sorted((set(before) - removed) | activated)

        def distance(cells):
            if not cells:
                return np.full(len(centers), 3.)
            # セルの箱への距離。SR復号座標やMPEG誤差の予測値としては扱わない。
            arr = np.asarray(cells)
            # 近傍中心で照会し、箱への距離を比較する。本特徴は局所近似。
            _, inds = cKDTree(arr * 4 + 1.5).query(centers, k=min(8, len(arr)))
            boxes = arr[np.asarray(inds).reshape(len(centers), -1)] * 4
            delta = centers[:, None, :] - boxes
            gap = np.maximum(np.maximum(-delta, delta - 3), 0)
            return np.minimum(3, np.sqrt(np.sum(gap**2, axis=-1)).min(1)/4)

        old_dist, new_dist = distance(before), distance(after)
        change = new_dist - old_dist
        features[:8] = [np.average(old_dist, weights=weights), np.average(new_dist, weights=weights),
                        np.average(np.maximum(change, 0), weights=weights),
                        np.average(np.maximum(-change, 0), weights=weights),
                        np.max(change), np.average(change > 0, weights=weights),
                        sum(n for c, (n, _) in gt if c in removed)/weights.sum(),
                        sum(c not in self.cells for c in activated)/max(1, len(activated))]
        return features


def locations(leaves, count, phase):
    # 撮影順や座標中央の1候補に依存せず、主軸方向の区間を少数代表で被覆する。
    axis = int(np.argmax(np.ptp(leaves, axis=0)))
    order = np.argsort(leaves[:, axis], kind='stable')
    for group in np.array_split(order, min(count, len(order))):
        offset = (phase * 0.381966) % 1
        yield leaves[group[min(len(group)-1, int(offset*len(group)))]]


def guided_locations(state, family, leaves, coverage, count, phase):
    """幅広い位置に加え、GTの穴とNativeの観測から異なる候補を加える。"""
    broad = list(locations(leaves, count, phase))
    if family not in ('Add','Prune','Swap'):
        return broad
    prior = np.array([state.env.native.get(tuple(c), .5) for c in leaves])
    weights = np.array([coverage.cells.get(tuple(c), (0, None))[0] for c in leaves])
    if family == 'Add':
        # GTに点がある欠落セルと、Nativeで占有が予想された空セルを別々に被覆する。
        score = prior + (weights > 0)
    else:
        # 低占有確率かつGT質量の小さいセル。これを実測符号量とは見なさない。
        score = (1-prior)/(1 + np.log1p(weights))
    # 高い候補を一領域に集中させず、空間区間ごとに代表を取る。
    axis = int(np.argmax(np.ptp(leaves, axis=0)))
    order = np.argsort(leaves[:, axis], kind='stable')
    for ids in np.array_split(order,min(3,len(order))):
        broad.append(leaves[ids[np.argmax(score[ids])]])
    return np.unique(np.asarray(broad), axis=0)


def gt_add_variant(state, row, coverage):
    # 本来GTが支持する位置に、実X0編集を一つ置く候補。新規X2集合は維持する。
    additions = []
    for first in row['add']:
        cell = np.asarray(first)//4
        support = coverage.cells.get(tuple(cell))
        if support is None:
            additions.append(first)
            continue
        point = np.rint(support[1]).astype(np.int64)
        point = np.clip(np.clip(point,cell*4,cell*4+3),state.lower,state.upper)
        additions.append(point)
    candidate = state.row('Add', add=additions, src=row['src'])
    if candidate:
        candidate.update(scope=row['scope'], layout='GT_centroid')
    return candidate


def dispersed_prune(state, coverage, sizes):
    """同じAmountの分散Pruneを作り、狭い領域への連続削除と比較する。"""
    cells = state.leaves['Prune']
    sizes = [size for size in sizes if size <= min(state.budget, len(cells))]
    if not sizes:
        return []
    priority = np.array([(1-state.env.native.get(tuple(c),.5))/(1+np.log1p(coverage.cells.get(tuple(c),(0,None))[0]))
                         for c in cells])
    order = np.argsort(-priority, kind='stable')
    rows = []
    # 異なる開始位置から候補を作り、候補の良否はPolicyとActualに委ねる。
    for seed in order[:2]:
        selected = [cells[seed]]
        for index in order[:max(256,16*max(sizes))]:
            c = cells[index]
            if all(np.max(np.abs(v-c)) > 1 for v in selected):
                selected.append(c)
            if len(selected) == max(sizes):
                break
        for size in sizes:
            if len(selected) < size:
                continue
            remove = np.concatenate([state.group(c) for c in selected[:size]])
            row = state.row('Prune', remove=remove, src=selected[0], dst=selected[size-1])
            if row:
                rows.append(dict(row,scope=size,layout='dispersed'))
    return rows


def proposals(state, phase, config, coverage=None):
    stop = dict(kind='Count', family='Stop', n0=state.n0, n1=state.n1, ratio0=1., ratio1=1.)
    rows = [stop] + count_candidates(state, config)
    for family, leaves in state.leaves.items():
        if not len(leaves):
            continue
        centers = (guided_locations(state, family, leaves, coverage, config['coverage_centers'], phase)
                   if config.get('coverage_guide') else locations(leaves, config['coverage_centers'], phase))
        for center in centers:
            generated = state.templates(family, center, config['coverage_scopes'])
            rows.extend(generated)
            if config.get('coverage_guide') and family=='Add':
                rows.extend(candidate for row in generated if (candidate:=gt_add_variant(state,row,coverage)))
    if config.get('dispersed_prune'):
        rows.extend(dispersed_prune(state,coverage,config.get('dispersed_scopes',[4,16])))
    seen = set()
    for action in rows:
        key = (action['family'], action['n0'], action['n1'], tuple(map(tuple, action.get('remove', []))),
               tuple(map(tuple, action.get('add', []))))
        if key not in seen:
            seen.add(key)
            yield action


def count_candidates(state, config):
    counts = state.count_rows()
    if not config.get('small_count_moves'):
        return counts
    # 大きなCount移動でよい方の品質だけが上がる場合に、細かい協調補正を選択肢にする。
    # 比率は候補生成にだけ用い、D1/D2測定値や過去の評価結果は入力にしない。
    rows = [a for a in counts if max(abs(a['ratio0']-1), abs(a['ratio1']-1)) <= .02001]
    initial = state.env.initial
    for shift in (-.02, -.005, .005, .02):
        n0, n1 = round(state.n0*(1+shift)), round(state.n1*(1+shift))
        if not state.n2 <= n1 <= 8*state.n2 or not n1 <= n0 <= 8*n1:
            continue
        if not .8 <= n0/initial['n0'] <= 1.25 or not .8 <= n1/initial['n1'] <= 1.25:
            continue
        if (n0, n1) == (state.n0, state.n1):
            continue
        rows.append(dict(kind='Count', family='Count', n0=n0, n1=n1, ratio0=n0/state.n0, ratio1=n1/state.n1))
    return rows


def amount_group(action):
    if action['family'] in ('Stop', 'Count'):
        return action['family']
    if action['family'] in ('FineAdd', 'FinePrune'):
        return str(action['cost'])
    return str(action['scope'])


def log_mean(values):
    return torch.logsumexp(values, 0) - math.log(len(values))


def distribution(scores, rows, settings):
    """Family → Amount → Where。全分岐を正規化し、実行行動の確率を保存する。"""
    groups = defaultdict(lambda: defaultdict(list))
    for index, action in enumerate(rows):
        groups[action['family']][amount_group(action)].append(index)
    z = scores / settings['temperature']
    epsilon = settings['epsilon']
    names = [name for name in FAMILIES if name in groups]
    amounts, leaves, family_logits = [], [], []
    for name in names:
        indices = list(groups[name].values())
        logits = torch.stack([log_mean(z[ids]) for ids in indices])
        family_logits.append(log_mean(logits))
        amounts.append(categorical(logits, 1., epsilon))
        leaves.append([(ids, categorical(z[ids], 1., epsilon)) for ids in indices])
    family = categorical(torch.stack(family_logits), 1., epsilon)
    return names, family, amounts, leaves


def scored_candidates(model, env, phase, config, settings, budget):
    start = time.perf_counter()
    state = SparseState(env, budget)
    coverage = None
    if config['candidate_mode'] == 'coverage':
        cache = getattr(env, 'gt_coverage', None)
        if cache is None or cache[0] != env.v:
            cache = env.v, LocalCoverage(env.grid)
            env.gt_coverage = cache
        coverage = cache[1]
    rows = list(proposals(state, phase, config, coverage))
    inputs = state.tensors(rows, 2, (config['max_decisions']-phase)/config['max_decisions'])
    features = (np.stack([coverage.features(state, row) for row in rows]) if coverage else
                np.zeros((len(rows), FEATURES), dtype=np.float32))
    logits = model(*inputs, coverage=torch.from_numpy(features))
    names, family, amounts, leaves = distribution(logits, rows, settings)
    return rows, features, names, family, amounts, leaves, start


def choose_follow(model, env, phase, config, settings, budget, greedy):
    rows, features, names, family, amounts, leaves, start = scored_candidates(model,env,phase,config,settings,budget)
    f = pick(family, greedy)
    a = pick(amounts[f], greedy)
    indices, where = leaves[f][a]
    w = pick(where, greedy)
    index = indices[w]
    parts = dict(Family=family.log_prob(torch.tensor(f)), Amount=amounts[f].log_prob(torch.tensor(a)),
                 Where=where.log_prob(torch.tensor(w)))
    lp = sum(parts.values())
    audit = dict(action=rows[index], family_probability=dict(zip(names, map(float, family.probs.detach()))),
                 amount=amount_group(rows[index]), where_choices=len(indices), coverage=features[index].tolist(),
                 scored_candidates=len(rows), materialized_templates=len(rows), location_path=[],
                 proposal='bounded Family/Amount/Where policy', proposal_seconds=time.perf_counter()-start)
    return rows[index], dict(logp=lp, parts=parts, regularizer=lp*0), audit


def strata_probabilities(rows, family, amounts, leaves):
    """各具体候補の共同確率。候補集合は互いに素な二群に分割する。"""
    strata = {'dispersed': [], 'other': []}
    for f, groups in enumerate(leaves):
        for a, (indices, where) in enumerate(groups):
            for w, index in enumerate(indices):
                row = rows[index]
                group = 'dispersed' if row.get('layout') == 'dispersed' else 'other'
                parts = dict(Family=family.log_prob(torch.tensor(f)), Amount=amounts[f].log_prob(torch.tensor(a)),
                             Where=where.log_prob(torch.tensor(w)))
                strata[group].append((index, parts))
    return strata


def sample_strata(model, env, config, settings, budget):
    rows, features, names, family, amounts, leaves, start = scored_candidates(model,env,1,config,settings,budget)
    strata = strata_probabilities(rows,family,amounts,leaves)
    result = []
    for group, entries in strata.items():
        if not entries:
            continue
        log_joint = torch.stack([sum(parts.values()) for _,parts in entries])
        log_mass = torch.logsumexp(log_joint,0)
        conditional = torch.distributions.Categorical(logits=log_joint.detach())
        j = int(conditional.sample())
        index, parts = entries[j]
        audit = dict(action=rows[index],family_probability=dict(zip(names,map(float,family.probs.detach()))),
                     amount=amount_group(rows[index]),coverage=features[index].tolist(), scored_candidates=len(rows),
                     materialized_templates=len(rows),location_path=[],proposal='stratified one-edit training',
                     proposal_seconds=(time.perf_counter()-start)/sum(bool(v) for v in strata.values()),
                     sampling_stratum=group,stratum_mass=float(log_mass.detach().exp()),
                     conditional_log_probability=float(conditional.log_prob(torch.tensor(j))))
        lp = log_joint[j]
        result.append((rows[index],dict(logp=lp,parts=parts,regularizer=lp*0,stratum_mass=audit['stratum_mass']),audit))
    return result
