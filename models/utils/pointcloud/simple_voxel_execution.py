"""Apply one learned joint latent action as legal Add/Prune/Adjust edits."""
import numpy as np
from .simple_voxel_observation import OPS, WHERE_DIM
from .packed_voxel_set import PackedVoxelSet
from ..loss.autonomous_native_loader import lexicographic_unique_rows


def amount_counts(latent, population, maximum,ratios=None):
    # Numerically stable sigmoid, with a genuine zero-count/no-op domain.
    values = np.asarray(latent[:3], dtype=float)
    ratio = float(maximum)/(1.+np.exp(-np.clip(values, -60., 60.))) if ratios is None else np.asarray(ratios,dtype=float)
    if ratio.shape!=(3,) or not np.isfinite(ratio).all() or (ratio<0).any() or (ratio>maximum+1e-8).any():
        raise ValueError('Invalid operation Amount ratios')
    cap = min(int(population*float(maximum)), max(population-1, 0))
    return dict(zip(OPS, np.minimum(np.floor(population*ratio).astype(int), cap)))


def effective_where_mask(observation, limits):
    active = [o for o in OPS if limits[o]>0 and np.any(observation[o+'_cost']<=limits[o])]
    mask = np.zeros((3, observation['Add_features'].shape[1]), dtype=bool)
    for i, op in enumerate(OPS):
        if op not in active:
            continue
        features = observation[op+'_features']
        # Constant score columns only affect cross-operation arbitration.
        mask[i] = np.any(features != 0., axis=0) if len(active)>1 else np.ptp(features, axis=0)>0.
    return mask


def execute(observation, latent, maximum,ratios=None,where_transform='tanh',rank_order=None):
    rows = observation['rows']
    limits = amount_counts(latent, len(rows), maximum,ratios)
    if rank_order is None:
        raw=np.asarray(latent[3:]).reshape(3,observation['Add_features'].shape[1])
        if where_transform=='tanh':weights=(2.*np.tanh(raw/2.)).astype(np.float32)
        elif where_transform=='linear':weights=raw.astype(np.float32)
        else:raise ValueError('Unknown Where transform')
    used = dict.fromkeys(OPS, 0)
    audit = dict(requested_counts=limits, executed_counts=used, rejected=0,
        candidate_counts={o:len(observation[o+'_src']) for o in OPS},
        complete_plans_evaluated=1, amount_owner='continuous_joint_actor',
        where_owner='continuous_joint_actor', heuristic_rank_selection=False)
    audit['ranking_prefix_length']=0
    if not any(limits.values()):
        return rows.copy(), audit
    score_parts, operations, indices = [], [], []
    for i, op in enumerate(OPS):
        valid = np.flatnonzero(observation[op+'_cost']<=limits[op]) if limits[op]>0 else np.empty(0, int)
        score_parts.append(observation[op+'_features'][valid]@weights[i] if rank_order is None else np.zeros(len(valid)))
        operations.append(np.full(len(valid), i, dtype=np.int8))
        indices.append(valid)
    scores = np.concatenate(score_parts)
    ops, ids = np.concatenate(operations), np.concatenate(indices)
    ranks = np.argsort(-scores, kind='stable') if rank_order is None else np.asarray(rank_order,dtype=np.int64)
    if rank_order is not None and (len(ranks)!=len(scores) or not np.array_equal(np.sort(ranks),np.arange(len(scores)))):
        raise ValueError('Where ranking must be a permutation of the eligible candidates')
    occupied = PackedVoxelSet(rows)
    removed = np.zeros(len(rows), dtype=bool)
    touched = np.zeros(len(rows), dtype=bool)
    added, new_sites = [], set()
    starts, group_order = observation['group_starts'], observation['group_order']
    for position,rank in enumerate(ranks):
        op, index = OPS[int(ops[rank])], int(ids[rank])
        cost = int(observation[op+'_cost'][index])
        if used[op]+cost>limits[op]:
            continue
        source = int(observation[op+'_src'][index])
        group = int(observation[op+'_group'][index])
        sources = group_order[starts[group]:starts[group+1]] if group>=0 else np.asarray([source])
        target = tuple(map(int, observation[op+'_dst'][index]))
        if op!='Add' and (touched[sources].any() or observation['protected'][sources].any()):
            audit['rejected'] += 1
            continue
        if op!='Prune' and (target in occupied or target in new_sites):
            audit['rejected'] += 1
            continue
        if op=='Adjust' and np.abs(np.asarray(target)-rows[source]).max()>1:
            raise ValueError('Illegal route 3 Adjust displacement')
        if op!='Add':
            if len(occupied)-len(sources)+(op=='Adjust')<1:
                audit['rejected'] += 1
                continue
            removed[sources] = True
            touched[sources] = True
            occupied.difference_update(rows[sources])
        if op!='Prune':
            occupied.add(target)
            new_sites.add(target)
            added.append(target)
        used[op] += cost
        # Once the last executable edit is accepted, any remaining rejected /
        # over-budget ordering cannot affect this Plan. Its permutation has
        # total probability one and must not add score-function variance.
        audit['ranking_prefix_length']=position+1
        if all(used[o]>=limits[o] for o in OPS):
            break
    final = np.concatenate((rows[~removed], np.asarray(added, dtype=np.int64).reshape(-1, 3)))
    canonical = lexicographic_unique_rows(final)
    final = canonical if canonical is not None else np.unique(final, axis=0)
    audit['noop'] = not any(used.values())
    audit['budget_utilization'] = {o:used[o]/max(limits[o], 1) for o in OPS}
    audit['net_removed_voxels'] = int(removed.sum())
    audit['net_added_voxels'] = len(added)
    return final, audit
