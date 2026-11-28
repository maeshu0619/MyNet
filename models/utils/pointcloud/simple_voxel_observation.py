"""Route 3: fixed observations and legal edit arrays, without candidate Networks.

The original cloud is never subsampled. A bounded, deterministic reservoir of
legal edit locations is constructed from native coded cells and local sites.
CDF gain is an observation and, optionally, a trainable initial score prior.
The reservoir does not Actual-evaluate or choose the final action. Only
Actual complete-plan measurements are learning targets.
"""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import tempfile
import os

import numpy as np

from .autonomous_context_arrays import RowIndex, first_rows
from .autonomous_context_proposals import canonical_voxel_sha, cell_counts
from ..loss.autonomous_native_loader import lexicographic_unique_rows

OPS = ('Add', 'Prune', 'Adjust')
WHERE_FEATURE_NAMES = ('bias','native_fixed_context_gain','native_gain_per_edit','log_edit_count',
    'log_source_population','log_destination_population','x','y','z','dx','dy','dz',
    'move_length','whole_coded_cell','native_source_known','native_destination_known')
WHERE_DIM = len(WHERE_FEATURE_NAMES)
QUALITY_FEATURE_NAMES=('baseline_source_decode_error','target_distance_to_unedited_grid','target_distance_to_baseline_decode')
STATE_DIM = 32
SCHEMA = 'simple_voxel_observation_v1'


def _reservoir(indices, count, rng):
    indices = np.asarray(indices, dtype=np.int64)
    return indices if len(indices) <= count else indices[rng.choice(len(indices), count, replace=False)]


def build_observation(raw, context_path, limit, seed, layout='uniform',decoded_path=None,voxel_size=1.):
    from scipy.spatial import cKDTree
    rows = np.asarray(raw, dtype=np.int64)
    canonical = lexicographic_unique_rows(rows)
    rows = canonical if canonical is not None else np.unique(rows, axis=0)
    with np.load(context_path, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata'].reshape(())))
        if metadata['input_voxel_sha256'] != canonical_voxel_sha(rows):
            raise ValueError('Route 3 native context does not match its integer GT voxels')
        scale = int(metadata['scale'])
        cells = data['coords'].astype(np.int64)
        probability = data['probability'].astype(float)
        occupied = data['occupied'].astype(bool)
        latent = np.asarray(data['slne_summary'], dtype=float).reshape(-1) if 'slne_summary' in data else np.empty(0)
    if (not len(rows) or scale < 1 or not np.isfinite(probability).all() or
            (probability <= 0).any() or (probability >= 1).any()):
        raise ValueError('Invalid native observation')
    native = RowIndex(cells)
    log_odds = np.log2(probability)-np.log2(1.-probability)
    coarse, inverse, counts = cell_counts(rows//scale)
    coarse_index = RowIndex(coarse)
    row_index = RowIndex(rows)
    order = np.argsort(inverse, kind='stable')
    starts = np.r_[0, np.cumsum(counts)]
    lo, hi = rows.min(0), rows.max(0)
    span = np.maximum(hi-lo, 1)
    protected = np.zeros(len(rows), dtype=bool)
    protected[np.r_[rows.argmin(0), rows.argmax(0)]] = True
    unsafe_group = np.zeros(len(coarse), dtype=bool)
    unsafe_group[inverse[protected]] = True
    rng = np.random.RandomState(int(seed) & 0x7fffffff)

    # Geometry-local sites and coded-empty-cell boundary projections share the
    # same domain: each displacement has Linf <= 1 in the codec grid.
    ids = _reservoir(np.arange(len(rows)), 2*limit, rng)
    directions = np.asarray([d for d in np.ndindex(3, 3, 3) if d != (1, 1, 1)])-1
    target = rows[ids]+directions[rng.randint(len(directions), size=len(ids))]
    source_ids = ids
    empty = _reservoir(np.flatnonzero(~occupied), max(limit//2, 1), rng)
    if len(empty):
        lower = cells[empty]*scale
        upper = lower+scale-1
        _, near = cKDTree(rows).query((lower+upper)/2., k=min(4, len(rows)), workers=2)
        near = np.asarray(near).reshape(len(empty), -1)
        projected = np.maximum(np.minimum(rows[near], upper[:, None, :]), lower[:, None, :])
        valid = (np.abs(projected-rows[near]).max(2) <= 1) & (projected != rows[near]).any(2)
        target = np.concatenate((target, projected[valid]))
        source_ids = np.r_[source_ids, near[valid]]
    valid = ((target >= lo) & (target <= hi)).all(1) & (row_index.find(target) < 0)
    target, source_ids = target[valid], source_ids[valid]
    pairs = np.c_[source_ids, target]
    pairs = pairs[first_rows(pairs)]
    if layout in ('balanced_native','balanced_joint'):
        from .simple_candidate_sampling import balanced_pairs
        pairs=balanced_pairs(rows,cells,probability,occupied,scale,pairs,limit,rng,full=layout=='balanced_joint')
    elif layout=='uniform':
        pairs = pairs[_reservoir(np.arange(len(pairs)), limit, rng)]
    else:raise ValueError('Unknown simple candidate layout: '+str(layout))

    result = dict(rows=rows, group_order=order, group_starts=starts, protected=protected)
    for op in OPS:
        if op == 'Prune':
            if layout in ('balanced_native','balanced_joint'):
                from .simple_candidate_sampling import signed_reservoir
                native_ids=native.find(coarse)
                cell_gain=np.zeros(len(coarse));known=native_ids>=0
                cell_gain[known]=-log_odds[native_ids[known]]
                groups=np.flatnonzero(~unsafe_group&(counts>1))
                group_ids=signed_reservoir(groups,cell_gain[groups]/counts[groups],limit//4,rng)
                solo=np.flatnonzero(~protected&(counts[inverse]==1))
                solo=signed_reservoir(solo,cell_gain[inverse[solo]],limit//2,rng)
                spatial=_reservoir(np.flatnonzero(~protected&(counts[inverse]>1)),limit-len(group_ids)-len(solo),rng)
                singles=np.r_[solo,spatial]
            else:
                group_ids = _reservoir(np.flatnonzero(~unsafe_group), limit//2, rng)
                singles = _reservoir(np.flatnonzero(~protected & (counts[inverse] > 1)), limit-len(group_ids), rng)
            src = np.r_[order[starts[group_ids]], singles]
            group = np.r_[group_ids, np.full(len(singles), -1)]
            dst = np.zeros((len(src), 3), dtype=np.int64)
            cost = np.r_[counts[group_ids], np.ones(len(singles), dtype=int)]
        else:
            candidates = pairs[first_rows(pairs[:, 1:])] if op == 'Add' else pairs[~protected[pairs[:, 0]]]
            if layout=='balanced_joint':
                from .simple_candidate_sampling import signed_reservoir
                sc=inverse[candidates[:,0]]
                dc=coarse_index.find(candidates[:,1:]//scale)
                ns=native.find(rows[candidates[:,0]]//scale)
                nd=native.find(candidates[:,1:]//scale)
                gains=np.zeros(len(candidates))
                change=(dc<0)&(nd>=0);gains[change]+=log_odds[nd[change]]
                if op=='Adjust':
                    change=(counts[sc]==1)&(ns>=0);gains[change]-=log_odds[ns[change]]
                    # Preserve support for coded-count-conserving paired moves.
                    paired=np.flatnonzero((counts[sc]==1)&(dc<0))
                    keep=signed_reservoir(paired,gains[paired],limit//2,rng)
                    rest=np.setdiff1d(np.arange(len(candidates)),keep,assume_unique=True)
                    keep=np.r_[keep,signed_reservoir(rest,gains[rest],limit-len(keep),rng)]
                else:keep=signed_reservoir(np.arange(len(candidates)),gains,limit,rng)
                candidates=candidates[keep]
            src, dst = candidates[:, 0], candidates[:, 1:]
            group = np.full(len(src), -1)
            cost = np.ones(len(src), dtype=int)
        source_cell = inverse[src]
        destination_cell = coarse_index.find(dst//scale) if op != 'Prune' else np.full(len(src), -1)
        p_src = native.find(rows[src]//scale)
        p_dst = native.find(dst//scale) if op != 'Prune' else np.full(len(src), -1)
        gain = np.zeros(len(src))
        removal_changes_cell = ((group >= 0) | (counts[source_cell] == 1)) if op != 'Add' else np.zeros(len(src), bool)
        changed = removal_changes_cell & (p_src >= 0)
        gain[changed] -= log_odds[p_src[changed]]
        if op != 'Prune':
            changed = (destination_cell < 0) & (p_dst >= 0)
            gain[changed] += log_odds[p_dst[changed]]
        position = ((dst if op=='Add' else rows[src])-lo)/span*2.-1.
        delta = dst-rows[src] if op != 'Prune' else np.zeros((len(src), 3))
        destination_count = np.where(destination_cell >= 0, counts[np.maximum(destination_cell, 0)], 0)
        features = np.c_[np.ones(len(src)), np.clip(gain/8., -4., 4.),
            np.clip(gain/np.maximum(cost, 1)/8., -4., 4.), np.log1p(cost)/8.,
            np.log1p(counts[source_cell])/8., np.log1p(destination_count)/8.,
            position, delta, np.linalg.norm(delta, axis=1)/np.sqrt(3.),
            (group >= 0).astype(float), (p_src >= 0).astype(float), (p_dst >= 0).astype(float)]
        assert features.shape == (len(src), WHERE_DIM)
        for name, values in dict(src=src, dst=dst, group=group, cost=cost, features=features.astype(np.float32)).items():
            result[op+'_'+name] = values
    nll = -np.log2(np.where(occupied, probability, 1.-probability))
    result['summary'] = np.asarray([np.log1p(len(rows))/16., np.log1p(len(cells))/16.,
        probability.mean(), probability.std(), occupied.mean(), nll.mean()/16., nll.std()/16.,
        np.log2(scale)/10., np.log1p(counts.mean())/8., np.log1p(counts.max())/8.,
        *(np.log1p(span)/16.), float(latent.mean()) if len(latent) else 0.,
        float(latent.std()) if len(latent) else 0., float(np.abs(latent).max()) if len(latent) else 0.,
        float(len(latent)>0)], dtype=np.float32)
    if decoded_path:
        # Frozen ORIGINAL-GT decode, not edited outcomes or a stored action.
        decoded=np.load(decoded_path,allow_pickle=False)
        if decoded.ndim!=2 or decoded.shape[1]!=3 or not len(decoded) or not np.isfinite(decoded).all():
            raise ValueError('Invalid baseline decoded observation')
        physical=rows*float(voxel_size)
        tree=cKDTree(decoded);gt_tree=cKDTree(physical)
        source_error=tree.query(physical,workers=2)[0]**2
        unit=max(float(source_error.mean()),float(voxel_size)**2*1e-6)
        group_error=np.bincount(inverse,weights=source_error,minlength=len(counts))/counts
        for op in OPS:
            src=result[op+'_src'];group=result[op+'_group']
            own=np.where(group>=0,group_error[np.maximum(group,0)],source_error[src])
            if op=='Prune':direct=np.zeros(len(src));target_error=source_error[src]
            else:
                dst=result[op+'_dst']*float(voxel_size)
                direct=gt_tree.query(dst,workers=2)[0]**2
                target_error=tree.query(dst,workers=2)[0]**2
            local=np.c_[np.log1p(own/unit),np.log1p(direct/float(voxel_size)**2),np.log1p(target_error/unit)]/8.
            result[op+'_features']=np.c_[result[op+'_features'],np.clip(local,0.,4.)].astype(np.float32)
    return result


class ObservationCache:
    def __init__(self, args):
        self.root = Path(args.simple_cache_dir)/SCHEMA
        self.limit = int(args.simple_candidate_limit)
        self.seed = int(args.seed)
        self.layout = getattr(args,'simple_candidate_layout','uniform')
        self.args=args
        self.maximum = int(args.simple_cache_memory_mb)*1024**2
        self.entries = OrderedDict()
        self.bytes = 0

    def get(self, rows, path):
        # Path fingerprints codec weights, settings and GT. Its full metadata
        # and canonical coordinate digest are validated when building arrays.
        identity = dict(schema=SCHEMA, context=str(Path(path).resolve()),
            stat=(Path(path).stat().st_mtime_ns, Path(path).stat().st_size),
            voxels=canonical_voxel_sha(rows), limit=self.limit, seed=self.seed)
        if self.layout!='uniform':identity['candidate_layout']=self.layout
        decoded=getattr(self.args,'_simple_gt_decoded_path',None) if getattr(self.args,'simple_quality_features','none')=='decoded' else None
        if getattr(self.args,'simple_quality_features','none')=='decoded' and not decoded:
            raise ValueError('Baseline decoded quality features must be prepared before proposing edits')
        if decoded:
            p=Path(decoded);identity['decoded_observation']=(str(p.resolve()),p.stat().st_mtime_ns,p.stat().st_size,float(self.args.sparsepcgc_voxel_size))
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]
        file = self.root/(key+'.npz')
        if file.is_file():
            with np.load(file, allow_pickle=False) as data:
                result = {name: data[name] for name in data.files}
        else:
            result = build_observation(rows, path, self.limit, self.seed,self.layout,decoded,self.args.sparsepcgc_voxel_size)
            self.root.mkdir(parents=True, exist_ok=True)
            fd, temporary = tempfile.mkstemp(dir=str(self.root))
            try:
                with os.fdopen(fd, 'wb') as f:
                    np.savez_compressed(f, **result)
                try:
                    os.link(temporary, str(file))
                except FileExistsError:
                    pass
            finally:
                Path(temporary).unlink()
        size = sum(v.nbytes for v in result.values())
        while self.entries and self.bytes+size > self.maximum:
            _, old = self.entries.popitem(last=False)
            self.bytes -= sum(v.nbytes for v in old.values())
        if size <= self.maximum:
            self.entries[key] = result
            self.bytes += size
        return result


def state_features(observation, args, baseline_bits):
    from ..training.compression_conditions import SPARSE_CONDITIONS
    c = SPARSE_CONDITIONS.index((args.sparsepcgc_scale_ae, args.sparsepcgc_scale_sr))
    condition = np.eye(6)[c]
    population = len(observation['rows'])
    values = np.r_[observation['summary'], condition, np.log2(args.sparsepcgc_voxel_size),
        np.log1p(baseline_bits)/24., baseline_bits/max(population, 1)/8.,
        [len(observation[o+'_src'])/max(population, 1) for o in OPS],
        [np.mean(observation[o+'_features'][:, 1]) if len(observation[o+'_src']) else 0. for o in OPS]]
    if len(values) != STATE_DIM or not np.isfinite(values).all():
        raise ValueError('Invalid route 3 state vector')
    return values.astype(np.float32), c
