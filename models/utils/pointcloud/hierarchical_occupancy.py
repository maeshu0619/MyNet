"""Integer COO occupancy graphs for Route 5 (no codec or policy execution).

Coordinates are [batch,x,y,z], without recentering/scaling. X_l is the unique
floor(X_0 / 2**l) set, with the batch column unchanged. Child slot is 4*x+2*y+z
modulo 2. Discrete topology has no coordinate gradient; feature pooling does.
"""
from dataclasses import dataclass
from itertools import product
import math

import torch


NEIGHBOR_OFFSETS = tuple(sorted((p for p in product((-1, 0, 1), repeat=3) if any(p)),
                                key=lambda p: (sum(abs(v) for v in p), p)))


def integer_coordinates(coordinates):
    if coordinates.ndim != 2 or coordinates.shape[1] not in (3, 4) or not len(coordinates):
        raise ValueError('Expected nonempty integer [N,3] or [N,4] COO coordinates')
    if coordinates.dtype == torch.bool or coordinates.is_complex():
        raise ValueError('Coordinates must be integers')
    if coordinates.is_floating_point() and (not torch.isfinite(coordinates).all() or
                                             not torch.equal(coordinates, coordinates.round())):
        raise ValueError('Route5 does not silently round or quantize coordinates')
    if coordinates.is_floating_point() and (coordinates.abs() >= 2**62).any():
        raise ValueError('Coordinates exceed exact supported integer range')
    coordinates = coordinates.to(torch.long)
    if ((coordinates < -(2**31)) | (coordinates >= 2**31)).any():
        raise ValueError('Coordinates/batch ids must fit the Native int32 COO convention')
    if coordinates.shape[1] == 3:
        coordinates = torch.cat((torch.zeros_like(coordinates[:, :1]), coordinates), 1)
    if (coordinates[:, 0] < 0).any():
        raise ValueError('Batch indices must be nonnegative')
    return coordinates


def _key_space(reference):
    low = reference.amin(0); high = reference.amax(0)
    spans = (high-low+1).tolist()
    if math.prod(spans) >= 2**63:
        raise ValueError('Coordinate key volume exceeds int64; split batches/spatial extent explicitly')
    strides = reference.new_tensor([math.prod(spans[i+1:]) for i in range(4)])
    return low, high, strides


def canonical_coordinates(coordinates):
    """Exact lexicographic unique/inverse via collision-free 1-D integer keys.

    Avoids the CUDA row merge-sort used by torch.unique(dim=0), which failed
    in the tested Native/ME process. This is not a hash or approximate unique.
    """
    low, _, strides = _key_space(coordinates)
    keys, order = ((coordinates-low)*strides).sum(1).sort()
    _, sorted_inverse = torch.unique_consecutive(keys, return_inverse=True)
    first = torch.ones_like(keys, dtype=torch.bool); first[1:] = keys[1:] != keys[:-1]
    inverse = torch.empty_like(order).scatter_(0, order, sorted_inverse)
    return coordinates[order[first]], inverse


def coordinate_lookup(reference, query):
    """Exact 4-D lookup, returning original reference rows or -1; no batch alias."""
    if not len(reference):
        return torch.full((len(query),), -1, dtype=torch.long, device=query.device)
    low, high, strides = _key_space(reference)
    keys, order = ((reference-low)*strides).sum(1).sort()
    valid = ((query >= low) & (query <= high)).all(1)
    # Clamp invalid queries before packing to prevent out-of-range overflow.
    q = (query.minimum(high).maximum(low)-low)*strides
    q = q.sum(1); pos = torch.searchsorted(keys, q).clamp_max(len(keys)-1)
    return torch.where(valid & (keys[pos] == q), order[pos], pos.new_full(pos.shape, -1))


def mean_pool(features, inverse, count):
    if features.is_cuda:
        # Floating index_add uses unordered CUDA atomics; repeated forwards in
        # the Native environment differed after several LayerNorm/residual
        # levels. Stable segment sums keep the same arithmetic mean, preserve
        # autograd, and avoid padded dense [groups,max_group,D] storage.
        n = len(inverse)
        order = torch.argsort(inverse*n+torch.arange(n, device=inverse.device))
        sizes = torch.bincount(inverse, minlength=count)
        ends = sizes.cumsum(0)
        values = features[order].to(torch.float64)
        prefix = torch.cat((values.new_zeros((1, values.shape[1])), values.cumsum(0)), 0)
        sums = prefix[ends]-prefix[ends-sizes]
        return (sums/sizes.clamp_min(1)[:, None]).to(features.dtype)
    result = features.new_zeros((count, features.shape[1])).index_add(0, inverse, features)
    sizes = torch.bincount(inverse, minlength=count).to(features.dtype).clamp_min(1)
    return result / sizes[:, None]


@dataclass
class OccupancyLevel:
    coordinates: torch.Tensor
    child_mask: torch.Tensor       # Occupied children in X_(l-1); 0 at X0.
    child_count: torch.Tensor
    child_slot: torch.Tensor       # This node's position in its next parent.
    parent_index: object           # Index into X_(l+1); None at last level.
    neighbor_index: torch.Tensor  # 6 axial neighbors first, then 20 others.


@dataclass
class OccupancyHierarchy:
    levels: tuple
    input_inverse: torch.Tensor    # Original input rows -> canonical unique X0.
    batch_ids: torch.Tensor
    counts: torch.Tensor           # [B,L], B follows batch_ids, not max(batch)+1.
    input_is_canonical: bool = False


def build_hierarchy(coordinates, max_level=4, query_chunk=32768, neighbors=True):
    """No dense grid, spatial downsampling cap, random sampling, or learned cache."""
    if not 2 <= max_level <= 16 or query_chunk < 1:
        raise ValueError('max_level must be 2..16 and query_chunk positive')
    coordinates = integer_coordinates(coordinates)
    current, inverse = canonical_coordinates(coordinates)
    levels = []; child_mask = current.new_zeros(len(current)); child_count = child_mask.clone()
    offsets = current.new_tensor([(0, *p) for p in NEIGHBOR_OFFSETS])
    for level in range(max_level+1):
        # Chunk the 26*N queries; no O(N**2) distance matrix or dense volume.
        neighbor_index = current.new_empty((len(current), 26 if neighbors else 0))
        for start in range(0, len(current), query_chunk)if neighbors else []:
            q = current[start:start+query_chunk, None, :] + offsets
            neighbor_index[start:start+query_chunk] = coordinate_lookup(current, q.reshape(-1, 4)).reshape(-1, 26)
        phase = current[:, 1:].remainder(2)
        slots = (phase * current.new_tensor([4, 2, 1])).sum(1)
        if level < max_level:
            parent = torch.cat((current[:, :1], torch.div(current[:, 1:], 2, rounding_mode='floor')), 1)
            parent, parent_index = canonical_coordinates(parent)
        else:
            parent_index = None
        levels.append(OccupancyLevel(current, child_mask, child_count, slots, parent_index, neighbor_index))
        if parent_index is not None:
            # Unique children have distinct slots in a parent: sum equals OR.
            child_mask = parent.new_zeros(len(parent)).index_add(0, parent_index, 1 << slots)
            child_count = torch.bincount(parent_index, minlength=len(parent))
            current = parent
    batches = torch.unique(coordinates[:, 0], sorted=True)
    counts = torch.stack([torch.bincount(torch.searchsorted(batches, x.coordinates[:, 0].contiguous()),
                                        minlength=len(batches)) for x in levels], 1)
    identity=len(inverse)==len(levels[0].coordinates)and torch.equal(inverse,torch.arange(len(inverse),device=inverse.device))
    return OccupancyHierarchy(tuple(levels), inverse, batches, counts, identity)


@dataclass
class NativeSOPAContext:
    source_coordinates: torch.Tensor
    observations: dict  # Global l -> (COO [M,4], integer-CDF occupied p [M], label [M]).
    # Before-edit context is an observation, NEVER an after-edit rate estimate.


def load_native_context(path, source_coordinates, batch_id=0, expected_fingerprint=None):
    """Read existing base/extended NativeOccupancyRecorder files; no codec call.

    Caller must provide the observation's original X0, not the proposed edited
    X0. build_hierarchy/encoder validate this binding before feature fusion.
    Unobserved upper levels remain missing, rather than invented probabilities.
    """
    import json
    import numpy as np
    groups = {}; source_coordinates = integer_coordinates(source_coordinates)
    if len(torch.unique(source_coordinates[:, 0])) != 1:
        raise ValueError('One Native observation file describes one point cloud')
    source_coordinates = source_coordinates.clone(); source_coordinates[:, 0] = batch_id
    with np.load(path, allow_pickle=False) as z:
        metadata = json.loads(str(z['metadata'])) if 'metadata' in z else {}
        if any(k in metadata and metadata[k] != v for k, v in [('AE', 0), ('SR', 2), ('voxel_size', 1.)]):
            raise ValueError('Native context must describe AE0/SR2/unit grid')
        if metadata.get('scale', 4) != 4:
            raise ValueError('Native scale must be four for AE0/SR2')
        if expected_fingerprint is not None and metadata.get('codec_fingerprint') != expected_fingerprint:
            raise ValueError('Native codec fingerprint differs')
        if not all(k in metadata for k in ('AE', 'SR')) and expected_fingerprint is None:
            raise ValueError('Legacy metadata needs an explicitly verified codec fingerprint; scale alone does not identify AE/SR')
        if 'input_voxel_sha256' in metadata:
            from .autonomous_context_proposals import canonical_voxel_sha
            if metadata['input_voxel_sha256'] != canonical_voxel_sha(source_coordinates[:, 1:].cpu().numpy()):
                raise ValueError('Native input hash differs from the supplied X0')
        if 'sopa_stages' not in z:
            xyz = torch.tensor(z['coords']); c = torch.cat((xyz.new_full((len(xyz), 1), batch_id), xyz), 1)
            groups[2] = [(integer_coordinates(c), torch.tensor(z['probability']), torch.tensor(z['occupied']))]
        for i, stage in enumerate(json.loads(str(z['sopa_stages'])) if 'sopa_stages' in z else []):
            prefix = 'sopa_stage_%03d_' % i
            xyz = torch.tensor(z[prefix+'coords'])
            c = torch.cat((xyz.new_full((len(xyz), 1), batch_id), xyz), 1)
            groups.setdefault(2+int(stage['level']), []).append((integer_coordinates(c), torch.tensor(z[prefix+'probability']),
                                                               torch.tensor(z[prefix+'occupied'])))
    return NativeSOPAContext(source_coordinates,
                             {l: tuple(torch.cat([v[j] for v in entries]) for j in range(3))
                              for l, entries in groups.items()})


def native_features(hierarchy, context, dtype):
    """Own p/NLL/count/label/available + ALL child-symbol NLL/count/available.

    Empty-child costs are retained at their occupied parent; they are not
    discarded simply because the encoder stores only occupied COO nodes.
    """
    result = [x.coordinates.new_zeros((len(x.coordinates), 5), dtype=dtype) for x in hierarchy.levels]
    child = [x.coordinates.new_zeros((len(x.coordinates), 3), dtype=dtype) for x in hierarchy.levels]
    if context is None:
        return [torch.cat((a, b), 1) for a, b in zip(result, child)]
    source, _ = canonical_coordinates(integer_coordinates(context.source_coordinates).to(hierarchy.batch_ids.device))
    if not torch.equal(source, hierarchy.levels[0].coordinates):
        raise ValueError('Stale native context: X0 differs; after-edit context must be recomputed')
    for level, (coordinates, probability, occupied) in context.observations.items():
        if level < 2 or level >= len(result):
            continue
        target = hierarchy.levels[level].coordinates
        coordinates = integer_coordinates(coordinates).to(target.device)
        probability = probability.to(device=target.device, dtype=dtype).reshape(-1)
        occupied = occupied.to(device=target.device, dtype=dtype).reshape(-1)
        if len(coordinates) != len(probability) or len(occupied) != len(probability):
            raise ValueError('Native coordinates/probabilities/labels must align')
        if (not torch.isfinite(probability).all() or ((probability <= 0) | (probability >= 1)).any()
                or ((occupied != 0) & (occupied != 1)).any()):
            raise ValueError('Expected finite integer-CDF p in (0,1) and binary labels')
        index = coordinate_lookup(target, coordinates)
        if ((index >= 0) != occupied.bool()).any():
            raise ValueError('Native occupancy labels do not match this hierarchy')
        valid = index >= 0; index = index[valid]
        p = probability[valid]; y = occupied[valid]
        n = torch.bincount(index, minlength=len(target)).to(dtype)
        values = torch.stack((p, -torch.log2(torch.where(y.bool(), p, 1-p)), y), 1)
        sums = mean_pool(values, index, len(target))
        result[level] = torch.stack((sums[:, 0], sums[:, 1], torch.log1p(n), sums[:, 2], (n > 0).to(dtype)), 1)
        if level+1 < len(result):
            parent_coords = torch.cat((coordinates[:, :1], torch.div(coordinates[:, 1:], 2, rounding_mode='floor')), 1)
            parent_target = hierarchy.levels[level+1].coordinates
            pi = coordinate_lookup(parent_target, parent_coords); keep = pi >= 0; pi = pi[keep]
            pc = torch.bincount(pi, minlength=len(parent_target)).to(dtype)
            true = torch.where(occupied.bool(), probability, 1-probability)
            cost = mean_pool(-torch.log2(true[keep])[:, None], pi, len(parent_target))[:, 0]
            child[level+1] = torch.stack((cost, torch.log1p(pc), (pc > 0).to(dtype)), 1)
    return [torch.cat((a, b), 1) for a, b in zip(result, child)]


def compare_hierarchies(before, after):
    """Whole-plan occupancy differences only; no gain, reward, or inherited CDF."""
    if len(before.levels) != len(after.levels):
        raise ValueError('Compare the same hierarchy depth')
    changes = []
    for a, b in zip(before.levels, after.levels):
        ai = coordinate_lookup(b.coordinates, a.coordinates)
        bi = coordinate_lookup(a.coordinates, b.coordinates)
        shared = torch.nonzero(ai >= 0, as_tuple=False).flatten()
        changes.append(dict(removed=a.coordinates[ai < 0], added=b.coordinates[bi < 0],
            shared_before_index=shared, shared_after_index=ai[shared],
            changed_child_mask=a.child_mask[shared] != b.child_mask[ai[shared]]))
    return dict(levels=tuple(changes), before_counts=before.counts, after_counts=after.counts,
                before_batch_ids=before.batch_ids, after_batch_ids=after.batch_ids,
                native_context_reused=False, rate_prediction=None)
