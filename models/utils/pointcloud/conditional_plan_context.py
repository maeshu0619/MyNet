"""Immutable GT context and explicit coarse occupancy changes of a joint plan.

The frozen-CDF term is an INPUT proxy, never an Actual teacher. Counterfactual
Native probabilities are not recomputed here; only a complete codec roundtrip
provides a training label. No trainable features are cached.
"""
from pathlib import Path
import numpy as np


def pack(rows):
    from models.utils.loss.exact_geometry_reference import integer_keys

    keys = integer_keys(np.asarray(rows, dtype=np.int64).reshape(-1, 3))
    if keys is None:
        raise ValueError("Coarse context coordinates outside exact packing range")
    return keys


def lookup(keys, queries, values=None):
    positions = np.searchsorted(keys, queries)
    safe = positions.clip(0, len(keys) - 1)
    found = (positions < len(keys)) & (keys[safe] == queries)
    return found if values is None else np.where(found, values[safe], 0)


class EditedCoarseContext:
    """33 raw features: before8, after8, neighbour8, frozen-CDF delta8, unknown1."""

    def __init__(self):
        self.native_key = None
        self.native_values = None

    def native(self, path):
        path = Path(path)
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key != self.native_key:
            with np.load(path, allow_pickle=False) as data:
                keys = pack(data["coords"])
                order = np.argsort(keys)
                self.native_values = (
                    keys[order],
                    data["probability"][order],
                    data["occupied"][order],
                )
            self.native_key = key
        return self.native_values

    def __call__(self, source_keys, source_counts, removed, added, level, path, total_bits):
        removed = np.asarray(removed, dtype=np.int64).reshape(-1, 3) // 2 ** level
        added = np.asarray(added, dtype=np.int64).reshape(-1, 3) // 2 ** level
        affected = np.unique(np.concatenate((removed, added)), axis=0)
        if not len(affected):
            return np.zeros(33, dtype=np.float32)
        affected_keys = pack(affected)
        delta = np.zeros(len(affected), dtype=np.int64)
        if len(removed):
            np.add.at(delta, np.searchsorted(affected_keys, pack(removed)), -1)
        if len(added):
            np.add.at(delta, np.searchsorted(affected_keys, pack(added)), 1)
        before_count = lookup(source_keys, affected_keys, source_counts)
        after_count = before_count + delta
        if (after_count < 0).any():
            raise ValueError("Joint edits remove absent coarse occupancy")
        parents = np.unique(affected // 2, axis=0)
        children = np.asarray(list(np.ndindex(2, 2, 2)), dtype=np.int64)
        sites = parents[:, None, :] * 2 + children[None, :, :]
        queries = pack(sites.reshape(-1, 3))
        before = lookup(source_keys, queries).reshape(-1, 8)
        after = before.copy()
        positions = np.searchsorted(affected_keys, queries)
        safe = positions.clip(0, len(affected) - 1)
        changed = (positions < len(affected)) & (affected_keys[safe] == queries)
        after.reshape(-1)[changed] = (after_count > 0)[safe[changed]]
        neighbours = (
            parents[:, None, :]
            + np.asarray([[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1]])[
                None, :, :
            ]
        )
        neighbours = np.unique(neighbours.reshape(-1, 3), axis=0)
        neighbour_sites = neighbours[:, None, :] * 2 + children[None, :, :]
        surrounding = lookup(source_keys, pack(neighbour_sites.reshape(-1, 3))).reshape(-1, 8)
        keys, probability, occupied = self.native(path)
        positions = np.searchsorted(keys, queries)
        safe = positions.clip(0, len(keys) - 1)
        known = (
            (positions < len(keys))
            & (keys[safe] == queries)
            & (occupied[safe].astype(bool) == before.reshape(-1))
        )
        p = probability[safe].clip(1.0 / 65536.0, 1.0 - 1.0 / 65536.0)
        # Fixed GT context, edited symbols only. Real context propagation and
        # SLNE effects must be learned from the full-plan Actual target.
        delta_cost = (after.astype(float) - before) * np.log2((1.0 - p) / p).reshape(-1, 8)
        delta_cost *= known.reshape(-1, 8)
        flips = (after != before).reshape(-1)
        unknown = float((flips & ~known).sum()) / max(int(flips.sum()), 1)
        return np.r_[
            before.mean(0),
            after.mean(0),
            surrounding.mean(0),
            100.0 * delta_cost.sum(0) / max(total_bits, 1.0),
            unknown,
        ].astype(np.float32)
