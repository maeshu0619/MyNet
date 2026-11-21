"""Exact mutable occupancy with one integer per voxel instead of NumPy tuples.

This changes storage only. The public elements remain coordinate triples and
the usual set comparisons/updates retain their meaning. Fractional or very
large coordinates use a small ordinary set rather than being rounded.
"""
from collections.abc import MutableSet
import numpy as np

from ..loss.exact_geometry_reference import integer_keys

_OFFSET = 1 << 20
_MASK = (1 << 21) - 1


def _key(point):
    try:
        x, y, z = point
        ix, iy, iz = int(x), int(y), int(z)
        if ix != x or iy != y or iz != z:
            return None
        if min(ix, iy, iz) < -_OFFSET or max(ix, iy, iz) >= _OFFSET:
            return None
        return ((ix + _OFFSET) << 42) | ((iy + _OFFSET) << 21) | (iz + _OFFSET)
    except (TypeError, ValueError, OverflowError):
        return None


class PackedVoxelSet(MutableSet):
    def __init__(self, rows):
        if not isinstance(rows, np.ndarray):
            rows = np.asarray(list(rows))
        rows = rows.reshape(-1, 3)
        try:
            keys = integer_keys(rows)
        except TypeError:
            keys = None
        self._keys = set(keys.tolist()) if keys is not None else set()
        self._other = set()
        if keys is None:
            self.update(rows)

    def __contains__(self, point):
        key = _key(point)
        return tuple(point) in self._other if key is None else key in self._keys

    def __len__(self):
        return len(self._keys) + len(self._other)

    def __iter__(self):
        for key in self._keys:
            yield ((key >> 42) - _OFFSET,
                   ((key >> 21) & _MASK) - _OFFSET,
                   (key & _MASK) - _OFFSET)
        yield from self._other

    def add(self, point):
        key = _key(point)
        if key is None:
            self._other.add(tuple(point))
        else:
            self._keys.add(key)

    def discard(self, point):
        key = _key(point)
        if key is None:
            self._other.discard(tuple(point))
        else:
            self._keys.discard(key)

    def update(self, *iterables):
        for points in iterables:
            for point in points:
                self.add(point)

    def difference_update(self, *iterables):
        for points in iterables:
            if points is self:
                self.clear()
            else:
                for point in points:
                    self.discard(point)

    def clear(self):
        self._keys.clear()
        self._other.clear()
