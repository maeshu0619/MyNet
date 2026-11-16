"""Exact nearest-neighbour geometry with reusable immutable GT references.

Coincident integer voxels have exactly zero Euclidean distance. Only those
queries are omitted; every remaining distance uses the same scipy cKDTree
query and float64 square/mean/max, in the original point order.
"""
from collections import OrderedDict
import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.spatial import cKDTree

_QUERY_POOL=None


def integer_keys(points):
    limit=2**20
    if points.size and (not np.isfinite(points).all() or points.min() < -limit or points.max() >= limit):
        return None
    coords=points.astype(np.int64)
    if not np.array_equal(points,coords):
        return None
    coords=coords+limit
    return (coords[:,0]*2**21+coords[:,1])*2**21+coords[:,2]


def matches(keys,sorted_reference):
    position=np.searchsorted(sorted_reference,keys)
    bounded=position.clip(0,len(sorted_reference)-1)
    return (position<len(sorted_reference)) & (sorted_reference[bounded]==keys)


class ExactGeometryReference:
    def __init__(self,points):
        self.points=np.array(points,dtype=np.float64,order='C',copy=True)
        if not len(self.points) or not np.isfinite(self.points).all():
            raise ValueError('Empty/nonfinite GT reference')
        self.points.flags.writeable=False
        self.keys=integer_keys(self.points)
        self.sorted_keys=np.sort(self.keys) if self.keys is not None else None
        self.tree=None
        self.last_key=None
        self.last_result=None

    @property
    def bytes(self):
        total=self.points.nbytes
        if self.keys is not None:total+=self.keys.nbytes+self.sorted_keys.nbytes
        if self.tree is not None:total+=self.tree.indices.nbytes+self.tree.size*72
        return total

    def measure(self,reconstructed,workers=2):
        reconstructed=np.asarray(reconstructed,dtype=np.float64)
        if reconstructed.ndim!=2 or reconstructed.shape[1]!=3 or not len(reconstructed) or not np.isfinite(reconstructed).all():
            raise ValueError('Empty/nonfinite reconstructed geometry')
        digest=hashlib.sha256(np.ascontiguousarray(reconstructed).view(np.uint8)).digest()
        key=(reconstructed.shape,digest)
        if key==self.last_key:
            return dict(self.last_result,quality_cache_hit=True)
        target_keys=integer_keys(reconstructed)
        forward=np.zeros(len(self.points),dtype=np.float64)
        reverse=np.zeros(len(reconstructed),dtype=np.float64)
        if self.keys is not None and target_keys is not None:
            forward_missing=~matches(self.keys,np.sort(target_keys))
            reverse_missing=~matches(target_keys,self.sorted_keys)
        else:
            forward_missing=np.ones(len(self.points),dtype=bool)
            reverse_missing=np.ones(len(reconstructed),dtype=bool)
        def query_forward(threads):
            return cKDTree(reconstructed).query(self.points[forward_missing],workers=threads)[0]**2
        def query_reverse(threads):
            if self.tree is None:self.tree=cKDTree(self.points)
            return self.tree.query(reconstructed[reverse_missing],workers=threads)[0]**2
        if workers==2 and forward_missing.any() and reverse_missing.any() and len(forward)+len(reverse)>16384:
            # Keep the same two-thread budget: one independent direction per
            # thread, including tree construction. Reduction order is unchanged.
            global _QUERY_POOL
            if _QUERY_POOL is None:_QUERY_POOL=ThreadPoolExecutor(max_workers=2,thread_name_prefix='exact-quality')
            fwd=_QUERY_POOL.submit(query_forward,1);rev=_QUERY_POOL.submit(query_reverse,1)
            forward[forward_missing]=fwd.result();reverse[reverse_missing]=rev.result()
        else:
            if forward_missing.any():forward[forward_missing]=query_forward(workers)
            if reverse_missing.any():reverse[reverse_missing]=query_reverse(workers)
        result=dict(d1=float(max(forward.mean(),reverse.mean())),
                    chamfer=float(forward.mean()+reverse.mean()),
                    max_distance=float(np.sqrt(max(forward.max(),reverse.max()))),
                    forward_queries=int(forward_missing.sum()),reverse_queries=int(reverse_missing.sum()),
                    forward_points=len(forward),reverse_points=len(reverse),quality_cache_hit=False)
        self.last_key,self.last_result=key,result
        return result


class GeometryReferenceCache:
    def __init__(self,max_bytes=256*1024**2,max_entries=8):
        self.entries=OrderedDict()
        self.max_bytes,self.max_entries=int(max_bytes),int(max_entries)

    def get(self,key,load):
        if key not in self.entries:
            self.entries[key]=ExactGeometryReference(load())
        self.entries.move_to_end(key)
        while len(self.entries)>1 and (len(self.entries)>self.max_entries
                or sum(x.bytes for x in self.entries.values())>self.max_bytes):
            self.entries.popitem(last=False)
        return self.entries[key]
