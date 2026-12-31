"""Reuse only original-input geometry; no learned scores, actions or final Plans."""
import hashlib
from collections import OrderedDict
from pathlib import Path
import numpy as np
from experiments.route9_count_joint.collect import SIDE


class GeometryReuse:
    geometry_capacity=24

    def state_from(self,name,q,seed,root,anchor):
        capacity=self.geometry_capacity
        if q<1.75 or capacity<=0:
            return super().state_from(name,q,seed,root,anchor)
        env=self.envs.get(self.records[name])
        header=SIDE.unpack_from(Path(anchor['actual']['streams'][1]).read_bytes())
        key=(self.records[name]['entry']['source_sha256'],q,tuple(header[4:7]),
             hashlib.sha256(np.ascontiguousarray(env.grid).tobytes()).hexdigest())
        pool=getattr(self,'_bd_original_geometry',None)
        if pool is None:
            pool=self._bd_original_geometry=OrderedDict()
        saved=pool.pop(key,None)
        if saved is not None:
            if not hasattr(self,'original_geometry'):self.original_geometry=OrderedDict()
            self.original_geometry[key]=saved
        state=super().state_from(name,q,seed,root,anchor)
        if saved is not None and state.geometry is not saved:
            raise RuntimeError('Original geometry cache key differs from the inherited key')
        pool[key]=state.geometry
        while len(pool)>capacity:pool.popitem(last=False)
        self.last_original_geometry_hit=saved is not None
        return state
