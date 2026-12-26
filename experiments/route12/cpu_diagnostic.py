"""Separate CPU Native contract and freshly measured CPU baseline curves.

This is a diagnostic backend, never an alias for the protected hybrid contract.
"""
from pathlib import Path
import numpy as np
from experiments.route9.fast_worker import FastWorker
from utils.bdrate.io import read_vertices
from .shared_input import Corpus as PlanningCorpus,local_contexts
from .cache_only import Preview


def factory(path):return FastWorker(path,backend='cpu',threads=2)


class Corpus(PlanningCorpus):
    def native_curve(self,name):
        if name not in self.curves:
            env=self.envs.get(self.records[name]);rows=[]
            source=read_vertices(env.entry['source'])[0]
            for q in self.records[name]['entry']['voxels']:
                grid=env.frame.ref.grid(source,q).astype(np.int64)
                env.v=q
                print('CPU_DIAGNOSTIC_BASELINE '+name+' q='+str(q),flush=True)
                row=env.encode(grid)
                if row['native_contract']!=self.worker.contract:raise ValueError('CPU baseline contract mismatch')
                rows.append(row)
            self.curves[name]=rows
        return self.curves[name]

    def environment(self,name):
        env=self.envs.get(self.records[name])
        if not hasattr(env,'cpu_observer_context'):
            # Preserve the protected observation model's original-input feature
            # protocol. Compact Native context is a different layout/scale and
            # must NOT be substituted merely because it has similar field names.
            # These immutable Codec descriptors contain no measured GT quality;
            # the context loader checks the canonical unedited voxel hash.
            env.cpu_observer_context={r['voxel_size']:r['actual']['native_context'] for r in env.frame.base}
            import json
            target=self.root/'cpu_observer_context'/name/'original_contexts.json'
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text(json.dumps(env.cpu_observer_context,indent=2))
        curve=self.native_curve(name)
        env.observer_context=local_contexts(self,env,env.cpu_observer_context)
        env.frame.base=curve;env.ready=True
        env.frame.inputs=lambda q:self.observation(env,q)
        return env
