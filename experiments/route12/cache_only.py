"""CPU-only cache reuse. Never starts a Codec/GPU and never fabricates a miss."""
from pathlib import Path
import json
from experiments.route11.runtime import measured_features
from .integrated_training import install_reuse


class CacheMiss(RuntimeError):pass

class Worker:
    def __init__(self,path):
        from experiments.route9_joint.common import SOURCE
        self.contract=json.loads((SOURCE/'native_contract.json').read_text())['contract']
        self.profile_requests=0;self.profile_seconds=0.
    def request(self,*args,**kwargs):raise CacheMiss('No exact Native cache entry; Actual required. GPU launch disabled.')
    def close(self):pass

def factory(path):return Worker(path)

class Preview:
    def __init__(self,root,corpus,reuse=()):self.root,self.corpus,self.reuse=root,corpus,reuse
    def features(self,state,points,identity):
        import numpy as np
        from experiments.route9.fast_environment import digest
        from experiments.route9_rd_explore.run import get_grid
        from utils.bdrate.io import read_vertices
        scoped=digest(get_grid(state.anchor))+'_'+identity
        for root in self.reuse:
            folder=Path(root)/'previews'/state.name/str(state.q)/scoped
            path=folder/'features.json'
            if path.is_file() and (folder/'grid.ply').is_file():
                if not np.array_equal(read_vertices(folder/'grid.ply')[0].astype(np.int64),points):
                    raise ValueError('Cached preview coordinates do not match')
                value=json.loads(path.read_text())
                if not np.isclose(value['rate'],100*np.log(value['bits']/state.anchor['bits'])):
                    raise ValueError('Cached preview Anchor rate does not match')
                return value
        env=self.corpus.environment(state.name);install_reuse(env)
        old=env.deferred_quality;env.v=state.q;env.deferred_quality=True
        try:row=env.encode(points)
        finally:env.deferred_quality=old
        return measured_features(state,row)
    def close(self):pass


def guard(corpus):
    from experiments.route10.unified_replay import REFERENCE
    from experiments.route10.data import SOURCE
    from experiments.route9.array_ops import unique_rows
    from experiments.route9.fast_environment import digest
    from experiments.route9_rd_explore.run import get_grid
    from experiments.route9_count_joint.collect import signature
    published=[]
    for folder in REFERENCE.glob('final_*'):
        for path in folder.glob('points/**/result.json'):
            value=json.loads(path.read_text())
            if 'row' in value:published.append(value['row'])
    for path in (SOURCE/'baselines').glob('*/*/baseline.json'):
        value=json.loads(path.read_text())
        for key in ('native','root','anchor'):
            if key in value:published.append(value[key])
    from experiments.route9_online.foundation import PRIOR
    from experiments.route9_toprefine import plan as top_plan
    previous=corpus.envs.get
    def get(record):
        env=previous(record)
        if hasattr(env,"caches"):
            env.caches=tuple(dict.fromkeys((*env.caches,PRIOR,top_plan.PREVIOUS)))
        if not getattr(env,'cache_only_guarded',False):
            original=env._encode_one
            full_metric_key=env.metric_key
            def cached(points,folder):
                if not (Path(folder)/'row.json').is_file():
                    key=digest(points)
                    for row in published:
                        if (row.get('native_contract')==env.worker.contract and row.get('voxel_size')==env.v
                            and row.get('quality_contract')==full_metric_key and digest(get_grid(row))==key):
                            if signature(row)['counts'] != [len(points),len(unique_rows(points//2))]:
                                raise ValueError('Published counts differ')
                            if row['bits']!=8*sum(Path(f).stat().st_size for f in row['actual']['streams']):
                                raise ValueError('Published physical bits differ')
                            env.reused_calls+=1
                            return row
                    raise CacheMiss('Exact Native entry missing (before budget charge): '+str(folder))
                return original(points,folder)
            env._encode_one=cached;env.cache_only_guarded=True
        return env
    corpus.envs.get=get
