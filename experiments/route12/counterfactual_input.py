"""CPU diagnostic baseline using exact, contract-scoped Native reuse."""
import numpy as np
from utils.bdrate.io import read_vertices
from .cpu_diagnostic import Corpus as Base
from .integrated_training import install_reuse

class Corpus(Base):
    def __init__(self,root,budget,reuse=()):
        super().__init__(root,budget,reuse)
        # Follow only declared Codec reuse provenance. No cached NN decisions
        # are loaded; encode() still verifies the full Native/input contract.
        import json
        from pathlib import Path
        pending=list(map(Path,reuse));visited=set()
        while pending:
            p=pending.pop().resolve()
            if p in visited:continue
            visited.add(p)
            if len(visited)>128:raise ValueError('Unexpected Codec cache provenance depth')
            f=p/'config.json'
            if f.is_file():pending.extend(map(Path,json.loads(f.read_text()).get('reuse_roots',[])))
        self.envs.caches=tuple(dict.fromkeys((*self.envs.caches,*sorted(visited))))

    def native_curve(self,name):
        if name not in self.curves:
            env=self.envs.get(self.records[name]);install_reuse(env)
            source=read_vertices(env.entry['source'])[0];rows=[]
            for q in self.records[name]['entry']['voxels']:
                env.v=q;grid=env.frame.ref.grid(source,q).astype(np.int64)
                old=env.deferred_quality;env.deferred_quality=True
                try:row=env.encode(grid)
                finally:env.deferred_quality=old
                row=env.ensure_quality(row)
                if row['native_contract']!=self.worker.contract:raise ValueError('CPU baseline contract mismatch')
                rows.append(row)
            self.curves[name]=rows
            from experiments.route9.run import atomic_json
            target=self.root/'cpu_baseline_curves'/name/'curve.json'
            target.parent.mkdir(parents=True,exist_ok=True)
            atomic_json(target,dict(
                native_contract=self.worker.contract,source_sha256=env.entry['source_sha256'],
                quality_contract=env.metric_key,points=rows))
        return self.curves[name]
