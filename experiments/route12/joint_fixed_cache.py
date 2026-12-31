"""Run-local exact memoization of the frozen observation subnetwork only.
Never caches the trainable basic/second decisions, their logits, or final Plans.
"""
import hashlib,json,os,time
from pathlib import Path
import torch
from .plan import Plan

def digest_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def cached_corpus(base):
 class CachedObservation(base):
    def observation(self,env,q):
        self.load_observer()
        if self.observer_draw is not None or self.observer_version or any(p.requires_grad for p in self.observer.parameters()):
            return super().observation(env,q)
        started=time.perf_counter()
        if not hasattr(self,'_fixed_code_digest'):
            root=Path(__file__).resolve().parents[2];h=hashlib.sha256()
            files=[p for p in (root/'models').rglob('*.py') if p.is_file()]+[root/'experiments/route12/planning_input.py',root/'experiments/route11/inherited_input.py',Path(__file__)]
            for p in sorted(files):h.update(str(p.relative_to(root)).encode());h.update(p.read_bytes())
            self._fixed_code_digest=h.hexdigest()
            self._fixed_recipe=json.loads((root/'models/route6/base_recipe.json').read_text())
        h=hashlib.sha256()
        for name,tensor in self.observer.state_dict().items():h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        context=Path(env.observer_context[q])
        legacy=Path(env.frame.ref.folder)/('v_'+str(q))/'grid.ply'
        key=dict(source=digest_file(env.entry['source']),source_path=str(Path(env.entry['source']).resolve()),legacy_grid_sha=digest_file(legacy) if legacy.is_file() else None,q=q,context=digest_file(context),weights=h.hexdigest(),code=self._fixed_code_digest,recipe=self._fixed_recipe,backend=self.worker.contract,metric=env.metric_key,nearest=env.entry['nearest_median'],seed=42)
        tag=hashlib.sha256(json.dumps(key,sort_keys=True,default=str).encode()).hexdigest()
        file=self.root/'fixed_observations'/(tag+'.pth');file.parent.mkdir(exist_ok=True)
        if file.exists():
            value=torch.load(file,map_location='cpu')
            if value['key']!=key:raise ValueError('Frozen observation cache key mismatch')
            if any(not Path(p).is_file() or digest_file(p)!=sha for p,sha in value['files'].items()):raise ValueError('Frozen observation cache artifact changed')
            env.v=q
            plan=Plan(value['remove'],value['add']);env.observation_plan=plan
            if not hasattr(env,'observation_plans'):env.observation_plans={}
            env.observation_plans[q]=plan
            env.last_observation_profile=dict(observation_forward_seconds=0.,observation_total_seconds=time.perf_counter()-started,fixed_observation_cache_hit=1)
            return value['result']
        result=super().observation(env,q)
        actual=result['prune']['actual'];paths=[result['grid'],result['prune_path'],result['low'],result['logits'],actual['decoded_path'],*actual['streams']]
        if actual.get('native_context'):paths.append(actual['native_context'])
        plan=env.observation_plans[q]
        value=dict(key=key,result=result,remove=plan.remove,add=plan.add,files={str(p):digest_file(p) for p in paths})
        temp=file.with_suffix('.tmp');torch.save(value,temp);os.replace(temp,file)
        env.last_observation_profile['fixed_observation_cache_hit']=0
        return result
 return CachedObservation
