"""Paired full update timing, same state/RNG/initial weights/optimizer; all Actual exact cache.
Resets weights between repetitions: a speed/equivalence diagnostic, not learning evidence.
"""
import sys,json,time,copy,random
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from experiments.route12.cpu_diagnostic import Corpus,Preview,factory
from experiments.route12.joint_fixed_cache import cached_corpus
from experiments.route10.data import Corpus as Base
from experiments.route12.shared_policy import Models
from experiments.route12.adaptive_actor import ContextActor
from experiments.route12 import joint_trace,first_planner
from experiments.route12.joint_training import update
Base.__init__.__kwdefaults__['worker_factory']=factory
first_planner.group_pool=joint_trace.group_pool;first_planner.top_decision=joint_trace.top_decision;first_planner.select_first=joint_trace.select_first
root=Path('/data/maejima/log/independent_experiments/report38_full_step_cache_bench_v2');root.mkdir(exist_ok=True)
c=cached_corpus(Corpus)(root,96,[Path('/data/maejima/log/independent_experiments/report37_joint_cpu4'),Path('/data/maejima/log/independent_experiments/report37_coverage4')]);preview=Preview(root,c)
try:
 m=Models(c,torch.load('/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/route10_000016.pth',map_location='cpu'),False)
 m.second['actor']=ContextActor.inherit(m.second['actor'],True);joint_trace.install(m)
 m.second['actor']._joint_reference=(copy.deepcopy(m.second['actor']).requires_grad_(False),)
 opts={k:torch.optim.AdamW(getattr(m,k).parameters(),lr=1e-4,weight_decay=0.) for k in ('first','second')}
 cfg=json.load(open('/data/maejima/log/independent_experiments/report37_coverage4/config.json'));cfg.update(joint_core_after=0.,joint_boundaries=[0.,.01])
 weights=copy.deepcopy(m.state_dict());optstates={k:copy.deepcopy(v.state_dict()) for k,v in opts.items()}
 env=c.environment('loot');base_observation=Corpus.observation.__get__(c,type(c));memo=c.observation
 rows=[];snapshots=[];grads=[];opt_out=[]
 for mode in ['prime','uncached','cached','uncached','cached','uncached','cached']:
  m.load_state_dict(weights)
  for k,opt in opts.items():opt.load_state_dict(optstates[k])
  torch.manual_seed(247);np.random.seed(247);random.seed(247)
  env.inputs_ready.clear();c.observation=base_observation if mode=='uncached' else memo
  t=time.perf_counter();v=update(m,opts,c,preview,'loot',1.75,247,cfg,torch.Generator().manual_seed(247),{},3);elapsed=time.perf_counter()-t
  if mode=='prime':continue
  rows.append(dict(mode=mode,seconds=elapsed,new_actual=v['new_actual'],native_requests=v['native_requests'],cache_hits=v['reused'],observation_hit=v.get('fixed_observation_cache_hit'),loss=v['loss'],plan=v['final_plan_sha256'],bits=v['bits'],d1=v['d1_psnr'],d2=v['d2_psnr'],first_seconds=v['first_seconds'],backward=v['backward_seconds']))
  snapshots.append({k:x.clone() for k,x in m.state_dict().items()})
  grads.append({k:p.grad.clone() for k,p in m.named_parameters() if p.grad is not None})
  opt_out.append(copy.deepcopy({k:v.state_dict() for k,v in opts.items()}))
 equivalent=all(all(torch.equal(v,snapshots[0][k]) for k,v in d.items()) for d in snapshots)
 def eq(a,b):
  if torch.is_tensor(a):return torch.equal(a,b)
  if isinstance(a,dict):return a.keys()==b.keys() and all(eq(v,b[k]) for k,v in a.items())
  if isinstance(a,(list,tuple)):return len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b))
  return a==b
 result=dict(rows=rows,gradients_bitwise_equal=all(eq(g,grads[0]) for g in grads),optimizer_bitwise_equal=all(eq(o,opt_out[0]) for o in opt_out),updated_weights_bitwise_equal=equivalent,scope='same point/RNG/initial weights, input observation evicted before each repetition; optimizer reset; pure update excludes logging/PNG',cache_contract=c.worker.contract)
 Path('reports/report38_route12/full_update_cache_equivalence.json').write_text(json.dumps(result,indent=2));print(result)
finally:preview.close();c.close()
