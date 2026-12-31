"""Minimal 4-update frozen / first-only / joint comparison, shared exact Codec cache."""
from pathlib import Path
import sys,copy,json,random,time
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from experiments.route12.cpu_diagnostic import Corpus,Preview,factory
from experiments.route10.data import Corpus as Base
from experiments.route12.joint_fixed_cache import cached_corpus
from experiments.route12.shared_policy import Models
from experiments.route12.adaptive_actor import ContextActor
from experiments.route12 import joint_trace,first_planner
from experiments.route12.joint_training import update
from experiments.route12.shared_training import update as inference
Base.__init__.__kwdefaults__['worker_factory']=factory
first_planner.group_pool=joint_trace.group_pool;first_planner.top_decision=joint_trace.top_decision;first_planner.select_first=joint_trace.select_first
root=Path('/data/maejima/log/independent_experiments/report38_ablation');root.mkdir(exist_ok=True)
c=cached_corpus(Corpus)(root,120,[Path('/data/maejima/log/independent_experiments/report37_joint_cpu4'),Path('/data/maejima/log/independent_experiments/report37_coverage4'),Path('/data/maejima/log/independent_experiments/report38_full_step_cache_bench_v2')]);preview=Preview(root,c)
try:
 m=Models(c,torch.load('/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/route10_000016.pth',map_location='cpu'),False)
 m.second['actor']=ContextActor.inherit(m.second['actor'],True);joint_trace.install(m);m.second['actor']._joint_reference=(copy.deepcopy(m.second['actor']).requires_grad_(False),)
 opts={k:torch.optim.AdamW(getattr(m,k).parameters(),lr=1e-4,weight_decay=0.) for k in ('first','second')}
 weights=copy.deepcopy(m.state_dict());states={k:copy.deepcopy(v.state_dict()) for k,v in opts.items()}
 basecfg=json.load(open('/data/maejima/log/independent_experiments/report37_coverage4/config.json'));basecfg.update(joint_core_after=0.,joint_boundaries=[0.,.01])
 results={}
 for condition in ('none','first','joint'):
  m.load_state_dict(weights)
  for k,v in opts.items():v.load_state_dict(states[k])
  torch.manual_seed(247);np.random.seed(247);random.seed(247);rng=torch.Generator().manual_seed(247);bank={};history=[]
  cfg=dict(basecfg,learn=condition);active={k:v for k,v in opts.items() if condition in (k,'joint')}
  for i,(name,q) in enumerate([('loot',3.),('david',1.75),('loot',1.75),('david',3.)]):
   t=time.perf_counter();v=update(m,active,c,preview,name,q,247,cfg,rng,bank.setdefault((name,q),{}),i)
   history.append(dict(name=name,q=q,rd=v['measured_rd'],chosen=v['chosen'],regret=v['regret'],actual=v['new_actual'],seconds=time.perf_counter()-t,updates=v['module_update']))
  probes=[]
  for name in ('loot','david'):
   cfg0=dict(cfg,exploration=0.,measure_all=True)
   with torch.no_grad():v=inference(m,{},c,preview,name,3.,247,cfg0,torch.Generator().manual_seed(247),{},0)
   probes.append(dict(name=name,rd=v['measured_rd'],chosen=v['chosen'],regret=v['regret']))
  results[condition]=dict(history=history,probe=probes)
  Path('reports/report38_route12/ablation.json').write_text(json.dumps(results,indent=2))
  print(condition,'done',probes,flush=True)
finally:preview.close();c.close()
