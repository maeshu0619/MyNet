"""Independent same-process hybrid reference/fixed/Where forward comparison."""
import sys,json,hashlib,copy,time
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import torch,numpy as np
from unittest.mock import patch
from experiments.route12.shared_input import Corpus
from experiments.route12.joint_run import ORIGINAL,AnchorPreview
from experiments.route12.shared_policy import Models
from experiments.route12.adaptive_actor import ContextActor
from experiments.route12 import planning_input,first_planner,joint_trace
from experiments.route12.shared_run import result_row
from experiments.route12.bd_point import _update
from experiments.route12.bd_observer import PruneWhere
from experiments.route12.bd_objective import WIDTHS,measured
from experiments.route9.run import atomic_json
from utils.bdrate.io import sha256,json_safe
O=Path(__file__).parent;root=Path('/data/maejima/log/independent_experiments/report42_hybrid18_final');root.mkdir(exist_ok=False);torch.set_num_threads(2)
class Live(Corpus):
 def observation(self,env,q):
  if hasattr(self,'where'):self.where.trace=[]
  orig=planning_input.forward
  def traced(*args,**kwargs):
   value=orig(*args,**kwargs)
   if hasattr(self,'where'):self.where_logp=self.where.score(value[1])
   self.debug=value[1];return value
  with patch.object(planning_input,'forward',traced):return super().observation(env,q)
c=Live(root,300,[Path('/data/maejima/log/independent_experiments/report42_hybrid18_v2')])
try:
 from experiments.route12.bd_run import source_manifest
 atomic_json(root/'sources.json',source_manifest())
 c.load_observer();m=Models(c,torch.load(ORIGINAL,map_location='cpu'));m.second['actor']=ContextActor.inherit(m.second['actor'],True)
 first_planner.group_pool=joint_trace.group_pool;first_planner.top_decision=joint_trace.top_decision;first_planner.select_first=joint_trace.select_first;joint_trace.install(m);m.second['actor']._joint_reference=(copy.deepcopy(m.second['actor']).requires_grad_(False),)
 preview=AnchorPreview(root);rng=torch.Generator().manual_seed(247)
 cfg=dict(bd_sample_proposals=False,horizon=72,exploration=0.,exploration_mode='stage',observer_every=0,root_anchor=.1,first_lr=1e-5,second_lr=1e-4,basic_weight=0.,second_baseline='anchor',credit_estimator='sampled',replay=0.,joint_second_kl=.02,clip_mode='module',clip=1.)
 rows={};points=[]
 for name in ('loot','david'):
  series={k:[] for k in ('reference','fixed','where')}
  for q in WIDTHS:
   env=c.environment(name);env.inputs_ready.pop(q,None)
   with torch.no_grad():
    reference=result_row(c,preview,m,name,q,247,verify=True)
    fixed=_update(m,{},c,preview,name,q,247,cfg,rng,{},0)
   fixed_debug=c.debug
   fixed_row=fixed['_bd_row'];prune=hashlib.sha256(env.observation_plans[q].remove.tobytes()).hexdigest()
   c.where=PruneWhere(c.observer);c.where.attach(c.observer);env.inputs_ready.pop(q,None)
   with torch.no_grad():where=_update(m,{},c,preview,name,q,247,cfg,rng,{},0)
   where_row=where['_bd_row'];wp=hashlib.sha256(env.observation_plans[q].remove.tobytes()).hexdigest()
   def physical(r):return dict(bits=r['bits'],d1=r['d1_psnr'],d2=r['d2_psnr'],streams=[sha256(p) for p in r['actual']['streams']],decoded=sha256(r['actual']['decoded_path']))
   check=dict(name=name,q=q,reference=reference,old_checks=reference.get('checked'),fixed=physical(fixed_row),where=physical(where_row),plan_equal=fixed['final_plan_sha256']==where['final_plan_sha256'],prune_equal=prune==wp,candidates_equal=json_safe(fixed['candidate_details'])==json_safe(where['candidate_details']))
   check['prune_pool_order_equal']=json_safe(fixed_debug['_joint_candidate_ids'])==json_safe(c.debug['_joint_candidate_ids'])
   check['prune_attempt_order_equal']=json_safe(fixed_debug['_joint_action']['where_prefix_ids']['Prune'])==json_safe(c.debug['_joint_action']['where_prefix_ids']['Prune'])
   check['where_zero_logits_exact']=all(torch.equal(z.detach(),reference) for z,order,reference in c.where.trace)
   check['reference_physical']=physical(reference['row'])
   check['reference_plan_equal']=hashlib.sha256(np.asarray(reference['final_plan']['remove'],np.int64).reshape(-1,3).tobytes()+np.asarray(reference['final_plan']['add'],np.int64).reshape(-1,3).tobytes()).hexdigest()==fixed['final_plan_sha256']
   check['equal']=check['prune_pool_order_equal']=json_safe(fixed_debug['_joint_candidate_ids'])==json_safe(c.debug['_joint_candidate_ids'])
   check['prune_attempt_order_equal']=json_safe(fixed_debug['_joint_action']['where_prefix_ids']['Prune'])==json_safe(c.debug['_joint_action']['where_prefix_ids']['Prune'])
   check['where_zero_logits_exact']=all(torch.equal(z.detach(),reference) for z,order,reference in c.where.trace)
   check['reference_physical']==check['fixed'] and check['reference_plan_equal'] and check['fixed']==check['where'] and check['plan_equal'] and check['prune_equal'] and check['candidates_equal']
   points.append(check)
   series['fixed'].append(dict(fixed_row,voxel_size=q));series['where'].append(dict(where_row,voxel_size=q))
   atomic_json(root/f'{name}_{q}.json',check);print(name,q,check['equal'],flush=True)
   # Remove only this process-local order hook before the next reference forward.
   for key in ('_build_exact_den6_residual_plan','build_joint_voxel_edit_plan','_bd_order'):c.observer.actuator.__dict__.pop(key,None)
   del c.where
  rows[name]={k:measured(c.native_curve(name),v) for k,v in series.items() if v}
 atomic_json(root/'summary.json',dict(all_equal=all(v['equal'] for v in points),rows=rows,points=points));print(rows,flush=True)
finally:c.close()
