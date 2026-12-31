import unittest,tempfile,json,csv,copy
from pathlib import Path
import torch
from .joint_monitor import episodes
from .joint_storage import event_file,load_history,append_csv,rebuild_csv
from .joint_control import adjust,stage_at
class Tests38(unittest.TestCase):
 def test_hundred_step_episode_positions(self):
  rows=[dict(step=i,episode=(i-1)//100+1,loss=float(i),optimizer_calls_cumulative=2*i) for i in range(1,501)]
  e=episodes(rows,100)
  self.assertEqual([r['step'] for r in e],[100,200,300,400,500])
  self.assertEqual([r['episode_steps'] for r in e],[100]*5)
  self.assertEqual(e[-1]['optimizer_calls_cumulative'],1000)
  self.assertEqual(e[0]['loss'],50.5)
 def test_real_steps_episode_and_nan(self):
  rows=[dict(step=i,episode=(i-1)//2+1,loss=float(i),seconds=1,optimizer_calls_cumulative=i+1) for i in range(1,6)]
  rows[1]['loss']=float('nan')
  e=episodes(rows,2);self.assertEqual([r['step'] for r in e],[2,4]);self.assertEqual(e[0]['loss'],1);self.assertEqual(e[0]['loss_valid_steps'],1)
  self.assertEqual(episodes(rows+[rows[0]],2)[0]['step'],4)
 def test_string_invalid_steps_not_averaged(self):
  e=episodes([dict(step=1,episode=1,loss=100,valid='False'),dict(step=2,episode=1,loss=2)],2)
  self.assertEqual(e[0]['loss'],2);self.assertEqual(e[0]['step'],2);self.assertEqual(e[0]['valid_episode_steps'],1)
 def test_fixed_cache_invalidates_weights_context_and_legacy_grid(self):
  from types import SimpleNamespace
  from .joint_fixed_cache import cached_corpus
  from .plan import Plan
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);source=root/'input.ply';source.write_bytes(b'input');ctx=root/'context';ctx.write_bytes(b'ctx');artifact=root/'artifact';artifact.write_bytes(b'result')
   legacy=root/'ref/v_3.0/grid.ply';legacy.parent.mkdir(parents=True);legacy.write_bytes(b'grid')
   class Base:
    def __init__(self):
     self.root=root;self.observer=torch.nn.Linear(1,1).requires_grad_(False);self.observer_draw=None;self.observer_version=None;self.worker=SimpleNamespace(contract='cpu');self.calls=0
    def load_observer(self):return self.observer
    def observation(self,env,q):
     self.calls+=1;env.last_observation_profile={};env.observation_plans={q:Plan([],[])}
     return dict(grid=str(artifact),prune_path=str(artifact),low=str(artifact),logits=str(artifact),prune={'actual':{'decoded_path':str(artifact),'streams':[str(artifact),str(artifact)]}})
   c=cached_corpus(Base)();env=SimpleNamespace(entry={'source':str(source),'nearest_median':1},observer_context={3.:str(ctx)},metric_key='metric',frame=SimpleNamespace(ref=SimpleNamespace(folder=root/'ref')))
   c.observation(env,3.);c.observation(env,3.);self.assertEqual(c.calls,1)
   with torch.no_grad():c.observer.weight.add_(1.)
   c.observation(env,3.);self.assertEqual(c.calls,2)
   ctx.write_bytes(b'new');c.observation(env,3.);self.assertEqual(c.calls,3)
   legacy.write_bytes(b'new-grid');c.observation(env,3.);self.assertEqual(c.calls,4)

 def test_ply_preview_then_encode_does_not_require_metric(self):
  from types import SimpleNamespace
  from .joint_ply import native_output
  env=SimpleNamespace(metric=None,deferred_quality=False)
  env.encode=lambda points: {'bits':8} if env.deferred_quality else (_ for _ in ()).throw(AssertionError('MPEG requested'))
  self.assertEqual(native_output(env,[[0,0,0]],3.)['bits'],8)
 def test_root_reference_is_shared_without_changing_values(self):
  from types import SimpleNamespace
  from .joint_trace import install
  root=torch.nn.Linear(2,1);ref=copy.deepcopy(root).requires_grad_(False)
  m=SimpleNamespace(first={'root':root,'fine':torch.nn.Linear(2,1)},reference_root=(ref,))
  install(m);self.assertIs(root._joint_reference[0],ref)
  self.assertTrue(torch.equal(root.weight,ref.weight));self.assertFalse(ref.weight.requires_grad)
 def test_horizon_10000(self):
  cfg=dict(horizon=10000,joint_boundaries=[.2,.4]);self.assertEqual([stage_at(i,cfg) for i in (0,1999,2000,3999,4000,9999)],[1,1,2,2,3,3])
 def test_actual_updater_formal_boundaries(self):
  from unittest.mock import patch
  from types import SimpleNamespace
  from models.route9.policy import EditingPolicy
  from .adaptive_actor import ContextActor
  from .joint_training import update
  m=torch.nn.Module();m.first=torch.nn.ModuleDict({'root':EditingPolicy(),'selector':torch.nn.Linear(1,1),'top':torch.nn.Linear(1,1)})
  m.second=torch.nn.ModuleDict({'actor':ContextActor(),'scorer':torch.nn.Linear(1,1)})
  m._joint_changes={};m._joint_grad_counts={};m._joint_last_audit={'first_kl':0.,'second_kl':0.}
  opts={k:torch.optim.AdamW(getattr(m,k).parameters()) for k in ('first','second')}
  cfg=dict(horizon=10000,joint_boundaries=[.2,.4],joint_core_after=.1,learn='joint')
  with patch('experiments.route12.joint_training._update',return_value={}):
   for step in (0,999,1000,1999,2000,3999,4000,9999):
    result=update(m,opts,None,None,'x',3,1,cfg,None,{},step)
    self.assertEqual(result['joint_stage'],stage_at(step,cfg))
    self.assertEqual(m.second['actor'].head.weight.requires_grad,step>=1000)
    self.assertEqual(m.first['selector'].weight.requires_grad,step>=2000)
    self.assertEqual(m.first['top'].weight.requires_grad,step>=4000)
    self.assertFalse(m.first['root'].decision.weight.requires_grad)
    self.assertFalse(m.first['root'].count.dual.weight.requires_grad)

 def test_cooldown_recovery_independent_stage_and_resume(self):
  p=torch.nn.Parameter(torch.ones(1));opt=torch.optim.AdamW([p],lr=.001)
  self.assertEqual(adjust({'first':opt},{'first':1.},0),{'first':'reduce'})
  for i in range(1,100):self.assertEqual(adjust({'first':opt},{'first':1.},i),{})
  old=copy.deepcopy(opt.state_dict());other=torch.optim.AdamW([p],lr=.001);other.load_state_dict(old)
  self.assertEqual(adjust({'first':opt},{'first':0.},100),adjust({'first':other},{'first':0.},100));self.assertEqual(opt.param_groups[0]['lr_scale'],.625)
 def test_immutable_event_integrity(self):
  with tempfile.TemporaryDirectory() as d:
   paths=[event_file(d,{'step':i,'episode':1,'candidate_details':list(range(50))}) for i in (1,2)]
   self.assertEqual(len(load_history(d,paths)),2)
   p=Path(d)/paths[0];p.write_text('{}')
   with self.assertRaises(ValueError):load_history(d,paths)
   with self.assertRaises(ValueError):event_file(d,{'step':1,'episode':1,'candidate_details':list(range(50))})
 def test_checkpoint_v2_roundtrip(self):
  from .joint_run import checkpoint
  import numpy as np,random
  with tempfile.TemporaryDirectory() as d:
   m=torch.nn.Linear(1,1);cfg={'storage_version':2};saved=dict(history=[{'step':1,'episode':1,'loss':.1}],archive={})
   checkpoint(Path(d)/'latest.pth',cfg,m,{},torch.Generator(),saved)
   v=torch.load(Path(d)/'latest.pth',map_location='cpu');self.assertNotIn('history',v);self.assertEqual(load_history(d,v['history_files']),saved['history'])
if __name__=='__main__':unittest.main()
