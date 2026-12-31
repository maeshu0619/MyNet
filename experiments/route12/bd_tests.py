import unittest,copy
import torch
from .bd_objective import CurveBatch,WIDTHS,measured
from .bd_observer import PruneWhere
class BDTests(unittest.TestCase):
 def rows(self,factor=1):return [dict(voxel_size=q,bits=factor*2**(15-i),bpp=factor*2**(15-i)/10000,d1_psnr=60-i,d2_psnr=62-i) for i,q in enumerate(WIDTHS)]
 def test_physical_curve_gradient(self):
  m=torch.nn.Linear(1,1,bias=False);b=CurveBatch(m);opt=torch.optim.AdamW(m.parameters(),lr=.01);before=m.weight.detach().clone()
  for q,r in zip(WIDTHS,self.rows(.96)):b.add(q,r,torch.log_softmax(torch.cat((m.weight.flatten(),m.weight.flatten()*0)),0)[0],m.weight.sum()*0)
  loss,pg,value=b.loss(self.rows());self.assertAlmostEqual(value['d1'],-4,places=5);loss.backward();self.assertGreater(float(m.weight.grad.abs().sum()),0);opt.step();self.assertFalse(torch.equal(before,m.weight))
 def test_mid_curve_mutation_rejected(self):
  m=torch.nn.Linear(1,1);b=CurveBatch(m)
  with torch.no_grad():m.weight.add_(1)
  with self.assertRaises(RuntimeError):b.add(1,self.rows()[0],m.weight.sum(),m.weight.sum()*0)
 def test_incomplete_rejected(self):
  with self.assertRaises(ValueError):measured(self.rows(),self.rows()[:8])
 def test_nonmonotonic_strict_rejected(self):
  r=self.rows();r[3]['bits']=r[1]['bits']*1.1
  with self.assertRaises(ValueError):measured(self.rows(),r)
 def test_other_operation_unchanged_and_zero_greedy(self):
  from types import SimpleNamespace
  a=torch.nn.Sequential(torch.nn.Linear(7,32),torch.nn.ReLU(),torch.nn.Linear(32,1));b=copy.deepcopy(a)
  a.requires_grad_(False);b.requires_grad_(False)
  w=PruneWhere(SimpleNamespace(actuator=SimpleNamespace(den6_candidate_actor=a,den6_candidate_proposal=b)))
  z=torch.tensor([2.,1.,3.]);x=torch.randn(3,7)
  self.assertTrue(torch.equal(w.order('Add',z,x),z.argsort(descending=True)))
  self.assertTrue(torch.equal(w.order('Prune',z,x),z.argsort(descending=True)))
  self.assertTrue(torch.equal(w.trace[-1][0].detach(),z))
  tiny=torch.tensor([2e-9,1e-9,3e-9]);self.assertTrue(torch.equal(w.order('Prune',tiny,x),tiny.argsort(descending=True)))
  self.assertTrue(torch.equal(w.trace[-1][0].detach(),tiny))
  self.assertEqual(sum(p.numel() for p in w.parameters() if p.requires_grad),578)
if __name__=='__main__':unittest.main()
class PrefixTests(unittest.TestCase):
 def test_exact_suffix_and_invalidation(self):
  from .bd_prefix import FusionPrefix
  class E(torch.nn.Module):
   def __init__(self):
    super().__init__();self.prefix=torch.nn.Conv1d(3,384,1);self.fuse_mlp=torch.nn.Conv1d(384,64,1);self.calls=0
   def forward(self,x,feat=None):self.calls+=1;return self.fuse_mlp(self.prefix(x))
  e=E().eval();e.prefix.requires_grad_(False);x=torch.randn(1,3,8);c=FusionPrefix(e)
  y=e(x);z=c(x);self.assertTrue(torch.equal(y,z));before=e.calls;c(x).sum().backward();self.assertEqual(e.calls,before);self.assertIsNotNone(e.fuse_mlp.weight.grad)
  with torch.no_grad():e.prefix.weight.add_(.1)
  c(x);self.assertGreater(e.calls,before)

class ObserverRNGTests(unittest.TestCase):
 def test_external_rng_is_not_rewound_by_observer_fork(self):
  from types import SimpleNamespace
  a=torch.nn.Sequential(torch.nn.Linear(7,32),torch.nn.ReLU(),torch.nn.Linear(32,1)).requires_grad_(False)
  w=PruneWhere(SimpleNamespace(actuator=SimpleNamespace(den6_candidate_actor=a,den6_candidate_proposal=copy.deepcopy(a))))
  w.stochastic=True;state=w.rng.get_state();x=torch.randn(5,7);z=torch.zeros(5)
  with torch.random.fork_rng():
   torch.manual_seed(42);order=w.order('Prune',z,x)
  self.assertFalse(torch.equal(state,w.rng.get_state()));w.rng.set_state(state)
  self.assertTrue(torch.equal(order,w.order('Prune',z,x)))
class PrefixLikelihoodTests(unittest.TestCase):
 def test_full_order_probabilities_normalize(self):
  import itertools
  from models.utils.training.joint_voxel_policy import where_prefix_log_prob
  z=torch.tensor([.2,-.1,.5],requires_grad=True)
  probs=[where_prefix_log_prob(z,torch.tensor(p),3,1.,True,temperature_override=1.).exp() for p in itertools.permutations(range(3))]
  total=torch.stack(probs).sum();self.assertAlmostEqual(float(total),1.,places=6);total.backward();self.assertLess(float(z.grad.abs().max()),1e-6)
class BaselineSignTests(unittest.TestCase):
 def test_worse_than_greedy_action_is_discouraged(self):
  m=torch.nn.Linear(1,1,bias=False);before=float(m.weight);b=CurveBatch(m,baseline=-5.)
  rows=BDTests().rows(.96);base=BDTests().rows()
  for q,r in zip(WIDTHS,rows):b.add(q,r,torch.log_softmax(torch.cat((m.weight.flatten(),m.weight.flatten()*0)),0)[0],m.weight.sum()*0)
  loss,_,_=b.loss(base);loss.backward();opt=torch.optim.SGD(m.parameters(),lr=.01);opt.step();self.assertLess(float(m.weight),before)

class ExecutorTraceTests(unittest.TestCase):
 def test_prefix_is_checked_against_executor(self):
  from types import SimpleNamespace
  a=torch.nn.Sequential(torch.nn.Linear(7,32),torch.nn.ReLU(),torch.nn.Linear(32,1)).requires_grad_(False)
  w=PruneWhere(SimpleNamespace(actuator=SimpleNamespace(den6_candidate_actor=a,den6_candidate_proposal=copy.deepcopy(a))))
  order=w.order('Prune',torch.tensor([2.,1.,3.]),torch.randn(3,7));ids=['a','b','c']
  debug={'_joint_candidate_ids':{'Prune':ids},'_joint_action':{'where_prefix_ids':{'Prune':['wrong']}}}
  with self.assertRaises(RuntimeError):w.score(debug)
  debug['_joint_action']['where_prefix_ids']['Prune']=[ids[int(order[0])]];w.score(debug);self.assertEqual(w.last_attempted,1)
  w.trace=[];w.score({});self.assertEqual(w.last_trace['attempted'],0)
