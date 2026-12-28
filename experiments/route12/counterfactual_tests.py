import copy,unittest
import tempfile,json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from experiments.route10.proposal import Actor
from .counterfactual import Intervention,conditional_risk
from .adaptive_actor import AdaptiveActor,IsolatedActor
from .counterfactual_input import Corpus

class CounterfactualTests(unittest.TestCase):
    def test_baseline_receipt_creates_nested_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            corpus=Corpus.__new__(Corpus);corpus.root=Path(folder);corpus.curves={}
            corpus.worker=SimpleNamespace(contract='test')
            corpus.records={'x':{'entry':{'voxels':[3.]}}}
            env=SimpleNamespace(entry={'source':'fixture','source_sha256':'abc'},deferred_quality=False,metric_key='metric',
                frame=SimpleNamespace(ref=SimpleNamespace(grid=lambda x,q:x)),
                encode=lambda x:{'native_contract':'test','bits':8},ensure_quality=lambda x:x)
            corpus.envs=SimpleNamespace(get=lambda x:env)
            with patch('experiments.route12.counterfactual_input.install_reuse'),patch('experiments.route12.counterfactual_input.read_vertices',return_value=(np.zeros((1,3)),None)):
                corpus.native_curve('x')
            result=json.loads((Path(folder)/'cpu_baseline_curves/x/curve.json').read_text())
            self.assertEqual(result['points'][0]['bits'],8)
    def test_expected_risk_matches_enumerated_policy_gradient(self):
        logits=torch.tensor([.1,-.2,.3],dtype=torch.double,requires_grad=True)
        p=logits.softmax(0);c=torch.tensor([.1,-.1,.2],dtype=torch.double)
        direct=torch.autograd.grad((p*c).sum(),logits,retain_graph=True)[0]
        pg=sum(p[i].detach()*(c[i]-c.mean())*p[i].log() for i in range(3))
        estimate=torch.autograd.grad(pg,logits)[0]
        self.assertTrue(torch.allclose(direct,estimate,atol=1e-12,rtol=0))
    def test_adam_does_not_move_an_unvisited_head(self):
        actor=IsolatedActor.inherit(Actor());reference=copy.deepcopy(actor);x=torch.randn(4,19)
        opt=torch.optim.AdamW(actor.parameters(),lr=.01,weight_decay=0)
        for head in [2,3]:
            opt.zero_grad(set_to_none=True)
            before=actor.delta[2].detach().clone()
            loss,*_=conditional_risk(actor,reference,head,x,[0,1,2,3],[0,.1,.2,.3]);loss.backward();opt.step()
            if head==3:self.assertTrue(torch.equal(before,actor.delta[2]))
    def test_adapter_is_exact_at_initialization(self):
        old=Actor();new=AdaptiveActor.inherit(old);x=torch.randn(8,19)
        for h in range(6):
            for eps,t in [(0,1),(.45,1.35)]:
                self.assertTrue(torch.equal(old.distribution(h,x,eps,t),new.distribution(h,x,eps,t)))
    def test_head_residual_does_not_change_other_heads(self):
        actor=AdaptiveActor.inherit(Actor());ref=copy.deepcopy(actor);x=torch.randn(4,19)
        old=[actor.distribution(h,x).detach().clone() for h in range(6)]
        loss,*_=conditional_risk(actor,ref,2,x,[0,1,2,3],[.1,0,.2,.3]);loss.backward()
        with torch.no_grad():actor.delta-=.01*actor.delta.grad
        self.assertFalse(torch.equal(old[2],actor.distribution(2,x)))
        for h in [0,1,3,4,5]:self.assertTrue(torch.equal(old[h],actor.distribution(h,x)))
    def test_actual_rd_risk_learns_lower_cost(self):
        torch.manual_seed(1);actor=Actor();reference=copy.deepcopy(actor)
        x=np.zeros((3,19),np.float32);x[:,5]=[-1,0,1]
        opt=torch.optim.AdamW(actor.parameters(),lr=.01,weight_decay=0)
        before=actor.distribution(2,x)[2].item()
        for _ in range(12):
            opt.zero_grad();loss,*_=conditional_risk(actor,reference,2,x,[0,1,2],[.02,.01,-.02])
            loss.backward();opt.step()
        self.assertGreater(actor.distribution(2,x)[2].item(),before)
        self.assertEqual(int(actor.distribution(2,x).argmax()),2)
    def test_equal_rd_has_zero_risk_gradient(self):
        actor=Actor();reference=copy.deepcopy(actor);x=np.eye(3,19,dtype=np.float32)
        loss,*_=conditional_risk(actor,reference,2,x,[0,2],[.1,.1],kl_weight=0)
        loss.backward()
        self.assertTrue(all(p.grad is None or float(p.grad.abs().max())==0 for p in actor.parameters()))
    def test_prefix_guard_and_forced_node(self):
        actor=Actor();x=np.eye(2,19,dtype=np.float32).tolist()
        d=Intervention(actor,[(0,x,1),(2,x,0)],1,1)
        self.assertEqual(d.pick('family',x),1);self.assertEqual(d.pick('source',x),1)
        self.assertTrue(d.reached)
        with self.assertRaises(RuntimeError):Intervention(actor,[(0,x,1)],0,0).pick('source',x)

if __name__=='__main__':unittest.main()
