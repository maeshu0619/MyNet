import copy,unittest
from types import SimpleNamespace
import numpy as np
import torch
from .joint_trace import JointDraw,LocalJoint,categorical_kl
from experiments.route9_stability.proposal import Proposer

class ToyView:
    def context(self,start):return torch.linspace(0.,.1,8)
    def available(self,start):return ['add']
    def amounts(self,*a):return [1,2]
    def positions(self,*a):return [(0,0,0),(1,0,0)]
    def cell_tensor(self,*a):return torch.arange(24).float().reshape(2,12)/24
    def materialize(self,start,family,size,center,weights):return dict(family='Prune',variant='toy',remove=[],add=[],removed=[],activated=[],cost=size)

class JointTests(unittest.TestCase):
    def test_prune_reenables_grad_inside_legal_generator(self):
        from .joint_trace import DispersedJoint
        from experiments.route9_joint.value import ValuePolicy
        m=ValuePolicy();m._joint_reference=(copy.deepcopy(m).requires_grad_(False),)
        d=JointDraw(torch.Generator().manual_seed(2),.1,1.,True)
        with torch.no_grad():DispersedJoint(m,d).scores(torch.randn(5,24))
        self.assertTrue(d.logp[0].requires_grad)
        d.logp[0].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in m.parameters()))

    def test_kl_receives_gradient(self):
        logits=torch.tensor([.2,-.1],requires_grad=True)
        d=JointDraw(torch.Generator().manual_seed(1),.1,1.,True)
        d.pick_ref('x',logits,torch.tensor([-.1,.2]))
        sum(d.kls).backward();self.assertGreater(float(logits.grad.norm()),0.)
    def test_local_teacher_forcing_and_continuous_kl(self):
        torch.manual_seed(4);actor=Proposer();actor._joint_reference=(copy.deepcopy(actor).requires_grad_(False),)
        with torch.no_grad():actor.layout.bias.add_(.2)
        draw=JointDraw(torch.Generator().manual_seed(2),.1,1.,True)
        LocalJoint(actor,draw).propose(ToyView(),dict(family='Stop'),dict(phase=3,sigma=.28,packing='legal'),0)
        self.assertEqual(len(draw.kls),4)
        self.assertGreater(float(draw.kls[-1]),0.)
        sum(draw.kls).backward();self.assertGreater(float(actor.layout.bias.grad.norm()),0.)
        self.assertTrue(draw.logp[0].requires_grad)
    def test_greedy_selector_accepts_legacy_decisions(self):
        from unittest.mock import patch
        from experiments.route11.inherited_policy import Decisions
        from .joint_trace import select_first
        class Net(torch.nn.Module):
            def forward(self,x):return torch.tensor([[-1.,-1.]]),None
        net=Net();net._joint_reference=(Net(),)
        view=SimpleNamespace(shortlist=lambda actor:[{'id':'candidate'}],vectors=lambda rows:torch.zeros(1,72),close=lambda:None)
        selector=SimpleNamespace(actor=None,model=net,offset=[0.,0.])
        with patch('experiments.route12.joint_trace.ViewFeatures',return_value=view):
            row,_=select_first(None,{},selector,Decisions(None,0.,1.,False))
        self.assertEqual(row['id'],'candidate')

    def test_reference_not_checkpoint_parameter(self):
        a=Proposer();before=set(a.state_dict());a._joint_reference=(copy.deepcopy(a),)
        self.assertEqual(before,set(a.state_dict()))

if __name__=='__main__':unittest.main()
