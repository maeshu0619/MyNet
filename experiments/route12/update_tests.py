"""Synthetic integration test of gradients; not an Actual performance test."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from .plan import Plan
from .shared_training import update

class Score(torch.nn.Module):
    def __init__(self):super().__init__();self.w=torch.nn.Parameter(torch.tensor([.1,.2]))
    def forward(self,*args):return self.w

class Model(torch.nn.Module):
    def __init__(self):
        super().__init__();self.first=torch.nn.ModuleDict({'root':torch.nn.Linear(1,1)})
        self.second=torch.nn.ModuleDict({'actor':torch.nn.Linear(1,1),'scorer':Score()});self.root_kl=None
    def first_forward(self,env,q,draw):
        if draw.learn:draw.logp.append(-self.first['root'].weight.square().sum())
        row=dict(coords=np.array([[0,0,0]]),bits=100,d1_psnr=30,d2_psnr=31,cost=0.)
        return row,row,dict(selected={'family':'Stop'},root={'family':'StartGT'})

class Updates(unittest.TestCase):
    def test_ablations(self):
        for learn in ('none','first','second','joint'):
            model=Model();original=np.array([[0,0,0]],np.int64)
            plan=Plan([],[]);state=SimpleNamespace(original=original,first_plan=plan)
            env=SimpleNamespace(reused_calls=0,quality=True,inputs_ready={},observer_logp=None)
            corpus=SimpleNamespace(worker=SimpleNamespace(profile_seconds=0.,profile_requests=0),environment=lambda name:env,budget=SimpleNamespace(used=0),
                state_from=lambda *args:state,observer_draw=None)
            opts={k:torch.optim.AdamW(getattr(model,k).parameters(),lr=.001) for k in ('first','second') if learn in (k,'joint')}
            cfg=dict(horizon=4,exploration=.45,root_anchor=0.,observer_every=0,first_lr=.001,
                     second_lr=.001,basic_weight=0.,replay=.04,clip=1.,clip_mode='module')
            candidate=dict(coords=original,bits=95,d1_psnr=31,d2_psnr=32,cost=-.05)
            env.ensure_quality=lambda row:row
            corpus.measure=lambda *args:(candidate,None,None)
            option=dict(points=original,id='test',probability=1.,plan={'family':'merge'},features={},x=[])
            def proposed(*args,**kwargs):
                draw=SimpleNamespace(logp=[-model.second['actor'].weight.square().sum()],entropy=[torch.tensor(.2)],trace=[])
                return [option],[draw]
            def outcome(s,row):return dict(com=row['cost'],geom=0.,measured_rd=row['cost'],d1_cost=row['cost'],d2_cost=row['cost'],status='synthetic')
            with patch('experiments.route12.shared_training.install_reuse'),patch('experiments.route12.shared_training.proposals',side_effect=proposed),patch('experiments.route12.shared_training.outcome',side_effect=outcome),patch('experiments.route12.shared_training.get_grid',side_effect=lambda row:row['coords']),patch('experiments.route12.shared_training.completed_plan',return_value=plan):
                result=update(model,opts,corpus,None,'test',3.,247,cfg,torch.Generator().manual_seed(2),{},0)
            self.assertTrue(np.isfinite(result['loss']))
            if opts:self.assertTrue(result['update_first']+result['update_second']>0)

if __name__=='__main__':unittest.main()
