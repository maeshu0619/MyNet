"""小さな離散空間・整数集合で確率、合法性、勾配、保存再開を検証する。"""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import numpy as np
import torch
from models.route9.args import Settings,validate
from models.route9.policy import EditingPolicy
from models.route9.entry import requested
from experiments.route8.selfplay_stable.tests import fake
from experiments.route8.selfplay.actions import roots,features,counts,apply
from experiments.route8.selfplay_stable.learning import restore as old_restore
from .geometry import SparseState
from .sampling import location,root_distribution
from .learning import StateBaseline,Learner
from .curriculum import Curriculum

INITIAL=Path('/data/maejima/log/independent_experiments/route8_stable_20261207_0220/best_verified_control_000008.pth')


def fixture(folder):
    e=fake(folder);e.initial=e.inp.copy();e.v=1.;e.entry.update(dataset='toy',source='toy.ply')
    return e


def leaf_probability(model,state,i):
    with patch('torch.rand',return_value=torch.tensor(0.)),patch('torch.randint',return_value=torch.tensor(i)):
        _,lp,_,_,_=location(model,state,'Prune',dict(temperature=2.,epsilon=.3),.5)
    return lp.exp()


class Tests(unittest.TestCase):
    def test_initial_weights_forward_and_root_probability(self):
        model=EditingPolicy();model.initialize(INITIAL);old,_=old_restore(INITIAL)
        with tempfile.TemporaryDirectory() as t:
            e=fixture(Path(t));rows=roots(e.inp);inputs=features(e.inp,e.entry,rows)
            self.assertTrue(torch.equal(model(*inputs),old(*inputs)))
            scores,labels,groups,family,mix=old.distribution(*inputs,[r['family'] for r in rows])
            p=torch.zeros_like(scores)
            for j,g in enumerate(groups):p[g]=family.probs[j]*mix(scores[g]).probs
            actual=root_distribution(model,e.inp,e.entry,dict(temperature=2.,epsilon=.1))[5]
            self.assertTrue(torch.equal(p,actual))
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),9409)

    def test_marginal_leaf_probability_and_gradient(self):
        torch.set_num_threads(2);m=EditingPolicy();m.initialize(INITIAL)
        with tempfile.TemporaryDirectory() as t:
            state=SparseState(fixture(Path(t)),1024)
            p=torch.stack([leaf_probability(m,state,i) for i in range(len(state.leaves['Prune']))])
            self.assertAlmostEqual(float(p.sum()),1.,places=5)
            # 一様経路で抽出しても、周辺化したNN混合分布の勾配が残る。
            m.zero_grad();(-p[0].log()).backward();self.assertGreater(float(m.decision.weight.grad.norm()),0)
            before=float(p[0]);opt=torch.optim.SGD(m.parameters(),lr=.01);opt.step()
            self.assertGreater(float(leaf_probability(m,state,0)),before)

    def test_all_templates_legal_budget_and_hierarchy(self):
        with tempfile.TemporaryDirectory() as t:
            e=fixture(Path(t));s=SparseState(e,100)
            for family,leaves in s.leaves.items():
                for c in leaves[:3]:
                    rows=s.templates(family,c,[1,4,16,64]);self.assertTrue(rows)
                    for r in rows:
                        edited=apply(e.points,r);self.assertEqual(counts(edited)[:2],[r['n0'],r['n1']])
                        self.assertTrue(np.array_equal(edited.min(0),e.points.min(0)));self.assertTrue(np.array_equal(edited.max(0),e.points.max(0)))
                        self.assertLessEqual(len(r['remove'])+len(r['add']),100)
                        self.assertEqual(len(np.unique(edited//4,axis=0))-len(s.cells),r['delta2'])

    def test_family_count_support_and_no_forced_action(self):
        with tempfile.TemporaryDirectory() as t:
            e=fixture(Path(t));s=SparseState(e,0)
            self.assertTrue(s.count_rows())
            for leaves in s.leaves.values():self.assertEqual(len(leaves),0)
            for a in s.count_rows():self.assertNotEqual((a['n0'],a['n1']),(s.n0,s.n1))

    def test_prefix_baseline_gradient_is_unbiased(self):
        z=torch.tensor([.2,-.1],dtype=torch.float64,requires_grad=True);w=torch.tensor([[.1,.3],[-.2,.4]],dtype=torch.float64,requires_grad=True)
        p=z.softmax(0);q=w.softmax(1);joint=p[:,None]*q;r=torch.tensor([[.1,-.2],[.04,.08]],dtype=torch.float64)
        exact=torch.autograd.grad(-(joint*r).sum(),(z,w),retain_graph=True)
        prefix=torch.tensor([.03,.02],dtype=torch.float64);b=.017
        loss=-(joint.detach()*((r-b)*p.log()[:,None]+(r-prefix[:,None]-b)*q.log())).sum()
        actual=torch.autograd.grad(loss,(z,w))
        for a,c in zip(exact,actual):self.assertTrue(torch.allclose(a,c,atol=1e-12))

    def test_curriculum_does_not_narrow_without_actual_gains(self):
        c=Curriculum(Settings().dictionary());r=dict(final_reward=-.1,actions=[{},dict(action={'family':'Prune'},gain=-.1,invalid=False,outside_support=False,family_probability={'Prune':.5,'Count':.5})])
        for i in range(1,200):c.observe(i,r)
        self.assertEqual(c.phase,1);self.assertEqual(c.epsilon,.3)

    def test_curriculum_progress_and_recovery(self):
        cfg=Settings().dictionary();cfg.update(min_broad_updates=2,min_improve_updates=2,adapt_window=4)
        c=Curriculum(cfg)
        for i in range(1,20):
            rows=[dict(action={'family':f},gain=.01,invalid=False,outside_support=False,family_probability={'Count':.5,'Prune':.5}) for f in ['Count','Prune','Add','Swap']]
            c.observe(i,dict(final_reward=i*.01,actions=[{}]+rows))
        self.assertEqual(c.phase,3);before=c.epsilon
        for i in range(20,36):c.observe(i,dict(final_reward=-.1,actions=[{}]))
        self.assertGreater(c.epsilon,before)

    def test_curriculum_does_not_focus_when_follow_plan_is_harmful(self):
        cfg=Settings().dictionary();cfg.update(min_broad_updates=2,min_improve_updates=2,adapt_window=4)
        c=Curriculum(cfg)
        for i in range(1,24):
            rows=[dict(action={'family':f},gain=g,invalid=False,outside_support=False,
                family_probability={'Count':.5,'Prune':.5}) for f,g in zip(['Count','Prune','Add','Swap'],[.01,-.02,.01,-.02])]
            c.observe(i,dict(final_reward=i*.01,actions=[{}]+rows))
        self.assertEqual(c.phase,2)

    def test_baseline_is_past_state_only(self):
        b=StateBaseline()
        with tempfile.TemporaryDirectory() as t:
            e=fixture(Path(t));key=b.key(e,1);self.assertEqual(b.predict(key),0)
            for i in range(5):b.update(key,.1)
            self.assertAlmostEqual(b.predict(key),.1);self.assertEqual(b.key(e,1),key)

    def test_resume_model_optimizer_rng_and_exploration(self):
        c=Settings().dictionary();a=Learner(INITIAL,c);p=a.payload({});p=copy.deepcopy(p)
        expected=torch.rand(5);b=Learner(INITIAL,c);b.resume(p)
        self.assertTrue(torch.equal(expected,torch.rand(5)));self.assertEqual(a.curriculum.state(),b.curriculum.state())
        for x,y in zip(a.model.parameters(),b.model.parameters()):self.assertTrue(torch.equal(x,y))

    def test_route_dispatch_only_nine(self):
        for x in ['1','2','3','4','5','6','7','8','True','False']:self.assertFalse(requested(['--test_route',x]))
        self.assertTrue(requested(['--test_route=9']));self.assertFalse(requested(['--test_route','9','--test_route','8']))

    def test_stop_rollout_finishes_without_codec_or_missing_runtime_dependencies(self):
        from .learning import rollout
        row=dict(bits=100,d1_psnr=40.,d2_psnr=42.)
        e=SimpleNamespace(current=row,initial={'baseline':row},inp={},entry={'source':'toy','dataset':'toy'},
            invalid=False,last_operations={},frame=SimpleNamespace(base=[]),prepare=lambda v:None,
            transition=lambda action,root:(row,True))
        lp=torch.tensor(0.,requires_grad=True);action={'family':'Stop'}
        token=dict(logp=lp,parts={'Root':lp},regularizer=lp*0)
        with patch('experiments.route9.learning.choose',return_value=(action,token,{'action':action})),patch(
            'experiments.route9.learning.reward',return_value=(0.,{'outside_support':False})):
            trajectory,record,_=rollout(None,e,1.,Settings().dictionary(),{})
        self.assertEqual(len(trajectory),1);self.assertEqual(record['final_reward'],0)
        self.assertGreaterEqual(record['actions'][0]['codec_seconds'],0.)

    def test_scope_validation_and_route9_finetune_initialization(self):
        c=Settings().dictionary();c['scopes']=[4,16]
        with self.assertRaises(ValueError):validate(c)
        a=Learner(INITIAL,Settings().dictionary())
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'route9.pth';torch.save(a.payload({}),p)
            b=EditingPolicy();b.initialize(p)
            for x,y in zip(a.model.parameters(),b.parameters()):self.assertTrue(torch.equal(x,y))

    def test_vectorized_swap_destinations_match_scalar_conditions(self):
        from experiments.route8.selfplay.actions import SLOTS
        with tempfile.TemporaryDirectory() as t:
            s=SparseState(fixture(Path(t)),100);expected={}
            for i,c in enumerate(s.cells):
                if not s.safe_cell[i] or 2*s.size[i]>s.budget:continue
                g=s.group(c);ds=[]
                for d in c//2*2+SLOTS:
                    shift=(d-c)*4
                    if tuple(d) in s.empty_set and np.all(g.min(0)+shift>=s.lower) and np.all(g.max(0)+shift<=s.upper):ds.append(d)
                if ds:expected[tuple(c)]=ds
            self.assertEqual(expected.keys(),s.destinations.keys())
            for c in expected:self.assertTrue(np.array_equal(expected[c],s.destinations[c]))

    def test_checkpoint_selection_preserves_both_reference_metrics(self):
        from .run import acceptable_validation
        ref=dict(d1=-2.5,d2=-3.3)
        self.assertFalse(acceptable_validation(dict(d1=-2.8,d2=-2.9),ref,ref))
        self.assertTrue(acceptable_validation(dict(d1=-2.8,d2=-3.4),ref,ref))
        self.assertFalse(acceptable_validation(None,ref,ref))


if __name__=='__main__':unittest.main()
