"""離散推定式、Root独立性、保存再開、旧Forwardを小規模に検証する。"""
import copy
import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from experiments.route9.tests import fixture
from experiments.route9.sampling import root_distribution
from experiments.route9.learning import restore
from experiments.route9_refine.policy import SplitPolicy
from experiments.route9_refine.learning import conditional_loss,Learner,root_objective
from experiments.route9_refine.selection import AggregateState
from experiments.route8.selfplay.actions import features,roots,apply,counts

INITIAL=Path('/data/maejima/log/independent_experiments/route9_20261209_130303/steps/000000/checkpoint.pth')


class Tests(unittest.TestCase):
    def test_success_curriculum_does_not_focus_on_noisy_negative_edits(self):
        import json
        from experiments.route9_refine.curriculum import SuccessCurriculum
        config=json.loads((INITIAL.parents[2]/'settings.json').read_text())
        c=SuccessCurriculum(config)
        for step in range(1,130):
            actions=[{}]+[dict(action={'family':name},gain=g,invalid=False,outside_support=False,
                              family_probability={'Add':.5,'Prune':.5})
                          for name,g in zip(('Add','Prune','Swap','Count'),(.01,-.02,.01,-.02))]
            c.observe(step,dict(final_reward=step*.001,actions=actions))
        self.assertEqual(c.phase,2)
        self.assertEqual(c.epsilon,config['initial_epsilon']*.75)

    def test_relative_pareto_does_not_hide_D2_degradation(self):
        info=dict(metrics={'d1':dict(log_rate_cost=-.006),'d2':dict(log_rate_cost=-.024)},
                  reference_metrics={'d1':dict(log_rate_cost=.081),'d2':dict(log_rate_cost=-.030)})
        self.assertAlmostEqual(root_objective(info,dict(root_reward='relative_pareto')), -.006)
        info['metrics']['d2']['log_rate_cost']=-.040
        self.assertGreater(root_objective(info,dict(root_reward='relative_pareto')),0)

    def test_two_step_conditional_credit_matches_exact_gradient(self):
        z=torch.tensor([.2,-.1],dtype=torch.float64,requires_grad=True)
        w=torch.tensor([[.1,.3],[-.2,.2]],dtype=torch.float64,requires_grad=True)
        p=z.softmax(0);q=w.softmax(1);r=torch.tensor([[.1,-.04],[.02,.06]],dtype=torch.float64)
        paths=[(i,j) for i in range(2) for j in range(2)]
        exact=torch.autograd.grad(-sum(p[i]*q[i,j]*r[i,j] for i,j in paths),(z,w),retain_graph=True)
        estimate=z.sum()*0
        for i,j in paths:
            for a,b in paths:
                ts=[[dict(logp=p[i].log(),prefix_objective=.01),dict(logp=q[i,j].log(),prefix_objective=.03*i)],
                    [dict(logp=p[a].log(),prefix_objective=.01),dict(logp=q[a,b].log(),prefix_objective=.03*a)]]
                estimate=estimate+(p[i]*q[i,j]*p[a]*q[a,b]).detach()*conditional_loss(ts,[float(r[i,j]),float(r[a,b])],.01)
        actual=torch.autograd.grad(estimate,(z,w))
        for x,y in zip(exact,actual):self.assertTrue(torch.allclose(x,y,atol=1e-12))

    def test_initial_root_and_follow_exact(self):
        old,_=restore(INITIAL);new=SplitPolicy(INITIAL)
        with tempfile.TemporaryDirectory() as t:
            e=fixture(Path(t));r=roots(e.inp);x=features(e.inp,e.entry,r)
            self.assertTrue(torch.equal(old(*x),new(*x)))
            s=AggregateState(e,100);rows=s.templates('Prune',s.leaves['Prune'][0],[1]);x=s.tensors(rows,2,.5)
            self.assertTrue(torch.equal(old(*x),new(*x)))

    def test_follow_update_cannot_change_root(self):
        model=SplitPolicy(INITIAL);before=copy.deepcopy(model.root.state_dict())
        opt=torch.optim.Adam(model.follow.parameters(),lr=.001)
        with tempfile.TemporaryDirectory() as t:
            s=AggregateState(fixture(Path(t)),100);rows=s.templates('Prune',s.leaves['Prune'][0],[1])
            model(*s.tensors(rows,2,.5)).sum().backward();opt.step()
        self.assertTrue(all(torch.equal(v,before[k]) for k,v in model.root.state_dict().items()))
        self.assertGreater(sum(float(p.grad.norm()) for p in model.follow.parameters() if p.grad is not None),0)

    def test_iid_conditional_comparison_is_unbiased(self):
        z=torch.tensor([.2,-.3,.1],dtype=torch.float64,requires_grad=True);p=z.softmax(0)
        r=torch.tensor([-.04,.02,.09],dtype=torch.float64)
        exact=torch.autograd.grad(-(p*r).sum(),z,retain_graph=True)[0]
        expected=z.sum()*0
        for i in range(3):
            for j in range(3):
                tokens=[[dict(logp=p[i].log(),prefix_objective=.01)],
                        [dict(logp=p[j].log(),prefix_objective=.01)]]
                expected=expected+(p[i]*p[j]).detach()*conditional_loss(tokens,[float(r[i]),float(r[j])],.01)
        self.assertTrue(torch.allclose(exact,torch.autograd.grad(expected,z)[0],atol=1e-12))

    def test_layouts_legal_and_charged(self):
        with tempfile.TemporaryDirectory() as t:
            e=fixture(Path(t));s=AggregateState(e,100)
            for name in ('Add','Prune','Swap','FineAdd','FinePrune'):
                for c in s.leaves[name][:2]:
                    for a in s.templates(name,c,[1,4,16]):
                        x=apply(e.points,a);self.assertEqual(counts(x)[:2],[a['n0'],a['n1']])
                        self.assertLessEqual(a['cost'],100)
                        self.assertTrue(torch.isfinite(s.tensors([a],2,.5)[3]).all())

    def test_restore_optimizer_rng_and_frozen_root(self):
        import json
        c=json.loads((INITIAL.parents[2]/'settings.json').read_text())
        c.update(freeze_root=True,seed=2)
        a=Learner(INITIAL,c);payload=copy.deepcopy(a.payload());expected=torch.rand(3)
        b=Learner(INITIAL,c);b.resume(payload)
        self.assertTrue(torch.equal(expected,torch.rand(3)))
        self.assertTrue(all(not p.requires_grad for p in b.model.root.parameters()))
        self.assertTrue(all(torch.equal(v,b.model.state_dict()[k]) for k,v in a.model.state_dict().items()))

    def test_actual_update_raises_good_follow_probability_and_resumes(self):
        import json
        settings=dict(temperature=2.,epsilon=.1,count_width=.02)
        for frozen in (False,True):
            config=json.loads((INITIAL.parents[2]/'settings.json').read_text())
            config.update(freeze_root=frozen,seed=3,reward_mode='joint',anchor_beta=.1,anchor_limit=.005)
            learner=Learner(INITIAL,config)
            with tempfile.TemporaryDirectory() as folder:
                env=fixture(Path(folder));s=AggregateState(env,100)
                rows=[dict(kind='Count',family='Stop',n0=s.n0,n1=s.n1,ratio0=1.,ratio1=1.),s.count_rows()[0]]
                inputs=s.tensors(rows,2,.5)
                p=torch.softmax(learner.model(*inputs),0);before=float(p[0])
                root=root_distribution(learner.model.root,env.inp,env.entry,settings)[5]
                token=dict(logp=root[0].log())
                a=dict(action={'family':'Count'},gain=.01,invalid=False,outside_support=False,family_probability={'Count':.5,'Stop':.5})
                record=dict(final_reward=.03,actions=[dict(action=roots(env.inp)[0]),a])
                runs=[dict(tokens=[dict(logp=p[0].log(),prefix_objective=.01)],objective=.04,record=record),
                      dict(tokens=[dict(logp=p[1].log(),prefix_objective=.01)],objective=-.02,record=record)]
                info=dict(metrics={'d1':{'log_rate_cost':-.01},'d2':{'log_rate_cost':-.02}})
                metrics=learner.update(token,info,runs,(env.inp,env.entry,settings),'toy')
                self.assertGreater(float(learner.model(*inputs).softmax(0)[0]),before)
                self.assertGreater(metrics['follow_PG'],0)
                self.assertEqual(metrics['root_update']==0,frozen)
                payload=copy.deepcopy(learner.payload());expected=torch.rand(3)
                restored=Learner(INITIAL,config);restored.resume(payload)
                self.assertTrue(torch.equal(expected,torch.rand(3)))
                self.assertTrue(restored.follow_opt.state_dict()['state'])


if __name__=='__main__':torch.set_num_threads(2);unittest.main()
