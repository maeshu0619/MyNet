import copy,csv,json,random,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from experiments.route10.proposal import Actor
from .adaptive_actor import ContextActor
from .half_schedule import schedule
from .fixed_monitor import record
from .counterfactual import teacher_trace,behavior_policy_loss

class HalfTests(unittest.TestCase):
    def test_behavior_pg_replays_only_actual_sampling_probability(self):
        actor=Actor();features=np.eye(3,19,dtype=np.float32).tolist();temperature=1.35
        p=actor.distribution(2,features,0.,temperature)
        draw=SimpleNamespace(trace=[(2,features,1)],logp=[p[1].log().detach()])
        event=dict(proposal_exploration_branch=True,temperature=temperature,advantage_second=-.03)
        loss,lp=behavior_policy_loss(actor,[draw],event)
        self.assertAlmostEqual(lp,float(p[1].log()),places=6)
        self.assertAlmostEqual(float(loss),-.03*lp,places=6)
        loss.backward();self.assertTrue(any(v.grad is not None and float(v.grad.norm())>0 for v in actor.parameters()))
        event['proposal_exploration_branch']=False
        self.assertFalse(behavior_policy_loss(actor,[draw],event)[0].requires_grad)
        event['proposal_exploration_branch']=True;draw.logp=[p[1].log().detach()+1]
        with self.assertRaises(RuntimeError):behavior_policy_loss(actor,[draw],event)
    def test_greedy_teacher_does_not_replace_behavior_or_consume_rng(self):
        actor=Actor();features=np.eye(3,19,dtype=np.float32).tolist()
        class Space:
            def propose(self,draw,**kwargs):
                draw.pick('source',features)
                return object(),{},[]
        state=SimpleNamespace(actions=lambda:Space())
        selected=int(actor.distribution(2,features).argmax())
        behavior=SimpleNamespace(trace=[(2,features,(selected+1)%3)])
        before=torch.get_rng_state().clone()
        trace=teacher_trace(state,actor,[behavior],True)
        self.assertEqual(trace[0][2],selected)
        self.assertEqual(behavior.trace[0][2],(selected+1)%3)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertIs(teacher_trace(state,actor,[behavior],False),behavior.trace)
    def test_schedule_reaches_floor_at_half(self):
        c=dict(schedule_profile='half',horizon=10000,exploration=.45,exploration_settle=.5,epsilon_floor=.08)
        a=[schedule(i,c) for i in range(10000)]
        self.assertAlmostEqual(a[0][1],.45)
        self.assertAlmostEqual(a[2500][1],.265,places=3)
        self.assertEqual(a[5000][1],.08)
        self.assertTrue(all(x[1]>=y[1] for x,y in zip(a,a[1:])))
        self.assertAlmostEqual(a[-1][3],.4)
        self.assertEqual(a[-1][2],.8)
        c.update(cf_greedy_prefix=True,lock_first_exploration=True)
        self.assertEqual(schedule(0,c)[2],1.)
    def test_context_actor_inherits_exact_outputs(self):
        old=Actor();new=ContextActor.inherit(old);x=torch.randn(7,19)
        self.assertEqual(sum(p.numel() for p in new.delta),144)
        for h in range(6):self.assertTrue(torch.equal(old.distribution(h,x),new.distribution(h,x)))
    def test_context_interaction_is_representable(self):
        torch.manual_seed(11);model=ContextActor.inherit(Actor());old=copy.deepcopy(model)
        with torch.no_grad():model.delta[4].copy_(torch.arange(24)*.05)
        def change(context):
            x=torch.zeros(2,19);x[:,4]=torch.tensor([.25,1.]);x[:,11]=context
            p=model.distribution(4,x);p0=old.distribution(4,x)
            return float((p[1]/p[0]).log()-(p0[1]/p0[0]).log())
        self.assertGreater(abs(change(0)-change(1)),1e-6)
    def test_unsupported_width_preserves_inherited_policy(self):
        old=Actor();model=ContextActor.inherit(old)
        model.support_widths=(3.,)
        with torch.no_grad():
            for p in model.delta:p.normal_(0,.3)
        x=torch.randn(6,19);x[:,11]=np.log(2.25)
        for head in range(6):
            self.assertTrue(torch.equal(old.distribution(head,x),model.distribution(head,x)))
        x[:,11]=np.log(3.)
        unrestricted=copy.deepcopy(model);unrestricted.support_widths=()
        for head in range(6):
            self.assertTrue(torch.equal(unrestricted.distribution(head,x),model.distribution(head,x)))
    def test_monitor_preserves_rng_and_is_idempotent(self):
        model=torch.nn.Linear(1,1);corpus=SimpleNamespace(budget=SimpleNamespace(used=0))
        def fake(*args,**kwargs):
            torch.rand(());np.random.rand();random.random()
            return dict(measured_rd=-.02,d1_cost=-.01,d2_cost=-.03,regret=0.,keep=0,bits=8,d1_psnr=50.,d2_psnr=51.,chosen='x',candidate_details=[dict(actual={'measured_rd':-.02})])
        before=(torch.get_rng_state().clone(),np.random.get_state(),random.getstate())
        cfg=dict(seed=247,horizon=8,exploration=.45)
        with tempfile.TemporaryDirectory() as f,patch('experiments.route12.fixed_monitor.update',side_effect=fake) as call:
            record(Path(f),model,corpus,None,cfg,['loot'],0)
            record(Path(f),model,corpus,None,cfg,['loot'],0)
            self.assertEqual(call.call_count,2)
            with (Path(f)/'policy_probe.csv').open() as handle:self.assertEqual(len(list(csv.DictReader(handle))),1)
        self.assertTrue(torch.equal(before[0],torch.get_rng_state()))
        after=np.random.get_state();self.assertTrue(np.array_equal(before[1][1],after[1]));self.assertEqual(before[2],random.getstate())

if __name__=='__main__':unittest.main()
