import tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import torch
from reports.report48_route12_elite.observer_replay import forced_amount,forced_order
from models.utils.training.joint_voxel_policy import sample_joint_amounts,where_prefix_log_prob
from reports.report48_route12_elite.elite import EliteReplay
from experiments.route12.adaptive_actor import ContextActor
from experiments.route10.preview import Scorer


class Tests(unittest.TestCase):
    def test_measured_batch_averages_current_state_losses(self):
        from reports.report48_route12_elite.batch_replay import BatchReplay
        with tempfile.TemporaryDirectory()as folder:
            torch.manual_seed(4);actor=ContextActor();scorer=Scorer()
            bank=BatchReplay(Path(folder),Path(folder),SimpleNamespace(second={'actor':actor,'scorer':scorer}),None,SimpleNamespace(elite_weight=.05))
            event=dict(curve=1,q=2.,candidates=[dict(id='self',features=dict(geometry=[0.]*4,rate=0.),x=[0.]*19,trace=[(0,[[0.]*19,[.1]*19],1)],temperature=1.)],
                bd_teacher=dict(candidates=[dict(id='self',true_gains=[.2,.3],both_improve=True)]))
            import copy
            other=copy.deepcopy(event);other['q']=3.;other['bd_teacher']['candidates'][0].update(true_gains=[-.1,-.2],both_improve=False)
            a,_=bank.head_loss(event);b,_=bank.head_loss(other)
            pooled,detail=bank.head_loss(dict(_measured_state_batch=[event,other]))
            self.assertTrue(torch.allclose(pooled,(a+b)/2));self.assertEqual(detail['measured_states'],2)
            pooled.backward();self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum())for p in actor.parameters()))

    def test_final_negative_only_batch_does_not_drift_actor_momentum(self):
        from reports.report48_route12_elite.final_replay import FinalReplay
        with tempfile.TemporaryDirectory()as folder:
            torch.manual_seed(4);actor=ContextActor();scorer=Scorer()
            bank=FinalReplay(Path(folder),Path(folder),SimpleNamespace(second={'actor':actor,'scorer':scorer}),None,SimpleNamespace(elite_weight=.05))
            features=[[0.]*19,[.1]*19,[.2]*19]
            event=dict(candidates=[dict(id='self',features=dict(geometry=[0.]*4,rate=0.),x=[0.]*19,trace=[(0,features,1)],temperature=1.)],
                bd_teacher=dict(candidates=[dict(id='self',true_gains=[.2,.3],both_improve=True)]))
            opt=torch.optim.AdamW(list(actor.parameters())+list(scorer.parameters()),lr=.001,weight_decay=0.)
            value,_=bank.head_loss(event);value.backward();opt.step();opt.zero_grad(set_to_none=True)
            before={k:p.detach().clone()for k,p in actor.named_parameters()}
            event['bd_teacher']['candidates'][0].update(true_gains=[-.2,-.3],both_improve=False)
            value,_=bank.head_loss(event);value.backward()
            self.assertTrue(all(p.grad is None for p in actor.parameters()))
            opt.step()
            self.assertTrue(all(torch.equal(before[k],p)for k,p in actor.named_parameters()))

    def test_final_replay_honors_first_only_ablation(self):
        from reports.report48_route12_elite.final_replay import FinalReplay
        with tempfile.TemporaryDirectory()as folder:
            bank=FinalReplay(Path(folder),Path(folder),None,None,SimpleNamespace(learn='first'))
            result=bank.step('heads',{}, {}, {})
            self.assertFalse(result['updated'])

    def test_teacher_forced_amount_is_current_likelihood(self):
        z=torch.zeros(16,requires_grad=True);means={s:torch.tensor(.1,requires_grad=True)for s in ('Add','Prune','Adjust')}
        gates=torch.zeros(3,requires_grad=True);bins=torch.linspace(0,.03,16)
        torch.manual_seed(33)
        actual=sample_joint_amounts(z,means,gates,bins,.03,1.,True,temperature_override=1.,fine_std_override=.04)
        rec=dict(temperature=1.,sigma=.04,amounts={op:dict(index=int(actual['indices'][op]),sample=float(actual['samples'][op]),ratio=float(actual['ratios'][op]))for op in means})
        owner=SimpleNamespace()
        forced=forced_amount(owner,rec,z,means,gates,bins,.03,0.,False)
        for op in means:self.assertTrue(torch.equal(actual['log_probs'][op],forced['log_probs'][op]))
        (-sum(forced['log_probs'].values())).backward();self.assertGreater(float(z.grad.norm()),0)

    def test_where_prefix_includes_rejections_not_suffix(self):
        z=torch.tensor([.1,.2,.3,.4],requires_grad=True)
        rec=dict(traces={'Prune':dict(prefix=torch.tensor([2,0]),requested=1,pool_size=4,tau=.3)})
        owner=SimpleNamespace(trace=[]);order=forced_order(owner,rec,'Prune',z,1)
        a=where_prefix_log_prob(z,order,2,1.,True,temperature_override=.3)
        expected=(z[2]/.3-torch.logsumexp(z/.3,0))+(z[0]/.3-torch.logsumexp(z[[0,1,3]]/.3,0))
        self.assertAlmostEqual(float(a),float(expected),places=6)
        (-a/2).backward();self.assertGreater(float(z.grad.norm()),0)

    def test_current_actor_ce_increases_positive_action_probability(self):
        with tempfile.TemporaryDirectory()as folder:
            torch.manual_seed(4);actor=ContextActor();scorer=Scorer()
            model=SimpleNamespace(second={'actor':actor,'scorer':scorer})
            args=SimpleNamespace(elite_weight=.05)
            bank=EliteReplay(Path(folder),Path(folder),model,None,args)
            features=[[0.]*19,[.1]*19,[.2]*19]
            trace=[(0,features,1)]
            event=dict(candidates=[dict(id='self',features=dict(geometry=[0.]*4,rate=0.),x=[0.]*19,trace=trace,temperature=1.)],
                bd_teacher=dict(candidates=[dict(id='self',true_gains=[.2,.3],both_improve=True)]))
            before=float(actor.distribution(0,features)[1]);opt=torch.optim.AdamW(list(actor.parameters())+list(scorer.parameters()),lr=.001,weight_decay=0.)
            loss,_=bank.head_loss(event);loss.backward();opt.step()
            after=float(actor.distribution(0,features)[1]);self.assertGreater(after,before)
            self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()>0)for p in scorer.parameters()))


if __name__=='__main__':unittest.main()
