import copy, unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from . import learning, formal

class TrainingTests(unittest.TestCase):
    def test_control_variate_enumerated_expectation_and_no_current_leakage(self):
        logits=torch.tensor([.3,-.7],requires_grad=True);p=logits.softmax(0)
        expected=sum(p[i]*torch.tensor([-.4,.8])[i] for i in range(2))
        exact=torch.autograd.grad(expected,logits,retain_graph=True)[0]
        estimate=torch.zeros_like(logits)
        for action,cost in enumerate([-.4,.8]):
            lp=p[action].log();data=dict(details=[{}],first_logps=[lp],second_logps=[lp*0])
            # Historical baseline can be arbitrary; it is not the sampled cost.
            key=str(('frame',learning.WIDTHS[0],(False,False,False),'first'))
            state={'_report46_control_variates':{key:dict(mean=3.,count=5)}}
            loss,audit=learning.controlled_policy_loss(data,[cost],[0.],state,'frame')
            self.assertEqual(audit[0]['first_baseline'],3.)
            estimate+=p[action].detach()*torch.autograd.grad(loss,logits,retain_graph=True)[0]
            self.assertEqual(state['_report46_control_variates'][key]['count'],6)
        torch.testing.assert_close(estimate,exact)

    def test_schedule_horizon_and_scope(self):
        self.assertEqual(learning.rate_factor(0,32),1.)
        self.assertAlmostEqual(learning.rate_factor(31,32),.2)
        self.assertTrue(all(.2<=learning.rate_factor(i,32)<=1 for i in range(32)))
        a=formal.parser().parse_args(['--dry-run'])
        self.assertEqual((a.observer_stage,a.learn,a.objective,a.credit),('full','joint','bd','rb'))

    def test_scorer_group_ids_and_resume_state(self):
        m=SimpleNamespace(second={'actor':torch.nn.Linear(2,2),'scorer':torch.nn.Linear(2,2)})
        params=list(m.second['actor'].parameters())+list(m.second['scorer'].parameters())
        args=SimpleNamespace(second_lr=1e-4,scorer_lr_scale=10.)
        opt=torch.optim.AdamW(params,lr=args.second_lr,weight_decay=0.)
        learning.configure_optimizers({'second':opt},m,args)
        ids=[id(p) for g in opt.param_groups for p in g['params']]
        self.assertEqual(len(set(ids)),len(params));self.assertEqual(opt.param_groups[1]['lr'],.001)
        opt.load_state_dict(copy.deepcopy(opt.state_dict()))
        self.assertEqual(opt.param_groups[1]['lr_scale'],10.)

    def test_ranking_and_keep_boundary_learn_positive_actual_gain(self):
        class Scorer(torch.nn.Module):
            def __init__(self):super().__init__();self.value=torch.nn.Parameter(torch.tensor([-.1,-.1]))
            def forward(self,*unused):return self.value
        scorer=Scorer();points=[({'metric':0.},[({'id':'candidate','features':{},'x':[]},{'metric':-.02})])]
        def measure(base,rows):return dict(d1=rows[0]['metric'],d2=rows[0]['metric'],j_bd=rows[0]['metric'])
        with patch.object(learning,'measured',measure):
            h,r,a=learning.scorer_losses(scorer,[],[{'metric':0.}],points)
        grad=torch.autograd.grad(.15*h+.04*r,scorer.value)[0]
        self.assertTrue(bool((grad<0).all()))
        self.assertTrue(a[0]['candidates'][0]['both_improve'])

if __name__=='__main__':unittest.main()
