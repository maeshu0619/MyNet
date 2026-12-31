import unittest,copy
from types import SimpleNamespace
from unittest.mock import patch
import torch
from . import calibrated,learning

class RefitTests(unittest.TestCase):
    def test_refit_updates_scorer_but_not_actor_weights_or_adam_clock(self):
        actor=torch.nn.Linear(2,2);scorer=torch.nn.Linear(2,2)
        model=SimpleNamespace(second={'actor':actor,'scorer':scorer})
        opt=torch.optim.AdamW(list(actor.parameters())+list(scorer.parameters()),lr=.001,weight_decay=0.)
        for p in actor.parameters():p.grad=torch.ones_like(p)
        for p in scorer.parameters():p.grad=2*(p.detach()-1)
        opt.step();before=[p.detach().clone() for p in actor.parameters()]
        clocks=[copy.deepcopy(opt.state[p]['step']) for p in actor.parameters()]
        values=[p.detach().clone() for p in scorer.parameters()]
        def losses(*unused):
            loss=sum((p-1).square().sum() for p in scorer.parameters())
            return loss,loss*0.,[]
        with patch.object(learning,'scorer_losses',losses):
            audit=calibrated.refit(model,{'second':opt},SimpleNamespace(native_curve=lambda name:[]),'frame',
                dict(summary={'valid':True,'bd_teachers':[{'candidates':[{'true_gains':[1.,1.]}]}]},rows=[],teachers=[]),SimpleNamespace(learn='joint',scorer_steps=4,clip=1.))
        self.assertEqual(audit['extra_steps'],3);self.assertEqual(audit['new_actual'],0)
        for p,b,c in zip(actor.parameters(),before,clocks):
            self.assertTrue(torch.equal(p,b));self.assertEqual(opt.state[p]['step'],c)
        self.assertTrue(any(not torch.equal(p,b) for p,b in zip(scorer.parameters(),values)))
        self.assertLess(audit['traces'][-1]['loss'],audit['traces'][0]['loss'])

    def test_no_measured_candidate_means_no_momentum_only_refit(self):
        result=calibrated.refit(None,None,None,None,dict(summary={'valid':True,'bd_teachers':[]}),SimpleNamespace(learn='joint'))
        self.assertEqual(result['extra_steps'],0)

if __name__=='__main__':unittest.main()
