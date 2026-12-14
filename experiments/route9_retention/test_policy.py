import unittest
from types import SimpleNamespace

import torch

from .learning import pair_loss
from .policy import LegalActor, WIDTH, action, distribution, dominates_or_equal, log_parts


class PolicyTest(unittest.TestCase):
    def test_action_tracks_actual_integer_edits(self):
        start = dict(removed=[(1, 0, 0)], remove=[(4, 0, 0)], add=[(8, 0, 0)])
        plan = dict(removed=[(2, 0, 0)], remove=[(8, 1, 0), (9, 1, 0)], add=[(13, 0, 0)])
        item = action(start, plan, "exchange")
        self.assertEqual(item.amount, (1, 1, 1, 1))
        self.assertEqual(item.where, ((1, 0, 0), (2, 0, 0), (3, 0, 0)))
        self.assertEqual(item.x0_changed, 5)

    def test_probability_and_credit(self):
        x = torch.tensor([0.3, 0.2, -0.1, 0.1], requires_grad=True)
        pool = [SimpleNamespace(family=f, amount=n) for f,n in (
            ("grow",(1,)), ("grow",(1,)), ("grow",(2,)), ("trim",(1,)))]
        d = distribution(x, 0.22)
        for j in range(len(pool)):
            j = torch.tensor(j)
            joint = d.log_prob(j)
            factored = sum(log_parts(d, pool, j).values())
            torch.testing.assert_close(joint, factored)
            g1 = torch.autograd.grad(joint,x,retain_graph=True)[0]
            g2 = torch.autograd.grad(factored,x,retain_graph=True)[0]
            torch.testing.assert_close(g1, g2)

    def test_pareto_gate_protects_both_frozen_scores(self):
        old = torch.tensor([-0.1, -0.1])
        self.assertFalse(dominates_or_equal(torch.tensor([-0.15, -0.08]), old))
        self.assertTrue(dominates_or_equal(torch.tensor([-0.15, -0.1]), old))

    def test_same_state_ranking_pushes_positive_above_negative(self):
        a = LegalActor()
        x = torch.zeros(2, WIDTH)
        x[0,0] = 1
        opt = torch.optim.AdamW(a.parameters(),lr=0.05)
        prior = torch.zeros(2)
        score = a(x,prior)
        torch.testing.assert_close(score, prior)
        loss = pair_loss(score,torch.tensor([0.08,-0.10]))
        loss.backward()
        opt.step()
        score = a(x,prior)
        self.assertGreater(float(score[0]), float(score[1]))


if __name__ == "__main__":
    unittest.main()
