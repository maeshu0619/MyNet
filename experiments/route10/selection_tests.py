import unittest

import torch

from .plan_policy import PlanNet, measured_losses
from .selection_run import acceptance_loss, loss, proposal_loss


class SelectionLossTests(unittest.TestCase):
    def test_proposal_moves_best_edit_above_incorrect_finalists(self):
        logits = torch.tensor([20.0, 0.0, 2.0, 1.0], requires_grad=True)
        reward = torch.tensor([0.0, 0.4, -0.5, -0.2])
        proposal_loss(logits, reward).backward()
        self.assertEqual(logits.grad[0].item(), 0)
        self.assertLess(logits.grad[1].item(), 0)
        self.assertTrue(torch.all(logits.grad[2:] > 0))

    def test_no_verified_improvement_has_zero_proposal_correction(self):
        logits = torch.randn(3, requires_grad=True)
        proposal_loss(logits, torch.tensor([0.0, -0.1, -0.2])).backward()
        self.assertTrue(torch.equal(logits.grad, torch.zeros(3)))

    def test_acceptance_improves_wrong_worst_axis_and_keeps_axis_regression(self):
        estimate = torch.tensor([[0.0, 0.0], [-0.1, 0.2], [0.8, 0.2]], requires_grad=True)
        actual = torch.tensor([[0.0, 0.0], [0.3, 0.4], [0.2, -0.3]])
        acceptance_loss(estimate, actual).backward()
        self.assertLess(estimate.grad[1, 0].item(), 0)
        self.assertGreater(estimate.grad[2, 1].item(), 0)

    def test_baseline_is_identical_and_modules_have_independent_gradients(self):
        model = PlanNet(exact_rate=True, reference_gain=True)
        rows = [dict(x=[n] * 19, gain=[n * 0.1, n * 0.2], rate=n / 2)
                for n in (0, 1, -1)]
        old = measured_losses(model, rows, "plan_pair")
        baseline = loss(model, rows, dict(selection="baseline", objective="plan_pair"))
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(old, baseline)))
        rank, pred = loss(model, rows, dict(selection="joint", objective="plan_pair"))
        rank.backward()
        self.assertTrue(all(p.grad is None for p in model.scorer.parameters()))
        model.zero_grad(set_to_none=True)
        pred.backward()
        self.assertTrue(all(p.grad is None for p in model.actor.parameters()))


if __name__ == "__main__":
    unittest.main()
