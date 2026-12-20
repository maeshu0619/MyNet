import unittest
from types import SimpleNamespace

import numpy as np
import torch

from .unified_policy import Decisions, EditSpace, Plan, Policy
from .unified_replay import difference
from .unified_run import distinct_logits, leave_one_out_losses, objective_losses, rd_terms


def fixture():
    rows = [
        dict(bits=800 + 100 * i, d1_psnr=40 + i, d2_psnr=45 + i,
             d1_mse=10 / (1 + i), d2_mse=5 / (1 + i))
        for i in range(9)
    ]
    return rows, dict(rows[4], curve=rows)


class UnifiedPolicyTests(unittest.TestCase):
    def test_baseline_and_two_axis_divergence(self):
        rows, base = fixture()
        self.assertAlmostEqual(rd_terms(base, base, "mean")["rd"], 0)
        y = dict(base, d1_psnr=rows[6]["d1_psnr"], d2_psnr=rows[2]["d2_psnr"])
        self.assertLess(rd_terms(base, y, "mean")["rd"], rd_terms(base, y, "worst")["rd"])
        bad = rd_terms(base, dict(y, d2_psnr=0), "worst")
        self.assertIn("censored", bad["status"])
        self.assertGreater(bad["rd"], 0)

    def test_equal_quality_uses_finite_support_and_flags_nonmonotonicity(self):
        rows, base = fixture()
        rows[-1]["d1_psnr"] = float("inf")
        value = rd_terms(base, dict(base, d1_psnr=100.), "worst")
        self.assertEqual(value["status"], "censored+measured")
        rows[2]["bits"] = rows[4]["bits"]
        value = rd_terms(base, rows[3], "worst")
        self.assertEqual(value["status"], "mse_fallback+mse_fallback")

    def test_selector_gradient_favors_actual_improvement(self):
        gate = torch.zeros(2, requires_grad=True)
        logp = torch.tensor(-.5, requires_grad=True)
        actor, selector, _ = objective_losses(gate, [0.0, -.05],
                                               [SimpleNamespace(logp=logp)], 0)
        selector.backward(retain_graph=True)
        self.assertLess(gate.grad[1], 0)
        actor.backward()
        self.assertLess(logp.grad, 0)

    def test_policy_gradient_matches_enumeration(self):
        theta = torch.tensor(.3, requires_grad=True)
        outcomes = torch.tensor([.01, -.05])
        p = torch.stack((1 - theta.sigmoid(), theta.sigmoid()))
        truth = torch.autograd.grad(p @ outcomes, theta, retain_graph=True)[0]
        estimate = 0
        for i in range(2):
            # Two equal selector logits yield zero or one edited branch with 1/2 probability.
            pg, _, _ = objective_losses(torch.zeros(2), [2 * outcomes[i].item(), 0],
                                        [SimpleNamespace(logp=p[i].log())], .07)
            estimate += p[i].detach() * torch.autograd.grad(pg / 100, theta, retain_graph=True)[0]
        self.assertTrue(torch.allclose(estimate, truth))

    def test_duplicate_plans_share_selector_mass(self):
        plans = [(None, None, label) for label in ("keep", "edit", "edit")]
        logits, groups = distinct_logits(plans, torch.zeros(3))
        probs = logits.softmax(0)
        self.assertAlmostEqual(float(probs[0]), 0.5)
        self.assertAlmostEqual(float(probs[groups["edit"]].sum()), 0.5)

    def test_counterfactual_credit_assigns_sign_to_each_sample(self):
        two = [torch.tensor(-.5, requires_grad=True) for _ in range(2)]
        options = [(None, None, "keep")] + [(SimpleNamespace(logp=p), None, i)
                                             for i, p in enumerate(two)]
        actor, selector, _ = leave_one_out_losses(options, torch.zeros(3), [0., -.06, .03])
        actor.backward()
        self.assertLess(two[0].grad, 0)
        self.assertGreater(two[1].grad, 0)
        self.assertAlmostEqual(float(selector), -1.0, places=6)

    def test_integer_composition(self):
        before = np.array([[0, 0, 0], [1, 0, 0], [6, 0, 0]])
        after = np.array([[1, 0, 0], [2, 0, 0], [6, 0, 0]])
        rm, add, changed = difference(before, after)
        self.assertEqual(rm.tolist(), [[0, 0, 0]])
        self.assertEqual(add.tolist(), [[2, 0, 0]])
        self.assertTrue(np.array_equal(after, changed))

    def test_sampled_plans_and_global_count_legality(self):
        x = np.indices((12, 12, 12)).reshape(3, -1).T
        x2 = np.unique(x // 4, axis=0)
        space = EditSpace(x, (x2, np.full(len(x2), .5)), np.zeros(3, dtype=int), 3, 1024, 29,
                          global_count=True)
        model = Policy()
        gen = torch.Generator().manual_seed(35)
        for move in space.moves["count", 1]:
            y = x[~np.isin(np.ravel_multi_index(x.T, (12, 12, 12)),
                           np.ravel_multi_index(move.remove.T, (12, 12, 12)))]
            self.assertTrue(np.array_equal(np.unique(y // 4, axis=0), x2))
        for _ in range(6):
            plan = space.build(Decisions(model, gen, .8, 1.2), nonempty=True)
            y = plan.apply(x)
            self.assertTrue(plan.trace)
            self.assertTrue(torch.isfinite(plan.logp))
            self.assertTrue(np.array_equal(x.min(0), y.min(0)))
            self.assertTrue(np.array_equal(x.max(0), y.max(0)))

    def test_joint_count_keeps_x2_and_can_increase_n0(self):
        x = np.indices((12, 12, 12)).reshape(3, -1).T
        x = x[np.count_nonzero(x % 2, axis=1) <= 1]
        x2 = np.unique(x // 4, axis=0)
        space = EditSpace(x, (x2, np.full(len(x2), .5)), np.zeros(3, dtype=int), 3, 1024, 29,
                          global_count=True, balanced_count=True)
        move = next(m for m in space.moves["count", 1] if len(m.add) > len(m.remove))
        y = Plan([move], [], None, None, None).apply(x)
        self.assertGreater(len(y), len(x))
        self.assertLess(len(np.unique(y // 2, axis=0)), len(np.unique(x // 2, axis=0)))
        self.assertTrue(np.array_equal(np.unique(y // 4, axis=0), x2))


if __name__ == "__main__":
    unittest.main()
