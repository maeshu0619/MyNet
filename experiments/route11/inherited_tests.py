import unittest
import tempfile
from pathlib import Path

import numpy as np
import torch

from experiments.route11.inherited_policy import Decisions
from experiments.route11.inherited_training import rd_cost, utility
from experiments.route11.runtime import publish


class InheritedTests(unittest.TestCase):
    def test_selected_log_probability_uses_the_actual_mixture(self):
        scores = torch.tensor([1., -1., 0.], requires_grad=True)
        for seed in range(8):
            draw = Decisions(torch.Generator().manual_seed(seed), .35, 1.25, True)
            index = draw.pick("family", scores)
            p = .65 * (scores / 1.25).softmax(0) + .35 / len(scores)
            self.assertTrue(torch.allclose(draw.logp[0], p[index].log()))
            self.assertAlmostEqual(draw.audit[0]["probability"], float(p[index]))
        draw.logp[0].backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(float(scores.grad.norm()), 0.)

    def test_old_threshold_breaks_ties_in_favor_of_anchor(self):
        draw = Decisions(None, 0., 1., False)
        self.assertEqual(draw.pick("top", torch.tensor([.1, .1, -.2])), 0)
        self.assertEqual(draw.logp, [])

    def test_original_gt_rd_unit_and_axis_weight(self):
        curve = [dict(bits=100 * (2 ** i), d1_psnr=30. + i, d2_psnr=40. + i,
                      d1_mse=1. / (2 ** i), d2_mse=1. / (2 ** i)) for i in range(5)]
        base = curve[2]
        com, geom, _ = rd_cost(curve, base, dict(base, bits=320))
        self.assertAlmostEqual(com, np.log(.8))
        np.testing.assert_allclose(geom, [0., 0.], atol=1e-12)
        self.assertGreater(utility(np.array([-.1, .1])), 0.)
        _, perfect, fallback = rd_cost(curve, base, dict(base, d1_psnr="inf", d1_mse=0.))
        self.assertIn("mse_fallback", fallback)
        self.assertTrue(np.isfinite(perfect).all())


class RuntimeTests(unittest.TestCase):
    def test_dated_log_aliases_are_idempotent_and_collision_safe(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            a, b = base/"a", base/"b"
            for root in (a,b):
                root.mkdir()
                (root/"config.json").write_text("{}")
                (root/"MyNetwork_train.txt").write_text("first\n")
            first = publish(a, base/"log")
            self.assertEqual(first, publish(a, base/"log"))
            second = publish(b, base/"log")
            self.assertNotEqual(first, second)
            self.assertEqual(first.resolve(), (a/"MyNetwork_train.txt").resolve())
            self.assertEqual((a/"training.jsonl").read_text(), "first\n")

    def test_route10_curriculum_reaches_all_phases_with_planned_steps(self):
        from experiments.route10.learning import curriculum

        phases = [curriculum(i, 8, [], .45)[0] for i in range(8)]
        self.assertEqual(phases, [1,1,2,2,3,3,3,4])


class RealizationTests(unittest.TestCase):
    def test_atomic_dependencies_and_family_filter_match_original(self):
        from experiments.route11.realization import compose
        from experiments.route4_frozen_rd.common import compose as original

        grid = np.array([[0,0,0], [1,0,0], [2,0,0]])
        actions = [
            dict(operation="Prune",remove_coords=[[1,0,0]],add_coords=[]),
            dict(operation="Prune",remove_coords=[[1,0,0]],add_coords=[]),
            dict(operation="Add",remove_coords=[],add_coords=[[1,0,0]]),
            dict(operation="Adjust",remove_coords=[[2,0,0]],add_coords=[[2,1,0]]),
            dict(operation="Add",remove_coords=[],add_coords=[[2,1,0]]),
        ]
        for families in (("Add","Prune","Adjust"), ("Prune",)):
            a, aa = original(grid, actions, families=families)
            b, bb = compose(grid, actions, families=families)
            np.testing.assert_array_equal(a,b)
            self.assertEqual(aa,bb)
