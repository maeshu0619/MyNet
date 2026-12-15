from unittest import TestCase

import numpy as np
import torch

from .compare import choose
from .data import archive
from .head import Head, fit, forecast, mean_and_gap, two_directions


class HeadTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [r for r in archive() if r["key"]["cohort"] == "study"][:24]
        torch.set_num_threads(1)

    def test_mpeg_uses_max_and_can_switch_direction(self):
        h = Head("directed", 4, 5)
        before = torch.tensor([[2.0, 1.8, 1.0]])
        after = torch.tensor([[1.8, 2.2, 0.8]])
        rate = h.rates(before, after).numpy()
        np.testing.assert_allclose(rate, np.log([[1.1, 0.8]]) * 100, rtol=1e-6)

    def test_gap_coordinate_change_preserves_physical_directions(self):
        t = torch.tensor([[2.0, 1.0, 0.5], [1.0, 2.0, 0.5]])
        torch.testing.assert_close(two_directions(mean_and_gap(t)), t)

    def test_features_do_not_use_held_quality(self):
        head, cp = fit(self.rows, "gap_holes", 19, updates=4)
        x = forecast(head, self.rows)["rate"]
        blind = [dict(r, label={}) for r in self.rows]
        np.testing.assert_array_equal(x, forecast(head, blind)["rate"])
        self.assertTrue(all(step["gradient"] > 0 for step in cp["history"]))

    def test_adam_and_rng_resume_exactly(self):
        head, full = fit(self.rows, "holes_rank", 19, updates=8)
        _, beginning = fit(self.rows, "holes_rank", 19, updates=4)
        _, resumed = fit(self.rows, "holes_rank", 19, updates=8, checkpoint=beginning)
        self.assertEqual(full["history"], resumed["history"])
        torch.testing.assert_close(full["rng"], resumed["rng"], rtol=0.0, atol=0.0)
        for key in full["weights"]:
            torch.testing.assert_close(
                full["weights"][key], resumed["weights"][key], rtol=0.0, atol=0.0
            )
        for group, state in full["optimizer"]["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(
                    value,
                    resumed["optimizer"]["state"][group][name],
                    rtol=0.0,
                    atol=0.0,
                )
        self.assertEqual(sum(p.numel() for p in head.parameters()), 369)

    def test_one_axis_cannot_hide_a_predicted_loss(self):
        points = np.asarray([[-9.0, 0.1], [-0.1, -0.2]])
        residuals = np.zeros((16, 2))
        self.assertEqual(choose("d1_only", points, points[None], residuals), 0)
        self.assertEqual(choose("joint", points, points[None], residuals), 1)
        self.assertEqual(choose("probability", points, points[None], residuals, 0.6), 1)
