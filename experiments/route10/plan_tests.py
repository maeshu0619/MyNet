"""完成Plan経路の合法性、学習信号、探索対照を確認する。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from experiments.route9.array_ops import unique_rows
from experiments.route9_patch_rd.patch import apply
from .plan_policy import (
    PlanNet,
    choose,
    explore_weights,
    make_bank,
    measured_losses,
    schedule,
)
from .proposal import FEATURES, Space
from .monitor import episodes, save_csv
from .plan_run import DEFAULT_EPISODE_STEPS, PROBE, planned_train_budget, plot_training


class PlanTests(unittest.TestCase):
    def test_training_plots_use_only_completed_episode_averages(self):
        from matplotlib.axes import Axes

        raw = [dict(step=i, loss=i, family="Keep") for i in range(1, 550)]
        completed = episodes(raw, DEFAULT_EPISODE_STEPS)
        self.assertEqual([row["step"] for row in completed], [100, 200, 300, 400, 500])
        expected = [50.5, 150.5, 250.5, 350.5, 450.5]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            save_csv(root / "training.csv", raw)
            save_csv(root / "episodes.csv", completed)
            with patch.object(Axes, "plot", autospec=True) as draw:
                plot_training(root)
            traces = [
                call.args[1:3]
                for call in draw.call_args_list
                if call.kwargs.get("label") == "Total loss"
            ]
            self.assertEqual(len(traces), 3)
            for (x, y), offsets in zip(
                traces,
                ([100, 200, 300, 400, 500], [100, 200, 300, 400, 500], [1, 2, 3, 4, 5]),
            ):
                np.testing.assert_array_equal(x, offsets)
                np.testing.assert_array_equal(y, expected)

    def test_budget_accounts_for_resume_and_pending_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            cfg = {"steps": 16, "validate_every": 2}
            self.assertEqual(planned_train_budget(root, cfg, 4, 0, 0), 151)
            for name, width in PROBE:
                measurement = root / "probe_bank" / name / str(width) / "actual.json"
                measurement.parent.mkdir(parents=True)
                measurement.touch()
            self.assertEqual(planned_train_budget(root, cfg, 4, 32, 50), 154)
            summary = root / "validation" / "000032" / "summary.json"
            summary.parent.mkdir(parents=True)
            summary.touch()
            self.assertEqual(planned_train_budget(root, cfg, 4, 32, 50), 118)
            self.assertEqual(planned_train_budget(root, cfg, 3, 42, 70), 76)

    def test_expanded_bank_preserves_counts_and_range(self):
        x0 = np.array(
            [[0, 0, 0], [4, 4, 4], [8, 4, 4], [8, 8, 8], [24, 24, 24], [32, 32, 32]]
        )
        root = np.vstack([x0, [[12, 4, 4], [16, 8, 8], [20, 24, 24], [24, 28, 24]]])
        occ = unique_rows(x0 // 4)
        space = Space(
            x0,
            root,
            (occ, np.full(len(occ), 0.5)),
            np.zeros(3, dtype=int),
            3.0,
            2048,
            247,
            expanded=True,
        )
        plans = make_bank(space, 247)
        self.assertGreater(len(plans), 1)
        self.assertIn(2, {p.level for p in plans})
        self.assertEqual(len(plans), len({p.identity for p in plans}))
        self.assertAlmostEqual(float(explore_weights(plans).sum()), 1.0, places=6)
        for plan in plans[1:]:
            points = apply(x0, plan.moves)
            self.assertEqual(len(points), len(x0))
            self.assertEqual(len(unique_rows(points // 2)), len(unique_rows(x0 // 2)))
            np.testing.assert_array_equal(points.min(axis=0), x0.min(axis=0))
            np.testing.assert_array_equal(points.max(axis=0), x0.max(axis=0))
        self.assertIn(choose(PlanNet(), plans)[0], range(len(plans)))
        new = {
            p.family: p
            for p in make_bank(space, 247, standalone=True)
            if p.family in ("add", "prune")
        }
        self.assertEqual(set(new), {"add", "prune"})
        self.assertGreater(len(apply(x0, new["add"].moves)), len(x0))
        self.assertLess(len(apply(x0, new["prune"].moves)), len(x0))

    def test_rank_and_residual_gain_update(self):
        torch.manual_seed(247)
        model = PlanNet(reference_gain=True)
        rows = [
            dict(x=[float(i)] + [0.0] * (FEATURES - 1), gain=g)
            for i, g in enumerate(([0.0, 0.0], [-1.0, -0.5], [0.6, 0.8]))
        ]
        before = float(sum(measured_losses(model, rows, "plan_pair")))
        opt = torch.optim.AdamW(model.parameters(), lr=0.03)
        for _ in range(16):
            loss = sum(measured_losses(model, rows, "plan_pair"))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        self.assertLess(float(sum(measured_losses(model, rows, "plan_pair"))), before)
        self.assertGreaterEqual(float(measured_losses(model, rows, "plan_kl")[0]), 0.0)
        sig, quality = model(torch.tensor([r["x"] for r in rows]))
        self.assertGreater(float(sig[2]), float(sig[1]))
        self.assertTrue(torch.equal(quality[0], torch.zeros(2)))
        self.assertGreater(schedule(0, 16, 0.85), schedule(8, 16, 0.85))
