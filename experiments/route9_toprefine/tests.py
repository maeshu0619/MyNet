import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from experiments.route8.selfplay.actions import apply
from experiments.route9_joint.value import ValuePolicy
from experiments.route9_precision.learner import Ranker, select
from experiments.route9_precision.tests import structured_fixture
from .actual import order_rows
from .candidates import CandidateSet, DIM, identity, cells_of
from .model import DeltaHead, calibrate, choose, fit


class Tests(unittest.TestCase):
    def test_frozen_selector_with_zero_residual(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = structured_fixture(Path(tmp))
            env.v = 1.5
            prior = Ranker()
            with torch.no_grad():
                prior.head[-1].bias.fill_(-0.3)
            pool = CandidateSet(env, 1024, ValuePolicy(), prior)
            expected, _ = select(prior, pool.edits, "fine_plus", 0.1)
            action, _ = choose(pool, DeltaHead())
            self.assertEqual(identity(expected), identity(action))

    def test_supported_candidates_use_valid_integer_geometry(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = structured_fixture(Path(tmp))
            env.v = 1.25
            prior = Ranker()
            with torch.no_grad():
                prior.head[-1].bias.fill_(-0.3)
            p = CandidateSet(env, 1024, ValuePolicy(), prior)
            rows = p.generate(parent_moves=True)
            x = p.encode(rows)
            self.assertEqual(x.shape, (len(rows), DIM))
            self.assertTrue(np.isfinite(x).all())
            for row in rows:
                if row["family"] == "Stop":
                    continue
                result = apply(env.points, row)
                np.testing.assert_array_equal(result.min(0), env.points.min(0))
                np.testing.assert_array_equal(result.max(0), env.points.max(0))
                self.assertLessEqual(row["cost"], 1024)
                if row["proposer"] in ("matching_x0", "parent_where"):
                    self.assertEqual(row["cost"], p.anchor["cost"])
                    self.assertEqual(len(cells_of(row)), len(cells_of(p.anchor)))
                if row["proposer"] == "parent_where":
                    counts = lambda cells: Counter(
                        tuple(z // 2 for z in c) for c in cells
                    )
                    self.assertEqual(counts(cells_of(row)), counts(cells_of(p.anchor)))

    def test_threshold_requires_heldout_gain_for_both_axes(self):
        def point(predicted, measured):
            return dict(
                predicted_gain=predicted,
                true_axes=measured,
                true_gain=-max(measured),
                rank=0.5,
                top_probs=[0.5],
                energy_over_anchor=max(0, -max(measured)),
            )

        mixed = [point(0.02, [-0.4, -0.3]), point(0.01, [0.1, -0.1])]
        self.assertEqual(calibrate(mixed)[0], 0.015)
        self.assertEqual(calibrate([point(0.02, [-0.4, 0.01])])[0], 0.08)

    def test_existing_only_scoring_matches_full_candidate_computation(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = structured_fixture(Path(tmp))
            env.v = 1.5
            prior = Ranker()
            old = ValuePolicy()
            pool = CandidateSet(env, 1024, old, prior)
            full = pool.generate()
            full_x = pool.encode(full)
            baseline = {
                identity(full[i]): full_x[i]
                for i in order_rows(full, full_x)
                if full[i]["proposer"] == "existing"
            }
            shortlist = CandidateSet(env, 1024, old, prior)
            rows = shortlist.generate(False)
            shortlist.backup_geometry()
            features = shortlist.encode(rows)
            self.assertTrue(baseline)
            for row, x in zip(rows[1:], features[1:]):
                np.testing.assert_allclose(
                    x, baseline[identity(row)], atol=1e-7, rtol=0
                )

    def test_top_training_resumes_with_identical_state(self):
        x = torch.zeros((3, DIM))
        x[:, 0] = torch.tensor([1.0, -0.6, 0.1])
        y = torch.tensor([[-0.8, -0.95], [0.3, 0.2], [-0.2, 0.3]])
        obs = [dict(source=f"toy{i}", q=1.5, x=x, y=y) for i in range(5)]
        trial = ("tiny", 93, "top", True)
        a, _ = fit(obs, trial, 6)
        _, checkpoint = fit(obs, trial, 3)
        b, _ = fit(obs, trial, 6, existing=checkpoint)
        self.assertTrue(
            all(torch.equal(u, v) for u, v in zip(a.parameters(), b.parameters()))
        )
        self.assertLess(float(b(x)[0].max()), float(b(x)[1].max()))


if __name__ == "__main__":
    unittest.main()
