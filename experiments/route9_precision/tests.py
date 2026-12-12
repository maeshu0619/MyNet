import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
import torch

from experiments.route8.selfplay.actions import apply, counts
from experiments.route9.tests import fixture
from experiments.route9_joint.value import ValuePolicy, select_follow
from .edits import Edits, WIDTH, cells_of, identity
from .evaluate import improved, no_worse
from .learner import Ranker, policy_loss, rank_loss, select, train


def structured_fixture(root):
    env = fixture(root)
    cells = np.asarray(list(np.ndindex(16, 16, 3)), dtype=np.int64)
    env.grid = cells * 4 + 1
    env.points = env.grid[(cells.sum(1) % 5) != 0]
    env.inp.update(zip(("n0", "n1", "n2"), counts(env.points)))
    env.initial = env.inp.copy()
    env.current = dict(bits=1000)
    env.v = 2.5
    env.native = {tuple(c): float(0.1 + 0.8 * ((sum(c) * 15) % 31) / 31) for c in cells}
    return env


class Tests(unittest.TestCase):
    def test_frozen_fallback_matches_previous_policy(self):
        with tempfile.TemporaryDirectory() as temp:
            env = structured_fixture(Path(temp))
            protected = ValuePolicy()
            with torch.no_grad():
                protected.predict[-1].bias.fill_(-1)
            reform = Edits(env, 1024, protected)
            old = select_follow(
                protected, env, None, {"structural_budget": 1024}, False, True, 2.0
            )[0]
            self.assertEqual(identity(old), identity(reform.anchor))
            for family in ("coarse", "add", "wide", "fine"):
                action, _ = select(Ranker(), reform, family, 0.0)
                self.assertEqual(identity(action), identity(old))

    def test_candidate_legal_balanced_where_and_subgrid(self):
        with tempfile.TemporaryDirectory() as temp:
            env = structured_fixture(Path(temp))
            reform = Edits(env, 1024, ValuePolicy())
            origin = reform.extend(set(), 32, reform.positions)
            start = reform.make(origin, "wide")
            rows = reform.generate("all", around=start)
            self.assertEqual(reform.encode(rows).shape, (len(rows), WIDTH))
            swaps = 0
            for row in rows:
                if row["family"] == "Stop":
                    continue
                edited = apply(env.points, row)
                self.assertEqual(counts(edited)[:2], [row["n0"], row["n1"]])
                self.assertEqual(len(row["add"]) + len(row["remove"]), row["cost"])
                self.assertLessEqual(row["cost"], 1024)
                np.testing.assert_array_equal(edited.min(0), env.points.min(0))
                np.testing.assert_array_equal(edited.max(0), env.points.max(0))
                if row["variant"] == "where":
                    self.assertEqual(row["cost"], start["cost"])
                    self.assertEqual(row["scope"], start["scope"])
                    self.assertIn(len(cells_of(row) - origin), (1, 2, 4))
                    swaps += 1
            self.assertGreater(swaps, 0)
            env.v = 1.5
            fine = Edits(env, 1024, ValuePolicy())
            self.assertEqual(len(fine.generate("wide")), 1)
            self.assertGreater(len(fine.generate("fine")), 1)

    def test_policy_expectation_gradient_and_rank(self):
        utility = torch.tensor([0.0, 0.25, -0.10], requires_grad=True)
        reward = torch.tensor([0.0, 0.8, -0.25])
        expected = -((utility / 0.25).softmax(0) * reward).sum()
        grad = torch.autograd.grad(expected, utility, retain_graph=True)[0]
        torch.testing.assert_close(
            torch.autograd.grad(
                policy_loss(utility, reward), utility, retain_graph=True
            )[0],
            grad,
        )
        self.assertLess(
            float(rank_loss(utility, reward)), float(rank_loss(-utility, reward))
        )

    def test_models_must_preserve_both_metrics(self):
        base = {"d1": -3.0, "d2": -4.0}
        self.assertFalse(no_worse(None, base))
        self.assertFalse(improved({"d1": -5.0, "d2": -3.9}, base))
        self.assertFalse(improved(base, base))
        self.assertTrue(improved({"d1": -3.2, "d2": -4.1}, base))

    def test_saved_training_and_optimizer_resume_bit_exact(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            paths = [folder / n for n in ("whole", "resumed")]
            for run in paths:
                (run / "bank").mkdir(parents=True)
                for j in range(3):
                    rows = [
                        dict(
                            action=dict(variant="wide", scope=16),
                            x=[0.1 + j / 10] * WIDTH,
                            y=[-0.4, -0.5],
                            phase=1,
                        ),
                        dict(
                            action=dict(variant="amount", scope=64),
                            x=[-0.2] * WIDTH,
                            y=[0.2, 0.1],
                            phase=1,
                        ),
                    ]
                    (run / "bank" / f"sample{j}.json").write_text(
                        json.dumps(
                            dict(frame=f"toy{j}", voxel=2.0, samples=rows, new_actual=0)
                        )
                    )
            trial = ("resume", 321, "huber", "coarse", 0.0)
            train(paths[0], trial, 4)
            train(paths[1], trial, 2)
            train(paths[1], trial, 4)
            models = [
                torch.load(
                    run / "training" / "resume" / "checkpoint.pth", map_location="cpu"
                )
                for run in paths
            ]
            for a, b in zip(models[0]["model"].values(), models[1]["model"].values()):
                self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.equal(models[0]["rng"], models[1]["rng"]))


if __name__ == "__main__":
    unittest.main()
