import copy
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from experiments.route8.selfplay.actions import apply, counts
from experiments.route9_joint.value import ValuePolicy
from experiments.route9_precision.tests import structured_fixture
from experiments.route9_precision.learner import Ranker
from experiments.route9_toprefine.candidates import CandidateSet

from .learning import Learner, actor_loss
from .monitor import Monitor
from .proposal import CELL, STRUCTURE, View, cells_of, selected_key
from .run import DEFAULT, Budget, LimitReached, log_line


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = structured_fixture(Path(self.tmp.name))
        pool = CandidateSet(self.env, 1024, ValuePolicy(), Ranker())
        original = pool.edits.extend(set(), 32, pool.edits.positions)
        self.view = View(pool, pool.edits.make(original, "amount"))

    def tearDown(self):
        self.view.close()
        self.tmp.cleanup()

    def test_score_function_matches_exact_gradient(self):
        logits = torch.tensor([-0.4, 0.2, 0.5], requires_grad=True)
        dist = torch.distributions.Categorical(logits=logits)
        values = [0.1, -0.2, 0.25]
        expected = -(dist.probs * torch.tensor(values)).sum()
        estimate = 0.0
        for i in range(3):
            for j in range(3):
                probability = (dist.probs[i] * dist.probs[j]).detach()
                ps = [dist.log_prob(torch.tensor(k)) for k in (i, j)]
                estimate += probability * actor_loss(ps, [values[i], values[j]], 0.0)
        a, = torch.autograd.grad(expected, logits, retain_graph=True)
        b, = torch.autograd.grad(estimate, logits)
        torch.testing.assert_close(a, b, atol=1e-7, rtol=1e-6)

    def test_proposal_gradients_and_new_legal_layouts(self):
        torch.manual_seed(4)
        l = Learner(DEFAULT)
        samples = [
            l.actor.propose(self.view, self.view.anchor, l.behavior())
            for _ in range(18)
        ]
        self.assertGreater(len({selected_key(a) for a, _, _ in samples}), 5)
        self.assertTrue(
            any(
                d["family"] in ("repair", "add") and a.get("add") for a, _, d in samples
            )
        )
        loss = actor_loss(
            [p for _, p, _ in samples], [i / 50 for i in range(len(samples))], 0.0
        )
        loss.backward()
        for names in ("families", "where", "amount", "layout"):
            self.assertGreater(
                sum(
                    float(p.grad.abs().sum())
                    for p in getattr(l.actor, names).parameters()
                ),
                0.0,
            )
        for row, _, info in samples:
            if row["family"] == "Stop":
                continue
            x = apply(self.env.points, row)
            self.assertEqual(counts(x)[:2], [row["n0"], row["n1"]])
            self.assertLessEqual(row["cost"], 1024)
            if info["family"] == "exchange":
                self.assertEqual(row["cost"], self.view.anchor["cost"])
                self.assertEqual(len(cells_of(row)), len(cells_of(self.view.anchor)))
            np.testing.assert_array_equal(x.min(0), self.env.points.min(0))
            np.testing.assert_array_equal(x.max(0), self.env.points.max(0))

    def test_same_x0_different_structure_has_different_features(self):
        origin = self.view.anchor
        candidates = [
            self.view.materialize(origin, "exchange", 2, c, np.zeros(CELL))
            for c in self.view.prunable[::9]
        ]
        r = next(
            row
            for row in candidates
            if row and selected_key(row) != selected_key(origin)
        )
        self.assertEqual(origin["cost"], r["cost"])
        a = self.view.structure(r)
        self.assertEqual(len(a), STRUCTURE)
        self.assertGreater(a[16], 0.0)
        self.assertEqual(a[21], 0.0)
        self.assertTrue(np.isfinite(a).all())

    def test_resume_same_rng_optimizer_and_next_proposal(self):
        torch.manual_seed(7)
        a = Learner(DEFAULT)

        def update(l):
            samples = [
                l.actor.propose(self.view, self.view.anchor, l.behavior())
                for _ in range(6)
            ]
            loss = actor_loss(
                [p for _, p, _ in samples], [0.2, 0.0, 0.1, -0.1, 0.0, 0.2], 0.0
            )
            l._clip_step(loss, l.actor, l.opt_actor)
            return [selected_key(row) for row, _, _ in samples]

        update(a)
        original = copy.deepcopy(a.payload())
        expected = update(a)
        b = Learner(DEFAULT)
        b.load(original)
        self.assertEqual(expected, update(b))
        for x, y in zip(a.actor.parameters(), b.actor.parameters()):
            self.assertTrue(torch.equal(x, y))

    def test_curriculum_gates_and_reopens(self):
        l = Learner(dict(DEFAULT, window=4))
        for phase, win, regret in [(1, 1, 0.02), (2, 1, 0.02), (3, 0, 0.3)]:
            self.assertEqual(l.phase, phase)
            for i in range(4):
                l.history.append(
                    dict(
                        frame=str(i),
                        positives=win,
                        novel=1,
                        regret=regret,
                        settings=dict(phase=phase),
                    )
                )
                l.adapt()
        self.assertEqual(l.phase, 2)
        self.assertGreaterEqual(l.behavior()["epsilon"], DEFAULT["broad_floor"])

    def test_budget_persists_before_native(self):
        path = Path(self.tmp.name) / "budget.json"
        Budget(path, 1).charge()
        with self.assertRaises(LimitReached):
            Budget(path, 1).charge()
        self.assertEqual(Budget(path, 3).used, 1)

    def test_progress_log_serializes_integer_grid_without_rounding(self):
        record = dict(where=(np.int64(31), np.int64(-8)), rate=np.float64(-0.123456789))
        self.assertEqual(
            json.loads(log_line(record)), dict(where=[31, -8], rate=-0.123456789)
        )
        with self.assertRaises(ValueError):
            log_line(dict(rate=float("nan")))


class MonitorTests(unittest.TestCase):
    def test_automatic_episode_artifacts_and_resume_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            monitor = Monitor(run, 2)
            row = dict(
                update=1,
                voxel=2.0,
                seconds=2.5,
                average_rate=-3.0,
                average_reward=0.2,
                regret=0.0,
                novel=1,
                positives=1,
                spent=2,
                settings={"phase": 1},
                next_phase=1,
            )
            rng = torch.get_rng_state().clone()
            display = StringIO()
            with redirect_stdout(display):
                monitor.record([row], 3, 10)
                first = (run / "episode_losses.png").read_bytes()
                rows = [row, dict(row, update=2, average_rate=-4.0)]
                monitor.record(rows, 3, 10)
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertIn("Epi1/Step2:2.5000s", display.getvalue())
            self.assertIn("Epi1 完了", display.getvalue())
            self.assertNotEqual(first, (run / "episode_losses.png").read_bytes())
            self.assertTrue((run / "training.csv").is_file())
            self.assertEqual(monitor.episode_rows(rows)[0]["mean_average_rate"], -3.5)
            self.assertEqual(Monitor(run).position(3), (2, 1))
            with self.assertRaises(ValueError):
                Monitor(run, 3)
