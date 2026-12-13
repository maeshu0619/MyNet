import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.route9_integrated.run import DEFAULT, seed
from experiments.route9_joint.value import ValuePolicy
from experiments.route9_precision.learner import Ranker
from experiments.route9_precision.tests import structured_fixture
from experiments.route9_selector.candidates import ViewFeatures
from experiments.route9_toprefine.candidates import CandidateSet

from .learning import Learner, credit_parts, key, leave_one_out, utility
from .where import AnchoredView, cells_of


class Tests(unittest.TestCase):
    def test_where_center_is_realized_in_a_legal_single_grow(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = structured_fixture(Path(tmp))
            pool = CandidateSet(env, 1024, ValuePolicy(), Ranker())
            old = pool.edits.make(
                pool.edits.extend(set(), 32, pool.edits.positions), "amount"
            )
            view = AnchoredView(pool, old)
            self.addCleanup(view.close)
            removed = cells_of(old)
            c = next(
                x for x in view.positions("grow", removed) if x not in view.witnesses
            )
            proposed = view.materialize(old, "grow", 1, c, np.zeros(12))
            self.assertEqual(cells_of(proposed) - removed, {c})

    def test_independent_and_conditional_baselines_preserve_score_expectation(self):
        # 二つの可能な行動を全列挙し、基準を引く前後の期待PGを比較する。
        logits = torch.tensor([0.2, -0.4], requires_grad=True)
        p = logits.softmax(0)
        reward = utility(torch.tensor([-2.0, 0.15]), 0.0)
        exact = torch.autograd.grad(p @ reward, logits, retain_graph=True)[0]
        estimator = torch.zeros_like(logits)
        for i in range(2):
            lp = p[i].log()
            score = torch.autograd.grad(lp, logits, retain_graph=True)[0]
            for j in range(2):
                adv = leave_one_out(reward[[i, j]])[0]
                estimator += p[i].detach() * p[j].detach() * adv * score
        torch.testing.assert_close(estimator, exact)
        estimator.zero_()
        for i in range(2):
            score = torch.autograd.grad(p[i].log(), logits, retain_graph=True)[0]
            estimator += p[i].detach() * (reward[i] - reward[0]) * score
        torch.testing.assert_close(estimator, exact)

    def test_layout_and_where_use_distinct_credit(self):
        a, b = (
            torch.tensor(0.1, requires_grad=True),
            torch.tensor(0.3, requires_grad=True),
        )
        rows = [
            (None, {"where": a, "layout": b}, {}),
            (None, {"where": -a, "layout": b}, {}),
        ]
        losses = credit_parts(
            rows, torch.tensor([0.4, -0.4]), torch.tensor([-0.2, -0.3])
        )
        ga, gb = torch.autograd.grad(sum(losses.values()), (a, b))
        torch.testing.assert_close(ga, torch.tensor(-0.4))
        torch.testing.assert_close(gb, torch.tensor(0.25))

    def test_actual_control_rows_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = structured_fixture(Path(tmp))
            env.entry.update(id="train", source_sha256="id")
            env.invalid = env.before_reward = None
            rd = dict(
                voxel_size=env.v,
                bits=1000,
                n0=600,
                n1=500,
                n2=400,
                d1_psnr=45.0,
                d2_psnr=46.0,
            )
            env.frame = SimpleNamespace(base=[rd])
            pool = CandidateSet(env, 1024, ValuePolicy(), Ranker())
            candidate = pool.edits.make(
                pool.edits.extend(set(), 32, pool.edits.positions), "amount"
            )
            view = ViewFeatures(pool, candidate)
            self.addCleanup(view.close)
            cfg = dict(DEFAULT, strategy="control", proposals=8, seed=512)
            seed(512)
            a = Learner(cfg, "direct")
            a.base_sha256 = "test"

            def actual(e, _, action):
                return dict(rd, bits=1000 + (int(key(action)[:4], 16) % 67) - 33)

            def comparison(base, a, b):
                d = (b["bits"] - a["bits"]) / 100
                return [d, d / 2]

            with patch(
                "experiments.route9_actor.learning.execute", side_effect=actual
            ), patch(
                "experiments.route9_actor.learning.compare", side_effect=comparison
            ):
                with patch(
                    "experiments.route9_integrated.learning.execute", side_effect=actual
                ), patch(
                    "experiments.route9_integrated.learning.compare",
                    side_effect=comparison,
                ):
                    first = a.step_online(view, rd)
                    self.assertGreater(first["actor_update"], 0)
                    self.assertGreater(len(first["layout_controls"]), 0)
                    before = copy.deepcopy(a.payload())
                    reference = a.step_online(view, rd)
                    b = Learner(cfg, "direct")
                    b.load(before)
                    self.assertEqual(reference, b.step_online(view, rd))
                    for x, y in ((a.actor, b.actor), (a.value, b.value)):
                        self.assertTrue(
                            all(
                                torch.equal(p, q)
                                for p, q in zip(x.parameters(), y.parameters())
                            )
                        )
                    self.assertTrue(
                        np.array_equal(
                            a.payload()["full_rng"]["numpy"][1],
                            b.payload()["full_rng"]["numpy"][1],
                        )
                    )
