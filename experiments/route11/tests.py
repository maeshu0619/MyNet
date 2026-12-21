import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments.route9.array_ops import unique_rows
from experiments.route11.entry import route11_args
from experiments.route11.policy import Draw, Editor, Occupancy, Policy, resize_counts
from experiments.route11.run import axis_loss, update


class Route11Tests(unittest.TestCase):
    @staticmethod
    def fixture():
        x = np.indices((24,24,24)).reshape(3,-1).T
        return x[(np.count_nonzero(x % 2, axis=1) <= 1) & (((x//2).sum(1) % 3) != 1)]

    def test_route_dispatch_is_exclusive(self):
        self.assertEqual(route11_args(["--help", "--test_route=11"]), ["--help"])
        self.assertIsNone(route11_args(["--test_route", "10"]))

    def test_occupancy_features_condition_the_same_count_action(self):
        x = self.fixture()
        a = Editor(x, 3., 1000, None, occupancy_context=True)
        b = Editor(x[(x % 2 == 0).all(1)], 3., 1000, None, occupancy_context=True)
        self.assertGreater(a.feature("Count")[28], b.feature("Count")[28])

    def test_both_counts_independent(self):
        x = self.fixture()
        state = Occupancy(x, x.min(0), x.max(0))
        for n0, n1 in ((len(x)+50, len(state.x1)-24), (len(x)-50, len(state.x1)+24)):
            y = resize_counts(state, n0, n1, 1)
            self.assertEqual(len(y), n0)
            self.assertEqual(len(unique_rows(y//2)), n1)
            np.testing.assert_array_equal(unique_rows(y//4), state.x2)
            np.testing.assert_array_equal(y.min(0), x.min(0))
            np.testing.assert_array_equal(y.max(0), x.max(0))

    def test_combination_is_one_legal_deterministic_plan(self):
        x = self.fixture()
        editor = Editor(x, 3., 1000, None)
        model, rng = Policy(), torch.Generator().manual_seed(42)
        directions = [
            dict(family="Spread", region=0, scale=2, amount=16, layout=0),
            dict(family="Count", layout=1, d0=0., d1=-.12),
            dict(family="Stop"),
        ]
        a,b = [editor.build(Draw(model,rng,greedy=True), 3, forced=directions) for _ in range(2)]
        self.assertTrue(all(t["applied"] for t in a.trace))
        self.assertEqual(len(a.points), len(x))
        self.assertEqual(len(unique_rows(a.points//2)), round(len(editor.initial.x1)*.88))
        np.testing.assert_array_equal(a.points,b.points)
        a.logp.backward()
        self.assertGreater(sum(float(p.grad.norm()) for p in model.actor.parameters()), 0)

    def test_one_measurement_updates_both(self):
        x = self.fixture()
        editor = Editor(x,3.,1000,None)
        curve = [dict(bits=800+100*i, d1_psnr=40+i, d2_psnr=40+i, d1_mse=10/(i+1), d2_mse=10/(i+1))
                 for i in range(9)]
        s = SimpleNamespace(actions=editor, plan_grid=x, anchor=dict(curve[2], curve=curve))
        class Bench:
            cfg=dict(exploration=.5, horizon=8, proposals=2, stages=2, local_only=False,
                     preview="cheap", objective="worst", measure_all=False, replay=.1, frozen=False)
            budget=SimpleNamespace(used=0)
            def preview(self, state, plan, key):
                return plan.features
            def measure(self, state, points):
                self.budget.used += 1
                return dict(state.anchor, bits=950, d1_psnr=42.1, d2_psnr=42.1)
        model = Policy()
        opt = torch.optim.AdamW(model.parameters(), lr=.003)
        rng = torch.Generator().manual_seed(9)
        torch.set_num_threads(2)
        mem=dict(ema=0., seen={})
        for i in range(12):
            row=update(model,opt,Bench(),s,mem,rng,i)
            self.assertLessEqual(row["new_actual"], 1)
            if row["new_actual"]:
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.actor.parameters()))
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.scorer.parameters()))
                break
        else:
            self.fail("No edited sample")

    def test_neighborhood_log_probability_is_the_executed_mixture(self):
        model = Policy()
        for p in model.actor.parameters():
            torch.nn.init.zeros_(p)
        editor = Editor(self.fixture(), 3., 1000, None)
        features = [editor.feature("Prune"), editor.feature("Count")]
        trace = Draw(model, torch.Generator(), exploration=.1,
                     focus={"0/0": features[0].tolist()}, neighborhood=.7)
        trace.pick(0, features, forced=0)
        logits = torch.tensor([.4, .4*np.exp(-8)])
        close = torch.tensor([0., -32.]).softmax(0)[0]
        expected = .9*(.3*logits.softmax(0)[0] + .7*close) + .05
        self.assertAlmostEqual(float(trace.logs[0].exp()), float(expected), places=6)

    def test_pareto_score_uses_worst_relative_axis(self):
        class FixedAxes(Policy):
            def raw_scores(self, features):
                return torch.tensor([[2., -5.], [2.3, -8.], [1.8, -5.6]])
        model = FixedAxes(pareto=True)
        score = model.score([None, None, None])
        self.assertAlmostEqual(float(score[0]), 0.)
        self.assertLess(float(score[1]), 0.)
        self.assertGreater(float(score[2]), 0.)
        self.assertAlmostEqual(float(axis_loss(model, [None]*3, [1, 2],
                                               [[.003, -.03], [-.002, -.006]])), 0.)
