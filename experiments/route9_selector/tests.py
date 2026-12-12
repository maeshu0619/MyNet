import copy
from contextlib import ExitStack
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.route9_joint.value import ValuePolicy
from experiments.route9_precision.learner import Ranker
from experiments.route9_precision.tests import structured_fixture
from experiments.route9_stability.proposal import Proposer
from experiments.route9_stability.scoring import net
from experiments.route9_toprefine.candidates import CandidateSet
from experiments.route9_joint.common import read_json
from experiments.route9.run import atomic_json
from utils.bdrate.io import sha256

from .candidates import (
    ViewFeatures,
    WIDTH_BASE,
    WIDTH_LOCAL,
    cells_of,
    activated,
    selected_key,
)
from .evaluate import publish
from .train import Head, audit, fit, out_of_group_predictions


class Tests(unittest.TestCase):
    def test_deployment_shortlist_is_deterministic_and_inside_envelope(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = structured_fixture(Path(tmp))
            pool = CandidateSet(env, 1024, ValuePolicy(), Ranker())
            row = pool.edits.make(
                pool.edits.extend(set(), 32, pool.edits.positions), "amount"
            )
            view = ViewFeatures(pool, row)
            try:
                a = Proposer()
                before = torch.get_rng_state().clone()
                x, y = view.shortlist(a), view.shortlist(a)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                self.assertEqual(
                    [selected_key(r) for r in x], [selected_key(r) for r in y]
                )
                self.assertEqual(len({selected_key(r) for r in x}), len(x))
                self.assertTrue(x)
                for r in x:
                    n = len(cells_of(r) ^ cells_of(row)) + len(
                        activated(r) ^ activated(row)
                    )
                    self.assertTrue(0 < n <= 8)
                self.assertEqual(
                    view.vectors(x).shape, (len(x), WIDTH_BASE + WIDTH_LOCAL)
                )
                self.assertTrue(torch.isfinite(view.vectors(x)).all())
            finally:
                view.close()

    def test_decomposed_rate_contributes_to_both_axes_with_same_sign(self):
        net = Head("split_local")
        with torch.no_grad():
            net.model[-1].bias.copy_(torch.tensor([0.3, -0.2, -0.4]))
        predicted, parts = net(torch.zeros((1, WIDTH_BASE + WIDTH_LOCAL)))
        torch.testing.assert_close(predicted, torch.tensor([[0.1, -0.1]]))
        torch.testing.assert_close(parts, torch.tensor([[0.3, -0.2, -0.4]]))

    def test_exact_resume_of_optimizer_and_rng(self):
        torch.manual_seed(19)
        data = [
            dict(
                x=torch.rand(3, WIDTH_BASE + WIDTH_LOCAL),
                y=torch.tensor([[-0.14, -0.12], [-0.1, 0.03], [0.1, 0.12]]),
                rate=torch.tensor([-0.1, -0.03, 0.09]),
            )
            for _ in range(12)
        ]
        a, _ = fit(data, "split_local", updates=8)
        _, half = fit(data, "split_local", updates=4)
        b, state = fit(data, "split_local", updates=8, previous=copy.deepcopy(half))
        self.assertTrue(
            all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
        )
        self.assertEqual(len(state["history"]), 8)

    def test_residual_starts_at_old_predictor_and_freezes_it(self):
        old = net("rank_full")
        with torch.no_grad():
            old.model[-1].weight.fill_(0.03)
            old.model[-1].bias.copy_(torch.tensor([-0.07, 0.03]))
        x = torch.rand(3, WIDTH_BASE + WIDTH_LOCAL)
        prior = old.state_dict()
        head = Head("residual_local_linear", prior)
        torch.testing.assert_close(head(x)[0], old.model(x[:, :WIDTH_BASE]))
        rows = [
            dict(
                x=x,
                y=torch.tensor([[-0.14, -0.12], [-0.1, 0.03], [0.1, 0.12]]),
                rate=torch.tensor([-0.1, -0.03, 0.09]),
            )
        ]
        trained, _ = fit(rows, "residual_local_linear", updates=4, prior=prior)
        self.assertTrue(torch.count_nonzero(trained.model[0].weight))
        for name, param in trained.prior.named_parameters():
            self.assertIsNone(param.grad)
            torch.testing.assert_close(param, prior[name], rtol=0, atol=0)

    def test_fixed_margin_risk_retains_anchor_and_exposes_raw_rank(self):
        row = dict(
            frame="train",
            q=1.75,
            invalid=0,
            samples=[{"identity": "one"}, {"identity": "two"}],
            y=torch.tensor([[-0.07, -0.08], [-0.025, -0.025]]),
            rate=torch.tensor([-0.07, -0.025]),
            p=torch.tensor([[-0.06, -0.06], [-0.025, -0.03]]),
        )
        raw, = audit([row])
        safe, = audit([row], (0.025, 0.025))
        self.assertEqual(raw["take"], 0)
        self.assertIsNone(safe["take"])
        self.assertEqual(safe["raw_rank"], 0)
        self.assertGreater(safe["regret"], 0)

    def test_ranker_learns_to_prefer_measured_dual_improvement(self):
        x = torch.zeros((2, WIDTH_BASE + WIDTH_LOCAL))
        x[:, 0] = torch.tensor([1.0, -1.0])
        y = torch.tensor([[0.19, 0.3], [-0.24, -0.18]])
        row = dict(
            frame="test_shape",
            q=1.5,
            x=x,
            y=y,
            rate=torch.zeros(2),
            invalid=0,
            samples=[{"identity": "harmful"}, {"identity": "improved"}],
        )
        model, _ = fit([row], "direct_linear", updates=90)
        with torch.no_grad():
            judged, = audit([dict(row, p=model(x)[0])])
        self.assertEqual(judged["take"], 1)
        self.assertGreater(judged["reward"], 0)
        self.assertEqual(judged["regret"], 0)

    def test_cross_fit_calibration_does_not_see_held_out_shapes(self):
        rows = [{"frame": f} for f in ("first", "first", "second", "third")]

        def fake_fit(training, _mode, **_):
            return {r["frame"] for r in training}, {}

        def fake_predict(seen, validation):
            self.assertFalse({r["frame"] for r in validation} & seen)
            return validation

        with ExitStack() as mocks:
            mocks.enter_context(
                patch("experiments.route9_selector.train.fit", side_effect=fake_fit)
            )
            mocks.enter_context(
                patch(
                    "experiments.route9_selector.train.predict",
                    side_effect=fake_predict,
                )
            )
            self.assertEqual(
                out_of_group_predictions(rows, "direct", 4, lambda r: r["frame"], None),
                rows,
            )

    def test_release_requires_matching_audit_and_all_metrics_nonworse(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "protected").mkdir()
            (root / "protected/top.pth").write_bytes(b"frozen")
            p = root / "candidate.pth"
            audit_file = root / "study.json"
            bank = {"shape": "hash"}
            actor = {"sha256": "model"}
            torch.save(dict(spec="split", bank=bank, actor=actor, history=[{}]), p)
            atomic_json(
                audit_file,
                dict(
                    chosen="split", passes_audit=True, bank=bank, actor=actor, updates=1
                ),
            )

            def report(group, d1, d2):
                atomic_json(
                    root / group / "summary.json",
                    dict(checkpoint_sha256=sha256(p), score=dict(d1=d1, d2=d2)),
                )

            for group in ("fixed", "development"):
                (root / group).mkdir()
                report(group, -2.0, -3.0)
            f = SimpleNamespace(
                reference={g: dict(d1=-2.0, d2=-3.0) for g in ("fixed", "development")}
            )

            def run():
                publish(root, root, p, f, audit_file)
                return read_json(root / "selected.json")["trial_adopted"]

            self.assertFalse(run())
            report("fixed", -2.1, -2.9)
            self.assertFalse(run())
            report("fixed", -2.1, -3.0)
            a = read_json(audit_file)
            a["passes_audit"] = False
            atomic_json(audit_file, a)
            self.assertTrue(run())
            report("fixed", -2.05, -3.1)
            self.assertFalse(run())
            published = read_json(root / "selected.json")
            self.assertEqual(published["fixed"], dict(d1=-2.1, d2=-3.0))
            self.assertTrue(published["adopted"])
            a = read_json(audit_file)
            a["updates"] = 2
            atomic_json(audit_file, a)
            report("fixed", -2.2, -3.1)
            self.assertFalse(run())
