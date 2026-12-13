import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from experiments.route9_joint.common import read_json
from experiments.route9_joint.value import ValuePolicy
from experiments.route9_precision.learner import Ranker
from experiments.route9_precision.tests import structured_fixture
from experiments.route9_selector.candidates import ViewFeatures
from experiments.route9_toprefine.candidates import CandidateSet
from experiments.route9.run import atomic_json
from utils.bdrate.io import sha256

from .learning import Learner, key, selection
from .monitor import Monitor
from .release import choose_best, evaluation_waiting, pin_checkpoint, validation_lock
from .run import DEFAULT, seed


class Tests(unittest.TestCase):
    def test_policy_and_scorer_gradients_and_exact_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = structured_fixture(Path(tmp))
            env.entry.update(source_sha256="train", id="train")
            env.invalid = env.before_reward = None
            baseline = dict(
                voxel_size=env.v,
                bits=1000,
                n0=600,
                n1=600,
                n2=600,
                d1_psnr=45.5,
                d2_psnr=46.0,
            )
            env.frame = SimpleNamespace(base=[baseline])
            pool = CandidateSet(env, 1024, ValuePolicy(), Ranker())
            anchor = pool.edits.make(
                pool.edits.extend(set(), 32, pool.edits.positions), "amount"
            )
            v = ViewFeatures(pool, anchor)
            self.addCleanup(v.close)
            cfg = dict(DEFAULT, proposals=8, seed=512)
            seed(cfg["seed"])
            a = Learner(cfg, "direct")
            a.base_sha256 = "test"

            def actual(_, _state, candidate):
                return dict(
                    baseline, bits=1000 + (int(key(candidate)[:4], 16) % 67) - 33
                )

            def label(_base, base, row):
                d = (row["bits"] - base["bits"]) / 100
                return [d, d / 2]

            with patch(
                "experiments.route9_integrated.learning.execute", side_effect=actual
            ), patch(
                "experiments.route9_integrated.learning.compare", side_effect=label
            ):
                first = a.step_online(v, baseline)
                self.assertGreater(first["actor_update"], 0)
                self.assertGreater(first["value_update"], 0)
                self.assertGreater(first["valid_labels"], 0)
                before = copy.deepcopy(a.payload())
                reference = a.step_online(v, baseline)
                b = Learner(cfg, "direct")
                b.load(before)
                self.assertEqual(reference, b.step_online(v, baseline))
                for x, y in ((a.actor, b.actor), (a.value, b.value)):
                    self.assertTrue(
                        all(
                            torch.equal(p, q)
                            for p, q in zip(x.parameters(), y.parameters())
                        )
                    )

    def test_selection_separates_threshold_error_and_wrong_rank(self):
        records = [{"reward": 0.12}, {"reward": -0.1}]
        result = selection(
            records, torch.tensor([[-0.02, -0.03], [0.1, 0.2]]), [0.0, 0.0], 0.04
        )
        self.assertTrue(result["margin_reject"])
        self.assertFalse(result["misrank"])
        result = selection(
            records, torch.tensor([[0.01, 0.02], [-0.12, -0.15]]), [0.0, 0.0], 0.04
        )
        self.assertTrue(result["wrong_accept"])
        self.assertTrue(result["misrank"])
        self.assertAlmostEqual(result["regret"], 0.22)

    def test_episode_and_rebuild_without_consuming_rng(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            m = Monitor(p)
            source = dict(
                settings={"phase": 1},
                average_rate=-1.0,
                selected_rate=-1.3,
                average_reward=0.02,
                rd_d1=0.02,
                rd_d2=0.03,
                selected_reward=0.0,
                regret=0.02,
                actor_loss=0.1,
                value_loss=0.2,
                actor_grad=0.3,
                value_grad=0.4,
                actor_update=0.01,
                value_update=0.01,
                seconds=1.0,
                new_actual=1,
                reused=2,
                novel=1,
                positives=1,
                actor_clipped=False,
                outside=0,
                actions=[],
                opportunity=True,
                selection_success=False,
                wrong_accept=False,
                unknown_accept=False,
                misrank=False,
                margin_reject=True,
                discovery_rate=1.0,
                legal_rate=1.0,
                next_phase=2,
                epsilon=0.3,
            )
            data = [dict(source, update=i) for i in range(1, 18)]
            (p / "training.jsonl").write_text("{incomplete")
            before = torch.get_rng_state().clone()
            m.restore_log(data)
            m.render(data, True, strict=True)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertEqual(len((p / "training.jsonl").read_text().splitlines()), 17)
            self.assertEqual(len((p / "training.csv").read_text().splitlines()), 18)
            self.assertEqual(
                [e["complete"] for e in m.episode_rows(data)], [True, False]
            )
            for name in ("episode_losses.png", "progress.png"):
                self.assertEqual((p / name).read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            before_plot = sha256(p / "progress.png")
            with patch.object(m, "plot", side_effect=OSError("test disk write")):
                m.render(data, True)
            self.assertEqual(sha256(p / "progress.png"), before_plot)
            self.assertEqual(len((p / "training.jsonl").read_text().splitlines()), 17)
            self.assertTrue((p / "monitor/plot_errors.log").is_file())

    def test_nonfinite_loss_or_gradient_stops_before_optimizer_update(self):
        learner = Learner(DEFAULT, "direct")
        parameter = next(learner.value.parameters())
        before = parameter.detach().clone()
        nan_loss = parameter.sum() * float("nan")
        with self.assertRaises(ValueError):
            learner._clip_step(nan_loss, learner.value, learner.opt_value)
        zero = parameter[0, 0] - parameter[0, 0].detach()
        with self.assertRaises(RuntimeError):
            learner._clip_step(zero.sqrt(), learner.value, learner.opt_value)
        self.assertTrue(torch.equal(before, parameter))
        self.assertFalse(learner.opt_value.state)

    def test_last_snapshot_is_immutable_and_selection_rejects_deterioration(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            self.assertFalse(evaluation_waiting(run))
            with validation_lock(run):
                self.assertTrue(evaluation_waiting(run))
            p = run / "last.pth"
            p.write_bytes(b"first")
            pin = pin_checkpoint(run, p)
            temp = run / "next"
            temp.write_bytes(b"next")
            temp.replace(p)
            self.assertEqual(pin.read_bytes(), b"first")
            (run / "protected").mkdir()
            base = {"checkpoint": str(pin), "sha256": sha256(pin)}
            base.update({g: dict(d1=-3.0, d2=-4.0) for g in ("fixed", "development")})
            atomic_json(run / "protected/selector_reference.json", base)
            folder = run / "validation" / "trial"
            folder.mkdir(parents=True)
            saved = dict(export=str(p), export_sha256=sha256(p), update=16)
            atomic_json(folder / "integrated.json", saved)
            for g in ("fixed", "development"):
                (folder / g).mkdir()
                atomic_json(
                    folder / g / "summary.json",
                    dict(
                        group=g,
                        test_used=False,
                        checkpoint_sha256=saved["export_sha256"],
                        score=dict(d1=-3.1, d2=-3.9 if g == "development" else -4.1),
                    ),
                )
            self.assertEqual(choose_best(run), base)
            self.assertEqual(read_json(run / "selected.json"), base)
