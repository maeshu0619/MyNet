import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.route8.selfplay.actions import apply, counts
from experiments.route9_joint.value import ValuePolicy
from experiments.route9_online.proposal import Proposer as OldProposer, selected_key
from experiments.route9_precision.tests import structured_fixture
from experiments.route9_precision.learner import Ranker
from experiments.route9_toprefine.candidates import CandidateSet

from .learning import Learner, advantage, limitation
from .proposal import View, Proposer, cells_of
from .run import DEFAULT, scheduled_task
from .scoring import objective


class Tests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.env = structured_fixture(Path(d.name))
        p = CandidateSet(self.env, 1024, ValuePolicy(), Ranker())
        anchor = p.edits.make(p.edits.extend(set(), 32, p.edits.positions), "amount")
        self.view = View(p, anchor)
        self.addCleanup(self.view.close)

    def test_legacy_sample_and_log_probability_match(self):
        a, b = OldProposer(), Proposer()
        b.load_state_dict(a.state_dict())
        settings = dict(phase=3, temperature=1.38, epsilon=0.135, sigma=0.14)
        torch.manual_seed(51)
        old = [a.propose(self.view, self.view.anchor, settings) for _ in range(12)]
        torch.manual_seed(51)
        new = [
            b.propose(self.view, self.view.anchor, dict(settings, packing="legacy"))
            for _ in range(12)
        ]
        for (x, lp, t), (y, parts, u) in zip(old, new):
            self.assertEqual(selected_key(x), selected_key(y))
            self.assertEqual(t["family"], u["family"])
            self.assertAlmostEqual(float(lp), float(sum(parts.values())), places=5)

    def test_spread_exact_x0_x2_and_spacing_for_every_admitted_amount(self):
        start = self.view.anchor
        mask = self.view.spread_mask(start, (1, 4, 16, 32, 64, 128, 300))
        self.assertTrue(mask)
        self.assertNotIn(300, mask)
        for n, groups in mask.items():
            for coords in groups.values():
                row = self.view.spread(
                    start, n, coords[-1], np.arange(12) * 0.002, groups
                )
                self.assertEqual(len(cells_of(row)), n)
                self.assertIn(coords[-1], cells_of(row))
                self.assertLessEqual(row["cost"], self.view.state.budget)
                cloud = apply(self.env.points, row)
                self.assertEqual(counts(cloud)[:2], [row["n0"], row["n1"]])
                new = sorted(cells_of(row))
                for i, p in enumerate(new):
                    self.assertTrue(
                        all(
                            max(abs(a - b) for a, b in zip(p, q)) >= 2
                            for q in new[i + 1 :]
                        )
                    )
                np.testing.assert_array_equal(cloud.max(0), self.env.points.max(0))
                np.testing.assert_array_equal(cloud.min(0), self.env.points.min(0))

    def test_resume_optimizer_rng_curriculum_and_exact_next_grad(self):
        a = Learner(dict(DEFAULT, trace_grad=1))

        def one(model):
            rows = [
                model.actor.propose(self.view, self.view.anchor, model.behavior())
                for _ in range(2)
            ]
            return (
                [selected_key(r) for r, _, _ in rows],
                model.update_actor(rows, [0.14, -0.31]),
            )

        torch.manual_seed(88)
        one(a)
        a.phase = 3
        a.visits[("shape", 3.0)] = 2
        a.scheduler["archive_turn"] = 8
        p = copy.deepcopy(a.payload())
        expected = one(a)
        b = Learner(dict(DEFAULT, trace_grad=1))
        b.load(p)
        self.assertEqual(expected, one(b))
        self.assertEqual(a.visits, b.visits)
        self.assertEqual(a.scheduler, b.scheduler)
        self.assertEqual(a.phase, b.phase)
        self.assertTrue(
            all(
                torch.equal(x, y)
                for x, y in zip(a.actor.parameters(), b.actor.parameters())
            )
        )

    def test_stabilized_advantage_preserves_sign_and_no_signal_no_update(self):
        r, v = advantage([-10.0, 0.3], 0.0, 1.0, True)
        self.assertTrue(torch.equal(r.sign(), v.sign()))
        self.assertLessEqual(float(v.abs().max()), 3.0)
        l = Learner(DEFAULT)
        p = [
            l.actor.propose(self.view, self.view.anchor, l.behavior()) for _ in range(2)
        ]
        self.assertEqual(l.update_actor(p, [0.3, 0.3])["actor_update"], 0.0)

    def test_rank_loss_improves_relative_margin_and_keeps_cost_sign(self):
        gt = torch.tensor([[0.2, 0.15], [-0.15, -0.1]])
        v = torch.zeros((2, 2), requires_grad=True)
        objective(v, gt, "rank_full").backward()
        self.assertGreater(float((-v.grad)[0].max()), 0.0)
        self.assertLess(float((-v.grad)[1].max()), 0.0)
        l = Learner(DEFAULT)
        l.offsets = [0.0, 0.02]
        self.assertIsNone(l.rank(torch.tensor([[-0.06, -0.05]]))[0])
        self.assertEqual(l.rank(torch.tensor([[-0.06, -0.08]]))[0], 0)

    def test_archive_schedule_reserved_slot_and_train_split(self):
        l = Learner(dict(DEFAULT, train_widths=[1.75], start_phase=3))
        l.history = [{}, {}, {}]
        l.archive = {("wrong", 1.75): (0.1, {}), ("right", 1.75): (0.1, {})}
        roster = [dict(entry=dict(source_sha256="right", voxels=[1.75]))]
        self.assertEqual(scheduled_task(l, roster), (roster[0], 1.75, True))
        self.assertEqual(l.scheduler["archive_turn"], 1)

    def test_curriculum_does_not_enter_phase_three_on_unselected_oracle(self):
        l = Learner(dict(DEFAULT, window=3, start_phase=2))
        l.history = [
            dict(
                settings={"phase": 2},
                positives=1,
                oracle_reward=0.08,
                selected_reward=0.0,
                regret=0.03,
            )
            for _ in range(3)
        ]
        l.adapt()
        self.assertEqual(l.phase, 2)
        l.history[-1]["selected_reward"] = 0.05
        l.adapt()
        self.assertEqual(l.phase, 3)
        l.history = [
            dict(
                settings={"phase": 3},
                positives=0,
                oracle_reward=0.08,
                selected_reward=0.0,
                regret=0.08,
            )
            for _ in range(3)
        ]
        l.adapt()
        self.assertEqual(l.phase, 2)

    def test_outside_debug_separates_anchor_and_candidate(self):
        base = [dict(d1_psnr=40.0, d2_psnr=48.0), dict(d1_psnr=41.0, d2_psnr=50.0)]
        a = dict(d1_psnr=39.0, d2_psnr=49.0)
        b = dict(d1_psnr=40.5, d2_psnr=51.0)
        self.assertEqual(
            limitation(base, a, b),
            ["anchor:d1:outside_psnr", "candidate:d2:outside_psnr"],
        )

    def test_successful_archive_masks_only_standalone_spread(self):
        model = Proposer()
        settings = dict(
            phase=3, temperature=1.38, epsilon=0.135, sigma=0.28, packing="legal"
        )
        _, _, broad = model.propose(self.view, self.view.anchor, settings, 0)
        _, _, local = model.propose(
            self.view, self.view.anchor, dict(settings, archive_local=True), 0
        )
        self.assertIn("spread", broad["probability"])
        self.assertEqual(
            set(broad["probability"]) - {"spread"}, set(local["probability"])
        )
        self.assertAlmostEqual(sum(local["probability"].values()), 1.0, places=6)
