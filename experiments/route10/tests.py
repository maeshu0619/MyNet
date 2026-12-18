"""確率・Native有効な配置・Phase/ログの回帰確認。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows
from experiments.route9_patch_rd.patch import Move, Patches, apply
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

from .entry import route10_args
from .learning import Learner, archive_pairwise, curriculum
from .monitor import episodes, publish_logs
from .proposal import Actor, Decision, FEATURES, Space


class Tests(unittest.TestCase):
    def test_replay_pair_prefers_the_actual_better_plan(self):
        torch.manual_seed(7)
        actor = Actor()
        features = [[0.0] * FEATURES, [0.0] * FEATURES, [0.0] * FEATURES]
        features[1][5] = 1.0
        features[2][6] = 1.0
        bank = [
            dict(trace=[(2, features, i)], reward=r)
            for i, r in enumerate((-1.0, 0.0, 1.0))
        ]
        opt = torch.optim.AdamW(actor.parameters(), lr=0.03)
        before = float(archive_pairwise(actor, bank))
        for _ in range(12):
            loss = archive_pairwise(actor, bank)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        self.assertLess(float(archive_pairwise(actor, bank)), before)
        scores = [float(actor.replay(entry["trace"])) for entry in bank]
        self.assertGreater(scores[2], scores[0])

    def test_dated_logs_survive_atomic_updates_and_separate_same_start_time(self):
        with TemporaryDirectory() as directory:
            logs = Path(directory)
            parent = logs / "20261219" / "MyNetwork_train" / "SparsePCGC"
            first = parent / "011844_route10_first"
            second = parent / "011844_route10_second"
            first.mkdir(parents=True)
            second.mkdir()
            route1_log = parent / "011844.txt"
            route1_log.write_text("Route1\n")

            paths = publish_logs(first, logs)
            self.assertEqual(
                paths["MyNetwork_train.txt"], parent / "011844_route10.txt"
            )
            self.assertEqual(publish_logs(first, logs), paths)
            other = publish_logs(second, logs)
            self.assertEqual(
                other["epi_loss.png"], parent / "011844_route10_01_epi_loss.png"
            )
            self.assertEqual(publish_logs(second, logs), other)
            self.assertEqual(route1_log.read_text(), "Route1\n")

            for data in (b"episode 1", b"episode 2"):
                tmp = first / "plot.tmp"
                tmp.write_bytes(data)
                tmp.replace(first / "epi_loss.png")
                self.assertEqual(paths["epi_loss.png"].read_bytes(), data)

    def test_dispatch_scope(self):
        for route in range(1, 10):
            self.assertIsNone(route10_args(["--test_route", str(route)]))
        self.assertEqual(
            route10_args(["--test_route", "10", "--episodes", "2"]), ["--episodes", "2"]
        )
        self.assertEqual(route10_args(["--test-route=10"]), [])

    def test_sampling_uses_executed_mixture(self):
        actor = Actor()
        feature = np.ones((3, FEATURES), dtype=np.float32)
        feature[2, 13] = 0.0
        feature[1, 18] = 1.0
        decision = Decision(actor, torch.Generator().manual_seed(0), 0.41, 1.25)
        ix = decision.pick("source", feature)
        p = actor.distribution(2, feature, 0.41, 1.25)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=6)
        self.assertEqual(float(decision.logp[0]), float(p[ix].log()))
        decision.logp[0].backward()
        self.assertGreater(float(actor.head.weight.grad.norm()), 0.0)

    def test_coverage_sampling_and_log_probability_agree(self):
        actor = Actor()
        features = np.zeros((2, FEATURES), dtype=np.float32)
        features[1, 5] = 1.0
        keys = [tuple(row[:2]) + tuple(row[5:8]) for row in features]
        visits = {keys[0]: 8}
        epsilon = 0.65
        base = actor.distribution(2, features, temperature=1.5)
        expected = (1.0 - epsilon) * base + epsilon * torch.tensor([0.25, 0.75])
        decision = Decision(
            actor, torch.Generator().manual_seed(4), epsilon, 1.5, visits=visits
        )
        choice = decision.pick("source", features)
        self.assertAlmostEqual(
            float(decision.logp[0]), float(expected[choice].log()), places=6
        )
        self.assertEqual(sum(visits.values()), 9)
        decision.logp[0].backward()
        self.assertGreater(float(actor.head.weight.grad.norm()), 0.0)

        eps = [curriculum(step, 100, [], epsilon, True)[1] for step in range(101)]
        self.assertEqual(eps[0], epsilon)
        self.assertGreater(eps[-1], 0.0)
        self.assertTrue(all(x >= y for x, y in zip(eps, eps[1:])))

        learner = Learner(247, 0.008)
        learner.source_visits = {"fixture/3.0": visits}
        restored = Learner(247, 0.008)
        restored.load_state_dict(learner.state_dict())
        self.assertEqual(restored.source_visits, learner.source_visits)

    def test_spatial_exploration_does_not_favor_dense_regions(self):
        actor = Actor()
        features = np.zeros((3, FEATURES), dtype=np.float32)
        features[:, 5] = [0.01, 0.05, 0.9]
        expected = torch.tensor([0.25, 0.25, 0.5])
        decision = Decision(
            actor, torch.Generator().manual_seed(5), 1.0, 1.5, visits={}, source_bins=4
        )
        choice = decision.pick("source", features)
        self.assertAlmostEqual(
            float(decision.logp[0]), float(expected[choice].log()), places=6
        )

    def test_keep_skips_scorer_momentum_before_and_after_resume(self):
        class Toy:
            edit = True
            name = "fixture"
            q = 3.0
            anchor = dict(bits=1000, d1_psnr=50.0, d2_psnr=51.0)
            gt = [dict(bits=1000, voxel_size=3.0)]

            def actions(self):
                return self

            def propose(self, decision, preferred=()):
                decision.pick("family", [[0.0] * FEATURES, [1.0] * FEATURES])
                if not self.edit:
                    return None
                return (
                    np.array([[0, 0, 0]]),
                    {"family": "merge", "source": [[0, 0, 0]]},
                    [0.0] * FEATURES,
                )

        state = Toy()
        corpus = SimpleNamespace(
            space_digest=lambda state, points: "stock",
            measure=lambda *args: (state.anchor, [-1.0, -0.5], "actual"),
        )
        preview = SimpleNamespace(
            features=lambda *args: {"geometry": [0.0] * 4, "rate": -0.2}
        )
        cfg = dict(
            schedule_steps=16, exploration=0.45, objective="hybrid", rank_every=0
        )
        model = Learner(247, 0.008)
        model.update(corpus, preview, state, cfg)
        saved = {k: v.detach().clone() for k, v in model.scorer.state_dict().items()}
        import copy

        checkpoint = copy.deepcopy(model.state_dict())
        state.edit = False
        model.update(corpus, preview, state, cfg)
        resumed = Learner(247, 0.008)
        resumed.load_state_dict(checkpoint)
        resumed.update(corpus, preview, state, cfg)
        for k, v in model.scorer.state_dict().items():
            self.assertTrue(torch.equal(v, saved[k]))
            self.assertTrue(torch.equal(v, resumed.scorer.state_dict()[k]))

        rows = [[0.0] * FEATURES, [1.0] * FEATURES]
        model.archive["other/3.0"] = [
            {"trace": [(2, rows, 0)], "reward": -1.0},
            {"trace": [(2, rows, 1)], "reward": 1.0},
        ]
        report = model.update(corpus, preview, state, dict(cfg, objective="replay"))
        self.assertEqual(report["family"], "Keep")
        self.assertEqual(report["rank_states"], 1)
        self.assertGreater(report["rank"], 0.0)
        self.assertEqual(report["scorer_grad"], 0.0)

    def test_placement_changes_x2_for_restore(self):
        x0 = np.array([[0, 0, 0], [8, 4, 4], [9, 12, 0], [30, 30, 30]])
        root = np.r_[x0, [[16, 4, 4], [16, 0, 4]]]
        space = Space.__new__(Space)
        space.patches = Patches(
            x0, root, np.empty((0, 3), dtype=int), np.empty(0), np.zeros(3, dtype=int)
        )
        space.occupied = RowIndex(unique_rows(x0 // 2))
        space.reference = cKDTree(root)
        src, dst = np.array([2, 1, 1]), np.array([4, 1, 1])
        move = Move(src, dst, x0[1:2], np.array([[16, 4, 4]]), 0.0, "restore")
        results = space.layouts(move)
        self.assertGreaterEqual(len(results), 2)
        self.assertEqual(len({tuple(m.target) for _, m in results}), len(results))
        for _, m in results:
            y = apply(x0, [m])
            self.assertEqual(len(unique_rows(y // 2)), len(unique_rows(x0 // 2)))
            self.assertEqual(len(y), len(x0))
            self.assertEqual(len(unique_rows(y // 4)), len(unique_rows(x0 // 4)))

    def test_curriculum_and_low_exploration_recovery(self):
        self.assertEqual(
            [curriculum(step, 100, [], 0.45)[0] for step in (0, 20, 50, 80)],
            [1, 2, 3, 4],
        )
        base = curriculum(90, 100, [], 0.45)[1]
        self.assertGreater(curriculum(90, 100, [dict(reward=-1.0)] * 8, 0.45)[1], base)

    def test_episode_omits_unfinished(self):
        keys = (
            "loss",
            "reward",
            "pg",
            "rank",
            "retain",
            "scorer",
            "compression_pct",
            "entropy",
            "epsilon",
            "temperature",
            "grad",
            "new_actual",
            "clip",
            "candidate_mean",
            "candidate_best",
            "improved",
            "seconds",
        )
        item = {k: 1.0 for k in keys}
        records = [dict(item, family="Keep", step=n) for n in range(1, 4)]
        self.assertEqual(episodes(records, 2)[0]["step"], 2)
        self.assertEqual(len(episodes(records, 2)), 1)
        self.assertEqual(episodes(records, 2)[0]["family_Keep"], 1.0)
