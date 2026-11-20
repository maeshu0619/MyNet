"""Synthetic unit fixtures for contracts, not measured compression results."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
import torch

from models.modules.conditional_plan_value import (
    ConditionalPlanValue,
    PairedStateFeatures,
    ConditionalReplay,
    ConditionalValueTrainer,
    FEATURE_DIM,
)
from models.modules.conditional_patch_policy import ConditionalPatchPolicy, packed
from models.utils.pointcloud.conditional_patch_geometry import compile_patch, apply_compiled
from models.utils.training.conditional_progress import ConditionalProgress


def fixture(folder):
    rows = np.asarray(list(np.ndindex(8, 8, 8)), dtype=np.int64)
    p = Path(folder) / "native.npz"
    np.savez(
        p,
        coords=rows,
        probability=np.full(len(rows), 0.5),
        occupied=np.ones(len(rows)),
        sopa_main_bits=200.0,
        slne_actual_bits=0.0,
        context_input_points=len(rows),
        sopa_stages=json.dumps(
            [dict(symbols=len(rows), occupied=len(rows), integer_cdf_nll_bits=200.0)]
        ),
    )
    args = SimpleNamespace(
        _autonomous_native_context_path=str(p),
        sparsepcgc_scale_ae=0,
        sparsepcgc_scale_sr=1,
        sparsepcgc_voxel_size=1.0,
        test_route_max_operation_ratio=0.03,
        conditional_patch_max_regions=16,
        conditional_broad_observations=12,
        conditional_refine_observations=36,
        _global_train_step=1,
        _current_input_file="synthetic_unit_fixture",
        seed=7,
        w_com=3.0,
        cp_lambda_geom=150.0,
        conditional_value_batch_size=12,
        conditional_value_update_interval=1,
        conditional_value_lr=3e-4,
    )
    return rows, torch.tensor(rows.T.copy()).unsqueeze(0), args


class ConditionalJointTests(unittest.TestCase):
    def test_coarse_context_distinguishes_invisible_and_topology_edits(self):
        from models.utils.pointcloud.conditional_plan_context import EditedCoarseContext, pack

        with tempfile.TemporaryDirectory() as folder:
            cells = np.asarray(list(np.ndindex(2, 2, 2)), dtype=np.int64)
            occupied = ((cells == [0, 0, 0]).all(1) | (cells == [1, 0, 0]).all(1)).astype(np.uint8)
            path = Path(folder) / "native.npz"
            np.savez(path, coords=cells, probability=np.full(8, 0.9), occupied=occupied)
            keys = pack(np.asarray([[0, 0, 0], [1, 0, 0]]))
            counts = np.asarray([2, 1])
            context = EditedCoarseContext()
            invisible = context(keys, counts, [[0, 0, 0]], [], 1, path, 1000.0)
            visible = context(keys, counts, [[2, 0, 0]], [], 1, path, 1000.0)
            self.assertTrue(np.array_equal(invisible[:8], invisible[8:16]))
            self.assertEqual(float(invisible[24:32].sum()), 0.0)
            self.assertFalse(np.array_equal(visible[:8], visible[8:16]))
            self.assertAlmostEqual(float(visible[24:32].sum()), 100 * np.log2(9.0) / 1000, places=6)
            self.assertEqual(float(visible[-1]), 0.0)

    def test_shared_native_lookup_is_numerically_identical(self):
        import weakref
        from models.utils.pointcloud.conditional_plan_context import EditedCoarseContext

        with tempfile.TemporaryDirectory() as folder:
            rows, _, args = fixture(folder)
            model = ConditionalPatchPolicy()
            original = model.local_native(args, rows)
            shared = EditedCoarseContext()
            model._native_shared_ref = weakref.ref(shared)
            self.assertTrue(np.array_equal(original, model.local_native(args, rows)))

    def test_compile_budget_and_nonlocal_move(self):
        plan = compile_patch([(0, 0, 0)], [(3, 0, 0)])
        self.assertEqual(len(plan["Adjust"]), 0)
        occupied = {(0, 0, 0)}
        used = dict(Add=0, Prune=0, Adjust=0)
        self.assertFalse(apply_compiled(occupied, plan, dict(Add=0, Prune=1, Adjust=1), used))
        self.assertEqual(occupied, {(0, 0, 0)})

    def test_patch_policy_actual_coordinates_counts_gradients_and_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            rows, coords, args = fixture(folder)
            model = ConditionalPatchPolicy()
            with torch.no_grad():
                model.region_amount.bias.fill_(-50)
                model.region_amount.bias[3] = 50
                model.amount.bias.fill_(-50)
                model.amount.bias[4] = 50
            before = torch.get_rng_state().clone()
            result, counts, lp, entropy, audit = model.propose(
                coords, dict(Add=0, Prune=0, Adjust=0), args, len(rows)
            )
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertEqual(len(np.unique(result[0].T.numpy(), axis=0)), result.shape[-1])
            self.assertTrue(all(counts[k] <= int(len(rows) * 0.03) for k in counts))
            old = set(map(tuple, rows))
            new = set(map(tuple, result[0].T.numpy()))
            self.assertEqual(len(old - new), counts["Prune"] + counts["Adjust"])
            self.assertEqual(len(new - old), counts["Add"] + counts["Adjust"])
            (lp + 0.001 * entropy).backward()
            self.assertTrue(
                all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
            )
            self.assertTrue(
                any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in model.occupancy.parameters()
                )
            )
            self.assertTrue(audit["network_only"])
            json.dumps(audit)

    def test_noop_and_greedy_need_no_training_memory(self):
        with tempfile.TemporaryDirectory() as folder:
            rows, coords, args = fixture(folder)
            model = ConditionalPatchPolicy().eval()
            with torch.no_grad():
                model.region_amount.bias.fill_(-100)
                model.region_amount.bias[0] = 100
            out, counts, lp, _, audit = model.propose(
                coords, dict(Add=0, Prune=0, Adjust=0), args, len(rows)
            )
            self.assertTrue(torch.equal(out, coords))
            self.assertEqual(sum(counts.values()), 0)
            self.assertFalse(hasattr(model, "replay"))

    def test_pair_shape_ae_mask_and_action_independent_baseline(self):
        with tempfile.TemporaryDirectory() as folder:
            rows, coords, args = fixture(folder)
            builder = PairedStateFeatures()
            counts = dict(Add=0, Prune=1, Adjust=0)
            debug = dict(
                selected_counts=counts,
                single_plan_shadow_teacher=dict(
                    candidates=[
                        dict(operation="Prune", remove_coords=[rows[30].tolist()], add_coords=[])
                    ]
                ),
            )
            x = builder(coords, coords[:, :, torch.arange(len(rows)) != 30], debug, args)
            self.assertEqual(x.shape, (1, FEATURE_DIM))
            model = ConditionalPlanValue()
            with torch.no_grad():
                torch.nn.init.normal_(model.baseline[-1].weight)
            y = x.clone()
            y[:, 16:48] += 1
            y[:, 88:112] += 1
            self.assertTrue(torch.equal(model.state_value(x), model.state_value(y)))
            self.assertEqual(float(model.components(x)[0, 1]), 0.0)

    def test_regression_update_uses_measured_part_identity(self):
        with tempfile.TemporaryDirectory() as folder:
            _, coords, args = fixture(folder)
            model = ConditionalPlanValue()
            trainer = ConditionalValueTrainer(args, model)
            debug = dict(
                selected_counts=dict(Add=0, Prune=0, Adjust=0),
                single_plan_shadow_teacher=dict(candidates=[]),
            )
            x = PairedStateFeatures()(coords, coords, debug, args)
            baseline = dict(
                bit=300.0,
                sparsepcgc_sopa_main_bits=250.0,
                sparsepcgc_slne_bits=0.0,
                sparsepcgc_wrapper_bits=50.0,
                sparsepcgc_decoded_d1_mse=1.0,
            )
            mine = dict(
                file_size=270.0,
                sparsepcgc_sopa_main_bits=220.0,
                sparsepcgc_slne_bits=0.0,
                sparsepcgc_wrapper_bits=50.0,
                sparsepcgc_decoded_d1_mse=0.9,
            )
            trainer.observe(x, baseline, mine, 0.0, args)
            self.assertGreater(trainer.last_grad, 0.0)
            self.assertGreater(trainer.last_update, 0.0)
            batch = trainer.replay.batch(6)
            self.assertTrue(torch.allclose(batch[1][:, :3].sum(1), torch.full((6,), -10.0)))
            self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            self.assertEqual(trainer.metrics()["(0, 1)"]["ranking_accuracy"], None)

    def test_condition_floor_progress_and_bounded_regression_replay(self):
        progress = ConditionalProgress()
        progress.costs[4].append(50.0)
        probabilities = progress.distribution()
        self.assertTrue((probabilities >= 1 / 12).all())
        self.assertAlmostEqual(float(probabilities.sum()), 1.0)
        self.assertGreater(probabilities[4], probabilities[0])
        replay = ConditionalReplay(per_condition=8)
        for i in range(100):
            replay.add(i % 6, torch.zeros(1, 119), torch.zeros(1, 5), {"synthetic": i})
        self.assertTrue(all(len(r) <= 4 for r in replay.recent + replay.history))

    def test_replay_and_optimizer_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            _, coords, args = fixture(folder)
            model = ConditionalPlanValue()
            trainer = ConditionalValueTrainer(args, model)
            debug = dict(
                selected_counts=dict(Add=0, Prune=0, Adjust=0),
                single_plan_shadow_teacher=dict(candidates=[]),
            )
            features = PairedStateFeatures()(coords, coords, debug, args)
            baseline = dict(
                bit=300.0,
                sparsepcgc_sopa_main_bits=250.0,
                sparsepcgc_slne_bits=0.0,
                sparsepcgc_wrapper_bits=50.0,
                sparsepcgc_decoded_d1_mse=1.0,
            )
            mine = dict(
                file_size=270.0,
                sparsepcgc_sopa_main_bits=220.0,
                sparsepcgc_slne_bits=0.0,
                sparsepcgc_wrapper_bits=50.0,
                sparsepcgc_decoded_d1_mse=0.9,
            )
            trainer.observe(features, baseline, mine, 0.0, args)
            path = Path(folder) / "independent_checkpoint.pth"
            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=trainer.optimizer.state_dict(),
                    trainer=trainer.state_dict(),
                ),
                path,
            )
            saved = torch.load(path, map_location="cpu")
            restored_model = ConditionalPlanValue()
            restored = ConditionalValueTrainer(args, restored_model)
            restored_model.load_state_dict(saved["model"])
            restored.optimizer.load_state_dict(saved["optimizer"])
            restored.load_state_dict(saved["trainer"])
            self.assertTrue(torch.equal(trainer.replay.batch(12)[0], restored.replay.batch(12)[0]))
            trainer.observe(features, baseline, mine, 0.0, args)
            restored.observe(features, baseline, mine, 0.0, args)
            self.assertTrue(
                all(
                    torch.equal(p, q)
                    for p, q in zip(model.parameters(), restored_model.parameters())
                )
            )

    def test_inference_refuses_training_runtime(self):
        from models.network import Network

        model = Network.__new__(Network)
        torch.nn.Module.__init__(model)
        model.args = SimpleNamespace(multi_condition_training=True, trainORtest="test")
        model.training = False
        model.load_actor_critic_runtime_state_dict(
            {
                "conditional_progress_v2": ConditionalProgress(),
                "actuator": {"training_plan": "must_not_load"},
            }
        )
        self.assertFalse(hasattr(model.args, "_conditional_progress"))

    def test_learning_rate_schedule_is_condition_local(self):
        progress = ConditionalProgress()
        progress.lr_factors[0] = 0.5
        args = SimpleNamespace(lr=0.001, min_main_lr=1e-6)
        optimizer = SimpleNamespace(
            param_groups=[
                dict(name="main", lr=0.001),
                dict(name="conditional_amount_c0", lr=0.00001),
                dict(name="conditional_amount_c1", lr=0.00001),
            ]
        )
        progress.apply_learning_rates(optimizer, args)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.001)
        self.assertEqual(optimizer.param_groups[1]["lr"], 0.000005)
        self.assertEqual(optimizer.param_groups[2]["lr"], 0.00001)
        from models.utils.training.lr_control import step_scheduler_with_floor

        args.multi_condition_training = True
        args.lr_scheduler_enabled = True
        args._conditional_progress = progress
        result = step_scheduler_with_floor(None, optimizer, args)
        self.assertEqual(result["scheduler_mode"], "condition_local")
        self.assertEqual(optimizer.param_groups[1]["lr"], 0.000005)

    def test_skipped_optimizer_does_not_shorten_exploration(self):
        progress = ConditionalProgress()
        progress.counts[0] = 5000
        args = SimpleNamespace(
            conditional_broad_observations=1200, conditional_refine_observations=3600
        )
        self.assertEqual(progress.stage(0, args, True)["strength"], 0.0)
        progress.optimizer_updates[0] = 2400
        self.assertGreater(progress.stage(0, args, True)["strength"], 0.0)

    def test_neighbor_lookup_preserves_compilation(self):
        rng = np.random.RandomState(31)
        cells = list(np.ndindex(4, 4, 4))
        for trial in range(100):
            before = [p for p in cells if rng.rand() < 0.4]
            after = [p for p in cells if rng.rand() < 0.4]
            removed = sorted(set(before) - set(after))
            remaining = set(after) - set(before)
            moves = []
            pruned = []
            for source in removed:
                targets = [p for p in remaining if max(abs(a - b) for a, b in zip(source, p)) <= 1]
                if targets:
                    target = min(
                        targets, key=lambda p: (sum((a - b) ** 2 for a, b in zip(source, p)), p)
                    )
                    moves.append((source, target))
                    remaining.remove(target)
                else:
                    pruned.append(source)
            self.assertEqual(
                compile_patch(before, after),
                dict(Add=sorted(remaining), Prune=pruned, Adjust=moves),
            )
            occupied = set(before)
            used = dict(Add=0, Prune=0, Adjust=0)
            self.assertTrue(
                apply_compiled(
                    occupied, compile_patch(before, after), dict(Add=64, Prune=64, Adjust=64), used
                )
            )
            self.assertEqual(occupied, set(after))


if __name__ == "__main__":
    unittest.main()
