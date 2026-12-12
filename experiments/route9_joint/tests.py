import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.functional import smooth_l1_loss

from experiments.route8.adapter import Reference
from experiments.route8.selfplay.actions import apply, counts
from experiments.route9.geometry import SparseState
from experiments.route9.tests import fixture
from experiments.route9_refine.coverage import LocalCoverage, dispersed_prune
from utils.bdrate.io import write_geometry
from .audit_probability import factors
from .diagnose import contiguous_match
from .joint import legacy_context
from .scaling import ScalePolicy, ScaledInputs
from .value import ValuePolicy, restore_counts


class Tests(unittest.TestCase):
    def test_rate_ranker_preserves_anchor_at_initialization(self):
        torch.manual_seed(7)
        model = ValuePolicy()
        x = torch.randn(3, 24)
        self.assertEqual(int(model.scores(x).argmax()), 0)
        opt = torch.optim.AdamW(model.parameters(), lr=0.02)
        labels = torch.tensor([[-0.50, -0.30], [-0.60, 0.25]])
        for _ in range(24):
            opt.zero_grad()
            smooth_l1_loss(model(x[1:]), labels).backward()
            opt.step()
        self.assertEqual(int(model.scores(x).argmax()), 1)
        self.assertTrue(
            all(
                p.grad is not None and p.grad.isfinite().all() and p.grad.norm() > 0
                for p in model.parameters()
            )
        )

    def test_matched_prune_and_replacement_count_recovery(self):
        with tempfile.TemporaryDirectory() as folder:
            e = fixture(Path(folder))
            # 既存X2内に復活可能な空X1がある場合を作る。
            e.points = e.points[~np.all(e.points // 2 % 2 == 1, axis=1)]
            e.inp.update(zip(("n0", "n1", "n2"), counts(e.points)))
            e.initial = e.inp.copy()
            state = SparseState(e, 256)
            coverage = LocalCoverage(e.points)
            dispersed = dispersed_prune(state, coverage, [2])[0]
            matched = contiguous_match(state, 2, dispersed["cost"])
            self.assertEqual(matched["cost"], dispersed["cost"])
            self.assertEqual(matched["delta2"], dispersed["delta2"])
            repaired = restore_counts(state, dispersed, coverage)
            self.assertIsNotNone(repaired)
            edited = apply(e.points, repaired)
            self.assertEqual(counts(edited), [state.n0, state.n1, state.n2 - 2])
            self.assertEqual(
                repaired["cost"], len(repaired["remove"]) + len(repaired["add"])
            )
            removed = set(map(tuple, state.cells)) - set(
                map(tuple, np.unique(edited // 4, axis=0))
            )
            self.assertEqual(removed, set(map(tuple, dispersed["removed"])))

    def test_hierarchical_mass(self):
        cat = lambda p: torch.distributions.Categorical(
            probs=torch.tensor(p, dtype=torch.float64)
        )
        rows = [{}, dict(layout="dispersed"), {}, {}]
        probability = factors(
            rows,
            ["Prune", "Stop"],
            cat([0.6, 0.4]),
            [cat([0.2, 0.8]), cat([1.0])],
            [[([0, 1], cat([0.65, 0.35])), ([2], cat([1.0]))], [([3], cat([1.0]))]],
        )
        np.testing.assert_allclose(probability, [0.6, 0.2, 0.35, 0.042])

    def test_scaled_grid_uses_one_physical_rounding_and_nominal_endpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            origin = np.array([10.0, -3.0, 5.0])
            xyz = np.array(list(np.ndindex(6, 7, 8))) + 0.25 + origin
            root = Path(directory)
            write_geometry(root / "GT.ply", xyz)
            entry = dict(origin=origin, voxels=[1.0, 2.0, 4.0], nearest_median=1.0)
            ref = Reference(entry, root)
            env = SimpleNamespace(frame=SimpleNamespace(ref=ref), entry=entry)
            inputs = ScaledInputs(env, 2.0)
            self.assertEqual(inputs.features.shape, (3, 16))
            self.assertEqual(int(ScalePolicy().scores(inputs.features).argmax()), 0)
            for a, grid in zip(inputs.alphas, inputs.grids):
                expected = np.unique(np.rint((xyz - origin) / (a * 2)), axis=0)
                np.testing.assert_array_equal(np.unique(grid, axis=0), expected)
            self.assertEqual(ScaledInputs(env, 1.0).alphas, [1.0])
            self.assertEqual(ScaledInputs(env, 4.0).alphas, [1.0])

    def test_legacy_codec_context_has_original_lattice_and_cdf_masses(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            grid = np.array([[0, 0, 0], [1, 1, 1], [4, 4, 4]])
            cells = np.array([[0, 0, 0], [1, 1, 1]])
            np.save(p / "x2.npy", np.column_stack((np.zeros(2, dtype=int), cells)))
            np.savez(
                p / "observed.npz",
                coords=np.array([[1, 1, 1], [0, 0, 1], [0, 0, 0]]),
                probability=np.array([0.0, 0.5, 1.0], np.float32),
            )
            b = dict(
                native_contract="test",
                actual=dict(low=p / "x2.npy", native_context=p / "observed.npz"),
            )
            path = legacy_context(p / "legacy.npz", b, grid)
            with np.load(path) as data:
                self.assertEqual(json.loads(data["metadata"].item())["scale"], 4)
                np.testing.assert_array_equal(data["occupied"], [True, False, True])
                np.testing.assert_array_equal(
                    data["probability"] * 65536, [1, 32768, 65535]
                )


if __name__ == "__main__":
    unittest.main()
