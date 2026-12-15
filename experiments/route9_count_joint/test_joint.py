from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from experiments.route9.array_ops import unique_rows
from utils.bdrate.io import write_geometry

from .analyze import strictly_better
from .collect import SIDE, SIGNS, realize, signature, verify_grid
from .diagnose import auc, predict
from .features import Geometry, PlanCoverage, decoded


class CountsTest(TestCase):
    def setUp(self):
        self.points = np.asarray(
            [
                (x, y, z)
                for x in range(1, 11)
                for y in range(1, 11)
                for z in range(1, 11)
                if (x // 2 + y // 2 + z // 2) % 3 and (x + y + z) % 5
            ],
            dtype=np.int64,
        )

    def test_all_joint_and_single_signs_are_exact(self):
        n0, n1 = len(self.points), len(unique_rows(self.points // 2))
        for a, b in SIGNS:
            with self.subTest(signs=(a, b)):
                target = (n0 + 2 * a, n1 + 2 * b)
                changed = realize(self.points, *target)
                self.assertIsNotNone(changed)
                edits = verify_grid(self.points, changed, *target)
                self.assertEqual(edits["add"] - edits["prune"], 2 * a)

    def test_full_parents_do_not_create_nonexistent_interior_capacity(self):
        points = np.asarray(list(np.ndindex(4, 4, 4)))
        self.assertIsNone(realize(points, len(points) + 1, 8))

    def test_main_and_side_have_separate_byte_accounting(self):
        with TemporaryDirectory() as directory:
            d = Path(directory)
            main, side, low = (d / f for f in ("main.bin", "side.bin", "low.npy"))
            main.write_bytes(b"1234")
            low.write_bytes(b"x2")
            raw = SIDE.pack(b"MYSP0001", 0, 2, 3.0, 0.0, 0.0, 0.0, 2, 0)
            side.write_bytes(
                raw + (9).to_bytes(8, "little") + (3).to_bytes(8, "little")
            )
            row = dict(
                n0=9,
                n1=3,
                voxel_size=3.0,
                bits=8 * (len(raw) + 20),
                actual=dict(streams=[main, side], low=low),
            )
            got = signature(row)
            self.assertEqual(got["counts"], [9, 3])
            self.assertEqual(got["side_bits"], 8 * (len(raw) + 16))
            with self.assertRaises(ValueError):
                signature(dict(row, bits=row["bits"] + 1))


class FeaturesTest(TestCase):
    def test_plan_coverage_detects_loss_without_original_gt(self):
        plan = np.asarray([(x, y, 0) for x in range(8) for y in range(8)])
        view = PlanCoverage(plan, plan)
        self.assertEqual(view.compare(plan)["plan_forward"], 0.0)
        loss = view.compare(plan[1:])
        self.assertGreater(loss["plan_gap_loss"], 0.0)
        self.assertEqual(loss["plan_gap_gain"], 0.0)

    def test_lattice_preview_and_local_pca_use_decoded_coordinates(self):
        xy = np.asarray([(x, y, 0) for x in range(8) for y in range(8)])
        after = np.vstack((xy, [4, 4, 1]))
        with TemporaryDirectory() as directory:
            p = Path(directory) / "preview.ply"
            write_geometry(p, (after + [1, 2, 3]) * 2.25)
            replay = decoded(p, [1, 2, 3], 2.25)
        features = Geometry(xy).compare(replay)
        self.assertAlmostEqual(features["sr_add_frac"], 1 / len(xy))
        self.assertEqual(features["sr_remove_frac"], 0.0)
        self.assertAlmostEqual(features["sr_add_normal"], 1.0)

    def test_grouped_regression_cannot_read_held_labels(self):
        x = np.asarray([[0.0], [1.0], [2.0], [3.0]])
        y = np.column_stack((x[:, 0], x[:, 0]))
        ref = np.asarray([True, True, False, False])
        before = predict(x, y, ref, ~ref)
        y[~ref] = 1e8
        np.testing.assert_array_equal(before, predict(x, y, ref, ~ref))
        self.assertEqual(auc(np.asarray([0.0, 1.0]), np.asarray([False, True])), 1.0)
        self.assertFalse(strictly_better([-0.2, 0.1], [0.0, 0.0]))
