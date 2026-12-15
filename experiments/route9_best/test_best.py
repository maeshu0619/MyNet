from unittest import TestCase, mock

import numpy as np
from numpy.testing import assert_array_equal

from experiments.route9.run import main
from .count_trial import add_x1, adjust_count
from .release import ACTOR_SHA, SELECTOR_SHA, SELECTOR, verified_selector


class BestInferenceTest(TestCase):
    def test_default_inference_uses_pinned_release(self):
        with mock.patch("experiments.route9_best.release.infer_best") as best:
            main(["--stage", "infer", "--input", "test.ply", "--output", "encoded"])
        self.assertIsNone(best.call_args.args[0].checkpoint)

    def test_explicit_checkpoint_keeps_existing_route(self):
        with mock.patch("experiments.route9.inference.infer") as legacy:
            main(["--stage", "infer", "--checkpoint", "experiment.pth"])
        self.assertEqual(legacy.call_args.args[0].checkpoint.name, "experiment.pth")

    def test_bad_release_hash_stops_before_inference(self):
        with mock.patch(
            "experiments.route9_best.release.sha256",
            side_effect=(ACTOR_SHA, SELECTOR_SHA),
        ):
            self.assertEqual(verified_selector(), SELECTOR)
        with mock.patch("experiments.route9_best.release.sha256", return_value="other"):
            with self.assertRaises(ValueError):
                verified_selector()


class CountTest(TestCase):
    def test_counts_change_with_identical_x1_and_bounds(self):
        points = np.asarray([[0, 0, 0], [4, 4, 4], [2, 2, 2], [2, 3, 3], [3, 2, 2]])
        for delta in (-1, 1):
            changed = adjust_count(points, delta)
            self.assertEqual(len(changed), len(points) + delta)
            assert_array_equal(
                np.unique(points // 2, axis=0), np.unique(changed // 2, axis=0)
            )
            assert_array_equal(points.min(0), changed.min(0))
            assert_array_equal(points.max(0), changed.max(0))

    def test_no_legal_removal_is_not_silently_applied(self):
        self.assertIsNone(adjust_count([[0, 0, 0], [3, 3, 3]], -1))

    def test_new_x1_cells_keep_n0_x2_and_bounds(self):
        points = np.asarray(
            [[0, 0, 0], [7, 7, 7], [2, 2, 2], [2, 3, 3], [4, 4, 4], [4, 5, 5]]
        )
        changed = add_x1(points, 2)
        self.assertEqual(len(changed), len(points))
        self.assertEqual(len(np.unique(changed // 2, axis=0)), 6)
        assert_array_equal(
            np.unique(changed // 4, axis=0), np.unique(points // 4, axis=0)
        )
        assert_array_equal(changed.min(0), points.min(0))
        assert_array_equal(changed.max(0), points.max(0))
