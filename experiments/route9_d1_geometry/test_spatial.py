from unittest import TestCase

import numpy as np
from scipy.spatial import cKDTree

from .measure import membership
from .spatial import changes, coverage_features, patch_damage, sq_nearest, surface


class SpatialTest(TestCase):
    def setUp(self):
        self.points = np.asarray([(i, j, 0.0) for i in range(11) for j in range(11)])

    def test_planar_boundary_has_a_larger_empty_angular_sector(self):
        info = surface(self.points, np.asarray([[5.0, 5.0, 0.0], [0.0, 5.0, 0.0]]))
        self.assertLess(info["gap"][0], np.deg2rad(135))
        self.assertGreaterEqual(info["gap"][1], np.deg2rad(135))
        np.testing.assert_allclose(abs(info["normal"][:, 2]), 1.0)

    def test_fixed_threshold_opens_a_hole_without_point_displacement(self):
        before = self.points
        after = before[np.max(np.abs(before[:, :2] - 5.0), axis=1) > 1.0]
        dt, _ = sq_nearest(cKDTree(after), before)
        c = changes(np.zeros(len(before)), dt, 1.0)
        self.assertEqual((c["up"], c["opened"], c["closed"]), (9, 1, 0))
        cells, inc, dec = patch_damage(before, dt, 1.0, np.zeros(3))
        self.assertEqual(inc.sum(), dt.sum())
        self.assertEqual(dec.sum(), 0.0)
        self.assertEqual(cells[np.argmax(inc)].tolist(), [1, 1, 0])
        x = coverage_features(
            before,
            surface(before, before),
            cKDTree(before),
            cKDTree(after),
            1.0,
            np.zeros(3),
        )
        self.assertGreater(x["interior_net"], x["boundary_net"])

    def test_reverse_delta_closes_with_a_changed_denominator(self):
        old = np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        new = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
        gt = old[:1]
        t = cKDTree(gt)
        d0, _ = sq_nearest(t, old)
        d1, _ = sq_nearest(t, new)
        added = ~membership(old, new, 1.0, np.zeros(3))
        removed = ~membership(new, old, 1.0, np.zeros(3))
        result = (
            (d1[added] - d0.mean()).sum() - (d0[removed] - d0.mean()).sum()
        ) / len(new)
        self.assertAlmostEqual(result, d1.mean() - d0.mean())
