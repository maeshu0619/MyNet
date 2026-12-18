"""階層編集の座標変換と整数会計を検証する。"""

import unittest

import numpy as np

from .propose import PLACEMENTS, depth_counts, transformed
from experiments.route9.array_ops import unique_rows
from experiments.route9_patch_rd.patch import Move, apply, check


class HierarchicalMoves(unittest.TestCase):
    def test_lattice_placements_preserve_x1_count(self):
        block = np.array([[0, 0, 0], [1, 0, 0], [2, 2, 2], [3, 2, 2], [1, 3, 0]])
        for p in PLACEMENTS:
            x = transformed(block, p)
            self.assertEqual(len(unique_rows(x)), len(block))
            self.assertEqual(len(unique_rows(x // 2)), len(unique_rows(block // 2)))
            self.assertTrue(np.all((x >= 0) & (x < 4)))

    def test_higher_parent_can_disappear_without_changing_n1(self):
        x = np.array([[0, 0, 0], [16, 0, 0], [34, 0, 0], [70, 0, 0]])
        a = np.array([[16, 0, 0]])
        b = np.array([[32, 0, 0]])
        m = Move(a[0] // 4, b[0] // 4, a, b, 0.0, "cascade")
        y = apply(x, [m])
        d = check(x, y)
        self.assertEqual(d["x1"]["before"], d["x1"]["after"])
        self.assertFalse(d["x1"]["same"])
        self.assertEqual(depth_counts(x, y)["x4"], [4, 3])
