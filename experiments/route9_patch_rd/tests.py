"""区間終了と合法な親間移送を検証する。"""

import unittest

import numpy as np

from .patch import Move, apply, check
from .rate import stage_bits


class Checks(unittest.TestCase):
    def test_equiprobable_bytes_and_empty_stage(self):
        for n, length in ((0, 8), (6, 8), (7, 16), (8, 16), (14, 16), (15, 24)):
            self.assertEqual(
                stage_bits(np.full(n, 0.5), np.ones(n, dtype=bool)), length
            )

    def test_count_equality_is_not_set_equality(self):
        x = np.array([[0, 0, 0], [7, 7, 7], [9, 9, 9], [10, 10, 10], [23, 23, 23]])
        move = Move(
            np.array([1, 1, 1]),
            np.array([2, 2, 2]),
            x[1:2],
            np.array([[11, 9, 9]]),
            0.0,
            "drop",
        )
        data = check(x, apply(x, [move]))
        self.assertEqual(data["x0"]["before"], data["x0"]["after"])
        self.assertEqual(data["x1"]["before"], data["x1"]["after"])
        self.assertFalse(data["x1"]["same"])
        self.assertEqual(data["x2"]["prune"], 1)

    def test_collision_is_rejected(self):
        x = np.array([[0, 0, 0], [4, 4, 4], [8, 8, 8]])
        move = Move(x[1] // 4, x[2] // 4, x[1:2], x[2:3], 0.0, "drop")
        with self.assertRaises(ValueError):
            apply(x, [move])
