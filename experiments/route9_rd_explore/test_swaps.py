"""同じ親・費用で編集を比較するための回帰試験。"""

from unittest import TestCase

import numpy as np

from .swaps import apply, options, proposals
from experiments.route9.array_ops import unique_rows


class SwapTest(TestCase):
    def setUp(self):
        parent = np.array([(x, 1, 1) for x in range(1, 19)], dtype=np.int64)
        # 同じ親に、Anchorにある子とRootにだけある子を置く。
        self.occupancy = 2 * parent
        self.missing = self.occupancy + [0, 1, 0]
        bounds = np.array([[0, 0, 0], [160, 16, 16]], dtype=np.int64)
        self.anchor = np.concatenate((4 * self.occupancy + 1, bounds))
        self.root = np.concatenate((4 * self.missing + 1, bounds))
        self.context = np.concatenate((self.occupancy, self.missing))
        self.probability = np.r_[np.full(18, 0.3), np.full(18, 0.7)]

    def test_same_budget_preserves_hierarchy_and_counts(self):
        options_ = options(
            self.anchor,
            self.root,
            self.context,
            self.probability,
            np.zeros(3, dtype=int),
            seed=4,
            max_parents=32,
        )
        self.assertEqual(len(options_), 18)
        sequences, cost = proposals(options_, seed=4, actions=8)
        self.assertEqual(cost, 16)
        for sequence in sequences.values():
            self.assertEqual(len(sequence), 8)
            for swap in sequence:
                self.assertLess(swap.rate, 0)
                self.assertLess(swap.coverage, 0)
            edited = apply(self.anchor, sequence)
            self.assertEqual(len(edited), len(self.anchor))
            for k in (2, 4):
                self.assertEqual(
                    len(unique_rows(edited // k)), len(unique_rows(self.anchor // k))
                )
            np.testing.assert_array_equal(
                unique_rows(edited // 8), unique_rows(self.anchor // 8)
            )

    def test_unsupported_parent_edit_is_not_charged(self):
        self.assertEqual(proposals([], seed=4, actions=8), ({}, None))

    def test_collapse_preserves_n1_within_occupied_destination(self):
        dst = 4 * self.missing + np.array([3, 3, 3])
        src = 4 * self.occupancy + 1
        bounds = self.anchor[-2:]
        anchor = np.concatenate((src, dst, bounds))
        options_ = options(
            anchor,
            self.root,
            self.context,
            self.probability,
            np.zeros(3, dtype=int),
            seed=4,
            max_parents=32,
            collapse=True,
        )
        sequences, cost = proposals(options_, seed=4, actions=4)
        self.assertEqual(cost, 8)
        edited = apply(anchor, sequences["joint"], collapse=True)
        self.assertEqual(
            len(unique_rows(edited // 4)), len(unique_rows(anchor // 4)) - 4
        )
        self.assertEqual(len(unique_rows(edited // 2)), len(unique_rows(anchor // 2)))
