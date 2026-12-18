"""合法な候補単位と選択分布の小さな回帰検証。"""

import unittest

import numpy as np
import torch

from experiments.route9_patch_rd.patch import Move, apply

from .actions import assemble
from .measure import key
from .policy import Policy, Scorer, top_actions, select
from .summarize import quick_strict


def spec(name, value, level, family="merge"):
    return dict(
        name=name,
        features=[value] * 14,
        level=level,
        family=family,
        sources=[[int(value), 0, 0]],
        destinations=[[int(value) + 2, 0, 0]],
        amount=1,
    )


class Tests(unittest.TestCase):
    def test_conditional_policy(self):
        plans = [spec("a", 1.0, 3), spec("b", 2.0, 3), spec("c", 3.0, 4, "restore")]
        model = Policy()
        prob = model(plans, 0.45)
        self.assertTrue(torch.allclose(prob.sum(), torch.tensor(1.0)))
        self.assertTrue(bool(torch.all(prob > 0)))
        p = prob[2]
        g = torch.autograd.grad(p.log(), model.keep)[0]
        with torch.no_grad():
            model.keep.fill_(0.001)
            positive = model(plans, 0.45)[2].log()
            model.keep.fill_(-0.001)
            negative = model(plans, 0.45)[2].log()
        self.assertAlmostEqual(float(g), float((positive - negative) / 0.002), places=3)
        self.assertEqual(len(top_actions(model, plans)), 2)
        self.assertIn(select(Scorer(), plans), {"Keep", "a", "b", "c"})

    def test_native_equivalence_checks_counts(self):
        origin = np.zeros(3, dtype=int)
        a = np.array([[0, 0, 0], [4, 0, 0]])
        b = np.array([[1, 0, 0], [5, 0, 0]])
        self.assertEqual(key(a, origin), key(b, origin))
        self.assertNotEqual(key(a, origin), key(np.vstack((a, [2, 0, 0])), origin))

    def test_same_edit_budget_and_parent_collision(self):
        def action(x, y):
            s, t = np.array([x, 0, 0]), np.array([y, 0, 0])
            return Move(s, t, np.array([s * 4]), np.array([t * 4]), 0.0, "merge")

        a, b, c = action(0, 4), action(4, 8), action(8, 12)
        picked = assemble((a, b, c), 4, 4, 2)
        self.assertEqual(len(picked), 2)
        self.assertEqual([m.source[0] for m in picked], [0, 8])
        x = apply(np.array([[0, 0, 0], [16, 0, 2], [32, 0, 0], [48, 0, 2]]), picked)
        self.assertEqual(len(x), 4)

    def test_strict_plateau(self):
        rows = [
            dict(bits=1, d1_psnr=2.0, d2_psnr=3.0),
            dict(bits=1, d1_psnr=1.0, d2_psnr=2.0),
        ]
        self.assertFalse(quick_strict(rows))


if __name__ == "__main__":
    unittest.main()
