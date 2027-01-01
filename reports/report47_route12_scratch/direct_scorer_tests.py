import unittest
import torch
from .direct_scorer import DirectBDScorer


class DirectScorerTests(unittest.TestCase):
    def test_parameter_count_and_untrained_neutral_gain(self):
        model = DirectBDScorer()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 626)
        value = model(dict(rate=.7, geometry=[.2, .1, -.1, 0.]), [0.] * 19)
        torch.testing.assert_close(value, torch.zeros(2))

    def test_actor_vector_is_not_mutated_and_rate_is_an_input(self):
        model = DirectBDScorer()
        x = torch.zeros(19)
        seen = []
        model.net[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].clone()))
        model(dict(rate=.7, geometry=[0.] * 4), x)
        self.assertEqual(float(x[18]), 0.)
        self.assertAlmostEqual(float(seen[0][18]), .7, places=6)
        with self.assertRaises(ValueError):
            model(dict(rate=.7, geometry=[0.] * 4), [1.] * 19)

    def test_true_bd_gain_supervision_has_gradient_and_updates(self):
        model = DirectBDScorer()
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0.)
        target = torch.tensor([.005, .008])
        before = model.net[-1].weight.detach().clone()
        value = model(dict(rate=.3, geometry=[.2, 0., 0., 0.]), [0.] * 19)
        loss = torch.nn.functional.smooth_l1_loss(value, target)
        loss.backward()
        self.assertGreater(float(model.net[-1].weight.grad.norm()), 0.)
        opt.step()
        self.assertFalse(torch.equal(before, model.net[-1].weight))


if __name__ == '__main__':
    unittest.main()
