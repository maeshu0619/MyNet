import unittest
from types import SimpleNamespace
import torch
from .broad_amount import FreshAmountObserver, install_amount
from models.utils.training.joint_voxel_policy import sample_joint_amounts


def owner():
    o = FreshAmountObserver.__new__(FreshAmountObserver)
    torch.nn.Module.__init__(o)
    o.network = SimpleNamespace(args=SimpleNamespace(_current_input_file='test-input', route6_voxel_size=1.))
    o.capture = True
    o.refs = {}
    o.stochastic = True
    o.sigma = .04
    o.temperature = 1.
    o.rng = torch.Generator().manual_seed(247)
    o._amount_original = sample_joint_amounts
    install_amount(o)
    return o


class BroadAmountTests(unittest.TestCase):
    def test_all_legal_bins_have_neural_support_and_kl_is_same_distribution(self):
        o = owner()
        z = torch.zeros(3, 16, requires_grad=True)
        means = {op: torch.tensor(0., requires_grad=True) for op in ('Add', 'Prune', 'Adjust')}
        value = o.amount(z, means, torch.zeros(3), torch.linspace(0, .02, 16), .02, 1., True)
        for op in means:
            torch.testing.assert_close(value['logits'][op].softmax(0), torch.full((16,), 1/16.))
        self.assertAlmostEqual(float(o.amount_trace[1]), 0., places=6)
        sum(value['log_probs'].values()).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.norm()), 0.)

    def test_sampling_covers_range_and_preserves_global_rng(self):
        o = owner()
        z = torch.zeros(3, 16)
        means = {op: torch.tensor(0.) for op in ('Add', 'Prune', 'Adjust')}
        seen = set()
        rng = torch.get_rng_state().clone()
        with torch.no_grad():
            for _ in range(256):
                value = o.amount(z, means, torch.zeros(3), torch.linspace(0, .02, 16), .02, 1., True)
                seen.add(int(value['indices']['Prune']))
        self.assertEqual(seen, set(range(16)))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main()
