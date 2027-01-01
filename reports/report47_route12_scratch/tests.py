import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import torch
from .initialization import FreshModels, fresh_observer, state_hash, receipt, save_receipt, same_state_tensor
from experiments.route12.full_observer import FullObserver


def corpus(root):
    return SimpleNamespace(root=Path(root), observer=None, foundation=SimpleNamespace(),
                           selector=SimpleNamespace(model=SimpleNamespace(spec='direct'),
                                                    offset=[999., -999.]))


class FreshInitializationTests(unittest.TestCase):
    def test_no_pretrained_load_in_fresh_constructors_and_parameter_scope(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(torch, 'load', side_effect=AssertionError('Pretrained load')):
            c = corpus(tmp)
            observer = fresh_observer(c, 247)
            model = FreshModels(c, 247)
            model.requires_grad_(True)
            model.first['root'].decision.requires_grad_(False)
            model.first['root'].count.dual.requires_grad_(False)
            wrapped = FullObserver(observer)
            wrapped.set_stage(3)
            total = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in observer.parameters())
            active = sum(p.numel() for p in model.parameters() if p.requires_grad) + sum(p.numel() for p in observer.parameters() if p.requires_grad)
            self.assertEqual((total, active), (644062, 508102))
            self.assertEqual(model.selector.offset, [0., 0.])
            self.assertTrue(torch.equal(model.first['selector'].scale, torch.ones_like(model.first['selector'].scale)))

    def test_same_seed_ignores_ancestral_weights_and_different_seed_changes_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = corpus(tmp)
            one = FreshModels(c, 247)
            expected = state_hash(one)
            for p in one.parameters():
                p.data.fill_(12345.)
            for b in one.buffers():
                b.fill_(12345)
            # The Corpus aliases now contain poisoned old modules. They must not
            # enter any new model, its initial reference or its calibration.
            two = FreshModels(c, 247)
            self.assertEqual(state_hash(two), expected)
            self.assertEqual(state_hash(two.reference_root[0]), state_hash(two.first['root']))
            self.assertNotEqual(state_hash(FreshModels(c, 248)), expected)

    def test_receipt_resume_never_overwrites_a_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'initialization.json'
            save_receipt(p, {'seed': 247})
            before = p.read_bytes()
            save_receipt(p, {'seed': 247})
            with self.assertRaises(ValueError):
                save_receipt(p, {'seed': 248})
            self.assertEqual(p.read_bytes(), before)

    def test_measured_cost_score_gradient_increases_better_action_probability(self):
        # Exact finite-action expectation: cost minimization, not a fake target
        # weight or a guarantee about the physical nine-point codec experiment.
        logits = torch.nn.Parameter(torch.tensor([0., 0.]))
        opt = torch.optim.SGD([logits], lr=.1)
        probabilities = logits.softmax(0)
        costs = torch.tensor([-.2, .1])
        loss = sum(probabilities[i].detach() * costs[i] * probabilities[i].log() for i in range(2))
        opt.zero_grad()
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.norm()), 0.)
        before = float(probabilities[0])
        opt.step()
        self.assertGreater(float(logits.softmax(0)[0]), before)

    def test_unused_nan_sentinel_is_preserved_without_accepting_weight_changes(self):
        a = torch.tensor([float('nan'), 1.])
        self.assertTrue(same_state_tensor(a, a.clone()))
        self.assertFalse(same_state_tensor(a, torch.tensor([0., 1.])))
        self.assertFalse(same_state_tensor(a, torch.tensor([float('nan'), 1.00001])))
        self.assertFalse(same_state_tensor(a, torch.tensor([1., float('nan')])))


if __name__ == '__main__':
    unittest.main()
