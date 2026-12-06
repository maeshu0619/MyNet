"""Codecを呼ばない確率・勾配・合法性・互換性の検証。"""
import copy
import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from models.route8.self_policy import SelfPolicy
from models.route8.self_v2 import Policy, paired_loss, decision
from experiments.route8.selfplay_v2.actions import proposals, features, key
from experiments.route8.selfplay.actions import apply, counts


class Tests(unittest.TestCase):
    def test_forward_migration(self):
        torch.manual_seed(11);old = SelfPolicy();m = Policy()
        missing, extra = m.load_state_dict(old.state_dict(), strict=False)
        self.assertEqual(missing, ['sparse.weight']);self.assertEqual(extra, [])
        x = [torch.randn(68), torch.randn(5, 11), torch.randn(5, 12), torch.randn(5, 41)]
        self.assertTrue(torch.equal(old(*x), m(*x, torch.randn(5, 32))))

    def test_action_units_preserve_initial_forward(self):
        torch.manual_seed(27);a = Policy();b = copy.deepcopy(a)
        inputs = [torch.randn(68), torch.randn(7, 11)*.05, torch.randn(7, 12),
                  torch.randn(7, 41), torch.randn(7, 32)]
        unit = [.07, .08, .006, .006, .009, .07, .08, .1, 1., 1., 1.]
        b.configure_action_units(unit, convert_weights=True)
        self.assertTrue(torch.allclose(a(*inputs), b(*inputs), atol=1e-6, rtol=1e-6))
        p = b.probabilities(inputs, ['Count']*7)[0]
        loss = -(p*torch.linspace(-.1, .1, 7)).sum();loss.backward()
        self.assertTrue(torch.isfinite(b.count.scorer[0].weight.grad).all())

    def test_joint_probability_gradient(self):
        m = Policy();x = [torch.zeros(68), torch.randn(5, 11), torch.zeros(5, 12), torch.randn(5, 41), torch.randn(5, 32)]
        p, rho, kl, labels, groups, pf = m.probabilities(x, ['Stop', 'Add', 'Add', 'Count', 'Count'])
        self.assertAlmostEqual(float(p.sum()), 1., places=6)
        self.assertAlmostEqual(float(rho.sum()), 1., places=6)
        r = torch.tensor([0., -.2, .1, .4, -.3]);param = m.count.scorer[0].weight
        exact = torch.autograd.grad((p*r).sum(), param, retain_graph=True)[0]
        estimate = torch.autograd.grad((p.detach()*(r-.17)*p.log()).sum(), param)[0]
        self.assertTrue(torch.allclose(exact, estimate, atol=2e-7))

    def test_uniform_kl_no_fanout_incentive(self):
        class Constant(Policy):
            def forward(self, *args):
                return self.z
        m = Constant();m.z = torch.nn.Parameter(torch.zeros(33))
        p, rho, kl, _, _, pf = m.probabilities([], ['Stop']+['FineAdd']*32)
        self.assertTrue(torch.allclose(p, rho, atol=1e-7))
        self.assertAlmostEqual(float(kl), 0., places=6)
        grad = torch.autograd.grad(kl, m.z)[0]
        self.assertLess(float(grad.abs().max()), 1e-7)

    def test_paired_estimator_full_enumeration(self):
        z = torch.tensor([.2, -.1, .1, .4, -.2, .3], dtype=torch.float64, requires_grad=True)
        root = z[:2].softmax(0);cond = [z[2:4].softmax(0), z[4:6].softmax(0)]
        reward = torch.tensor([[.1, -.3], [.4, -.1]], dtype=torch.float64)
        objective = sum(root[i]*(cond[i]*reward[i]).sum() for i in range(2))
        exact = torch.autograd.grad(-objective, z, retain_graph=True)[0];loss = 0.
        for i, j, k in itertools.product(range(2), repeat=3):
            branches = [dict(reward=float(reward[i, q]), trajectory=[dict(logp=cond[i][q].log())]) for q in (j, k)]
            probability = (root[i]*cond[i][j]*cond[i][k]).detach()
            loss = loss+probability*paired_loss(root[i].log(), branches)
        estimate = torch.autograd.grad(loss, z)[0]
        self.assertTrue(torch.allclose(exact, estimate, atol=1e-12))

    def test_independent_root_control_variate_enumeration(self):
        z = torch.tensor([.2, -.1, .1, .4, -.2, .3], dtype=torch.float64, requires_grad=True)
        root = z[:2].softmax(0);cond = [z[2:4].softmax(0), z[4:6].softmax(0)]
        reward = torch.tensor([[.1, -.3], [.4, -.1]], dtype=torch.float64)
        objective = sum(root[i]*(cond[i]*reward[i]).sum() for i in range(2))
        exact = torch.autograd.grad(-objective, z, retain_graph=True)[0];loss = 0.
        # Root2個×各Rootの独立継続2本を完全列挙する。
        for i, j, a, b, c, d in itertools.product(range(2), repeat=6):
            first = [dict(reward=float(reward[i, q]), trajectory=[dict(logp=cond[i][q].log())]) for q in (a, b)]
            second = [dict(reward=float(reward[j, q]), trajectory=[dict(logp=cond[j][q].log())]) for q in (c, d)]
            probability = (root[i]*root[j]*cond[i][a]*cond[i][b]*cond[j][c]*cond[j][d]).detach()
            value = .5*(paired_loss(root[i].log(), first, np.mean([x['reward'] for x in second]))+
                        paired_loss(root[j].log(), second, np.mean([x['reward'] for x in first])))
            loss = loss+probability*value
        self.assertTrue(torch.allclose(exact, torch.autograd.grad(loss, z)[0], atol=1e-12))

    def test_paired_prefix_estimator_two_follow_actions(self):
        z = torch.linspace(-.3, .4, 14, dtype=torch.float64, requires_grad=True)
        root = z[:2].softmax(0);first = z[2:6].reshape(2, 2).softmax(1)
        second = z[6:14].reshape(2, 2, 2).softmax(2)
        values = torch.tensor([[[.1, -.2], [.3, -.1]], [[.4, -.2], [.2, -.3]]], dtype=torch.float64)
        prefix = [[.02, -.03], [.04, -.01]]
        objective = sum(root[i]*first[i, a]*second[i, a, b]*values[i, a, b] for i, a, b in itertools.product(range(2), repeat=3))
        exact = torch.autograd.grad(-objective, z, retain_graph=True)[0];loss = 0.
        for i, a, b, c, d in itertools.product(range(2), repeat=5):
            branches = [dict(reward=float(values[i, u, v]), trajectory=[
                dict(logp=first[i, u].log(), prefix=0.),
                dict(logp=second[i, u, v].log(), prefix=prefix[i][u])]) for u, v in ((a, b), (c, d))]
            probability = (root[i]*first[i, a]*second[i, a, b]*first[i, c]*second[i, c, d]).detach()
            loss = loss+probability*paired_loss(root[i].log(), branches)
        self.assertTrue(torch.allclose(exact, torch.autograd.grad(loss, z)[0], atol=1e-12))

    def test_mutable_v2_state_is_atomic(self):
        import json
        from experiments.route8.selfplay_v2.io import replace_json
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'new_v2_state.json';replace_json(p, {'step': 1});replace_json(p, {'step': 2})
            self.assertEqual(json.loads(p.read_text()), {'step': 2})

    def test_decision_rules_distinct(self):
        p = torch.tensor([.40, .30, .30]);rho = torch.tensor([.5, .25, .25])
        groups = [torch.tensor([0]), torch.tensor([1, 2])];pf = torch.tensor([.4, .6])
        self.assertEqual(decision(p, rho, groups, pf, 'joint'), 0)
        self.assertEqual(decision(p, rho, groups, pf, 'hierarchical'), 1)
        self.assertEqual(decision(p, rho, groups, pf, 'root_hier_follow_joint', phase=0), 1)
        self.assertEqual(decision(p, rho, groups, pf, 'root_hier_follow_joint', phase=1), 0)

    def test_original_train_exact_git_match(self):
        import subprocess
        root = Path(__file__).resolve().parents[3]
        original = subprocess.check_output(['git', 'show', 'HEAD:train.py'], cwd=root)
        self.assertEqual(original, (root/'train.py').read_bytes())

    def test_invalid_not_averaged_as_formal(self):
        from experiments.route8.selfplay_v2.report import formal_summary
        base = dict(scope='test', dataset='external', method='NN', metric='d1', interpolator='akima')
        rows = [dict(base, strict_valid=True, BD_percent=-1.), dict(base, strict_valid=False, BD_percent=-99.)]
        r = formal_summary(rows)[0]
        self.assertEqual(r['formal_BD_percent'], -1.)
        self.assertEqual(r['valid_frames'], 1);self.assertEqual(r['total_frames'], 2)

    def test_sparse_geometry_origin_and_label_exclusion(self):
        from unittest.mock import patch
        from utils.bdrate.io import write_geometry
        from experiments.route8.selfplay_v2.geometry_features import observe, ground, activation
        with tempfile.TemporaryDirectory() as td:
            p = Path(td);xyz = np.array([[1, 0, 0], [2, 0, 0], [5, 4, 4]])
            write_geometry(p/'GT.ply', xyz)
            coords = np.c_[np.zeros(3, int), xyz-np.array([1, 0, 0])]
            np.savez(p/'logits.npz', coordinates=coords, logits=np.array([-.5, .1, 2.]))
            inp = dict(grid=str(p/'GT.ply'), logits=str(p/'logits.npz'), baseline={'voxel_size': 1., 'd1_psnr': 100.},
                       prune={'actual': {'streams': ['main', 'side']}})
            entry = {'origin': [0., 0., 0.]}
            with patch('experiments.route8.selfplay_v2.geometry_features.header', return_value={'origin': [1., 0., 0.]}):
                g, local = observe(inp, entry);a = local(np.array([0, 0, 0]), np.array([1, 1, 1]))
                inp['baseline']['d1_psnr'] = -10000.;h, _ = observe(inp, entry)
            self.assertTrue(np.isfinite(g).all());self.assertTrue(np.isfinite(a).all())
            self.assertTrue(np.array_equal(g, h));self.assertEqual(a[4], 1.)
            ground.cache_clear();activation.cache_clear()

    def test_legal_rotating_candidates(self):
        x = np.asarray([v for v in np.ndindex(16, 16, 16) if sum(v)%3 == 0], np.int64)
        n0, n1, n2 = counts(x);inp = dict(n0=n0, n1=n1, n2=n2)
        a = proposals(x, inp, {}, 1, limit=8);b = proposals(x, inp, {}, 2, limit=8)
        self.assertNotEqual([key(z) for z in a], [key(z) for z in b])
        for row in a+b:
            if 'remove' in row:
                y = apply(x, row);self.assertEqual(counts(y)[:2], [row['n0'], row['n1']])
                self.assertTrue(np.array_equal(y.min(0), x.min(0)))
                self.assertTrue(np.array_equal(y.max(0), x.max(0)))

    def test_existing_feature_match_and_quality_exclusion(self):
        from experiments.route8.selfplay.actions import features as old_features
        x = np.asarray([v for v in np.ndindex(12, 12, 12) if sum(v)%3 == 0], np.int64)
        n0, n1, n2 = counts(x)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'logits.npz';np.savez(path, logits=np.linspace(-2, 2, 32))
            inp = dict(context=np.zeros(68, np.float32), logits=str(path), n0=n0, n1=n1, n2=n2,
                baseline=dict(bits=1000, voxel_size=2., d1_psnr=50), prune=dict(bits=950))
            entry = dict(nearest_median=1., points=len(x), density=.1);rows = proposals(x, inp, {}, 13, limit=4)
            a = features(inp, entry, rows, x, {}, 1);old = old_features(inp, entry, rows, x, {})
            for i in range(4):
                self.assertTrue(torch.allclose(a[i], old[i], atol=1e-6))
            inp['baseline']['d1_psnr'] = -100000
            b = features(inp, entry, rows, x, {}, 1)
            self.assertTrue(all(torch.equal(v, w) for v, w in zip(a, b)))

    def test_count_state_action_cross_features(self):
        from unittest.mock import patch
        x = np.array(list(np.ndindex(8, 8, 8)), np.int64);n0, n1, n2 = counts(x)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/'logits.npz';np.savez(p, logits=np.linspace(-2, 2, 24))
            low = Path(td)/'low.npy';np.save(low, np.unique(x//4, axis=0))
            inp = dict(context=np.zeros(68, np.float32), logits=str(p), low=str(low), n0=n0, n1=n1, n2=n2,
                baseline=dict(bits=1000, voxel_size=2.), prune=dict(bits=950))
            entry = dict(nearest_median=1., points=len(x), density=.1)
            rows = proposals(x, inp, {}, 13, limit=4)
            g = np.linspace(.1, .8, 12).astype(np.float32)
            with patch('experiments.route8.selfplay_v2.geometry_features.observe',
                       return_value=(g, lambda src, dst: np.zeros(12, np.float32))):
                d = features(inp, entry, rows, x, {}, 1, mode='D')[-1]
            checked = 0
            for i, row in enumerate(rows):
                if 'src' not in row:
                    self.assertTrue(np.allclose(d[i, 18:24], g[::2]*(row['ratio0']-1)/.1))
                    self.assertTrue(np.allclose(d[i, 24:30], (1-g[1::2])*(row['ratio1']-1)/.1))
                    checked += 1
            self.assertGreater(checked, 1);self.assertTrue(torch.isfinite(d).all())

    def test_only_verified_equivalents_merge(self):
        from experiments.route8.selfplay_v2.environment import Environment
        from experiments.route8.selfplay.actions import digest
        e = Environment.__new__(Environment);e.points = np.array([[0, 0, 0]])
        rows = [dict(family='FineAdd', n0=2, n1=1, add=[[1, 0, 0]]), dict(family='FineAdd', n0=2, n1=1, add=[[0, 1, 0]])]
        e.evidence = {};self.assertEqual(len(e.merge_verified(rows)[0]), 2)
        e.evidence[digest(e.points)] = {key(a): 'observed_same_stream_and_order' for a in rows}
        self.assertEqual(len(e.merge_verified(rows)[0]), 1)

    def test_independent_branches_do_not_share_proof_updates(self):
        from experiments.route8.selfplay_v2.environment import Environment
        e = Environment.__new__(Environment)
        for k in ('points', 'current', 'inp', 'before_reward', 'invalid', 'last_operations'):
            setattr(e, k, None)
        e.policy_evidence = {};s = e.snapshot()
        e.restore(s);e.policy_evidence['branch1'] = {'action': 'proof'}
        e.restore(s);self.assertEqual(e.policy_evidence, {})
        self.assertEqual(s['policy_evidence'], {})

    def test_complete_evaluation_reuse(self):
        import json
        from utils.bdrate.io import sha256
        from experiments.route8.selfplay_v2.run import evaluate_one
        with tempfile.TemporaryDirectory() as td:
            p = Path(td);cp = p/'model.pth';cp.write_bytes(b'unchanged checkpoint')
            entry = dict(id='frame', voxels=[1., 2., 3.]);f = p/'evaluations/first/frame';f.mkdir(parents=True)
            d = dict(entry=entry, checkpoint_sha256=sha256(cp), decision_mode='joint',
                rollouts=[{'voxel': v} for v in entry['voxels']], new_Actual_encodes=4)
            (f/'completed.json').write_text(json.dumps(d))
            r = evaluate_one(p, cp, {'entry': entry}, 'second', 'joint')
            self.assertEqual(r['new_Actual_encodes'], 0)
            self.assertEqual(r['original_new_Actual_encodes'], 4)

    def test_report_controls_and_independent_integral(self):
        from experiments.route8.selfplay_v2.report import _collect
        from experiments.route8.rd import curves
        base = [dict(voxel_size=float(i+1), bits=1000*(i+1), bpp=float(i+1), d1_psnr=20.+i, d2_psnr=21.+i) for i in range(9)]
        mine = [dict(r, bits=r['bits']*.95, bpp=r['bpp']*.95) for r in base]
        methods = dict(GT=base, V2_Network=mine)
        d = dict(entry={'source': '/read_only/test.ply', 'dataset': 'synthetic', 'points': 1000}, baseline=base,
                 methods=methods, BD={name: curves(base, rows) for name, rows in methods.items()})
        bd, rd, comp, ints = [], [], [], []
        _collect(d, 'test', bd, rd, comp, ints)
        self.assertEqual(len(rd), 18)
        self.assertLess(max(r['absolute_error_percent'] for r in ints), 1e-8)

    def test_optimizer_resume_and_gradients(self):
        from experiments.route8.selfplay_v2.learning import Learner
        with tempfile.TemporaryDirectory() as td:
            p = Path(td);old = SelfPolicy();torch.save(dict(model=old.state_dict()), p/'old.pth')
            cfg = dict(seed=1, lr=1e-4, kl_beta=1e-5,
                       action_units=[.07, .08, .006, .006, .009, .07, .08, .1, 1., 1., 1.])
            a = Learner(p/'old.pth', cfg)
            x = [torch.zeros(68), torch.randn(3, 11), torch.zeros(3, 12), torch.ones(3, 41), torch.ones(3, 32)]
            probs, _, kl, _, _, _ = a.model.probabilities(x, ['Stop', 'Add', 'Count'])
            t = dict(logp=probs[1].log(), kl=kl, prefix=0.)
            branches = [dict(reward=.1, trajectory=[t]), dict(reward=-.1, trajectory=[dict(t, logp=probs[2].log())])]
            run = dict(root=dict(logp=probs[0].log(), kl=kl), branches=branches)
            rec = dict(root={'Actual_compression_percent': 0., 'reward_after': 0.}, branches=[dict(reward=.1, actions=[]), dict(reward=-.1, actions=[])])
            m = a.update([(run, rec)]);self.assertGreater(m['parameter_update_l2'], 0.)
            self.assertTrue(torch.isfinite(a.model.sparse.weight.grad).all())
            self.assertGreater(float(a.model.sparse.weight.grad.norm()), 0.)
            a.save(p/'last.pth', {});expected = torch.rand(5)
            b = Learner(p/'old.pth', cfg);b.resume(p/'last.pth')
            self.assertTrue(torch.equal(expected, torch.rand(5)))
            self.assertTrue(torch.equal(a.model.action_unit, b.model.action_unit))
            self.assertTrue(torch.equal(a.model(*x), b.model(*x)))
            self.assertEqual(a.optimizer.state_dict()['state'].keys(), b.optimizer.state_dict()['state'].keys())


if __name__ == '__main__':
    unittest.main()
