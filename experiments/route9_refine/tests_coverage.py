import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from .coverage import LocalCoverage, count_candidates, dispersed_prune, distribution
from .learning import follow_advantage
from .rollout import follow_objective


class CoverageTests(unittest.TestCase):
    def test_joint_removal_does_not_count_deleted_neighbours_as_backups(self):
        grid = np.asarray([[3, 1, 1], [4, 1, 1], [11, 1, 1]])
        coverage = LocalCoverage(grid)
        state = SimpleNamespace(occupied={(0, 0, 0), (1, 0, 0), (2, 0, 0)})
        single = dict(removed=[[0, 0, 0]], ratio0=1., ratio1=1.)
        bundle = dict(single, removed=[[0, 0, 0], [1, 0, 0]])
        self.assertGreater(coverage.features(state, bundle)[4], coverage.features(state, single)[4])

    def test_amount_changes_the_where_distribution_and_joint_is_normalized(self):
        rows = [dict(family='Stop'), *[dict(family='Prune', scope=s) for s in (1, 1, 4, 4)]]
        scores = torch.tensor([0., 3., -3., -3., 3.], requires_grad=True)
        names, family, amounts, leaves = distribution(scores, rows, dict(temperature=1., epsilon=.1))
        p = names.index('Prune')
        self.assertEqual(int(leaves[p][0][1].probs.argmax()), 0)
        self.assertEqual(int(leaves[p][1][1].probs.argmax()), 1)
        probabilities = [family.probs[i]*amounts[i].probs[j]*w.probs
                         for i, groups in enumerate(leaves) for j, (_, w) in enumerate(groups)]
        self.assertAlmostEqual(float(torch.cat(probabilities).sum()), 1., places=6)
        (-probabilities[-1][1].log()).backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertGreater(float(scores.grad.norm()), 0)

    def test_follow_pareto_compares_both_metrics_to_executed_root(self):
        def info(d1,d2):
            return {'metrics':dict(d1=dict(log_rate_cost=d1),d2=dict(log_rate_cost=d2))}
        cfg = dict(follow_reward='relative_pareto')
        self.assertAlmostEqual(follow_objective(info(-.05,-.02),info(-.01,-.03),cfg),-.01)
        self.assertEqual(follow_objective(info(-.01,-.03),info(-.01,-.03),cfg),0.)

    def test_small_count_moves_include_coordinated_adjustment(self):
        state = SimpleNamespace(n0=4000, n1=1200, n2=300,
                                env=SimpleNamespace(initial=dict(n0=4000,n1=1200)))
        large = dict(n0=4000,n1=1128,ratio0=1.,ratio1=.94)
        state.count_rows = lambda: [large]
        self.assertEqual(count_candidates(state, {}), [large])
        moves = count_candidates(state, {'small_count_moves':True})
        self.assertIn((3980,1194), {(a['n0'],a['n1']) for a in moves})
        self.assertTrue(all(max(abs(a['ratio0']-1),abs(a['ratio1']-1))<=.02001 for a in moves))

    def test_dispersed_prune_preserves_bounds_and_charges_real_x0_edits(self):
        from experiments.route8.selfplay.actions import apply
        from experiments.route9.geometry import SparseState
        from experiments.route9.tests import fixture

        with TemporaryDirectory() as folder:
            env = fixture(Path(folder))
            state = SparseState(env, 128)
            rows = dispersed_prune(state, LocalCoverage(env.points), [4])
            self.assertTrue(rows)
            for action in rows:
                edited = apply(env.points, action)
                self.assertEqual(action['cost'], len(env.points)-len(edited))
                self.assertLessEqual(action['cost'], 128)
                self.assertEqual(action['delta2'],-4)
                self.assertTrue(np.array_equal(edited.min(0),env.points.min(0)))
                self.assertTrue(np.array_equal(edited.max(0),env.points.max(0)))

    def test_stratified_policy_gradient_matches_full_action_expectation(self):
        logits = torch.tensor([.6,.2,-.4,.1], dtype=torch.float64, requires_grad=True)
        p = logits.softmax(0)
        rewards = torch.tensor([.02,-.05,.001,.09], dtype=torch.float64)
        reference = .007
        expected = torch.autograd.grad(-sum(p*rewards), logits, retain_graph=True)[0]
        estimate = logits.sum()*0
        for ids in ([0,2],[1,3]):
            mass = float(p[ids].detach().sum())
            for i in ids:
                probability_given_stratum = float(p[i].detach())/mass
                coefficient = follow_advantage([],rewards,i,dict(stratum_mass=mass),reference,True)
                estimate = estimate-probability_given_stratum*coefficient*p[i].log()
        actual = torch.autograd.grad(estimate,logits)[0]
        self.assertTrue(torch.allclose(actual,expected,atol=1e-12))
