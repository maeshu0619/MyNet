"""Joint likelihood gradients must hold sampled conditioning actions fixed."""
import unittest
import numpy as np
import torch
from models.utils.training.joint_voxel_policy import sampled_operation_order_logits


class ConditionalCreditTests(unittest.TestCase):
    def test_inactive_operation_positions_are_exactly_marginalized(self):
        from itertools import permutations
        from models.utils.training.joint_voxel_policy import where_prefix_log_prob
        scores=torch.tensor([.3,-.6,.8],dtype=torch.double,requires_grad=True)
        # Operation 1 has zero budget. Sum full-order probabilities for every
        # way it can be interleaved with active order 0 before 2.
        mass=sum(where_prefix_log_prob(scores,torch.tensor(p),3,1.,True,1.).exp()
                 for p in permutations(range(3)) if p.index(0)<p.index(2))
        marginal=where_prefix_log_prob(scores,torch.tensor([0,2]),2,1.,True,1.).exp()
        self.assertTrue(torch.allclose(mass,marginal,atol=1e-12))
        self.assertEqual(float(torch.autograd.grad(marginal,scores)[0][1]),0.)

    def test_zero_amount_marginalizes_where_and_preserves_global_random_state(self):
        import tempfile
        from models.modules.budgeted_joint_actor import BudgetedJointActor
        from tests.test_conditional_joint_learning import fixture
        with tempfile.TemporaryDirectory() as folder:
            rows,coords,args=fixture(folder)
            actor=BudgetedJointActor().train()
            pools={o:[] for o in ('Add','Prune','Adjust')}
            logits={o:torch.empty(0,requires_grad=True) for o in pools}
            rng=torch.get_rng_state().clone()
            final,counts,lp,entropy,primitives,audit=actor.propose(coords.float(),pools,logits,
                dict.fromkeys(pools,0),args,lambda a,x:np.zeros(len(x)))
            self.assertTrue(torch.equal(final,coords.float()))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertEqual(sum(counts.values()),0)
            self.assertFalse(lp.requires_grad)
            self.assertEqual(float(entropy),0.)
            self.assertTrue(audit['zero_budget_marginalized'])

    def test_context_is_numerically_identical_and_has_no_latent_path(self):
        latent=torch.tensor([-.2,.4,.7],requires_grad=True)
        shares=latent.exp()/latent.exp().sum()
        before=shares.clamp_min(1e-8).log()
        after=sampled_operation_order_logits(shares)
        self.assertTrue(torch.equal(before,after))
        self.assertFalse(after.requires_grad)
        arbitration=torch.nn.Parameter(torch.tensor([.1,-.3,.2]))
        torch.log_softmax(arbitration+after,0)[0].backward()
        self.assertIsNone(latent.grad)
        self.assertGreater(arbitration.grad.norm(),0.)

    def test_correct_joint_score_matches_finite_difference_and_bad_path_can_reverse_it(self):
        # Analytic fixture, NOT an Actual codec measurement. Integrate both
        # conditional discrete actions and the Normal by Gauss-Hermite.
        nodes,weights=np.polynomial.hermite.hermgauss(64)
        z=torch.tensor(nodes,dtype=torch.double)
        weights=torch.tensor(weights/np.sqrt(np.pi),dtype=torch.double)
        sigma=.8
        def expectation(mu):
            y=mu+np.sqrt(2)*sigma*z
            return float((weights*(2*y.sigmoid()-.5*y)).sum())
        eps=1e-5;finite=(expectation(.2+eps)-expectation(.2-eps))/(2*eps)
        estimates=[]
        for detach in (True,False):
            mu=torch.tensor(.2,dtype=torch.double,requires_grad=True)
            y=mu+np.sqrt(2)*sigma*z
            context=y.detach() if detach else y
            lp=torch.distributions.Normal(mu,sigma).log_prob(y.detach())
            probability=y.detach().sigmoid()
            expected_score=mu*0
            for action in (0.,1.):
                cost=2*action-.5*y.detach()
                conditional_lp=action*torch.nn.functional.logsigmoid(context)+(1-action)*torch.nn.functional.logsigmoid(-context)
                mass=probability if action else 1-probability
                expected_score=expected_score+(weights*mass*cost*(lp+conditional_lp)).sum()
            estimates.append(float(torch.autograd.grad(expected_score,mu)[0]))
        self.assertAlmostEqual(estimates[0],finite,places=8)
        self.assertLess(estimates[0]*estimates[1],0.)


if __name__=='__main__':unittest.main()
