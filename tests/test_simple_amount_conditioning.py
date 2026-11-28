"""Amount-conditioned likelihood contracts; synthetic costs are not codec data."""
import tempfile
import unittest
import numpy as np
import torch

from models.modules.simple_categorical_action import CategoricalVoxelAction
from models.modules.simple_conditional_policy import SimpleConditionalVoxelPolicy
from tests.test_simple_route import fixture


def settings(args,conditioned):
    vars(args).update(simple_amount_mode='categorical',simple_amount_conditioned_where=conditioned,
        simple_candidate_layout='balanced_native',simple_quality_features='none',
        simple_amount_bins=[0.,.01,.03],simple_amount_exploration=1e-6,
        simple_amount_exploration_floor=1e-6,simple_where_transform='linear',simple_where_prior='native')


class AmountConditioningTests(unittest.TestCase):
    def test_conditioned_weights_export_restores_adapter_without_training_state(self):
        from pathlib import Path
        from models.utils.training.simple_policy_learning import SimplePolicyLearning
        from models.utils.training.simple_training import save_checkpoint
        from models.utils.testing.simple_inference import load_simple_model
        with tempfile.TemporaryDirectory() as folder:
            rows,_,args=fixture(folder);settings(args,True)
            vars(args).update(simple_route=True,training_route=3,cpu=True,simple_where_mode='coefficients',
                multi_condition_training=True,conditional_design='recovered',conditional_validation_voxel_panel=[1.]*6,
                conditional_voxel_sizes=[1.],sparsepcgc_ckptdir='main.pth',sparsepcgc_ckptdir_ae='ae.pth',sparsepcgc_ckptdir_sr='sr.pth')
            model=SimpleConditionalVoxelPolicy(args).eval();learner=SimplePolicyLearning(model,args)
            with torch.no_grad():model.where_head.amount_adapter.weight.fill_(.0123)
            save_checkpoint(Path(folder)/'conditioned.pth',model,learner,0,{},None)
            args.ckpt=str(Path(folder)/'inference_conditioned.pth')
            payload=torch.load(args.ckpt,map_location='cpu')
            self.assertNotIn('training_state',payload)
            self.assertTrue(payload['args']['simple_amount_conditioned_where'])
            restored=load_simple_model(args)
            xyz=torch.tensor(rows.T.copy()).float().unsqueeze(0)
            with torch.inference_mode():self.assertTrue(torch.equal(model(xyz,12345.),restored(xyz,12345.)))

    def test_zero_adapter_preserves_weights_rng_and_initial_actions(self):
        with tempfile.TemporaryDirectory() as folder:
            rows,_,args=fixture(folder);models=[];states=[]
            for conditioned in (False,True):
                settings(args,conditioned);torch.manual_seed(99)
                models.append(SimpleConditionalVoxelPolicy(args));states.append(torch.get_rng_state())
            self.assertTrue(torch.equal(*states))
            old,new=[model.state_dict() for model in models]
            for name,value in old.items():self.assertTrue(torch.equal(value,new[name]),name)
            self.assertEqual(int(new['where_head.amount_adapter.weight'].count_nonzero()),0)
            outputs=[];latents=[]
            xyz=torch.tensor(rows.T.copy()).float().unsqueeze(0)
            for model in models:
                torch.manual_seed(45);outputs.append(model(xyz,12345.));latents.append(model.last_action['latent'])
            self.assertTrue(torch.equal(*latents));self.assertTrue(torch.equal(*outputs))

    def test_conditional_log_density_matches_explicit_joint_density(self):
        logits=torch.zeros(1,3,3,dtype=torch.float64,requires_grad=True)
        adapter=torch.ones(2,3,dtype=torch.float64,requires_grad=True)
        def location(indices):return indices.double()@adapter.T
        distribution=CategoricalVoxelAction(logits,torch.zeros(1,2,dtype=torch.float64),
            torch.ones(1,2,dtype=torch.float64),[0.,.01,.03],.15,location)
        action=torch.tensor([[0.,1.,2.,.3,-.2]],dtype=torch.float64)
        observed=distribution.log_prob(action)
        expected=distribution._amount_log_prob(action,True)+torch.distributions.Normal(location(action[:,:3].long()),1.).log_prob(action[:,3:]).sum(1)
        self.assertTrue(torch.allclose(observed,expected,atol=1e-12))
        a=torch.autograd.grad(observed.sum(),(logits,adapter),retain_graph=True)
        b=torch.autograd.grad(expected.sum(),(logits,adapter))
        for left,right in zip(a,b):self.assertTrue(torch.allclose(left,right,atol=1e-12))

    def test_actual_score_updates_conditional_adapter_and_eval_is_deterministic(self):
        from models.utils.training.simple_policy_learning import SimplePolicyLearning
        with tempfile.TemporaryDirectory() as folder:
            rows,_,args=fixture(folder);settings(args,True)
            torch.manual_seed(33);model=SimpleConditionalVoxelPolicy(args)
            with torch.no_grad():model.amount_head.bias.reshape(3,3)[:,2]=100.
            learner=SimplePolicyLearning(model,args);xyz=torch.tensor(rows.T.copy()).float().unsqueeze(0)
            before=model.where_head.amount_adapter.weight.detach().clone();model(xyz,12345.)
            rd=dict(reference_relative_cost=-3.,geometry_cost=0.,rd_loss=-1.,reference_relative_rd=-1.,
                known_no_edit_reference=dict(geometry=0.,rd_loss=0.),rd_reference=dict(available=True))
            stats=dict(sparsepcgc_decoded_d1_mse=1.,sparsepcgc_decoded_d2_mse=1.)
            learner.update(model.last_action,rd,-1.,stats,stats,'synthetic')
            self.assertFalse(torch.equal(before,model.where_head.amount_adapter.weight))
            model.eval();rng=torch.get_rng_state().clone()
            with torch.inference_mode():a=model(xyz,12345.);b=model(xyz,12345.)
            self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(rng,torch.get_rng_state()))


if __name__=='__main__':unittest.main()
