"""Exact local policy likelihood and real update contracts; no codec claims."""
import itertools
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from models.modules.simple_local_policy import SimpleLocalVoxelPolicy,ranking_log_probability
from tests.test_simple_route import fixture


class LocalTests(unittest.TestCase):
    def test_irrelevant_rejected_tail_is_marginalized(self):
        from models.utils.pointcloud.simple_voxel_observation import build_observation
        from models.utils.pointcloud.simple_voxel_execution import execute
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            obs=build_observation(rows,path,128,42)
            # Every candidate adds at the same vacant site: after the first,
            # all remaining positions in the random order have no effect.
            op='Add';valid=obs[op+'_dst'][0].copy()
            obs[op+'_dst'][:]=valid
            eligible=len(obs[op+'_src'])
            _,audit=execute(obs,np.zeros(51),.03,[.03,0.,0.],rank_order=np.arange(eligible))
            self.assertEqual(audit['executed_counts']['Add'],1)
            self.assertGreater(audit['rejected'],0)
            self.assertEqual(audit['ranking_prefix_length'],1)

    def test_stopped_ranking_likelihood_is_normalized(self):
        logits=torch.tensor([.7,-.3,1.1],dtype=torch.float64,requires_grad=True)
        for prefix in (1,2,3):
            values=[]
            for selected in itertools.permutations(range(3),prefix):
                remaining=[i for i in range(3) if i not in selected]
                values.append(ranking_log_probability(logits,torch.tensor(list(selected)+remaining),prefix))
            mass=torch.stack(values).exp().sum()
            self.assertAlmostEqual(float(mass),1.,places=12)
            gradient=torch.autograd.grad(mass,logits,retain_graph=True)[0]
            self.assertTrue(torch.allclose(gradient,torch.zeros_like(gradient),atol=1e-12))

    def test_local_where_updates_and_eval_uses_no_training_state(self):
        from models.utils.training.simple_policy_learning import SimplePolicyLearning
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            vars(args).update(simple_amount_mode='categorical',simple_candidate_layout='balanced_joint',
                simple_amount_bins=[0.,.01,.03],simple_amount_exploration=1e-6,
                simple_amount_exploration_floor=1e-6,simple_where_prior='native',simple_quality_features='none')
            torch.manual_seed(22)
            model=SimpleLocalVoxelPolicy(args).train();learner=SimplePolicyLearning(model,args)
            with torch.no_grad():
                model.amount_head.bias.reshape(3,3)[:,2]=100.
            xyz=torch.tensor(rows.T.copy()).float().unsqueeze(0)
            model(xyz,12345.)
            self.assertGreater(model.last_action['audit']['ranking_prefix_length'],0)
            rd=dict(reference_relative_cost=-3.,geometry_cost=0.,rd_loss=-1.,reference_relative_rd=-1.,
                known_no_edit_reference=dict(geometry=0.,rd_loss=0.),rd_reference=dict(available=True))
            mine=dict(sparsepcgc_decoded_d1_mse=.9,sparsepcgc_decoded_d2_mse=.4)
            base=dict(sparsepcgc_decoded_d1_mse=1.,sparsepcgc_decoded_d2_mse=.5)
            result=learner.update(model.last_action,rd,-1.,mine,base,'synthetic')
            self.assertGreater(result['modules']['Where']['update_l2'],0.)
            model(xyz,12345.)
            again=learner.update(model.last_action,rd,-1.,mine,base,'synthetic')
            self.assertGreater(again['replay_batch'],0)
            model.eval()
            state=torch.get_rng_state().clone()
            with torch.inference_mode():a=model(xyz,12345.);b=model(xyz,12345.)
            self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(state,torch.get_rng_state()))
            self.assertLess(sum(p.numel() for p in model.parameters()),5496)
            model.args._simple_first_success=[None]*6
            broad=model.distribution(np.zeros(32),0,100000)[0]
            self.assertAlmostEqual(float(broad.exploration[0]),1e-6,places=10)

    def test_local_weights_export_restores_architecture_without_replay(self):
        from models.utils.training.simple_policy_learning import SimplePolicyLearning
        from models.utils.training.simple_training import save_checkpoint
        from models.utils.testing.simple_inference import load_simple_model
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            vars(args).update(simple_route=True,training_route=3,cpu=True,simple_where_mode='local',
                simple_amount_mode='categorical',simple_candidate_layout='balanced_joint',
                simple_amount_bins=[0.,.001,.03],simple_amount_exploration=.15,
                simple_amount_exploration_floor=.005,simple_where_prior='native',simple_quality_features='none',
                multi_condition_training=True,conditional_design='recovered',conditional_validation_voxel_panel=[1.]*6,
                conditional_voxel_sizes=[1.],sparsepcgc_ckptdir='main.pth',sparsepcgc_ckptdir_ae='ae.pth',sparsepcgc_ckptdir_sr='sr.pth')
            model=SimpleLocalVoxelPolicy(args).eval();learner=SimplePolicyLearning(model,args)
            save_checkpoint(Path(folder)/'local.pth',model,learner,0,{},None)
            args.ckpt=str(Path(folder)/'inference_local.pth')
            payload=torch.load(args.ckpt,map_location='cpu')
            self.assertNotIn('training_state',payload)
            restored=load_simple_model(args)
            xyz=torch.tensor(rows.T.copy()).float().unsqueeze(0)
            with torch.inference_mode():self.assertTrue(torch.equal(model(xyz,12345.),restored(xyz,12345.)))


if __name__=='__main__':unittest.main()
