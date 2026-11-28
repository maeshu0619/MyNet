"""Exact policy contracts; synthetic teachers are not compression results."""
import itertools,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from unittest.mock import patch
from models.modules.simple_categorical_action import CategoricalVoxelAction
from models.modules.simple_conditional_policy import SimpleConditionalVoxelPolicy
from tests.test_simple_route import fixture


class CategoricalTests(unittest.TestCase):
    def test_automatic_bank_import_uses_only_matching_training_gt(self):
        import json
        from types import SimpleNamespace
        from models.utils.training.simple_rd_learning import seed_training_references
        from models.utils.training.training_rd_curves import frame_key,frame_identity
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);gt=root/'train.ply';gt.write_text('synthetic identity fixture, not a codec result')
            held=root/'evaluation.ply';held.write_text('synthetic excluded identity')
            logs=root/'logs';bank=logs/'20261123/MyNetwork_train/pretrained/sample/training_gt_rd_v1';bank.mkdir(parents=True)
            for file in (gt,held):
                (bank/(frame_key(file)+'.json')).write_text(json.dumps(dict(schema='training_GT_RD_v1',split='training',
                    frame=frame_identity(file),codec_sha256={},resolution=1023.,measurements=[])))
            before={p.name:p.read_bytes() for p in bank.glob('*.json')}
            args=SimpleNamespace(simple_training_rd_bank='auto',log_root=str(logs),
                conditional_rd_curve_root=str(root/'private'),sparsepcgc_psnr_resolution=1023.)
            output=root/'output';output.mkdir()
            with patch('models.utils.config.args._LOG_ROOT',logs):seed_training_references(args,[str(gt)],output)
            copied=list((root/'private').glob('*.json'))
            self.assertEqual(len(copied),1);self.assertEqual(copied[0].name,frame_key(gt)+'.json')
            self.assertEqual(copied[0].read_bytes(),before[copied[0].name])
            self.assertFalse(hasattr(args,'_current_input_file'))
            self.assertEqual(before,{p.name:p.read_bytes() for p in bank.glob('*.json')})

    def test_bins_follow_an_explicit_smaller_operation_cap(self):
        from models.utils.config.training_route import configure_simple_route
        with tempfile.TemporaryDirectory() as folder:
            _,_,args=fixture(folder)
            vars(args).update(simple_route=True,compress='SparsePCGC',multi_condition_training=True,
                conditional_initialization_manifest='',conditional_rd_mode='rate_aux',
                train_until_converged=False,loss_type='cd',simple_score_unit=0.,
                simple_amount_mode='categorical',simple_amount_bins=[0.,.0001,.001,.01,.03],
                simple_amount_exploration=.15,simple_amount_exploration_floor=.005,
                test_route_max_operation_ratio=.001)
            configure_simple_route(args,lambda option:option=='--test_route_max_operation_ratio')
            self.assertEqual(args.simple_amount_bins,[0.,.0001,.001])

    def test_joint_mixture_normalizes_and_has_exact_gradients(self):
        logits=torch.tensor([[[1.,-2.,.5]]*3],dtype=torch.float64,requires_grad=True)
        where=torch.zeros(1,48,dtype=torch.float64,requires_grad=True)
        dist=CategoricalVoxelAction(logits,where,torch.ones_like(where),[0.,.001,.03],.2)
        combos=torch.tensor(list(itertools.product(range(3),repeat=3)),dtype=torch.float64)
        action=torch.cat((combos,torch.zeros(27,48,dtype=torch.float64)),1)
        normal=dist.log_prob(action,torch.zeros(27,48,dtype=torch.bool))
        base=logits.log_softmax(-1).expand(27,-1,-1).gather(-1,combos.long()[:,:,None]).squeeze(-1).sum(1).exp()
        broad=.5/27+.5*(combos[:,0]==combos[:,1]).double()/9
        expected=(.8*base+.2*broad).log()
        self.assertTrue(torch.allclose(normal,expected,atol=1e-12))
        self.assertAlmostEqual(float(normal.exp().sum()),1.,places=12)
        a=torch.autograd.grad(normal.sum(),logits,retain_graph=True)[0]
        b=torch.autograd.grad(expected.sum(),logits)[0]
        self.assertTrue(torch.allclose(a,b,atol=1e-12))

    def test_shared_exploration_keeps_three_operation_combinations(self):
        logits=torch.full((80000,3,4),-100.)
        logits[:,:,0]=100.
        dist=CategoricalVoxelAction(logits,torch.zeros(80000,48),torch.ones(80000,48),[0.,.001,.01,.03],.2)
        torch.manual_seed(81);samples=dist.sample()
        observed=float((samples[:,:3]>0).all(1).float().mean())
        self.assertAlmostEqual(observed,.2*(.5*(3/4)**3+.5*(3/4)**2),delta=.004)
        self.assertGreater(observed,.05)

    def test_replay_regression_can_reopen_a_collapsed_amount(self):
        logits=torch.zeros(1,3,3,dtype=torch.float64,requires_grad=True)
        with torch.no_grad():logits[:,:,1]=-1000.
        dist=CategoricalVoxelAction(logits,torch.zeros(1,48,dtype=torch.float64),torch.ones(1,48,dtype=torch.float64),[0.,.001,.03],.15)
        action=torch.cat((torch.ones(1,3,dtype=torch.float64),torch.zeros(1,48,dtype=torch.float64)),1)
        loss=-dist.regression_log_prob(action,torch.zeros(1,48,dtype=torch.bool)).sum()
        loss.backward()
        self.assertTrue(torch.isfinite(loss));self.assertTrue((logits.grad[:,:,1]<-.99).all())
        self.assertTrue(torch.isfinite(dist.log_prob(action)).all())

    def test_native_residual_policy_updates_and_quality_features_are_frozen(self):
        from models.utils.training.simple_policy_learning import SimplePolicyLearning
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            decoded=Path(folder)/'decoded.npy';np.save(decoded,rows.astype(float)+.1)
            vars(args).update(simple_amount_mode='categorical',simple_candidate_layout='balanced_native',
                simple_amount_bins=[0.,.001,.003,.01,.03],simple_amount_exploration=.15,
                simple_amount_exploration_floor=.005,simple_where_prior='native',simple_where_transform='linear',
                simple_quality_features='decoded',_simple_gt_decoded_path=str(decoded),simple_initial_where_std=.15,simple_min_std=.03)
            torch.manual_seed(22)
            model=SimpleConditionalVoxelPolicy(args).train(); learner=SimplePolicyLearning(model,args)
            output=model(torch.tensor(rows.T.copy()).float().unsqueeze(0),12345.)
            self.assertEqual(model.where_dim,19);self.assertEqual(model.log_std.shape,(6,57))
            self.assertFalse(output.requires_grad)
            self.assertEqual(len(model.last_action['audit']['amount_probabilities']),3)
            rd=dict(reference_relative_cost=-3.,geometry_cost=0.,rd_loss=-1.,reference_relative_rd=-1.,
                known_no_edit_reference=dict(geometry=0.,rd_loss=0.),rd_reference=dict(available=True))
            mine=dict(sparsepcgc_decoded_d1_mse=.9,sparsepcgc_decoded_d2_mse=.4)
            base=dict(sparsepcgc_decoded_d1_mse=1.,sparsepcgc_decoded_d2_mse=.5)
            result=learner.update(model.last_action,rd,-1.,mine,base,'synthetic')
            self.assertGreater(result['modules']['Amount']['update_l2'],0.)
            self.assertEqual(learner.first_success[1],0)
            state=torch.zeros(32);model.args._simple_first_success=[None]*6
            a=model.distribution(state,0,100000)[0]
            self.assertAlmostEqual(float(a.exploration[0]),.15,places=6)
            model.args._simple_first_success[0]=0
            b=model.distribution(state,0,100000)[0]
            self.assertAlmostEqual(float(b.exploration[0]),.005,places=6)

    def test_signed_reservoir_retains_rare_positive_and_negative_sites(self):
        from models.utils.pointcloud.simple_candidate_sampling import signed_reservoir
        values=np.r_[np.zeros(10000),np.ones(4)*12.,np.ones(4)*-12.]
        ids=signed_reservoir(np.arange(len(values)),values,64,np.random.RandomState(21))
        self.assertEqual(len(ids),64)
        self.assertEqual(int((values[ids]>8.).sum()),4)
        self.assertEqual(int((values[ids]<-8.).sum()),4)

    def test_rd_objective_does_not_reward_rate_reduction_with_worse_matched_rate(self):
        from models.utils.training.simple_rd_learning import policy_objective
        from types import SimpleNamespace
        args=SimpleNamespace(simple_objective='matched_rd',w_com=3.,cp_lambda_geom=150.,cp_tau_geom=0.)
        before=dict(cost=-12.5,geometry_cost=0.,actual_compression_percent=-5.,rd_loss=10.,
            rd_reference=dict(available=True),known_no_edit_reference=dict(geometry=0.,rd_loss=0.,cost=0.),baseline_cost=0.)
        result=policy_objective(args,before,{},{} )
        self.assertEqual(result['cost'],30.)
        self.assertEqual(result['legacy_rate_aux_cost'],-12.5)
        self.assertEqual(before['actual_compression_percent'],-5.)
        self.assertGreater(result['reference_relative_cost'],0.)

    def test_old_checkpoint_flags_restore_gaussian_and_bins_have_separate_cli_tokens(self):
        from utils.bdrate.checkpoint_policy import policy_switches
        flags=policy_switches(dict(args=dict(training_route=3)))
        self.assertEqual(flags[flags.index('--simple_amount_mode')+1],'gaussian')
        self.assertEqual(flags[flags.index('--simple_quality_features')+1],'none')
        start=flags.index('--simple_amount_bins')+1
        self.assertEqual(float(flags[start]),0.)
        self.assertEqual(float(flags[start+1]),.00005)


if __name__=='__main__':unittest.main()
