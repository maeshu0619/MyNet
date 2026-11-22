"""Synthetic contracts and gradient tests, not measured codec-performance claims."""
import argparse
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from models.utils.config.training_route import parse_training_route, normalize_training_route
from models.modules.simple_conditional_policy import SimpleConditionalVoxelPolicy, ACTION_DIM
from models.utils.pointcloud.simple_voxel_observation import build_observation, state_features
from models.utils.pointcloud.simple_voxel_execution import execute
from models.utils.pointcloud.autonomous_context_proposals import canonical_voxel_sha


def fixture(folder):
    rows = np.asarray(list(np.ndindex(8, 8, 8)), dtype=np.int64)
    rows = rows[~((rows>=2)&(rows<4)).all(1)]
    cells = np.asarray(list(np.ndindex(5, 5, 5)), dtype=np.int64)
    keys = {tuple(p) for p in rows//2}
    occupied = np.asarray([tuple(p) in keys for p in cells])
    path = Path(folder)/'native.npz'
    np.savez(path, coords=cells, occupied=occupied, probability=np.linspace(.05, .95, len(cells)),
        slne_summary=np.asarray([.1, -.2, .3]),
        metadata=json.dumps(dict(input_voxel_sha256=canonical_voxel_sha(rows), scale=2)))
    args = SimpleNamespace(simple_hidden_dim=32, simple_cache_dir=str(Path(folder)/'cache'),
        simple_candidate_limit=128, simple_cache_memory_mb=8, seed=42,
        simple_initial_where_std=.75, simple_initial_amount_std=1.25, simple_min_std=.15,
        simple_broad_updates=128, simple_refine_updates=1024, test_route_max_operation_ratio=.03,
        sparsepcgc_voxel_size=1., sparsepcgc_scale_ae=0, sparsepcgc_scale_sr=1,
        _autonomous_native_context_path=str(path), simple_actor_lr=.001, simple_critic_lr=.001,
        simple_replay_weight=.1, simple_replay_per_condition=16, simple_replay_batch=6,
        w_com=3., cp_lambda_geom=150., cp_tau_geom=0., conditional_rd_aux_weight=.25)
    return rows, path, args


class SimpleRouteTests(unittest.TestCase):
    def test_original_geometry_cache_is_lossless_and_invalidates_changed_source(self):
        from models.utils.cache.original_geometry_cache import OriginalGeometryCache
        from models.utils.data.dataset import load_ply
        with tempfile.TemporaryDirectory() as folder:
            source=Path(folder)/'raw.ply'
            header='ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nend_header\n'
            source.write_text(header+'1.25 2 3\n1.25 2 3\n4 5.5 6\n')
            cache=OriginalGeometryCache(Path(folder)/'cache')
            original=load_ply(str(source),return_color=False)
            self.assertTrue(np.array_equal(original,cache.get(source)))
            cached=cache.get(source)
            self.assertIsInstance(cached,np.memmap)
            self.assertTrue(np.array_equal(original,cached))
            self.assertEqual(len(cached),3)  # duplicates are retained
            source.write_text(header+'2.25 2 3\n2.25 2 3\n4 5.5 6\n')
            self.assertFalse(np.array_equal(original,cache.get(source)))

    def test_route_numbers_and_legacy_boolean_spellings(self):
        for value, expected in [(False,1), (True,2), ('False',1), ('True',2), ('1',1), ('2',2), ('3',3)]:
            self.assertEqual(parse_training_route(value), expected)
            a=normalize_training_route(SimpleNamespace(test_route=value))
            self.assertEqual(a.training_route, expected)
            self.assertEqual(a.test_route, expected!=1)
            self.assertEqual(a.simple_route, expected==3)
        with self.assertRaises(argparse.ArgumentTypeError):
            parse_training_route('4')

    def test_observations_preserve_full_cloud_and_feature_contract(self):
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            obs=build_observation(rows,path,args.simple_candidate_limit,args.seed)
            self.assertTrue(np.array_equal(obs['rows'],rows))
            state,c=state_features(obs,args,12345.)
            self.assertEqual(state.shape,(32,));self.assertEqual(c,1)
            self.assertTrue(np.isfinite(state).all())
            for op in ('Add','Prune','Adjust'):
                self.assertEqual(obs[op+'_features'].shape[1],16)
                self.assertTrue(np.isfinite(obs[op+'_features']).all())

    def test_joint_execution_budget_legality_and_group_accounting(self):
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            obs=build_observation(rows,path,128,42)
            for seed in range(5):
                latent=np.random.RandomState(seed).normal(size=ACTION_DIM)
                final,audit=execute(obs,latent,.03)
                self.assertEqual(len(final),len(np.unique(final,axis=0)))
                self.assertTrue((final.min(0)==rows.min(0)).all())
                self.assertTrue((final.max(0)==rows.max(0)).all())
                used=audit['executed_counts']
                self.assertEqual(len(final),len(rows)+used['Add']-used['Prune'])
                for op in used:
                    self.assertLessEqual(used[op],audit['requested_counts'][op])
            latent=np.zeros(ACTION_DIM);latent[:3]=[-100,10,-100]
            latent[3+16+13]=5.  # Select group Prune before individual Prune.
            final,audit=execute(obs,latent,.1)
            self.assertEqual(len(rows)-len(final),audit['executed_counts']['Prune'])
            self.assertGreater(audit['executed_counts']['Prune'],1)

    def test_eval_is_deterministic_and_does_not_use_replay_or_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            model=SimpleConditionalVoxelPolicy(args).eval()
            xyz=torch.tensor(rows.T.copy(),dtype=torch.float32).unsqueeze(0)
            rng=torch.get_rng_state().clone()
            first=model(xyz,12345.);second=model(xyz,12345.)
            self.assertTrue(torch.equal(first,second))
            self.assertTrue(torch.equal(rng,torch.get_rng_state()))
            self.assertFalse(first.requires_grad)
            self.assertFalse(hasattr(model,'encoder'))
            self.assertFalse(hasattr(model,'actuator'))
            self.assertFalse(hasattr(model,'replay'))
            self.assertLess(sum(p.numel() for p in model.parameters()),10000)

    def test_actual_score_reaches_amount_where_and_shared_encoder(self):
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            torch.manual_seed(9)
            model=SimpleConditionalVoxelPolicy(args).train()
            model(torch.tensor(rows.T.copy(),dtype=torch.float32).unsqueeze(0),12345.)
            (-5.*model.last_action['log_prob']).backward()
            for prefix in ('amount_head.','where_head.','state_encoder.','condition_offset.','log_std'):
                norm=sum(float(p.grad.square().sum()) for n,p in model.named_parameters() if n.startswith(prefix) and p.grad is not None)
                self.assertGreater(norm,0.,prefix)

    def test_zero_amount_marginalizes_where_without_blocking_amount_credit(self):
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            model=SimpleConditionalVoxelPolicy(args).train()
            with torch.no_grad():model.amount_head.bias.fill_(-100.)
            xyz=torch.tensor(rows.T.copy(),dtype=torch.float32).unsqueeze(0)
            final=model(xyz,12345.)
            self.assertTrue(torch.equal(final,xyz))
            model.last_action['log_prob'].backward()
            self.assertEqual(float(model.where_head.weight.grad.abs().sum()),0.)
            self.assertGreater(float(model.amount_head.weight.grad.abs().sum()),0.)

    def test_training_update_and_optimizer_restore(self):
        from models.utils.training.simple_policy_learning import SimplePolicyLearning
        with tempfile.TemporaryDirectory() as folder:
            rows,path,args=fixture(folder)
            model=SimpleConditionalVoxelPolicy(args).train()
            learner=SimplePolicyLearning(model,args)
            model(torch.tensor(rows.T.copy(),dtype=torch.float32).unsqueeze(0),12345.)
            # Synthetic complete-plan teacher, not a measured compression result.
            rd=dict(reference_relative_cost=-8., geometry_cost=1., rd_loss=0., reference_relative_rd=0.,
                known_no_edit_reference=dict(geometry=0.,rd_loss=0.), rd_reference=dict(available=False))
            mine=dict(sparsepcgc_decoded_d1_mse=.9,sparsepcgc_decoded_d2_mse=.4)
            baseline=dict(sparsepcgc_decoded_d1_mse=1.,sparsepcgc_decoded_d2_mse=.5)
            result=learner.update(model.last_action,rd,-3.,mine,baseline,'synthetic.ply')
            for role in ('Where','Amount','Shared','Condition','Exploration'):
                self.assertGreater(result['modules'][role]['update_l2'],0.)
            self.assertEqual(learner.updates,[0,1,0,0,0,0])
            clone=SimpleConditionalVoxelPolicy(args)
            clone.load_state_dict(model.state_dict(),strict=True)
            restored=SimplePolicyLearning(clone,args)
            restored.load_state_dict(learner.state_dict())
            self.assertEqual(restored.updates,learner.updates)
            self.assertEqual(len(restored.replay[1]),1)

    def test_published_comparison_frames_are_reserved(self):
        from models.utils.training.simple_training import reserved_evaluation_frame
        for file in ('longdress/longdress_vox10_1300.ply','loot/loot_vox10_1200.ply',
                     'redandblack/redandblack_vox10_1550.ply','soldier/soldier_vox10_0690.ply'):
            self.assertTrue(reserved_evaluation_frame(file))
        self.assertFalse(reserved_evaluation_frame('longdress/longdress_vox10_1051.ply'))

    def test_checkpoint_flags_preserve_route3_and_policy_identity(self):
        from utils.bdrate.checkpoint_policy import policy_switches
        flags=policy_switches(dict(args=dict(training_route=3, multi_condition_training=True,seed=7,simple_hidden_dim=32)))
        self.assertEqual(flags[:2],['--test_route','3'])
        self.assertIn('--seed',flags)


if __name__=='__main__':
    unittest.main()
