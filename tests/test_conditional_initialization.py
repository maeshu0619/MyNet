"""Initialization changes learnable parameters, never hard forward actions."""
import json
import hashlib
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
from torch import nn

from models.utils.training.conditional_initialization import load_manifest, initialize_policy, anneal_controls
from models.utils.training.compression_conditions import SPARSE_CONDITIONS
from models.utils.training.conditional_progress import ConditionalProgress
from models.utils.training.joint_voxel_policy import sample_joint_amounts


def payload():
    return dict(schema='conditional_policy_initialization_v1',training_only=True,dataset='8i',
        codec_checkpoint_sha256={},conditions=[dict(ae=a,sr=s,voxel_size=1.,native_weight=1.,
            ratios=dict(Add=.002,Prune=.003,Adjust=.002)) for a,s in SPARSE_CONDITIONS])


class InitializationTests(unittest.TestCase):
    def test_only_matching_inactive_conditional_sentinel_is_accepted(self):
        from utils.bdrate.checkpoint_policy import checkpoint_tensor_matches
        nan=torch.tensor(float('nan'));finite=torch.tensor(1.)
        self.assertTrue(checkpoint_tensor_matches('single_plan_shadow_balance_scale',nan,nan,True))
        self.assertFalse(checkpoint_tensor_matches('single_plan_shadow_balance_scale',nan,nan,False))
        self.assertFalse(checkpoint_tensor_matches('actor.weight',nan,nan,True))
        self.assertFalse(checkpoint_tensor_matches('single_plan_shadow_balance_scale',nan,finite,True))

    def test_false_and_inference_do_not_read_manifest(self):
        for multi,mode in ((False,'train'),(True,'test')):
            args=SimpleNamespace(multi_condition_training=multi,trainORtest=mode,
                                 conditional_initialization_manifest='/missing/file.json')
            self.assertIsNone(load_manifest(args))

    def test_manifest_requires_complete_training_conditions_and_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'manifest.json';p=payload();path.write_text(json.dumps(p))
            args=SimpleNamespace(multi_condition_training=True,trainORtest='train',
                conditional_initialization_manifest=str(path),dataname='8i',test_route_max_operation_ratio=.03)
            weights=Path(folder)/'weights';weights.write_bytes(b'fixture checkpoint identity')
            names=('sparsepcgc_ckptdir','sparsepcgc_ckptdir_ae','sparsepcgc_ckptdir_sr')
            for name in names:setattr(args,name,str(weights))
            p['codec_checkpoint_sha256']={name:hashlib.sha256(weights.read_bytes()).hexdigest() for name in names}
            path.write_text(json.dumps(p))
            self.assertEqual(len(load_manifest(args)['conditions']),6)
            p['conditions'].pop();path.write_text(json.dumps(p))
            with self.assertRaises(ValueError):load_manifest(args)
            p=payload();p['dataset']='MVUB';path.write_text(json.dumps(p))
            with self.assertRaises(ValueError):load_manifest(args)

    def test_seeded_amount_has_full_support_and_updates_away_from_initialization(self):
        actor=nn.Sequential(nn.Linear(1,1))
        actor.register_parameter('exploration_log_scales',nn.Parameter(torch.zeros(5)))
        actuator=nn.Module();actuator.den6_candidate_actor=actor
        actuator.algorithmic_amount_selector_head=nn.Sequential(nn.Linear(1,5))
        actuator.conditional_where_adapter=nn.ParameterList([nn.Parameter(torch.zeros(6)) for _ in range(6)])
        actuator.conditional_amount_adapter=nn.ParameterList([nn.Parameter(torch.zeros(18)) for _ in range(6)])
        args=SimpleNamespace(multi_condition_training=True,_conditional_initialization_data=payload(),
            sparsepcgc_algorithmic_amount_bin_values=[.001,.002,.003,.005])
        initialize_policy(actuator,args)
        bins=torch.tensor([0.,.001,.002,.003,.005]);means={k:torch.tensor(0.) for k in ('Add','Prune','Adjust')}
        logits=actuator.conditional_amount_adapter[0][:15].reshape(3,5)
        sampled=sample_joint_amounts(logits,means,torch.zeros(3),bins,.03,1.,False)
        self.assertAlmostEqual(float(sampled['ratios']['Add']),.002,places=6)
        self.assertTrue(bool((logits.softmax(-1)>0).all()))
        before=logits.detach().clone()
        # A lower measured cost for another bin must move the ordinary logits.
        objective=-logits.log_softmax(-1)[:,4].sum();objective.backward()
        torch.optim.SGD(actuator.parameters(),lr=.2).step()
        self.assertFalse(torch.equal(before,logits))

    def test_annealing_uses_condition_updates_and_retains_learned_gradient(self):
        tracker=ConditionalProgress()
        args=SimpleNamespace(multi_condition_training=True,conditional_anneal_exploration=True,
            conditional_design='recovered',conditional_voxel_sizes=[1.],
            sparsepcgc_scale_ae=0,sparsepcgc_scale_sr=2,sparsepcgc_voxel_size=1.,
            conditional_broad_observations=2,conditional_refine_observations=4,_conditional_progress=tracker)
        actor=nn.Linear(1,1);controls={k:torch.tensor(v,requires_grad=True) for k,v in
            dict(native_std=1.,where_temperature=1.,amount_temperature=1.,fine_std=.3,uniform_fraction=.1).items()}
        early=anneal_controls(controls,actor,args)
        tracker.triple_updates={(0,2,1.):6}
        late=anneal_controls(controls,actor,args)
        for k in controls:self.assertLess(float(late[k]),float(early[k]))
        sum(late.values()).backward()
        self.assertTrue(all(v.grad is not None and v.grad>0 for v in controls.values()))
        actor.eval();self.assertIs(anneal_controls(controls,actor,args),controls)


if __name__=='__main__':unittest.main()
