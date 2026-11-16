"""Numerical and gradient equivalence of lossless conditional optimizations."""
import importlib.util
import json
from pathlib import Path
import tempfile
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
import torch

from models.utils.loss.exact_geometry_reference import ExactGeometryReference, integer_keys
from models.modules.compression_condition_adapter import CompressionConditionAdapter
from utils.bdrate.learned_worker import _same_sparse_coordinates
from models.utils.loss.autonomous_codec_context import _write_lossless_observation


class ExactQualityTests(unittest.TestCase):
    def test_fast_observation_container_preserves_every_array_and_dtype(self):
        values=dict(coords=np.arange(300,dtype=np.int32).reshape(-1,3),
                    probability=np.linspace(.01,.99,100),occupied=np.ones(100,dtype=np.uint8),
                    metadata=json.dumps(dict(codec='fixture')),latent=np.zeros((4,32),dtype=np.float32))
        stream=io.BytesIO();_write_lossless_observation(stream,values);stream.seek(0)
        with np.load(stream,allow_pickle=False) as data:
            self.assertEqual(set(data.files),set(values))
            for key,value in values.items():
                self.assertEqual(data[key].dtype,np.asarray(value).dtype)
                self.assertTrue(np.array_equal(data[key],value))
    def compare(self,gt,rec):
        a=cKDTree(rec).query(gt,workers=2)[0]**2
        b=cKDTree(gt).query(rec,workers=2)[0]**2
        ref=ExactGeometryReference(gt);actual=ref.measure(rec)
        self.assertEqual(actual['d1'],float(max(a.mean(),b.mean())))
        self.assertEqual(actual['chamfer'],float(a.mean()+b.mean()))
        self.assertEqual(actual['max_distance'],float(np.sqrt(max(a.max(),b.max()))))
        self.assertTrue(ref.measure(rec.copy())['quality_cache_hit'])
        return actual

    def test_coincident_points_and_duplicates_keep_original_reduction_order(self):
        rng=np.random.RandomState(4)
        gt=rng.randint(-30,30,(1000,3)).astype(float)
        rec=np.concatenate((gt[:800],gt[:20],rng.randint(-30,30,(100,3))))
        result=self.compare(gt,rec)
        self.assertLess(result['forward_queries'],len(gt))
        self.assertLess(result['reverse_queries'],len(rec))

    def test_fractional_and_out_of_range_coordinates_use_full_query(self):
        rng=np.random.RandomState(9)
        gt=rng.normal(size=(150,3));rec=rng.normal(size=(130,3))
        self.assertEqual(self.compare(gt,rec)['forward_queries'],len(gt))
        self.assertIsNone(integer_keys(gt))
        self.compare(gt+2**22,rec+2**22)

    def test_coordinate_assertion_is_exact_for_batches_duplicates_and_overflow(self):
        rng=np.random.RandomState(7)
        a=rng.randint(-100,100,(200,4)).astype(np.int32)
        b=np.concatenate((a[rng.permutation(len(a))],a[:4]))
        self.assertTrue(_same_sparse_coordinates(torch.from_numpy(a),torch.from_numpy(b)))
        b[0,1]+=1
        self.assertFalse(_same_sparse_coordinates(torch.from_numpy(a),torch.from_numpy(b)))
        self.assertTrue(_same_sparse_coordinates(torch.from_numpy(a.astype(np.int64)),torch.from_numpy(a.astype(np.int64))))


class AdapterCacheTests(unittest.TestCase):
    def setup_observation(self,folder):
        rng=np.random.RandomState(3)
        path=Path(folder)/'context.npz'
        coords=rng.randint(0,20,(160,3))
        coords=np.unique(coords,axis=0)
        p=rng.uniform(.01,.99,len(coords))
        np.savez_compressed(path,coords=coords,probability=p,occupied=(p>.5).astype(np.uint8),
            sopa_stages=json.dumps([dict(symbols=len(p),integer_cdf_nll_bits=100.)]),
            context_input_points=1000,sopa_main_bits=500,slne_actual_bits=40,
            slne_nll_bits=35.,slne_coords=rng.randint(0,40,(30,3)),
            slne_features=rng.normal(size=(30,32)).astype(np.float32))
        return path

    def test_disk_and_ram_do_not_freeze_trainable_projection(self):
        with tempfile.TemporaryDirectory() as folder:
            path=self.setup_observation(folder)
            args=SimpleNamespace(_autonomous_native_context_path=str(path),sparsepcgc_voxel_size=1.,
                sparsepcgc_scale_ae=1,sparsepcgc_scale_sr=0,structure_fixed_disk_cache_dir=folder)
            torch.manual_seed(9);model=CompressionConditionAdapter(40)
            points=torch.randint(0,40,(1,3,130)).float();features=torch.randn(1,40,130,requires_grad=True)
            cold=model(features,points,args);cold.square().sum().backward()
            grads=[p.grad.clone() for p in model.parameters()]
            model.zero_grad();features.grad=None
            warm=model(features,points,args);warm.square().sum().backward()
            self.assertTrue(model.last_correspondence_cache_hit)
            self.assertTrue(torch.equal(cold,warm))
            self.assertTrue(all(torch.equal(a,p.grad) for a,p in zip(grads,model.parameters())))
            another=CompressionConditionAdapter(40);another.load_state_dict(model.state_dict())
            self.assertTrue(torch.equal(another(features,points,args),cold))
            self.assertTrue(another.last_correspondence_cache_hit)
            with torch.no_grad():another.projection[0].weight.add_(.1)
            self.assertFalse(torch.equal(another(features,points,args),cold))
            another(features,points.flip(-1),args)
            self.assertFalse(another.last_correspondence_cache_hit)


class PolicyCaptureTests(unittest.TestCase):
    def test_restricted_temporary_backward_keeps_snapshot_and_final_update(self):
        from models.utils.training.train_runtime import capture_joint_policy_gradients
        from torch.utils.checkpoint import checkpoint
        outcomes=[]
        for conditional in (False, True):
            torch.manual_seed(5)
            model=torch.nn.Module()
            model.upstream=torch.nn.Linear(3,4)
            model.head=torch.nn.Linear(4,2)
            model.args=SimpleNamespace(multi_condition_training=conditional)
            features=model.upstream(torch.arange(9,dtype=torch.float32).reshape(3,3))
            decision=checkpoint(model.head,features,use_reentrant=False)
            decision.retain_grad()
            model.actuator=SimpleNamespace(_den6_online_operation_decision_tensors={'Add':{'decision':decision}})
            policy=decision.square().sum()
            with patch('models.utils.training.train_runtime.joint_policy_parameters',return_value=list(model.head.parameters())):
                snapshot=capture_joint_policy_gradients(policy,model)
            captured=[g.clone() for _,g in snapshot]
            decisions=[g.clone() for _,g in model.actuator._den6_policy_decision_grad_snapshot]
            self.assertTrue(all(p.grad is None for p in model.parameters()))
            # The regular full objective still updates both feature and head.
            (policy+features.sin().sum()).backward()
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            optimizer.step()
            outcomes.append((captured,decisions,[p.detach().clone() for p in model.parameters()]))
        for before,after in zip(outcomes[0],outcomes[1]):
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,after)))


if __name__=='__main__':unittest.main()
