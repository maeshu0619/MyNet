"""Exact topology, batch/feature alignment and autograd; no compression claims."""
import argparse
import unittest
from types import SimpleNamespace

import torch

from models.modules.hierarchical_sparse_encoder import HierarchicalSparseEncoder
from models.utils.config.training_route import parse_training_route, normalize_training_route, route5_requested
from models.utils.pointcloud.hierarchical_occupancy import (
    build_hierarchy, coordinate_lookup, mean_pool, native_features, NativeSOPAContext,
    load_native_context,
)
from models.utils.training.route5_phase1 import dry_run


class Route5Tests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(7)

    def test_aliases_and_explicit_route_dispatch(self):
        for value,expected in [(True,2),(False,1),('True',2),('False',1),('0',1),('1',1),('2',2),('3',3),('4',4),('5',5)]:
            a=normalize_training_route(SimpleNamespace(test_route=value))
            self.assertEqual(a.training_route,expected)
            self.assertEqual(a.test_route,expected in (2,3))
        self.assertTrue(route5_requested(['--test_route=5']))
        self.assertFalse(route5_requested(['--test_route','5','--test_route','1']))
        self.assertFalse(route5_requested([]))
        with self.assertRaises(argparse.ArgumentTypeError):parse_training_route('6')

    def test_exact_floor_batch_parents_slots_and_masks(self):
        x=torch.tensor([[7,1,0,0],[3,-1,-1,-1],[7,0,0,0],[3,-2,-1,-1],[7,1,0,0],[3,4,1,0]])
        h=build_hierarchy(x,max_level=4)
        for l,level in enumerate(h.levels):
            truth=sorted(set((b,a//2**l,c//2**l,d//2**l)for b,a,c,d in x.tolist()))
            self.assertEqual(level.coordinates.tolist(),[list(p)for p in truth])
            self.assertEqual(h.counts[:,l].tolist(),[sum(p[0]==b for p in truth)for b in h.batch_ids.tolist()])
            if l<4:
                parent=h.levels[l+1]; expected={tuple(p):0 for p in parent.coordinates.tolist()}
                for i,p in enumerate(level.coordinates.tolist()):
                    key=(p[0],p[1]//2,p[2]//2,p[3]//2);slot=4*(p[1]%2)+2*(p[2]%2)+p[3]%2
                    self.assertEqual(parent.coordinates[level.parent_index[i]].tolist(),list(key))
                    self.assertEqual(level.child_slot[i].item(),slot);expected[key]|=1<<slot
                self.assertEqual(parent.child_mask.tolist(),[expected[tuple(p)]for p in parent.coordinates.tolist()])
        self.assertTrue(torch.equal(h.levels[0].coordinates[h.input_inverse],x))

    def test_neighbors_are_exact_and_never_cross_batches(self):
        x=torch.tensor([[0,0,0,0],[0,1,0,0],[1,0,0,0],[1,1,1,1]])
        h=build_hierarchy(x);level=h.levels[0]
        from models.utils.pointcloud.hierarchical_occupancy import NEIGHBOR_OFFSETS
        for i,p in enumerate(level.coordinates.tolist()):
            for j,offset in enumerate(NEIGHBOR_OFFSETS):
                query=[p[0]]+[a+b for a,b in zip(p[1:],offset)]
                expected=level.coordinates.tolist().index(query)if query in level.coordinates.tolist()else -1
                self.assertEqual(level.neighbor_index[i,j].item(),expected)
        self.assertEqual(coordinate_lookup(torch.tensor([[0,0,0,0],[0,1,0,0]]),torch.tensor([[0,0,1,0],[1,0,0,0]])).tolist(),[-1,-1])

    def test_input_validation_and_key_overflow(self):
        for x in [torch.empty(0,3),torch.tensor([[.5,0,0]]),torch.tensor([[float('nan'),0,0]]),torch.tensor([[-1,0,0,0]])]:
            with self.assertRaises(ValueError):build_hierarchy(x)
        with self.assertRaises(ValueError):coordinate_lookup(torch.tensor([[0,0,0,0],[0,2**30,2**30,2**30]]),torch.zeros(1,4,dtype=torch.long))

    def test_duplicate_features_remain_aligned_and_differentiable(self):
        x=torch.tensor([[2,4,0,0],[2,0,0,0],[2,4,0,0]])
        f=torch.tensor([[1.],[7.],[3.]],requires_grad=True);h=build_hierarchy(x)
        pooled=mean_pool(f,h.input_inverse,len(h.levels[0].coordinates))
        self.assertEqual(pooled.flatten().tolist(),[7.,2.])
        pooled.sum().backward();self.assertEqual(f.grad.flatten().tolist(),[.5,1.,.5])
        model=HierarchicalSparseEncoder(width=8).eval()
        a=model(x,f);order=torch.tensor([2,0,1]);b=model(x[order],f[order])
        torch.testing.assert_close(a.level_features[0],b.level_features[0],rtol=0,atol=0)
        torch.testing.assert_close(b.input_features,a.input_features[order],rtol=0,atol=0)
        a.level_features[0].square().sum().backward();self.assertTrue(torch.isfinite(f.grad).all())

    def test_sparse_tensor_like_C_F_adapter(self):
        model=HierarchicalSparseEncoder(width=8)
        x=torch.tensor([[3,2,0,1],[0,1,0,0],[3,0,0,0]])
        f=torch.tensor([[2.],[8.],[4.]])
        a=model(SimpleNamespace(C=x,F=f));b=model(x,f)
        torch.testing.assert_close(a.input_features,b.input_features,rtol=0,atol=0)
        self.assertEqual(a.global_features.shape,(2,5,8))
        with self.assertRaises(ValueError):model(SimpleNamespace(C=x,F=f,tensor_stride=[2,2,2]))

    def test_only_fixed_topology_is_reusable(self):
        model=HierarchicalSparseEncoder(width=8)
        x=torch.tensor([[0,0,0],[1,0,0],[4,0,0]])
        graph=model.prepare_hierarchy(x)
        a=model(x);b=model(x,hierarchy=graph)
        torch.testing.assert_close(a.input_features,b.input_features,rtol=0,atol=0)
        self.assertFalse(graph.levels[0].coordinates.requires_grad)
        with self.assertRaises(ValueError):model(x.flip(0),hierarchy=graph)
        with torch.no_grad():next(model.parameters()).add_(.01)
        c=model(x,hierarchy=graph)
        self.assertFalse(torch.equal(c.input_features,b.input_features))

    def test_batch_independence(self):
        model=HierarchicalSparseEncoder(width=8).eval()
        x=torch.tensor([[0,0,0,0],[0,1,0,0],[3,0,0,0],[3,7,7,7]])
        all_output=model(x)
        for batch in (0,3):
            selected=x[:,0]==batch;part=model(x[selected])
            torch.testing.assert_close(all_output.input_features[selected],part.input_features,rtol=1e-5,atol=1e-6)

    def test_native_empty_children_cost_and_stale_context_rejection(self):
        x=torch.tensor([[0,0,0]])
        context=NativeSOPAContext(x,{2:(torch.tensor([[0,0,0,0],[0,1,0,0]]),torch.tensor([.8,.6]),torch.tensor([1,0]))})
        features=native_features(build_hierarchy(x),context,torch.float32)
        self.assertAlmostEqual(features[2][0,0].item(),.8,places=6)
        self.assertAlmostEqual(features[3][0,5].item(),(-torch.log2(torch.tensor(.8))-torch.log2(torch.tensor(.4))).item()/2,places=6)
        self.assertAlmostEqual(features[3][0,6].item(),torch.log(torch.tensor(3.)).item(),places=6)
        self.assertEqual(features[0][0].tolist(),[0.]*8)
        with self.assertRaises(ValueError):native_features(build_hierarchy(torch.tensor([[1,0,0]])),context,torch.float32)

    def test_plan_difference_is_structural_not_a_rate_estimate(self):
        model=HierarchicalSparseEncoder(width=8)
        a=torch.tensor([[0,0,0],[1,0,0],[4,0,0]]);b=torch.tensor([[1,0,0],[5,0,0]])
        d=model.plan_structure_difference(a,b)
        self.assertEqual(len(d['levels'][0]['removed']),2);self.assertEqual(len(d['levels'][0]['added']),1)
        self.assertTrue(d['levels'][1]['changed_child_mask'].any())
        self.assertIsNone(d['rate_prediction']);self.assertFalse(d['native_context_reused'])

    def test_legacy_native_files_require_verified_identity(self):
        import json
        import tempfile
        from pathlib import Path
        import numpy as np
        from models.utils.pointcloud.autonomous_context_proposals import canonical_voxel_sha
        x=torch.tensor([[0,0,0]])
        with tempfile.TemporaryDirectory()as d:
            path=Path(d)/'native.npz'
            np.savez(path,coords=np.array([[0,0,0],[1,0,0]]),probability=[.8,.6],occupied=[1,0],
                     metadata=json.dumps(dict(scale=4,codec_fingerprint='verified-reference',
                                              input_voxel_sha256=canonical_voxel_sha(x.numpy()))))
            with self.assertRaises(ValueError):load_native_context(path,x)
            with self.assertRaises(ValueError):load_native_context(path,x,expected_fingerprint='different')
            context=load_native_context(path,x,expected_fingerprint='verified-reference')
            native_features(build_hierarchy(x),context,torch.float32)
            with self.assertRaises(ValueError):load_native_context(path,torch.tensor([[1,0,0]]),expected_fingerprint='verified-reference')

    def test_native_label_alignment_is_checked(self):
        x=torch.tensor([[0,0,0]])
        wrong=NativeSOPAContext(x,{2:(torch.tensor([[0,0,0,0]]),torch.tensor([.8]),torch.tensor([0]))})
        with self.assertRaises(ValueError):native_features(build_hierarchy(x),wrong,torch.float32)

    def test_gradients_registration_and_actual_updates(self):
        x=torch.cartesian_prod(torch.arange(4),torch.arange(4),torch.arange(4))
        result=dry_run(x,width=8)
        self.assertEqual(result['parameters'],result['trainable_parameters'])
        self.assertEqual(set(result['learned_blocks']),{'stem','upward','fusion'})
        for values in result['gradients'].values():
            self.assertGreater(values['l2'],0);self.assertGreater(values['rms'],0);self.assertGreater(values['update_l2'],0)
        self.assertEqual(result['actual_encodes'],0);self.assertFalse(result['compression_target_achieved'])

    def test_factory_does_not_construct_old_network(self):
        from unittest.mock import patch
        from models.network import build_network,Network
        with patch.object(Network,'__init__',side_effect=AssertionError('Legacy constructed')):
            model=build_network(SimpleNamespace(training_route=5))
        self.assertIsInstance(model,HierarchicalSparseEncoder)
        with self.assertRaises(ValueError):build_network(SimpleNamespace(training_route=5,autonomous_route=True))


if __name__=='__main__':unittest.main()
