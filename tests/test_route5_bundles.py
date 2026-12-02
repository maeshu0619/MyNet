"""合成fixtureによるBundle・条件付き方策勾配・保存再開。Actual成果には数えない。"""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import json
import numpy as np
import torch

from tests import test_route5_x2 as fixtures
from models.modules.route5_bundle_policy import BundleEditingPolicy
from models.utils.pointcloud.route5_bundles import BundleCatalogue,build_bundle
from models.utils.pointcloud.route5_x2_actions import synthesize,SparseEditState
from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy
from models.utils.training.route5_bundle_runtime import BundleLearner,save_checkpoint,load_checkpoint


class BundleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.X2Tests.setUpClass();cls.x=fixtures.X2Tests.x;cls.u=fixtures.X2Tests.u;cls.catalogue=BundleCatalogue(cls.u);cls.config=fixtures.X2Tests.config
    def setUp(self):torch.manual_seed(42)
    def test_bounded_trajectory_exact_charge_and_pair(self):
        model=BundleEditingPolicy();encoded=model.encoder(self.x);gen=torch.Generator().manual_seed(8)
        allocation=model.allocation(encoded,self.u,gen,.04)
        allocation.update(budget=128,Add_quota=32,Prune_quota=96)
        a=model.plan(encoded,self.catalogue,gen,17,allocation,.04,pool_size=4)
        b=model.plan(encoded,self.catalogue,gen,21,allocation,.04,pool_size=4)
        for action in(a,b):
            points,ops=synthesize(self.u,action['events'],action['selected'],128)
            self.assertEqual(ops['realized_charge'],128);self.assertLessEqual(action['decisions'],8);self.assertFalse(action['exhausted'])
            self.assertEqual(ops['Adjust'],0);self.assertEqual(len(points),len(torch.unique(points,dim=0)))
        learner=BundleLearner(model,self.config);stats,_=learner.update([a,b],[dict(rate_percent=-.2,CD=.0001),dict(rate_percent=.1,CD=.0001)],'f',True)
        for name,p in model.named_parameters():self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
        for role in('encoder','policy'):self.assertGreater(stats['roles'][role]['update']['l2'],0)
        self.assertEqual(sum(p.numel()for p in model.parameters()),18112)
    def test_conditional_comparison_gradient_unbiased(self):
        theta=torch.tensor([-.3,.2,.6],dtype=torch.float64,requires_grad=True)
        allocation_lp=torch.stack((theta[0],-theta[0])).log_softmax(0);expected=theta.sum()*0;estimator=theta.sum()*0
        for z in range(2):
            lp=torch.stack((theta[1]+z*theta[0],theta[2]-z*theta[0])).log_softmax(0)
            costs=[.4+z,-.8+2*z]
            for i in range(2):expected=expected+(allocation_lp[z]+lp[i]).exp()*costs[i]
            for i in range(2):
                for j in range(2):
                    probability=(allocation_lp[z]+lp[i]+lp[j]).exp().detach()
                    estimator=estimator+probability*((sum((costs[i],costs[j]))/2-.37)*allocation_lp[z]+(costs[i]-costs[j])/2*(lp[i]-lp[j]))
        a=torch.autograd.grad(expected,theta,retain_graph=True)[0];b=torch.autograd.grad(estimator,theta)[0]
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    def test_saved_next_allocation_and_plan_exact(self):
        model=BundleEditingPolicy();learner=BundleLearner(model,self.config);gen=torch.Generator().manual_seed(5)
        action=model.plan(model.encoder(self.x),self.catalogue,gen,18,ratio=.04,pool_size=4)
        learner.update([action],[dict(rate_percent=.2,CD=.0001)],'fixture')
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'model.pth';save_checkpoint(path,model,learner,gen,self.config,{'train':['fixture']})
            a=model.plan(model.encoder(self.x),self.catalogue,gen,12,ratio=.04,pool_size=4)
            other=BundleEditingPolicy();g=torch.Generator();load_checkpoint(path,other,BundleLearner(other,self.config),g)
            b=other.plan(other.encoder(self.x),self.catalogue,g,12,ratio=.04,pool_size=4)
            self.assertEqual(a['budget'],b['budget']);self.assertEqual(a['bundles'],b['bundles'])
            torch.testing.assert_close(a['log_probability'],b['log_probability'],atol=0,rtol=0)

    def test_family_structure_and_updated_masks(self):
        for family in('x2_add','x2_prune','x3_exchange','sr_count'):
            state=SparseEditState(self.u);bundle=build_bundle(self.catalogue,state,4,96,2,family,np.random.RandomState(41),100,200,100,.04)
            self.assertIsNotNone(bundle,family)
            for event in bundle.atoms:self.assertTrue(state.legal(event));state.apply(event)
            points,ops=synthesize(self.u,bundle.atoms,list(range(len(bundle.atoms))),100)
            hierarchy=build_hierarchy(points,neighbors=False)
            delta=len(hierarchy.levels[2].coordinates)-len(fixtures.X2Tests.h.levels[2].coordinates)
            if family=='x2_add':self.assertGreaterEqual(delta,0)
            elif family=='x2_prune':self.assertLessEqual(delta,0)
            else:self.assertEqual(delta,0)
            if family=='x3_exchange':
                coarse=[e for e in bundle.atoms if e.coarse]
                self.assertTrue(coarse)
                for a,b in zip(coarse[::2],coarse[1::2]):np.testing.assert_array_equal(a.cells//2,b.cells//2)
            for level in range(1,5):
                expected={tuple(c):int(m)for c,m in zip(hierarchy.levels[level].coordinates[:,1:].tolist(),hierarchy.levels[level].child_mask.tolist())}
                for c in set(expected)|set(self.u['base_masks'][level])|set(state.overlay[level]):self.assertEqual(state.mask(level,c),expected.get(c,0))

    def test_two_step_runner_and_resumption(self):
        from models.utils.training import route5_bundle_training as runner
        from models.utils.loss.exact_geometry_reference import ExactGeometryReference
        from utils.bdrate.io import write_geometry
        case=self
        class FixtureCodec:
            process=SimpleNamespace(pid=0);actual_calls=0
            def __init__(self,*args):
                from utils.bdrate.io import sha256
                from utils.bdrate.route5_actual import default_settings
                # 実測とは別のfixtureにも本番と同じ重み照合契約を持たせる。
                self.fingerprint={k:sha256(v)for k,v in default_settings().items()if k.endswith('checkpoint')}
            def encode(self,source,folder,**kwargs):
                self.actual_calls+=1;Path(folder).mkdir();return dict(bits=1000,decoded_path=str(source))
            def close(self):pass
        class FixtureStore:
            def __init__(self,root,model,*unused):self.root=root;root.mkdir();self.model=model
            def get(self,source):
                obs=self.model.encoder.prepare_observation(case.x)
                return dict(source=source,identity=source,coordinates=obs.hierarchy.levels[0].coordinates,
                    observation=obs,universe=case.u,bundle_catalogue=case.catalogue,reference=ExactGeometryReference(case.x.numpy()),
                    grid=source,actual=dict(bits=1000,decoded_path=source))
        def fixture_metric(*args):return dict(sparsepcgc_decoded_d1_psnr=42.,sparsepcgc_decoded_d2_psnr=42.)
        with tempfile.TemporaryDirectory()as folder:
            root=Path(folder);sources=[]
            for i in range(3):
                source=root/('%d.ply'%i);write_geometry(source,self.x.numpy());sources.append(str(source))
            split=root/'split.json';split.write_text(json.dumps(dict(zip(('train','validation','test'),[[s]for s in sources]))))
            base=['--test_route','5','--route5-design','bundles','--route5-mode','train','--route5-pool-size','4','--route5-split',str(split)]
            with patch.object(runner,'X2ActualCodec',FixtureCodec),patch.object(runner,'BundleFrameStore',FixtureStore),patch.object(runner,'measure',fixture_metric):
                runner.main(base+['--route5-output',str(root/'first'),'--route5-steps','2'])
                runner.main(base+['--route5-output',str(root/'resumed'),'--route5-steps','1','--route5-resume',str(root/'first/checkpoint_000002.pth')])
                runner.main(base+['--route5-output',str(root/'continuous'),'--route5-steps','3'])
            a=torch.load(root/'resumed/checkpoint_000003.pth',map_location='cpu');b=torch.load(root/'continuous/checkpoint_000003.pth',map_location='cpu')
            for name,value in a['model'].items():torch.testing.assert_close(value,b['model'][name],atol=0,rtol=0)
            torch.testing.assert_close(a['generator'],b['generator'],atol=0,rtol=0)


if __name__=='__main__':unittest.main()
