"""編集配置・局所stem・正確な選択確率。合成fixtureをActual結果に混ぜない。"""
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
from models.modules.route5_spatial_policy import SpatialBundlePolicy
from models.utils.pointcloud.route5_spatial_bundles import SpatialCatalogue,raw_structure,describe,spatial_candidates
from models.utils.pointcloud.route5_x2_actions import SparseEditState,EditEvent,synthesize
from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy
from models.utils.training.route5_bundle_runtime import BundleLearner,load_checkpoint
from models.utils.training.route5_spatial_training import save_spatial,load_spatial


class SpatialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.X2Tests.setUpClass();cls.x=fixtures.X2Tests.x;cls.u=fixtures.X2Tests.u;torch.set_num_threads(2)
    def setUp(self):
        torch.manual_seed(42);self.model=SpatialBundlePolicy();self.obs=self.model.encoder.prepare_observation(self.x)
        self.catalogue=SpatialCatalogue(self.u,self.obs)
    def test_module_count_parameter_names_and_baseline_raw_exact(self):
        torch.manual_seed(42);old=BundleEditingPolicy()
        self.assertEqual(sum(p.numel()for p in self.model.parameters()),18112)
        self.assertEqual(list(self.model.state_dict()),list(old.state_dict()))
        self.assertEqual(len(list(self.model.modules())),len(list(old.modules())))
        for key,value in old.state_dict().items():torch.testing.assert_close(value,self.model.state_dict()[key],rtol=0,atol=0)
        captured=[];handle=self.model.encoder.stem.register_forward_pre_hook(lambda module,inputs:captured.append(inputs[0].detach().numpy()))
        self.model.encoder(self.x,observation=self.obs);handle.remove()
        for level in range(5):
            raw,present=raw_structure(self.catalogue,SparseEditState(self.u),level,self.obs.hierarchy.levels[level].coordinates[:,1:].numpy())
            np.testing.assert_array_equal(raw,captured[level]);self.assertTrue(present.all())
    def test_same_anchor_and_amount_different_child_layout_scores(self):
        options=[]
        for row in range(len(self.u['xyz'])):
            point=self.u['xyz'][row];q=point//2;choices=[]
            for offset in np.ndindex(2,2,2):
                target=q*2+offset
                if self.u['support']['occupied'].find(target[None])[0]<0 and(target>=self.u['lower']).all()and(target<=self.u['upper']).all():choices.append(target)
            if len(choices)>1:options=[row,choices[:2]];break
        row,targets=options;state=SparseEditState(self.u);bundles=[]
        for target in targets:
            event=EditEvent(1,np.empty(0,np.int64),np.array([row]),target[None],(target//4)[None],False,.4)
            bundles.append(describe(self.catalogue,state,[event],'quality',1,100,1))
        np.testing.assert_array_equal(bundles[0].token_anchors,bundles[1].token_anchors)
        self.assertFalse(np.array_equal(bundles[0].raw_after,bundles[1].raw_after))
        encoded=self.model.encoder(self.x,observation=self.obs);scores=self.model.candidate_logits(encoded,bundles)
        self.assertGreater(abs(float(scores[0]-scores[1])),1e-8)
        torch.autograd.grad(scores[0]-scores[1],list(self.model.parameters()),allow_unused=True)
    def test_rate_quality_purity_hierarchy_and_exact_charge(self):
        state=SparseEditState(self.u);pool=spatial_candidates(self.catalogue,state,8,24,np.random.RandomState(3),32,200,32,8)
        self.assertTrue(pool);self.assertTrue(any(b.family=='quality'for b in pool))
        for bundle in pool:
            self.assertEqual(bundle.add+bundle.prune,32)
            self.assertTrue(all(e.coarse==(bundle.family=='rate')for e in bundle.atoms))
            points,op=synthesize(self.u,bundle.atoms,list(range(len(bundle.atoms))),32)
            after=build_hierarchy(points,neighbors=False)
            if bundle.family=='quality':torch.testing.assert_close(after.levels[2].coordinates,self.obs.hierarchy.levels[2].coordinates,atol=0,rtol=0)
            self.assertEqual(op['realized_charge'],32)
            for level in(2,3):
                part=bundle.layout['hierarchy']['X%d'%level]
                expected={tuple(c):int(m)for c,m in zip(after.levels[level].coordinates[:,1:].tolist(),after.levels[level].child_mask.tolist())}
                for coord,mask in zip(part['coordinates'],part['after_mask']):self.assertEqual(mask,expected.get(tuple(coord),0))
        enriched=spatial_candidates(self.catalogue,state,8,24,np.random.RandomState(3),32,200,32,8,True)
        self.assertTrue(enriched)
        self.assertTrue(all(b.add+b.prune==32 for b in enriched))
    def test_executed_log_probability_and_gradient_update(self):
        encoded=self.model.encoder(self.x,observation=self.obs);gen=torch.Generator().manual_seed(19)
        allocation=self.model.allocation(encoded,self.u,gen,.05)
        # 外部固定quotaの条件付き検証。未sampleのbudget/配分logpを更新に使わない。
        allocation.update(budget=64,Add_quota=32,Prune_quota=32,budget_score=allocation['budget_score']*0,composition_score=allocation['composition_score']*0)
        action=self.model.plan(encoded,self.catalogue,gen,12,allocation,.05,pool_size=4)
        selected=sum(np.log(d['probabilities'][d['chosen']])for d in action['bundle_distributions'])
        self.assertAlmostEqual(float(action['score_components']['selection']),selected,places=10)
        points,ops=synthesize(self.u,action['events'],action['selected'],64)
        self.assertEqual(ops['realized_charge'],64);self.assertLessEqual(action['decisions'],8)
        stats,_=BundleLearner(self.model,fixtures.X2Tests.config).update([action],[dict(rate_percent=-.2,CD=.0001)],'fixture',True)
        for name,param in self.model.named_parameters():self.assertIsNotNone(param.grad,name);self.assertTrue(torch.isfinite(param.grad).all(),name)
        for role in('encoder','policy'):self.assertGreater(stats['roles'][role]['update']['l2'],0)
    def test_spatial_schema_resume_and_old_loader_rejects(self):
        encoded=self.model.encoder(self.x,observation=self.obs);gen=torch.Generator().manual_seed(17)
        action=self.model.plan(encoded,self.catalogue,gen,12,ratio=.05,pool_size=4)
        config=dict(fixtures.X2Tests.config,design='spatial-bundles');learner=BundleLearner(self.model,config)
        learner.update([action],[dict(rate_percent=.1,CD=.0001)],'f')
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'state.pth';save_spatial(path,self.model,learner,gen,config,{'train':['f']})
            old_action=self.model.plan(self.model.encoder(self.x,observation=self.obs),self.catalogue,gen,13,ratio=.05,pool_size=4)
            other=SpatialBundlePolicy();other_learner=BundleLearner(other,config);generator=torch.Generator()
            load_spatial(path,other,other_learner,generator)
            new_action=other.plan(other.encoder(self.x,observation=self.obs),self.catalogue,generator,13,ratio=.05,pool_size=4)
            self.assertEqual(old_action['bundles'],new_action['bundles']);torch.testing.assert_close(old_action['log_probability'],new_action['log_probability'],atol=0,rtol=0)
            self.assertEqual(learner.baselines,other_learner.baselines);self.assertEqual(learner.step,other_learner.step)
            with self.assertRaises(ValueError):load_checkpoint(path,BundleEditingPolicy())
    def test_sr_correction_counts_and_X2_preserved(self):
        from experiments.route5_spatial.sr_diagnosis import correct_counts,counts
        points=self.x.numpy();before=counts(points)
        for n0,n1 in [(before[0]+8,before[1]),(before[0]-8,before[1]),(before[0]+8,before[1]+2)]:
            result=correct_counts(points,n0,n1,17);self.assertIsNotNone(result)
            edited,ops=result;self.assertEqual(counts(edited)[:2],[n0,n1])
            np.testing.assert_array_equal(np.unique(edited//4,axis=0),np.unique(points//4,axis=0))
            self.assertEqual(ops['Add']-ops['Prune'],n0-before[0])
        result=correct_counts(points,before[0],before[1]-2,17,fit_count_budget=True)
        self.assertIsNotNone(result);self.assertEqual(counts(result[0])[:2],[before[0],before[1]-2])
    def test_explicit_runner_training_and_optimizer_resume(self):
        from models.utils.training import route5_spatial_training as runner
        from utils.bdrate.io import write_geometry,sha256
        from utils.bdrate.route5_actual import default_settings
        from models.utils.loss.exact_geometry_reference import ExactGeometryReference
        test=self
        class Codec:
            process=SimpleNamespace(pid=0);actual_calls=0
            def __init__(self,*unused):self.fingerprint={k:sha256(v)for k,v in default_settings().items()if k.endswith('checkpoint')}
            def encode(self,source,folder,**unused):
                self.actual_calls+=1;Path(folder).mkdir();return dict(bits=1000,decoded_path=str(source))
            def close(self):pass
        class Store:
            def __init__(self,root,model,*unused):self.root=root;root.mkdir();self.model=model
            def get(self,source):
                obs=self.model.encoder.prepare_observation(test.x)
                return dict(identity=source,source=source,coordinates=obs.hierarchy.levels[0].coordinates,observation=obs,
                    universe=test.u,bundle_catalogue=SpatialCatalogue(test.u,obs),reference=ExactGeometryReference(test.x.numpy()),
                    grid=source,actual=dict(bits=1000,decoded_path=source))
        with tempfile.TemporaryDirectory()as temporary:
            root=Path(temporary);sources=[]
            for index in range(3):
                path=root/('%d.ply'%index);write_geometry(path,self.x.numpy());sources.append(str(path))
            split=root/'split.json';split.write_text(json.dumps(dict(zip(('train','validation','test'),[[s]for s in sources]))))
            base=['--test_route','5','--route5-design','spatial-bundles','--route5-mode','train','--route5-pool-size','4','--route5-split',str(split)]
            with patch.object(runner,'X2ActualCodec',Codec),patch.object(runner,'SpatialFrameStore',Store),patch('models.utils.training.route5_bundle_training.measure',return_value=dict(sparsepcgc_decoded_d1_psnr=42.,sparsepcgc_decoded_d2_psnr=42.)):
                runner.main(base+['--route5-output',str(root/'first'),'--route5-steps','2'])
                runner.main(base+['--route5-output',str(root/'next'),'--route5-steps','1','--route5-resume',str(root/'first/checkpoint_000002.pth')])
                runner.main(base+['--route5-output',str(root/'full'),'--route5-steps','3'])
            a=torch.load(root/'next/checkpoint_000003.pth',map_location='cpu');b=torch.load(root/'full/checkpoint_000003.pth',map_location='cpu')
            for name,value in a['model'].items():torch.testing.assert_close(value,b['model'][name],rtol=0,atol=0)
            torch.testing.assert_close(a['generator'],b['generator'],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
