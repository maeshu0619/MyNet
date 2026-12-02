"""X2新経路の合法性、疎なmask更新、勾配、独立baselineの検証。"""
import itertools
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import json
import struct

import numpy as np
import torch

from models.modules.route5_x2_policy import X2EditingPolicy
from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy,NativeSOPAContext
from models.utils.pointcloud.route5_x2_actions import prepare_universe,candidates,SparseEditState,synthesize
from models.utils.training.route5_x2_runtime import X2Learner,save_state,load_state
from models.utils.loss.exact_geometry_reference import ExactGeometryReference


class X2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);rng=np.random.RandomState(8)
        x=np.array(list(itertools.product(range(20),repeat=3)))
        x=x[(x//4).sum(1)%5!=0];x=x[rng.rand(len(x))<.5]
        cls.x=torch.tensor(x);cls.h=build_hierarchy(cls.x)
        q=torch.cartesian_prod(*(torch.arange(6)for _ in range(3)));c=torch.cat((torch.zeros(len(q),1,dtype=torch.long),q),1)
        occupied=set(map(tuple,cls.h.levels[2].coordinates.tolist()))
        y=torch.tensor([tuple(row)in occupied for row in c.tolist()]);p=torch.where(y,torch.tensor(.4),torch.tensor(.6))
        context=NativeSOPAContext(cls.h.levels[0].coordinates,{2:(c,p,y)})
        cls.u=prepare_universe(cls.h,context)
        cls.config=dict(lr=1e-4,w_rate=3.,w_cd=150.,clip=1.,max_ratio=.006)
    def setUp(self):torch.manual_seed(42)
    def test_state_matches_recomputed_hierarchy(self):
        events=candidates(self.u,8,16,17);state=SparseEditState(self.u);chosen=[]
        for i,e in enumerate(events):
            if not e.op or not e.coarse:continue
            state.apply(e);chosen=[i];break
        edited,op=synthesize(self.u,events,chosen,events[chosen[0]].cost)
        after=build_hierarchy(edited,neighbors=False)
        for l in range(1,5):
            for c,m in zip(after.levels[l].coordinates[:,1:].numpy(),after.levels[l].child_mask.numpy()):self.assertEqual(state.mask(l,c),m)
    def test_policy_gradient_and_optimizer(self):
        model=X2EditingPolicy();obs=model.encoder.prepare_observation(self.x)
        encoded=model.encoder(self.x,observation=obs)
        action=model.act_x2(encoded,self.u,torch.Generator().manual_seed(4),17,.02)
        traced=model.act_x2(encoded,self.u,torch.Generator().manual_seed(4),17,.02,trace_scores=True)
        self.assertEqual(action['selected'],traced['selected'])
        torch.testing.assert_close(action['log_probability'],traced['log_probability'],atol=0,rtol=0)
        torch.testing.assert_close(sum(traced['score_components'].values()),traced['log_probability'],atol=1e-10,rtol=1e-12)
        points,op=synthesize(self.u,action['events'],action['selected'],action['budget'])
        self.assertEqual(len(np.unique(points.numpy(),axis=0)),len(points));self.assertEqual(op['Adjust'],0)
        self.assertLessEqual(op['realized_charge'],action['budget'])
        stats,_=X2Learner(model,self.config).update([action],[dict(rate_percent=.2,CD=.0001)],'f')
        for role in ('encoder','policy'):self.assertGreater(stats['gradients'][role]['update']['l2'],0)
        for name,p in model.named_parameters():
            self.assertIsNotNone(p.grad,name);self.assertTrue(torch.isfinite(p.grad).all(),name)
            self.assertGreater(float(p.grad.norm()),0,name)
        self.assertEqual(sum(p.numel()for p in model.parameters()),18112)

    def test_multiple_add_prune_state_and_charge(self):
        events=candidates(self.u,24,32,19);state=SparseEditState(self.u);selected=[];charge=0
        for op in (1,0):
            taken=0
            for i,e in enumerate(events):
                if e.op!=op or not state.legal(e)or taken+e.cost>24:continue
                state.apply(e);selected.append(i);charge+=e.cost;taken+=e.cost
        edited,record=synthesize(self.u,events,selected,charge)
        self.assertEqual(record['realized_charge'],charge)
        after=build_hierarchy(edited,neighbors=False)
        for l in range(1,5):
            expected={tuple(c):int(m)for c,m in zip(after.levels[l].coordinates[:,1:].tolist(),after.levels[l].child_mask.tolist())}
            cells=set(expected)|set(self.u['base_masks'][l])|set(state.overlay[l])
            for c in cells:self.assertEqual(state.mask(l,c),expected.get(c,0),(l,c))
    def test_two_independent_plan_baseline_is_unbiased(self):
        theta=torch.tensor([-.4,.2],dtype=torch.float64,requires_grad=True);logp=theta.log_softmax(0);p=logp.exp();cost=[-.7,.8]
        expected=sum(p[i]*cost[i]for i in range(2));pair=sum((p[i]*p[j]).detach()*(cost[i]-cost[j])/2*(logp[i]-logp[j])for i in range(2)for j in range(2))
        a=torch.autograd.grad(expected,theta,retain_graph=True)[0];b=torch.autograd.grad(pair,theta)[0]
        torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)

    def test_serialized_physical_scale_and_original_stream_unchanged(self):
        # stream内容は合成fixture。Native符号化の実測とは別のserialize契約。
        from experiments.route5_x2.evaluate_rd import physical_stream
        from utils.bdrate.io import write_geometry,read_vertices,sha256
        with tempfile.TemporaryDirectory()as folder:
            root=Path(folder);main=root/'main.bin';main.write_bytes(b'unit')
            side=root/'side.bin';side.write_bytes(struct.pack('<8sBId3dIQ',b'MYSP0001',0,2,1.,1.,2.,3.,2,0)+np.array([3,2],dtype='<u8').tobytes())
            decoded=root/'unit.ply';points=np.array([[12,13,14],[15,16,17]]);write_geometry(decoded,points)
            before=(sha256(main),sha256(side))
            actual=dict(streams=[str(main),str(side)],decoded_path=str(decoded),bits=616,sopa_main_bits=32,slne_side_bits=0,wrapper_bits=584)
            result=physical_stream(actual,1.5,root/'physical')
            np.testing.assert_array_equal(read_vertices(result['decoded_path'])[0],points*1.5)
            self.assertEqual(result['bits'],616);self.assertEqual(before,(sha256(main),sha256(side)))
            header=struct.unpack('<8sBId3dIQ',Path(result['streams'][1]).read_bytes()[:57])
            self.assertEqual(header[3],1.5);self.assertEqual(header[4:7],(1.,2.,3.))
    def test_checkpoint_next_action_exact(self):
        model=X2EditingPolicy();learner=X2Learner(model,self.config);gen=torch.Generator().manual_seed(12)
        obs=model.encoder.prepare_observation(self.x)
        action=model.act_x2(model.encoder(self.x,observation=obs),self.u,gen,17,.01)
        learner.update([action],[dict(rate_percent=-.1,CD=.0001)],'f')
        with tempfile.TemporaryDirectory()as folder:
            path=Path(folder)/'state.pth';save_state(path,model,learner,gen,self.config,{'train':['f']})
            a=model.act_x2(model.encoder(self.x,observation=obs),self.u,gen,19,.01)
            other=X2EditingPolicy();g=torch.Generator();load_state(path,other,X2Learner(other,self.config),g)
            b=other.act_x2(other.encoder(self.x,observation=obs),self.u,g,19,.01)
            self.assertEqual(a['selected'],b['selected']);self.assertEqual(a['budget'],b['budget'])
            torch.testing.assert_close(a['log_probability'],b['log_probability'],atol=0,rtol=0)

    def test_two_step_runner_checkpoint_boundary(self):
        # 合成fixtureのrunner契約テスト。Actual測定の成果には数えない。
        from models.utils.training import route5_x2_training as runner
        from utils.bdrate.io import write_geometry
        case=self
        class FixtureCodec:
            fingerprint={'fixture':'unit-test-only'}
            actual_calls=0
            def __init__(self,*args):pass
            def encode(self,source,folder,**kwargs):
                self.actual_calls+=1;Path(folder).mkdir()
                return dict(bits=1000,decoded_path=source)
            def close(self):pass
        class FixtureStore:
            def __init__(self,root,model,codec,*unused):
                self.root=root;root.mkdir();self.model=model
            def get(self,source):
                obs=self.model.encoder.prepare_observation(case.x)
                return dict(source=source,identity=source,coordinates=obs.hierarchy.levels[0].coordinates,
                    observation=obs,universe=case.u,reference=ExactGeometryReference(case.x.numpy()),
                    actual=dict(bits=1000,decoded_path=source))
        def fixture_metric(*args):return dict(sparsepcgc_decoded_d1_psnr=42.,sparsepcgc_decoded_d2_psnr=42.)
        with tempfile.TemporaryDirectory()as folder:
            root=Path(folder);sources=[]
            for i in range(3):
                source=root/('%d.ply'%i);write_geometry(source,self.x.numpy());sources.append(str(source))
            split=root/'split.json';split.write_text(json.dumps(dict(zip(('train','validation','test'),[[s]for s in sources]))))
            with patch.object(runner,'X2ActualCodec',FixtureCodec),patch.object(runner,'FrameStore',FixtureStore),patch.object(runner,'measure',fixture_metric):
                base=['--test_route','5','--route5-design','x2','--route5-mode','train','--route5-split',str(split),
                    '--route5-views','1','--route5-pilot-steps','0']
                runner.main(base+['--route5-output',str(root/'run'),'--route5-steps','2'])
                runner.main(base+['--route5-output',str(root/'resumed'),'--route5-steps','1','--route5-resume',str(root/'run/checkpoint_000002.pth')])
                runner.main(base+['--route5-output',str(root/'continuous'),'--route5-steps','3'])
                a=torch.load(root/'resumed/checkpoint_000003.pth',map_location='cpu')
                b=torch.load(root/'continuous/checkpoint_000003.pth',map_location='cpu')
                for key,value in a['model'].items():torch.testing.assert_close(value,b['model'][key],atol=0,rtol=0)
                torch.testing.assert_close(a['generator'],b['generator'],atol=0,rtol=0)
            self.assertTrue((root/'run/checkpoint_000002.pth').is_file())
            self.assertEqual(json.loads((root/'run/completed.json').read_text())['steps'],2)


if __name__=='__main__':unittest.main()
