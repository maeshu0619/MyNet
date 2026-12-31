import copy
import tempfile
import unittest
from pathlib import Path
import torch
from .bd_control import StageGate, admissible
from .bd_run import save_checkpoint, render, parser


class GateTests(unittest.TestCase):
    def test_both_axes_required(self):
        initial=dict(d1=-3.,d2=-4.,j_bd=-3.25)
        value=dict(d1=-3.2,d2=-3.9,j_bd=-3.375)
        self.assertFalse(admissible(initial,value))
        gate=StageGate()
        self.assertFalse(gate.consider(initial,value,4,True,True)['advance'])

    def test_no_time_only_transition(self):
        value=dict(d1=-3.,d2=-4.,j_bd=-3.25)
        gate=StageGate()
        self.assertFalse(gate.consider(value,value,1000,True,True)['advance'])

    def test_safe_stage1_plateau_expands_where_without_claiming_improvement(self):
        initial=dict(d1=-3.,d2=-4.,j_bd=-3.25)
        gate=StageGate()
        self.assertFalse(gate.consider(initial,initial,7,True,False,plateau=True)['advance'])
        result=gate.consider(initial,initial,8,True,False,plateau=True)
        self.assertTrue(result['advance']);self.assertFalse(result['improved'])
        self.assertEqual(gate.stage,2)
        self.assertEqual(result['reason'],'validated_safe_stage1_plateau_expand_where')
        self.assertFalse(gate.consider(initial,initial,100,True,False,plateau=True)['advance'])

    def test_plateau_cannot_override_axes_or_gradients(self):
        initial=dict(d1=-3.,d2=-4.,j_bd=-3.25)
        bad=dict(d1=-3.1,d2=-3.9,j_bd=-3.3)
        for value,gradient in ((bad,True),(initial,False)):
            self.assertFalse(StageGate().consider(initial,value,8,gradient,False,plateau=True)['advance'])

    def test_adapter_and_fusion_need_two_distinct_safe_validations(self):
        initial=dict(d1=-3.,d2=-4.,j_bd=-3.25)
        value=dict(d1=-3.01,d2=-4.01,j_bd=-3.26)
        for stage in (2,3):
            gate=StageGate(stage=stage)
            self.assertFalse(gate.consider(initial,value,4,True,True)['advance'])
            self.assertFalse(gate.consider(initial,value,4,True,True)['advance'])
            self.assertEqual(gate.confirmation_count,1)
            restored=StageGate(**__import__('dataclasses').asdict(gate))
            self.assertTrue(restored.consider(initial,value,6,True,True)['advance'])

    def test_bad_intermediate_validation_resets_confirmation(self):
        initial=dict(d1=-3.,d2=-4.,j_bd=-3.25)
        good=dict(d1=-3.01,d2=-4.01,j_bd=-3.26)
        gate=StageGate(stage=2)
        gate.consider(initial,good,4,True,True)
        gate.consider(initial,dict(d1=-3.02,d2=-3.99,j_bd=-3.26),6,True,True)
        self.assertEqual(gate.confirmation_count,0)
        self.assertFalse(gate.consider(initial,good,8,True,True)['advance'])
        self.assertTrue(gate.consider(initial,good,10,True,True)['advance'])

    def test_preview_requires_backend_receipt_and_checks_bytes(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import patch
        from .bd_preview import ContractPreview
        from utils.bdrate.io import sha256
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder);producer=folder/'producer';consumer=folder/'consumer';producer.mkdir();consumer.mkdir()
            corpus=SimpleNamespace(worker=SimpleNamespace(contract='hybrid-contract'))
            first=ContractPreview(producer,corpus)
            relative=Path('previews/cloud/1.75/anchor_candidate');target=producer/relative;target.mkdir(parents=True)
            order=target/'order.npy';order.write_bytes(b'order')
            saved=target/'features.json';saved.write_text(json.dumps(dict(order=str(order),geometry=[1,2,3,4])))
            state=SimpleNamespace(anchor_id='anchor',name='cloud',q=1.75,
                sig=dict(counts=(10,5),origin=(0,0,0)),record=dict(entry=dict(source_sha256='cloud-sha')))
            proof=dict(input=dict(anchor='anchor',proposal='candidate',source='cloud-sha',counts=[10,5],origin=[0,0,0],q=1.75),
                contract=first.contract,features_sha256=sha256(saved),order_sha256=sha256(order))
            (target/'verified_preview.json').write_text(json.dumps(proof))
            second=ContractPreview(consumer,corpus,[producer])
            self.assertEqual(second.features(state,None,'candidate')['geometry'],[1,2,3,4])
            self.assertEqual(second.hits,1)
            order.write_bytes(b'corrupted')
            with self.assertRaisesRegex(ValueError,'Codec order changed'):second.features(state,None,'candidate')
            incompatible=folder/'incompatible';incompatible.mkdir()
            wrong=ContractPreview(incompatible,SimpleNamespace(worker=SimpleNamespace(contract='different')),[producer])
            self.assertEqual(wrong.external,[])

    def test_validated_effect_and_resume(self):
        initial=dict(d1=-3.,d2=-4.,j_bd=-3.25)
        value=dict(d1=-3.2,d2=-4.1,j_bd=-3.425)
        gate=StageGate()
        self.assertFalse(gate.consider(initial,value,1,True,True)['advance'])
        # A sustained safe improvement can unlock once the minimum is met.
        self.assertTrue(gate.consider(initial,value,2,True,True)['advance'])
        value['d1']=-3.3;value['j_bd']=-3.5
        self.assertFalse(gate.consider(initial,value,3,True,True)['advance'])
        from dataclasses import asdict
        restored=StageGate(**asdict(gate))
        self.assertEqual(asdict(restored),asdict(gate))

    def test_atomic_checkpoint_rng_optimizer(self):
        torch.manual_seed(55)
        m=torch.nn.Linear(2,1);o=torch.optim.AdamW(m.parameters(),lr=.01)
        def update():
            o.zero_grad();m(torch.randn(3,2)).square().sum().backward();o.step()
        update()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'latest.pth'
            save_checkpoint(path,dict(model=copy.deepcopy(m.state_dict()),opt=o.state_dict(),rng=torch.get_rng_state()))
            update();continuous=copy.deepcopy(m.state_dict())
            d=torch.load(path);m.load_state_dict(d['model']);o.load_state_dict(d['opt']);torch.set_rng_state(d['rng']);update()
            self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in continuous.items()))

    def test_plots_are_decodable_and_missing_is_not_zero(self):
        from PIL import Image
        rows=[dict(training_step=9,stage=1,d1=-3.,d2=-4.,j_bd=-3.25,pg_loss=2.,aux_loss=.01,scorer_loss=.2,optimization_loss=2.04,seconds=3.,new_actual=0,trainable=17598,updated=100),
              dict(training_step=18,stage=2,d1=None,d2=None,j_bd=None,pg_loss=4.,aux_loss=.01,scorer_loss=None,optimization_loss=4.01,seconds=5.,new_actual=2,trainable=18176,updated=100)]
        with tempfile.TemporaryDirectory() as folder:
            render(Path(folder),rows,[dict(training_step=0,d1=-3.,d2=-4.,j_bd=-3.25)])
            for path in Path(folder).glob('*.png'):
                with Image.open(path) as image:image.verify()

    def test_horizon_is_separate_from_target(self):
        a=parser().parse_args(['--run-root','/tmp/a','--curves','8','--horizon-curves','32'])
        self.assertEqual((a.curves,a.horizon_curves),(8,32))

    def test_other_module_gradient_cannot_unlock_observer(self):
        gate=StageGate(stage=2)
        gate.observe({'first.root':dict(nonzero=100)}, {}, {'first.root':100})
        self.assertFalse(gate.effective())
        gate.observe({'observer.where':dict(nonzero=1)}, {}, {'observer.where':1})
        self.assertTrue(gate.effective())
        gate.stage=3
        self.assertFalse(gate.effective())

    def test_cache_hit_cannot_reuse_stale_pool_trace(self):
        from .bd_run import observer_pool_hash
        debug={'_joint_candidate_ids':{'Prune':['old-input-id']}}
        self.assertIsNone(observer_pool_hash(debug,{'fixed_observation_cache_hit':1}))
        self.assertIsNotNone(observer_pool_hash(debug,{'fixed_observation_cache_hit':0}))
        self.assertIsNone(observer_pool_hash(None,{}))

    def test_feature_residual_preserves_standardized_units(self):
        from .bd_features import normalized_prune_delta
        from types import SimpleNamespace
        normalize=lambda x: .5*torch.tanh(x-x.mean().detach())
        standardize=lambda x:(x-x.mean())/(x-x.mean()).square().mean().sqrt().clamp_min(1e-7)
        actuator=SimpleNamespace(_normalize_candidate_network_score=normalize,_standardize_candidate_feature=standardize)
        raw=torch.tensor([.001,.002,.004])
        delta=torch.zeros_like(raw,requires_grad=True)
        change=normalized_prune_delta(actuator,raw,delta)
        self.assertTrue(torch.equal(change,torch.zeros_like(change)))
        change[0].backward();self.assertGreater(float(delta.grad.abs().max()),100.)

    def test_learned_normalization_has_full_score_derivative(self):
        from .bd_features import differentiable_pool_score
        from models.modules.voxel_edit_controller import VoxelEditController
        from types import SimpleNamespace
        args=SimpleNamespace();owner=SimpleNamespace(args=args)
        value=torch.tensor([-4.,-.25,.8,3.,5.],requires_grad=True)
        current=differentiable_pool_score(value,args)
        frozen=VoxelEditController._normalize_candidate_network_score(owner,value)
        self.assertTrue(torch.equal(current.detach(),frozen.detach()))
        weights=value.new_tensor([.3,.8,-.2,.1,-.4])
        gradient=torch.autograd.grad((weights*current).sum(),value)[0]
        finite=[]
        for i in range(len(value)):
            plus=value.detach().clone();minus=plus.clone();plus[i]+=.001;minus[i]-=.001
            finite.append(float(((differentiable_pool_score(plus,args)-differentiable_pool_score(minus,args))*weights).sum()/.002))
        self.assertTrue(torch.allclose(gradient,torch.tensor(finite),atol=1e-4,rtol=.005))

    def test_constant_pool_forward_and_backward_are_finite(self):
        from .bd_features import differentiable_pool_score,differentiable_standardize
        from models.modules.voxel_edit_controller import VoxelEditController
        from types import SimpleNamespace
        value=torch.ones(5,requires_grad=True);args=SimpleNamespace();owner=SimpleNamespace(args=args)
        result=differentiable_standardize(differentiable_pool_score(value,args))
        reference=VoxelEditController._standardize_candidate_feature(VoxelEditController._normalize_candidate_network_score(owner,value))
        self.assertTrue(torch.equal(result.detach(),reference.detach()))
        (result*torch.arange(5)).sum().backward()
        self.assertTrue(torch.isfinite(value.grad).all())
        from .bd_features import feature_rms
        x=torch.zeros(1,64,8,requires_grad=True)
        (x/feature_rms(x)).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_gradient_audit_fingerprints_match_backward(self):
        from .bd_run import audit_grad
        m=torch.nn.Linear(3,2);groups={'module':list(m.parameters())}
        loss=m(torch.ones(2,3)).square().sum()
        exact=audit_grad(groups,loss);loss.backward();actual=audit_grad(groups)
        self.assertEqual(exact,actual)

    def test_original_geometry_reuse_keeps_exact_key_and_order(self):
        import hashlib
        import numpy as np
        from collections import OrderedDict
        from types import SimpleNamespace
        from unittest.mock import patch
        from .bd_inputs import GeometryReuse
        class Base:
            def state_from(self,name,q,*args):
                key=('source',q,(0,0,0),hashlib.sha256(np.ascontiguousarray(self.env.grid).tobytes()).hexdigest())
                if not hasattr(self,'original_geometry'):self.original_geometry=OrderedDict()
                geometry=self.original_geometry.pop(key,None)
                if geometry is None:geometry=object();self.builds+=1
                self.original_geometry[key]=geometry
                if len(self.original_geometry)>4:self.original_geometry.popitem(last=False)
                return SimpleNamespace(geometry=geometry)
        class Corpus(GeometryReuse,Base):pass
        with tempfile.TemporaryDirectory() as folder:
            side=Path(folder)/'side';side.write_bytes(b'fixture')
            anchor={'actual':{'streams':['unused',str(side)]}}
            c=Corpus();c.builds=0;c.records={'cloud':{'entry':{'source_sha256':'source'}}}
            c.env=SimpleNamespace(grid=np.array([[1,2,3],[4,5,6]],dtype=np.int64))
            c.envs=SimpleNamespace(get=lambda record:c.env)
            with patch('experiments.route12.bd_inputs.SIDE',SimpleNamespace(unpack_from=lambda data:(0,0,0,0,0,0,0))):
                for _ in range(2):
                    for q in (1.75,2.,2.25,2.5,3.,4.):c.state_from('cloud',q,247,anchor,anchor)
                self.assertEqual(c.builds,6)
                c.env.grid=c.env.grid[::-1].copy();c.state_from('cloud',4.,247,anchor,anchor)
                self.assertEqual(c.builds,7)


if __name__=='__main__':unittest.main()
