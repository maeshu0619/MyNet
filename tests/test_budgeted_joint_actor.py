"""Budget recovery and measured RD reference contracts, not codec fixtures."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from models.modules.budgeted_joint_actor import BudgetedJointActor
from models.utils.training.training_rd_curves import equivalent_bits,frontier
from tests.test_conditional_joint_learning import fixture


class BudgetedActorTests(unittest.TestCase):
    def test_no_second_amount_or_decision_cap(self):
        with tempfile.TemporaryDirectory() as root:
            rows,coords,args=fixture(root);args.conditional_joint_decisions=1
            candidates=[dict(remove_coords=[r.tolist()],add_coords=[]) for r in rows[80:300]]
            pools=dict(Add=[],Prune=candidates,Adjust=[])
            logits=dict(Add=torch.empty(0),Prune=torch.zeros(len(candidates),requires_grad=True),Adjust=torch.empty(0))
            actor=BudgetedJointActor().eval()
            result,used,lp,h,primitives,audit=actor.propose(coords.float(),pools,logits,dict(Add=0,Prune=100,Adjust=0),args,lambda a,x:np.zeros(len(x)))
            self.assertEqual(used['Prune'],100)
            self.assertEqual(result.shape[-1],coords.shape[-1]-100)
            self.assertEqual(audit['amount_owner'],'existing_joint_amount_heads')
            self.assertEqual(audit['stop_decisions'],0)

    def test_patch_rejection_leaves_budget_and_has_gradient(self):
        with tempfile.TemporaryDirectory() as root:
            rows,coords,args=fixture(root)
            pools=dict(Add=[],Prune=[dict(remove_coords=[r.tolist()],add_coords=[]) for r in rows[80:300]],Adjust=[])
            logits=dict(Add=torch.empty(0),Prune=torch.zeros(220,requires_grad=True),Adjust=torch.empty(0))
            actor=BudgetedJointActor().train()
            out,used,lp,entropy,primitives,audit=actor.propose(coords.float(),pools,logits,dict(Add=0,Prune=50,Adjust=0),args,lambda a,x:np.zeros(len(x)))
            self.assertEqual(used['Prune'],50)
            self.assertTrue(all(used[o]<=v for o,v in dict(Add=0,Prune=50,Adjust=0).items()))
            lp.backward()
            self.assertGreater(actor.allocation.weight.grad.norm(),0)
            self.assertGreater(logits['Prune'].grad.norm(),0)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters()))

    def test_zero_amount_is_legal_noop(self):
        with tempfile.TemporaryDirectory() as root:
            rows,coords,a=fixture(root);pools={o:[] for o in ('Add','Prune','Adjust')};logits={o:torch.empty(0) for o in pools}
            out,counts,*_=BudgetedJointActor().eval().propose(coords.float(),pools,logits,dict.fromkeys(pools,0),a,lambda a,x:np.zeros(len(x)))
            self.assertTrue(torch.equal(out,coords.float()));self.assertEqual(sum(counts.values()),0)

    def test_rd_interpolation_envelope_and_no_extrapolation(self):
        rows=[dict(d1=30.,bits=100.),dict(d1=40.,bits=1000.),dict(d1=35.,bits=10000.),dict(d1=30.,bits=200.)]
        self.assertEqual(frontier(rows,'d1'),[(30.,100.),(40.,1000.)])
        rate,status=equivalent_bits(rows,'d1',35.)
        self.assertAlmostEqual(rate,10**2.5)
        self.assertIsNone(equivalent_bits(rows,'d1',29.)[0])

    def test_checkpoint_only_architecture_no_replay_or_training_bank(self):
        from utils.bdrate.checkpoint_policy import policy_switches
        out=policy_switches(dict(args=dict(multi_condition_training=True,conditional_design='recovered',conditional_joint_policy='budgeted',conditional_rd_mode='rate_aux',_best_plan='secret',conditional_rd_curve_root='/training')))
        self.assertIn('budgeted',out);self.assertNotIn('secret',out);self.assertNotIn('/training',out)

    def test_condition_switch_updates_quantizer_frame_and_roundtrip(self):
        from models.utils.training.compression_conditions import set_condition
        from models.utils.pointcloud.sparsepcgc_voxel import quantize_sparsepcgc_coords,dequantize_sparsepcgc_coords
        args=SimpleNamespace(sparsepcgc_native_bit_depth=10,sparsepcgc_pos_quantscale=1,sparsepcgc_effective_qs=1.,compress='SparsePCGC')
        raw=torch.tensor([[[2.,4.,6.],[3.,6.,9.],[1.,3.,5.]]])
        for v in (1.,1.25,1.5,2.,3.,4.):
            set_condition(args,dict(voxel_size=v,scale_ae=0,scale_sr=2))
            q,meta=quantize_sparsepcgc_coords(raw,args,return_metadata=True)
            self.assertEqual(args.sparsepcgc_effective_qs,v)
            self.assertTrue(torch.equal(q,torch.round(raw/v).long()))
            restored=dequantize_sparsepcgc_coords(q,meta,args,dtype=raw.dtype)
            self.assertTrue(torch.equal(torch.round(restored/v).long(),q))

    def test_auxiliary_rd_does_not_impose_same_setting_quality_hinge(self):
        from models.utils.training.conditional_rd_objective import ConditionalRDObjective
        from tests.test_conditional_rd_learning import configuration,baseline
        a=configuration();a.conditional_rd_mode='rate_aux';a.conditional_rd_curve_root='';a.conditional_rd_aux_weight=.25
        m=dict(file_size=950.,sparsepcgc_decoded_d1_mse=1.1,sparsepcgc_decoded_d2_mse=.55)
        value=ConditionalRDObjective().evaluate(a,baseline(),m,0.)
        self.assertAlmostEqual(value['cost'],-15.)
        self.assertFalse(value['quality_ok']);self.assertFalse(value['rd_reference']['available'])

    def test_native_integer_reader_preserves_all_supported_grid_sites(self):
        from utils.bdrate.codec_grid_bridge import integer_grid_preimage
        q=np.arange(1024,dtype=np.float64).reshape(-1,1).repeat(3,axis=1)
        for v in (1.,1.25,1.5,2.,3.,4.):
            physical=q*v;rep=integer_grid_preimage(physical,v)
            if rep is None:rep=physical
            self.assertTrue(np.array_equal(np.rint(np.trunc(rep)/v),q))
        physical=np.asarray([[3.75,3.75,3.75]])
        self.assertFalse(np.array_equal(np.rint(np.trunc(physical)/1.25),np.asarray([[3.,3.,3.]])))

    def test_audit_compaction_keeps_totals_and_original_provenance(self):
        import copy,json
        from models.utils.training.compression_conditions import compact_joint_audit
        raw=dict(requested_counts=dict(Add=0,Prune=10000,Adjust=0),
            decisions=[dict(kind='individual',level=None,counts=dict(Add=0,Prune=1,Adjust=0)) for _ in range(10000)])
        original=copy.deepcopy(raw);small=compact_joint_audit(raw)
        self.assertEqual(raw,original)
        self.assertEqual(sum(d['counts']['Prune'] for d in small['decision_summaries']),10000)
        self.assertLess(len(json.dumps(small)),len(json.dumps(raw))//100)

    def test_known_reference_changes_variance_not_expected_objective_gradient(self):
        logits=torch.tensor([.1,-.2,.4],dtype=torch.float64,requires_grad=True)
        p=logits.softmax(0);lp=logits.log_softmax(0)
        cost=150.+torch.tensor([-2.,5.,-1.],dtype=torch.float64)
        expected=torch.autograd.grad((p*cost).sum(),logits,retain_graph=True)[0]
        estimate=sum(p[i].detach()*torch.autograd.grad((cost[i]-150.)*lp[i],logits,retain_graph=True)[0] for i in range(3))
        self.assertTrue(torch.allclose(expected,estimate,atol=1e-12))

    def test_known_reference_is_cached_state_only_and_preserves_rng(self):
        from models.utils.training.quantization_reference import prepare_reference
        a=SimpleNamespace(sparsepcgc_voxel_size=1.5,conditional_rd_curve_root='',cp_lambda_geom=150.,
            cp_tau_geom=0.,conditional_rd_aux_weight=.25,_conditional_collect_training_curves=False)
        loss=SimpleNamespace();raw=np.asarray([[0.,0.,0.],[2.,0.,0.],[4.,0.,0.]])
        grid=np.unique(np.rint(raw/1.5),axis=0);before=torch.get_rng_state().clone()
        one=prepare_reference(a,loss,raw,grid,dict(bit=1000.),False)
        two=prepare_reference(a,loss,raw,grid,dict(bit=1000.),False)
        self.assertEqual(one,two);self.assertGreater(one['geometry'],0.)
        self.assertEqual(len(loss._conditional_quantization_reference['geometry']),1)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

if __name__=='__main__':unittest.main()
