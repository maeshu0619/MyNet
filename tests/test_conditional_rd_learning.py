"""Contracts for RD labels, unbiased corrections and legal joint actions."""
import copy
import itertools
import json
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from models.utils.training.conditional_rd_objective import ConditionalRDObjective,corrected_control_variate
from models.modules.conditional_joint_actor import ConditionalJointActor
from models.modules.conditional_plan_value import ConditionalPlanValue,ConditionalValueTrainer
from tests.test_conditional_joint_learning import fixture


def configuration():
    return SimpleNamespace(sparsepcgc_scale_ae=0,sparsepcgc_scale_sr=1,sparsepcgc_voxel_size=1.,
        sparsepcgc_psnr_resolution=1023.,_current_input_file='training_GT',conditional_rd_mode='rd',
        conditional_rd_quality_tolerance=0.,conditional_rd_dual_lr=.01,w_com=3.,cp_lambda_geom=150.,cp_tau_geom=0.)


def baseline():
    return dict(bit=1000.,sparsepcgc_decoded_d1_mse=1.,sparsepcgc_decoded_d2_mse=.5)


class ConditionalRDTests(unittest.TestCase):
    def test_false_and_legacy_dispatch_preserve_original_arguments(self):
        from models.utils.training import joint_voxel_policy as module
        marker=object();compression=object();geometry=object()
        for enabled,mode in ((False,'constrained'),(True,'legacy')):
            model=SimpleNamespace(args=SimpleNamespace(multi_condition_training=enabled,conditional_rd_mode=mode))
            with patch.object(module,'_legacy_joint_voxel_policy_loss',return_value=marker) as legacy:
                self.assertIs(module.compute_joint_voxel_policy_loss(model,compression,geometry),marker)
                legacy.assert_called_once_with(model,compression,geometry)

    def test_rd_score_cost_has_one_baseline_and_one_backward_scale(self):
        from models.utils.training.conditional_rd_objective import policy_loss
        a=configuration();a.multi_condition_training=True
        a._conditional_rd_result=dict(cost=.05,log_rate_ratio=float(np.log10(.95)),baseline_cost=0.,quality_violation=[.01,.02],dual=[1.,1.])
        lp=torch.tensor(2.,requires_grad=True)
        debug=dict(_joint_policy_log_prob=lp,_joint_entropy=lp*0.,exploration_multiplier=1.,conditional_rd_state_baseline=.02)
        model=SimpleNamespace(args=a,last_actuator_voxel_state={'ana_den6_exact_residual_plan_debug':debug})
        a.heuristic_guidance_online_policy_backward_scale=10.
        policy_loss(model,torch.tensor(-5.),torch.tensor(0.)).backward()
        self.assertAlmostEqual(lp.grad.item(),.003,places=7)

    def test_actual_rate_and_quality_unchanged(self):
        a=configuration();s=ConditionalRDObjective();b=baseline();m=dict(b,file_size=950.)
        original=copy.deepcopy((b,m));r=s.evaluate(a,b,m,0.,True)
        self.assertEqual((b,m),original)
        self.assertAlmostEqual(r['rd_loss'],np.log10(.95));self.assertTrue(r['quality_ok'])
        self.assertEqual(r['baseline_cost'],0.);self.assertEqual(s.updates[1],1)

    def test_validation_never_fits_slopes_or_dual(self):
        a=configuration();s=ConditionalRDObjective();b=baseline();m=dict(b,file_size=950.,sparsepcgc_decoded_d2_mse=.6)
        r=s.evaluate(a,b,m,0.,False)
        self.assertFalse(r['quality_ok']);self.assertFalse(s.baselines)
        self.assertTrue(np.array_equal(s.dual,np.ones((6,2))))

    def test_exact_local_rd_slope_and_no_external_data(self):
        points={i:dict(d1=q,d2=q+3,log_rate=.05*q) for i,q in enumerate((60.,65.,70.))}
        self.assertEqual(ConditionalRDObjective.slopes(points,1),[.05,.05])
        self.assertEqual(ConditionalRDObjective.slopes(points,5),[None,None])

    def test_bad_quality_can_outweigh_five_percent_rate(self):
        a=configuration();a.conditional_rd_mode='constrained';s=ConditionalRDObjective();b=baseline()
        m=dict(b,file_size=950.,sparsepcgc_decoded_d1_mse=1.1,sparsepcgc_decoded_d2_mse=.55)
        self.assertGreater(s.evaluate(a,b,m,0.)['cost'],0.)

    def test_missing_d2_is_never_replaced_with_zero(self):
        a=configuration();s=ConditionalRDObjective();m=dict(file_size=950.,sparsepcgc_decoded_d1_mse=1.)
        with self.assertRaises(KeyError):s.evaluate(a,baseline(),m,0.)

    def test_control_variate_has_actual_expected_gradient(self):
        logits=torch.tensor([.1,-.2,.4],dtype=torch.float64,requires_grad=True)
        p=logits.softmax(0);lp=logits.log_softmax(0)
        actual=torch.tensor([1.,-4.,2.],dtype=torch.float64);q=torch.tensor([-2.,2.,5.],dtype=torch.float64)
        target=torch.autograd.grad((p*actual).sum(),logits,retain_graph=True)[0]
        estimate=torch.zeros_like(target)
        for i,j in itertools.product(range(3),repeat=2):
            loss=corrected_control_variate(actual[i],q[i],lp[i],q[j:j+1],lp[j:j+1],.7)
            g=torch.autograd.grad(loss,logits,retain_graph=True)[0]
            estimate+=p[i].detach()*p[j].detach()*g
        self.assertTrue(torch.allclose(target,estimate,atol=1e-12,rtol=1e-12))

    def test_d2_head_keeps_existing_five_components(self):
        torch.manual_seed(7);five=ConditionalPlanValue()
        torch.manual_seed(7);six=ConditionalPlanValue(include_d2=True)
        x=torch.randn(2,152);x[:,-2]=0.
        self.assertTrue(torch.equal(five.components(x),six.components(x)[:,:5]))
        self.assertEqual(six.components(x).shape,(2,6));self.assertEqual(six.components(x)[:,1].abs().sum(),0.)
        with torch.no_grad():six.rd_baseline[-1].weight.normal_()
        other=x.clone();other[:,16:48]+=5.;other[:,88:-7]-=3.
        self.assertTrue(torch.equal(six.rd_state_value(x),six.rd_state_value(other)))

    def test_joint_actor_budget_provenance_gradient_and_rng(self):
        with tempfile.TemporaryDirectory() as folder:
            rows,coords,a=fixture(folder);a.conditional_joint_decisions=6
            coords=coords.float()
            pools={op:[dict(remove_coords=([rows[100].tolist()] if op!='Add' else []),
                add_coords=([[1,1,9]] if op!='Prune' else []))] for op in ('Add','Prune','Adjust')}
            logits={op:torch.zeros(1,requires_grad=True) for op in pools}
            actor=ConditionalJointActor()
            before=torch.get_rng_state().clone()
            out,counts,lp,entropy,primitives,audit=actor.propose(coords,pools,logits,{op:15 for op in pools},a,
                lambda args,points:np.zeros(len(points)))
            self.assertTrue(torch.equal(before,torch.get_rng_state()))
            self.assertTrue(all(v<=15 for v in counts.values()))
            old=set(map(tuple,rows));new=set(map(tuple,out[0].T.numpy()))
            self.assertEqual(len(old-new),counts['Prune']+counts['Adjust'])
            self.assertEqual(len(new-old),counts['Add']+counts['Adjust'])
            json.dumps(primitives);json.dumps(audit)
            (lp+.001*entropy).backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in actor.parameters()))
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None))

    def test_joint_eval_has_no_training_counter_or_memory_dependency(self):
        with tempfile.TemporaryDirectory() as folder:
            rows,coords,a=fixture(folder);del a._global_train_step;a.conditional_joint_decisions=2
            actor=ConditionalJointActor().eval()
            with torch.no_grad():
                actor.arbitration[-1].weight.zero_();actor.arbitration[-1].bias.fill_(-100.);actor.arbitration[-1].bias[6]=100.
            pools={op:[] for op in ('Add','Prune','Adjust')};logits={op:torch.empty(0) for op in pools}
            out,counts,*_=actor.propose(coords.float(),pools,logits,{op:15 for op in pools},a,lambda args,x:np.zeros(len(x)))
            self.assertTrue(torch.equal(out,coords.float()));self.assertEqual(sum(counts.values()),0)

    def test_d2_regression_replay_and_optimizer_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            _,_,a=fixture(folder);a._conditional_rd_result={'cost':.03}
            model=ConditionalPlanValue(include_d2=True);trainer=ConditionalValueTrainer(a,model)
            x=torch.zeros(1,152);x[:,-1]=1
            b=dict(bit=1000.,sparsepcgc_sopa_main_bits=900.,sparsepcgc_slne_bits=0.,sparsepcgc_wrapper_bits=100.,sparsepcgc_decoded_d1_mse=1.,sparsepcgc_decoded_d2_mse=.5)
            m=dict(file_size=970.,sparsepcgc_sopa_main_bits=870.,sparsepcgc_slne_bits=0.,sparsepcgc_wrapper_bits=100.,sparsepcgc_decoded_d1_mse=1.02,sparsepcgc_decoded_d2_mse=.51)
            trainer.observe(x,b,m,.001,a)
            self.assertGreater(trainer.last_update,0.);self.assertTrue(all(not p.requires_grad for p in model.parameters()))
            self.assertEqual(trainer.replay.recent[1][-1][1].shape,(1,7))
            clone=ConditionalValueTrainer(a,ConditionalPlanValue(include_d2=True))
            clone.model.load_state_dict(model.state_dict());clone.optimizer.load_state_dict(copy.deepcopy(trainer.optimizer.state_dict()))
            clone.load_state_dict(copy.deepcopy(trainer.state_dict()))
            trainer.observe(x,b,m,.001,a);clone.observe(x,b,m,.001,a)
            self.assertTrue(all(torch.equal(v,clone.model.state_dict()[k]) for k,v in model.state_dict().items()))


if __name__=='__main__':unittest.main()
