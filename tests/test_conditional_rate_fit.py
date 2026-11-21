"""Physical rate supervision must not redirect auxiliary gradients to quality."""
import unittest
import torch
from types import SimpleNamespace
from models.modules.conditional_plan_value import ConditionalPlanValue
from utils.bdrate.checkpoint_policy import policy_switches


class RateFitTests(unittest.TestCase):
    def test_direction_candidate_gather_preserves_values_and_gradients(self):
        from models.modules.voxel_edit_controller import VoxelEditController
        torch.manual_seed(12);raw=torch.randn(1,26,100);source=torch.tensor([4,8,4,20,60,20]);direction=torch.tensor([0,6,8,19,22,25])
        guidance=dict(candidate_tensor_map={'Adjust':dict(rank_score=torch.zeros(6),source_index=source,direction_index=direction)})
        results=[]
        for conditional in (False,True):
            fake=SimpleNamespace(args=SimpleNamespace(multi_condition_training=conditional),
                _normalize_candidate_network_score=lambda x,**kw:(x,{}))
            logits=raw.clone().requires_grad_(True);score=torch.zeros(1,1,100,requires_grad=True)
            values=VoxelEditController._gather_candidate_head_scores(fake,guidance,score,score,logits,None)
            values['Adjust'].square().sum().backward();results.append((values['Adjust'].detach(),logits.grad))
        torch.testing.assert_close(results[0][0],results[1][0],atol=1e-7,rtol=1e-6)
        torch.testing.assert_close(results[0][1],results[1][1],atol=1e-7,rtol=1e-6)

    def test_old_component_forward_is_identical(self):
        torch.manual_seed(4);m=ConditionalPlanValue();x=torch.randn(3,152);x[:,-2]=1.
        self.assertTrue(torch.equal(m.net(x),m.components(x)))

    def test_rate_auxiliary_only_updates_stream_head(self):
        torch.manual_seed(5);m=ConditionalPlanValue(include_d2=True,fixed_wrapper=True).requires_grad_(True)
        x=torch.randn(3,152);x[:,-2]=torch.tensor([1.,0.,1.])
        pred,rate=m.components(x,rate_fit=True)
        self.assertTrue(torch.equal(pred[:,:5],rate))
        self.assertTrue(torch.equal(pred[:,2],torch.zeros(3)))
        self.assertEqual(pred[1,1].item(),0.)
        rate[:,:3].sum().backward()
        self.assertTrue(all(p.grad is None for p in m.net[:-1].parameters()))
        self.assertTrue(all(p.grad is None for p in m.d2_head.parameters()))
        self.assertGreater(m.net[-1].weight.grad.norm(),0.)

    def test_old_checkpoint_cannot_implicitly_enable_new_regression_mode(self):
        flags=policy_switches(dict(args=dict(multi_condition_training=True,conditional_design='recovered')))
        self.assertEqual(flags[flags.index('--conditional_value_rate_fit')+1],'components')
        flags=policy_switches(dict(args=dict(multi_condition_training=True,conditional_design='recovered',conditional_value_rate_fit='head_total')))
        self.assertIn('head_total',flags)

if __name__=='__main__':unittest.main()
