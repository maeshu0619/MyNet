import unittest
import torch

from .model import candidate_order, ranking, select


class PairTest(unittest.TestCase):
    def test_positive_pair_gets_positive_rank_gradient(self):
        scores = torch.zeros(3,requires_grad=True)
        loss=ranking(scores,torch.tensor([0.10,-0.20,-0.10]),hard=True)
        gradient=torch.autograd.grad(loss,scores)[0]
        self.assertLess(float(gradient[0]),0)
        self.assertTrue(torch.all(gradient[1:]>0))

    def test_calibrated_guard_requires_two_axes(self):
        row=dict(x=torch.zeros((3,1)),incumbent_x=torch.zeros(1),logits=torch.tensor([0.10,0.09,0.0]),
                 prediction=torch.tensor([[-0.20,0.02],[-0.08,-0.07],[0.,0.]]),
                 incumbent_prediction=torch.zeros(2),old_actor=[],keys=["a","b","safe"],
                 source="safe",legal_count=3)
        self.assertEqual(candidate_order(row,None),[0,1])
        identity=lambda features,prior:prior
        self.assertEqual(select(row,None,identity,"calibrated",[0.02,0.02]),1)
        self.assertIsNone(select(row,None,identity,"calibrated",[0.02,0.08]))

    def test_restore_never_challenges(self):
        row=dict(logits=torch.tensor([0.10]),old_actor=[],keys=["p"],source="r",legal_count=1)
        self.assertIsNone(select(row,None,None,"restore"))
