"""共同count・非漏洩特徴・勾配・保存復元・旧Route分岐の小規模検証。"""
import io
from pathlib import Path
import sys
import unittest
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from models.route7.features import context_features,actions,action_features,parent_features
from models.route7.policy import CountPolicy
from models.route7.entry import requested


class Tests(unittest.TestCase):
    def test_dispatch(self):
        for token in ('1','2','3','4','5','6','True','False'):self.assertFalse(requested(['--test_route',token]))
        self.assertTrue(requested(['--test_route=7']))
        self.assertFalse(requested(['--test_route','7','--test_route','1']))

    def test_hierarchy_mask_order(self):
        x=np.array(list(np.ndindex(4,4,4)));a,stats=parent_features(x);b,other=parent_features(x[::-1])
        np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(stats,other)
        self.assertEqual(stats[7],1.)

    def test_feature_gradient_and_resume(self):
        torch.manual_seed(2);x=np.array(list(np.ndindex(5,5,5)))
        f=context_features(x,1500,600,2.,x*4,np.arange(-30,30))
        rows=actions(1500,600,len(x),[.9,1,1.1],[.9,1,1.1]);a=action_features(rows)
        model=CountPolicy(len(f));opt=torch.optim.Adam(model.parameters(),lr=.001)
        old=[p.clone() for p in model.parameters()];scores=model(torch.from_numpy(f),torch.from_numpy(a))
        loss=torch.nn.functional.cross_entropy(scores,torch.tensor([2]));loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertTrue(all(float(p.grad.norm())>0 for p in model.parameters()));opt.step()
        self.assertTrue(all(not torch.equal(p,q) for p,q in zip(model.parameters(),old)))
        buf=io.BytesIO();torch.save(model.state_dict(),buf);buf.seek(0);copy=CountPolicy(len(f));copy.load_state_dict(torch.load(buf))
        self.assertTrue(torch.equal(model(torch.from_numpy(f),torch.from_numpy(a)),copy(torch.from_numpy(f),torch.from_numpy(a))))

    def test_legality_and_joint_scores(self):
        rows=actions(100,30,10,[.1,.9,1,1.1,10],[.1,.9,1,1.1,10])
        for r in rows[1:]:self.assertTrue(10<=r['n1']<=80 and r['n1']<=r['n0']<=8*r['n1'])
        self.assertEqual(rows[0]['kind'],'NoEdit')
        a=action_features(rows);self.assertEqual(len(np.unique(a,axis=0)),len(rows))

    def test_unsupported_quality_is_not_an_inference_mask(self):
        from experiments.route7_distill.train import distillation_loss
        logits=torch.tensor([0.,0.,5.],requires_grad=True)
        support=torch.tensor([True,True,False]);cost=torch.tensor([0.,-3.,0.])
        loss=distillation_loss(logits,cost,support,torch.tensor(1),'kl');loss.backward()
        self.assertGreater(float(logits.grad[2]),0.)
        self.assertLess(float(logits.grad[1]),0.)


if __name__=='__main__':unittest.main()
