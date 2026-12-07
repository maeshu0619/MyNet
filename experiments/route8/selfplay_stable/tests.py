"""Codecを呼ばず、v1互換・確率・勾配・Root制約を検証する。"""
import copy
import itertools
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
import torch
from models.route8.self_policy import SelfPolicy
from experiments.route8.selfplay.actions import roots,proposals,counts,apply
from experiments.route8.selfplay.learning import choose as old_choose
from .policy import choose,candidates,distribution
from .learning import Learner,mean_kl

INITIAL=Path('/data/maejima/log/independent_experiments/route8_self_20261205_2120/best_trained_policy.pth')


def fake(folder):
    x=np.asarray([p for p in np.ndindex(12,12,12) if sum(p)%3==0],np.int64)
    n0,n1,n2=counts(x);np.savez(folder/'logits.npz',logits=np.linspace(-3,3,96))
    (folder/'side.bin').write_bytes(struct.pack('<8sBId3dIQ',b'MYSP0001',0,2,1.,0.,0.,0.,2,0)+np.array([n0,n1],dtype='<u8').tobytes())
    inp=dict(context=np.zeros(68,np.float32),logits=str(folder/'logits.npz'),n0=n0,n1=n1,n2=n2,
        baseline=dict(bits=1000,voxel_size=1.,actual={'streams':['unused',str(folder/'side.bin')]}),prune={'bits':950})
    return SimpleNamespace(points=x,inp=inp,native={},entry={'nearest_median':1.,'points':len(x),'density':.1})


class Tests(unittest.TestCase):
    def test_exact_v1_candidate_probability_and_sample(self):
        with tempfile.TemporaryDirectory() as td:
            e=fake(Path(td));model=SelfPolicy();cfg=dict(temperature=2.,epsilon=.1,proposal='v1')
            for phase in (0,1):
                rows=roots(e.inp) if phase==0 else proposals(e.points,e.inp,e.native)
                self.assertEqual(rows,candidates(e,phase,cfg)[0])
                torch.manual_seed(83);a,lp,entropy,_,audit=old_choose(model,e.inp,e.entry,rows,None if phase==0 else e.points,e.native)
                torch.manual_seed(83);b,t,other=choose(model,e,phase,cfg)
                self.assertEqual(a,b);self.assertTrue(torch.equal(lp,t['logp']))
                self.assertTrue(torch.equal(entropy,t['entropy']))
                self.assertEqual(audit['family_prob'],other['family_prob'])
                a=old_choose(model,e.inp,e.entry,rows,None if phase==0 else e.points,e.native,True)[0]
                self.assertEqual(a,choose(model,e,phase,cfg,True)[0])

    def test_kl_prior_no_candidate_count_bonus(self):
        from experiments.route8.selfplay.actions import features
        with tempfile.TemporaryDirectory() as td:
            e=fake(Path(td));rows=proposals(e.points,e.inp,e.native);model=SelfPolicy()
            with torch.no_grad():
                for p in model.parameters():p.zero_()
            _,_,_,_,_,p,_,kl=distribution(model,features(e.inp,e.entry,rows,e.points),rows,{})
            self.assertAlmostEqual(float(p.sum()),1.,places=6);self.assertLess(abs(float(kl)),1e-6)

    def test_rotating_candidates_legal_and_root_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            e=fake(Path(td));cfg={'proposal':'rotating'}
            self.assertEqual(roots(e.inp),candidates(e,0,cfg)[0]);np.random.seed(7)
            a=candidates(e,1,cfg)[0];b=candidates(e,1,cfg)[0]
            self.assertNotEqual(a,b)
            for r in a+b:
                if 'remove' in r:
                    y=apply(e.points,r);self.assertEqual(counts(y)[:2],[r['n0'],r['n1']])
                    self.assertTrue(np.array_equal(y.min(0),e.points.min(0)))
                    self.assertTrue(np.array_equal(y.max(0),e.points.max(0)))

    def test_score_function_sign_and_baseline(self):
        z=torch.tensor([.2,-.3,.1],dtype=torch.float64,requires_grad=True);p=z.softmax(0)
        reward=torch.tensor([.2,-.1,.05],dtype=torch.float64)
        exact=torch.autograd.grad(-(p*reward).sum(),z,retain_graph=True)[0]
        estimated=torch.autograd.grad(-(p.detach()*(reward-.07)*p.log()).sum(),z)[0]
        self.assertTrue(torch.allclose(exact,estimated,atol=1e-12))

    def test_two_step_prefix_credit_is_unbiased(self):
        # Rootには最終報酬、後続には行動前prefixとの差を使う。小さな全行動空間で検算する。
        root=torch.tensor([.2,-.1],dtype=torch.float64,requires_grad=True)
        follow=torch.tensor([[.1,.3,-.2],[-.2,.4,.1]],dtype=torch.float64,requires_grad=True)
        p=root.softmax(0);q=follow.softmax(1);joint=p[:,None]*q
        final=torch.tensor([[.02,.06,-.03],[.05,-.01,.08]],dtype=torch.float64)
        prefix=torch.tensor([.025,.04],dtype=torch.float64)
        exact=torch.autograd.grad(-(joint*final).sum(),(root,follow),retain_graph=True)
        estimate=-(joint.detach()*(final*p.log()[:,None]+(final-prefix[:,None])*q.log())).sum()
        measured=torch.autograd.grad(estimate,(root,follow))
        for a,b in zip(exact,measured):self.assertTrue(torch.allclose(a,b,atol=1e-12))

    def test_root_trust_and_shared_gradients(self):
        config=dict(lr=.01,guard=True,regularizer='entropy',beta=1e-4,
            root_step_kl=1e-8,root_step_max_kl=5e-8,root_anchor_kl=1e-6)
        with tempfile.TemporaryDirectory() as td:
            e=fake(Path(td));from experiments.route8.selfplay.actions import features
            rows=roots(e.inp);inputs=features(e.inp,e.entry,rows)
            learner=Learner(INITIAL,config,[(inputs,rows)])
            _,t,_=choose(learner.model,e,0,config);t['prefix']=0.
            record=dict(final_reward=.1,root_reward=.1,actions=[{'Actual_compression_percent':-1.}])
            before=learner.probabilities();m=learner.update([([t],record)]);after=learner.probabilities()
            self.assertTrue(np.isfinite(m['PG_l2']));self.assertGreater(m['Root_l2'],0)
            self.assertLessEqual(mean_kl(before,after)[0],1.1e-8)
            self.assertEqual(m['Follow_l2'],0.)

    def test_save_resume_rng_and_optimizer(self):
        c=dict(lr=1e-4,guard=False,regularizer='entropy',beta=1e-4)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);a=Learner(INITIAL,c);a.save(p/'x.pth',{});expected=torch.rand(5)
            b=Learner(INITIAL,c);b.resume(p/'x.pth')
            self.assertTrue(torch.equal(expected,torch.rand(5)))
            self.assertEqual(a.optimizer.state_dict()['state'].keys(),b.optimizer.state_dict()['state'].keys())
            for x,y in zip(a.model.parameters(),b.model.parameters()):self.assertTrue(torch.equal(x,y))

    def test_local_trust_without_permanent_anchor(self):
        cfg=dict(lr=1e-4,guard=True,regularizer='entropy',beta=1e-4,
            root_step_kl=1e-4,root_step_max_kl=5e-4,root_anchor_kl=None,root_anchor_max_kl=None)
        with tempfile.TemporaryDirectory() as td:
            from experiments.route8.selfplay.actions import features
            e=fake(Path(td));rows=roots(e.inp);inputs=features(e.inp,e.entry,rows)
            learner=Learner(INITIAL,cfg,[(inputs,rows)]);_,t,_=choose(learner.model,e,0,cfg);t['prefix']=0.
            record=dict(final_reward=.1,root_reward=.1,actions=[{'Actual_compression_percent':-1.}])
            m=learner.update([([t],record)])
            self.assertTrue(m['root_KL_measured']);self.assertTrue(m['accepted'])
            self.assertGreater(m['parameter_update_l2'],0.);self.assertLessEqual(m['root_step_KL'],1e-4)

    def test_unguarded_update_matches_v1(self):
        from experiments.route8.selfplay.learning import Learner as Old
        from models.route8.self_policy import StateBaseline
        cfg=dict(lr=1e-4,guard=False,regularizer='entropy',beta=1e-4)
        with tempfile.TemporaryDirectory() as td:
            e=fake(Path(td));a=Learner(INITIAL,cfg)
            b=Old.__new__(Old);b.model=copy.deepcopy(a.model);b.mode='prefix';b.step=0;b.critic=StateBaseline()
            b.optimizer=torch.optim.Adam([p for p in b.model.parameters() if p.requires_grad],lr=1e-4)
            b.optimizer.load_state_dict(copy.deepcopy(a.optimizer.state_dict()))
            b.critic_optimizer=torch.optim.Adam(b.critic.parameters(),lr=3e-4)
            records=[]
            for m in (a.model,b.model):
                ts=[]
                for phase in (0,1):
                    _,t,_=choose(m,e,phase,cfg,True);t['prefix']=phase*.02;t['state']=torch.zeros(68);ts.append(t)
                records.append((ts,dict(final_reward=.05,root_reward=.02,actions=[dict(Actual_compression_percent=-1.,d1_psnr=60.,d2_psnr=62.)])))
            a.update([records[0]]);b.update([records[1]])
            for x,y in zip(a.model.parameters(),b.model.parameters()):
                self.assertTrue(torch.allclose(x,y,atol=1e-7,rtol=1e-7))

    def test_formal_invalid_not_accepted(self):
        from .experiment import vector
        rows=[dict(method='Network',metric=m,interpolator='akima',valid=3,total=4,formal_BD=-6.) for m in ['d1','d2']]
        self.assertIsNone(vector(rows))


if __name__=='__main__':unittest.main()
