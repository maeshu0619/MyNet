"""実Codecを実行しない離散確率・合法性・報酬・保存復元検証。"""
import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from models.route8.self_policy import SelfPolicy
from experiments.route8.selfplay.actions import proposals,apply,counts
from experiments.route8.selfplay.environment import reward

class Tests(unittest.TestCase):
    def test_probability(self):
        m=SelfPolicy();c=torch.zeros(68);a=torch.randn(5,11);e=torch.zeros(5,12);s=torch.zeros(5,41)
        score,labels,groups,f,mix=m.distribution(c,a,e,s,['A','A','B','B','B'])
        joint=torch.zeros(5)
        for i,g in enumerate(groups):joint[g]=f.probs[i]*mix(score[g]).probs
        self.assertAlmostEqual(float(joint.sum()),1.,places=6)
        loss=-joint[2].log();loss.backward();self.assertTrue(torch.isfinite(m.count.scorer[0].weight.grad).all())
    def test_candidate_union_without_teacher_labels(self):
        from unittest.mock import patch
        from experiments.route8.selfplay.actions import roots
        inp=dict(n0=1000,n1=300,n2=100,baseline={'actual':{'streams':['main','side']}})
        with patch('experiments.native_rd_search.pilot.header',return_value={'counts':[1002,301]}):
            a=roots(inp);b=roots(inp,'union')
        key=lambda r:(r['family'],r['n0'],r['n1'])
        self.assertTrue(set(map(key,a))<=set(map(key,b)))
        self.assertEqual(len(b),len(set(map(key,b))))
    def test_exact_score_function(self):
        x=torch.tensor([.1,.3,-.2],requires_grad=True);p=x.softmax(0);r=torch.tensor([-.2,.1,.4])
        expected=torch.autograd.grad((p*r).sum(),x,retain_graph=True)[0]
        estimate=sum(p[i].detach()*(r[i]-.17)*torch.autograd.grad(p[i].log(),x,retain_graph=True)[0] for i in range(3))
        self.assertTrue(torch.allclose(expected,estimate,atol=1e-7))
    def test_joint_score_function(self):
        m=SelfPolicy();score,labels,groups,f,mix=m.distribution(torch.zeros(68),torch.randn(5,11),torch.zeros(5,12),torch.zeros(5,41),['A','A','B','B','B'])
        probs=[];lps=[]
        for k,g in enumerate(groups):
            d=mix(score[g])
            for j in range(len(g)):
                probs.append(f.probs[k]*d.probs[j]);lps.append(f.log_prob(torch.tensor(k))+d.log_prob(torch.tensor(j)))
        target=torch.tensor([.1,-.3,.5,.7,-.1]);p=m.count.scorer[0].weight
        exact=torch.autograd.grad((torch.stack(probs)*target).sum(),p,retain_graph=True)[0]
        estimate=sum(probs[i].detach()*(target[i]-.2)*torch.autograd.grad(lps[i],p,retain_graph=True)[0] for i in range(5))
        self.assertTrue(torch.allclose(exact,estimate,atol=1e-7))
    def test_rng_and_optimizer_resume(self):
        from experiments.route8.selfplay.learning import Learner
        from models.route8.policy import CountPolicy
        from models.route8.features import VERSION
        with tempfile.TemporaryDirectory() as td:
            path=Path(td);seed=path/'init.pth';m=CountPolicy()
            torch.save(dict(schema=VERSION,config=m.config(),model=m.state_dict()),seed)
            a=Learner(seed,'critic')
            score,labels,groups,f,mix=a.model.distribution(torch.zeros(68),torch.randn(2,11),torch.zeros(2,12),torch.ones(2,41),['A','B'])
            lp=f.log_prob(torch.tensor(0))+mix(score[groups[0]]).log_prob(torch.tensor(0))
            trajectory=[dict(logp=lp,entropy=f.entropy(),state=torch.zeros(68),prefix=0.)]
            record=dict(final_reward=.1,actions=[dict(Actual_compression_percent=-1.,d1_psnr=30.,d2_psnr=31.)])
            metric=a.update([(trajectory,record)]);self.assertGreater(metric['parameter_update_l2'],0.)
            self.assertTrue(a.optimizer.state_dict()['state']);a.save(path/'resume.pth',dict(test=True));rng=torch.rand(3)
            b=Learner(seed,'prefix');b.resume(path/'resume.pth')
            self.assertTrue(torch.equal(rng,torch.rand(3)));self.assertEqual(b.mode,'critic')
            self.assertEqual(a.optimizer.state_dict()['state'].keys(),b.optimizer.state_dict()['state'].keys())
            for k,v in a.model.state_dict().items():self.assertTrue(torch.equal(v,b.model.state_dict()[k]))
    def test_geometry(self):
        x=np.asarray([p for p in np.ndindex(12,12,12) if sum(p)%3==0],np.int64)
        n0,n1,n2=counts(x);inp=dict(n0=n0,n1=n1,n2=n2)
        rows=proposals(x,inp,{})
        seen=set()
        for a in rows:
            if 'remove' not in a:continue
            y=apply(x,a);b=counts(y);self.assertEqual(b[:2],[a['n0'],a['n1']]);seen.add(a['family'])
            self.assertTrue(np.array_equal(y.min(0),x.min(0)));self.assertTrue(np.array_equal(y.max(0),x.max(0)))
        self.assertIn('Prune',seen)
    def test_identity_reuses_original_stream(self):
        from experiments.route8.selfplay.environment import Environment
        from experiments.route8.selfplay.actions import digest
        with tempfile.TemporaryDirectory() as td:
            e=Environment.__new__(Environment);e.root=Path(td);e.v=1.;x=np.array([[0,0,0],[1,2,3],[4,5,6]])
            e.grid_key=digest(x);e.prune_key=digest(x[:-1]);e.initial={'prune':{'bits':200}}
            e.gt_state=lambda:{'bits':208,'identity':True}
            self.assertEqual(e.encode(x[::-1])['bits'],208);self.assertTrue(e.encode(x)['identity'])
            self.assertEqual(e.encode(x[:-1][::-1])['bits'],200)
    def test_reward(self):
        base=[dict(bits=b,d1_psnr=q,d2_psnr=q,bpp=b/1000) for b,q in [(100,20),(200,30),(400,40),(800,50)]]
        r,info=reward(base,dict(bits=180,d1_psnr=30,d2_psnr=30))
        self.assertAlmostEqual(r,-np.log(.9));self.assertFalse(info['outside_support'])
        r,info=reward(base,dict(bits=180,d1_psnr=30,d2_psnr=25));self.assertLess(r,0.)
        _,info=reward(base,dict(bits=50,d1_psnr=15,d2_psnr=15));self.assertTrue(info['outside_support'])
    def test_no_structure_average(self):
        m=SelfPolicy();s=torch.zeros(2,41);s[0,8]=1;s[1,9]=1
        with torch.no_grad():m.structure.weight[0,8]=2
        y=m(torch.zeros(68),torch.zeros(2,11),torch.zeros(2,12),s)
        self.assertNotEqual(float(y[0]),float(y[1]))
    def test_quality_not_policy_input(self):
        from experiments.route8.selfplay.actions import features
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'logits.npz';np.savez(p,logits=np.array([-.2,.1,.8]))
            inp=dict(context=np.zeros(68,np.float32),logits=str(p),n0=100,n1=30,n2=8,
                baseline=dict(bits=1000,voxel_size=2.,d1_psnr=10.,d2_psnr=12.),prune=dict(bits=950))
            entry=dict(nearest_median=1.,points=100,density=.2)
            rows=[dict(kind='Count',family='Count',n0=101,n1=30,ratio0=1.01,ratio1=1.)]
            a=features(inp,entry,rows);inp['baseline'].update(d1_psnr=-10000,d2_psnr=10000)
            b=features(inp,entry,rows)
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))

if __name__=='__main__':unittest.main()
