import csv,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from experiments.route10.evaluation import candidates,choose
from experiments.route10.proposal import Actor
from .shared_policy import proposals,select,completed_plan
from .validation_guard import preserve
from .safe_monitor import png,plt,render,read
from experiments.route10.monitor import save_csv,episodes


class Space:
    def __init__(self):self.calls=0
    def propose(self,draw,banned=(),allow_keep=True):
        self.calls+=1
        x=[[0.]*19 for _ in range(3)]
        for i,v in enumerate(x):v[0]=i/6;v[2]=i/7
        index=draw.pick('source',x)
        point=np.array([[index,self.calls,0]],np.int64)
        return point,dict(source=[[self.calls,0,0]],family='merge'),x[index]

class SharedTests(unittest.TestCase):
    def test_large_csv_field_roundtrip_and_limit_restore(self):
        previous=csv.field_size_limit()
        try:
            csv.field_size_limit(131072)
            with tempfile.TemporaryDirectory() as folder:
                path=Path(folder)/'training.csv'
                payload='candidate,"trace"\r\n'+('座標'*100000)
                with path.open('w',newline='') as handle:
                    writer=csv.DictWriter(handle,fieldnames=['step','cf_details'])
                    writer.writeheader();writer.writerow(dict(step=100,cf_details=payload))
                with path.open(newline='') as handle:
                    with self.assertRaises(csv.Error):list(csv.DictReader(handle))
                self.assertEqual(read(path),[dict(step='100',cf_details=payload)])
                self.assertEqual(csv.field_size_limit(),131072)
        finally:csv.field_size_limit(previous)
    def test_csv_read_error_restores_limit(self):
        previous=csv.field_size_limit()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'training.csv';path.write_bytes(b'header\n\xff\n')
            with self.assertRaises(UnicodeDecodeError):read(path)
        self.assertEqual(csv.field_size_limit(),previous)
    def state(self):return SimpleNamespace(q=3.,actions=lambda:space)
    def test_legacy_candidates(self):
        actor=Actor();corpus=SimpleNamespace(space_digest=lambda s,p:p.tobytes().hex())
        preview=SimpleNamespace(features=lambda *a:dict(rate=-1,geometry=[0]*4))
        global space
        space=Space();old=candidates(corpus,preview,self.state(),actor)
        space=Space();new,draws=proposals(corpus,preview,self.state(),actor)
        self.assertEqual([(v['id'],v['plan'],v['x'],v['probability']) for v in old],[(v['id'],v['plan'],v['x'],v['probability']) for v in new])
        scorer=lambda f,x:torch.tensor([1.+x[0],2.+x[0]])
        self.assertIs(select(new,scorer)[0],choose(new,scorer))
    def test_sampler_probabilities(self):
        options=[dict(features={},x=[v]) for v in (-1.,2.)]
        scorer=lambda f,x:torch.tensor(x*2)
        rng=torch.Generator().manual_seed(19)
        counts=[0]*3
        for _ in range(2000):
            pick,a=select(options,scorer,rng,.45);counts[a['index']]+=1
            self.assertAlmostEqual(sum(a['selection_distribution']),1.,places=6)
        self.assertTrue(abs(counts[2]/2000-.7)<.04)
    def test_stage_selection_branches(self):
        options=[dict(features={},x=[v]) for v in (-1.,2.)]
        scorer=lambda f,x:torch.tensor(x*2)
        rng=torch.Generator().manual_seed(7);explored=0;best=0
        for _ in range(2000):
            _,audit=select(options,scorer,rng,.45,record_branch=True)
            explored+=audit['exploration_branch'];best+=audit['index']==2
        self.assertLess(abs(explored/2000-.45),.04)
        self.assertLess(abs(best/2000-.70),.04)
        self.assertEqual(select(options,scorer,rng,0,record_branch=True)[1]['index'],2)

    def test_validation_rng(self):
        model=torch.nn.Sequential(torch.nn.Linear(2,2),torch.nn.Dropout())
        before=torch.get_rng_state().clone()
        @preserve
        def eval(model):torch.rand(8);return model(torch.ones(2))
        eval(model);self.assertTrue(torch.equal(before,torch.get_rng_state()));self.assertTrue(model.training)
    def test_png_and_failed_replace(self):
        with tempfile.TemporaryDirectory() as path:
            p=Path(path)/'plot.png';fig=plt.figure();png(fig,p);old=p.read_bytes()
            fig=plt.figure()
            with patch.object(fig,'savefig',side_effect=OSError('test')):
                with self.assertRaises(OSError):png(fig,p)
            self.assertEqual(p.read_bytes(),old)
            with Image.open(p) as image:image.verify()
    def test_multiple_episodes_csv_replot(self):
        with tempfile.TemporaryDirectory() as path:
            p=Path(path);history=[]
            for step in range(1,5):
                history.append(dict(step=step,family='Keep',loss=float(step),com=-.01,geom=.02,measured_rd=.01,
                    epsilon=.4,temperature=1.,grad_first=.1,grad_second=.2,seconds=.5))
                if step%2==0:
                    save_csv(p/'training.csv',history);save_csv(p/'episodes.csv',episodes(history,2,extra_metrics=('com','geom','measured_rd')))
                    rng_state=torch.get_rng_state().clone();render(p);self.assertTrue(torch.equal(rng_state,torch.get_rng_state()))
                    with Image.open(p/'total_loss.png') as im:im.verify()
            self.assertEqual(len(list(p.glob('*.png'))),12)

if __name__=='__main__':unittest.main()
