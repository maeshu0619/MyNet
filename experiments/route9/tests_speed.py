"""高速経路の整数集合・観測cache・一行動実行の回帰確認。"""
import hashlib
import itertools
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from utils.bdrate.io import write_geometry
from .array_ops import unique_rows
from .input_integrity import verify
from .feature_cache import context_extra,structural_context
from .tests import fixture,INITIAL
from .learning import action_rollout,rollout
from models.route7.features import context_features
from models.route8.features import context_extra as original_extra
from models.route9.policy import EditingPolicy
from .sampling import choose
from .cached_metric import CachedMetric


class Tests(unittest.TestCase):
    def test_metric_cache_reuses_only_identical_decoded_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);a=d/'a.ply';b=d/'b.ply';a.write_bytes(b'original');b.write_bytes(b'original')
            m=CachedMetric.__new__(CachedMetric);m.root=d/'metric';calls=[]
            def measure(decoded,folder):
                calls.append(str(decoded));return dict(d1_mse=1.,d2_mse=.5)
            m._evaluate=measure
            self.assertFalse(m.evaluate(a,d/'first')['metric_cache_hit'])
            self.assertTrue(m.evaluate(b,d/'second')['metric_cache_hit'])
            b.write_bytes(b'different');self.assertFalse(m.evaluate(b,d/'third')['metric_cache_hit'])
            self.assertEqual(len(calls),2)

    def test_integer_rows_match_all_unique_interfaces(self):
        rng=np.random.RandomState(23);x=rng.randint(-8,9,(300,3))
        for a,b,c in itertools.product((False,True),repeat=3):
            kw=dict(return_index=a,return_inverse=b,return_counts=c)
            expected=np.unique(x,axis=0,**kw);actual=unique_rows(x,**kw)
            if a or b or c:
                for p,q in zip(expected,actual):self.assertTrue(np.array_equal(p,q))
            else:self.assertTrue(np.array_equal(expected,actual))

    def test_integer_rows_empty_and_overflow_fallback(self):
        for x in [np.empty((0,3),np.int64),np.array([[0,0,0],[2**40,2**40,2**40]],np.int64)]:
            self.assertTrue(np.array_equal(unique_rows(x),np.unique(x,axis=0)))

    def test_content_hash_cache_does_not_accept_changed_geometry(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);a=d/'source.ply';b=d/'GT.ply';x=np.arange(18).reshape(6,3)
            write_geometry(a,x);write_geometry(b,x);h=hashlib.sha256(a.read_bytes()).hexdigest()
            verify(a,b,h,d/'proof');verify(a,b,h,d/'proof');b.unlink();write_geometry(b,x+1)
            with self.assertRaises(ValueError):verify(a,b,h,d/'proof')

    def test_fixed_native_stats_match_original(self):
        with tempfile.TemporaryDirectory() as td:
            env=fixture(Path(td));a,b=original_extra(env.inp,env.entry);c,d=context_extra(env.inp,env.entry)
            self.assertTrue(np.array_equal(a,c));self.assertTrue(np.array_equal(b,d))

    def test_updated_context_matches_full_recalculation(self):
        with tempfile.TemporaryDirectory() as td:
            e=fixture(Path(td));grid=e.points;cells=np.unique(grid//4,axis=0);logits=np.load(e.inp['logits'])['logits']
            initial=dict(e.inp,context=context_features(cells,e.inp['n0'],e.inp['n1'],1.,grid,logits))
            initial['context'][0]=np.log(1./e.entry['nearest_median'])
            changed=cells[:-1];n0=e.inp['n0']-3;n1=e.inp['n1']-1
            expected=context_features(changed,n0,n1,1.,grid,logits);expected[0]=initial['context'][0]
            actual=structural_context(initial,changed,n0,n1,e.inp['logits'],len(grid))
            self.assertTrue(np.array_equal(expected,actual))

    def test_packed_proposals_preserve_sample_and_gradient(self):
        with tempfile.TemporaryDirectory() as td:
            e=fixture(Path(td));m=EditingPolicy();m.initialize(INITIAL);cfg=dict(max_decisions=4,scopes=[1,4,16,64])
            settings=dict(temperature=2.5,epsilon=.3,count_width=.04);outputs=[]
            for fast in (False,True):
                e.fast_index=fast;torch.manual_seed(48);a,t,_=choose(m,e,1,cfg,settings,1024)
                g=torch.autograd.grad(t['logp'],[p for p in m.parameters() if p.requires_grad],allow_unused=True)
                outputs.append((a,float(t['logp']),g))
            self.assertEqual(outputs[0][:2],outputs[1][:2])
            for a,b in zip(outputs[0][2],outputs[1][2]):
                self.assertTrue(a is None and b is None or a is not None and b is not None and torch.equal(a,b))

    def test_generator_has_same_terminal_value_as_legacy_rollout(self):
        from types import SimpleNamespace
        row=dict(bits=100,d1_psnr=40.,d2_psnr=42.)
        env=SimpleNamespace(current=row,initial={'baseline':row},inp={},entry={'source':'x','dataset':'toy'},
            invalid=False,last_operations={},frame=SimpleNamespace(base=[]),prepare=lambda v:None,
            transition=lambda a,root:(row,True))
        p=torch.tensor(0.,requires_grad=True);a={'family':'Stop'};t=dict(logp=p,parts={'Root':p},regularizer=p*0)
        with patch('experiments.route9.learning.choose',return_value=(a,t,{'action':a})),patch(
                'experiments.route9.learning.reward',return_value=(0.,{'outside_support':False})):
            expected=rollout(None,env,1,{'max_decisions':4,'structural_budget':1024},{})
            g=action_rollout(None,env,1,{'max_decisions':4,'structural_budget':1024},{})
            self.assertTrue(next(g)['finished'])
            with self.assertRaises(StopIteration) as ended:next(g)
            actual=ended.exception.value
        self.assertEqual(expected[1]['final_reward'],actual[1]['final_reward'])
        self.assertTrue(torch.equal(expected[0][0]['logp'],actual[0][0]['logp']))


if __name__=='__main__':unittest.main()
