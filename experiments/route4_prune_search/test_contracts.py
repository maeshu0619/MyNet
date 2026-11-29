import unittest
import math
import numpy as np
from experiments.route4_prune_search.positions import choose
from experiments.route4_prune_search.runner import cost


class Contracts(unittest.TestCase):
    def fixture(self):
        pool=[dict(candidate_id=str(i),pool_index=i,operation='Prune',remove_coords=[[i,0,0]],add_coords=[])for i in range(12)]
        selected=pool[:8]
        return dict(selected=selected,pool=pool,coord=lambda c:tuple(c['remove_coords'][0]),score=lambda c:12-c['pool_index'],
            score_valid=True,score_key='observed_test',risk=lambda c:c['pool_index']if c in selected else 0,
            region=lambda c:c['pool_index']%4)
    def test_replacement_preserves_count_and_is_nontrivial(self):
        d=self.fixture();r,a=choose(d,'replace25')
        self.assertEqual(len(r),8);self.assertEqual(len({d['coord'](c)for c in r}),8)
        self.assertEqual(a['replaced_count'],2);self.assertEqual([c['candidate_id']for c in r],['0','1','2','3','4','5','8','9'])
    def test_replacement_respects_available_candidates(self):
        d=self.fixture();d['pool']=d['selected'];r,a=choose(d,'replace25')
        self.assertEqual(r,d['selected']);self.assertEqual(a['replaced_count'],0)
    def test_score_filter_drops_bottom_scores(self):
        d=self.fixture();r,a=choose(d,'score_drop25')
        self.assertEqual([c['candidate_id']for c in r],list(map(str,range(6))))
    def test_geometry_filter_and_regions(self):
        d=self.fixture();r,_=choose(d,'geometry_drop25');self.assertEqual(len(r),6)
        r,_=choose(d,'region_drop1');self.assertTrue(all(d['region'](c)!=1 for c in r));self.assertEqual(len(r),6)
    def test_same_quality_log_rate_known_percent(self):
        b=[dict(bits=10**(q/10),d1_psnr=q,d2_psnr=q)for q in (10,20,30,40)]
        r=dict(bits=.98*100,d1_psnr=20,d2_psnr=20);c=cost(r,b)
        self.assertAlmostEqual(c['d1']['equal_quality_percent'],-2,places=10)
    def test_parent_completion_stays_legal_and_same_count(self):
        d=self.fixture();d['base']=np.array([[i,0,0]for i in range(12)])
        r,a=choose(d,'parent2_replace25')
        self.assertEqual(len(r),len(d['selected']));self.assertEqual(len({d['coord'](c)for c in r}),8)
        self.assertTrue(all(c in d['pool']for c in r));self.assertEqual(a['parent_stride'],2)
    def test_no_extrapolation(self):
        b=[dict(bits=q,d1_psnr=q,d2_psnr=q)for q in (10,20,30,40)]
        self.assertIsNone(cost(dict(bits=9,d1_psnr=9,d2_psnr=9),b))


if __name__=='__main__':unittest.main()
