"""独立runnerの単体検証。Nativeとの一致はActual対照で別途検証する。"""
import sys
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from experiments.native_rd_search.pilot import score
from experiments.route5_spatial.sr_diagnosis import correct_counts
from experiments.route6_diagnosis.structure import compare
from utils.bdrate.curves import bd_rate


class RDOTests(unittest.TestCase):
    def test_fixed_counts_are_real_occupancy(self):
        xyz=np.array(list(np.ndindex(8,8,8)),dtype=np.int64)
        edited,ops=correct_counts(xyz,486,61,0,fit_count_budget=True)
        change=compare(xyz,edited)
        self.assertTrue(change['X2_unchanged']);self.assertEqual(change['N0_after'],486)
        self.assertEqual(change['N1_after'],61);self.assertEqual(ops['Prune']-ops['Add'],26)
        self.assertEqual(len(np.unique(edited,axis=0)),len(edited))

    def test_infeasible_counts_are_not_faked(self):
        xyz=np.array(list(np.ndindex(8,8,8)),dtype=np.int64)
        self.assertIsNone(correct_counts(xyz,512,1,0,fit_count_budget=True))

    def test_score_requires_both_metrics_and_no_extrapolation(self):
        base=[dict(bits=100*(i+1),d1_psnr=40.+i,d2_psnr=42.+i)for i in range(9)]
        row=dict(bits=base[4]['bits'],d1_psnr=44.,d2_psnr=46.)
        worst,_=score(base,row);self.assertEqual(worst,0.)
        row['d2_psnr']=41.;self.assertIsNone(score(base,row)[0])
        row['d2_psnr']=45.;self.assertGreater(score(base,row)[0],0.)

    def test_bdrate_known_reduction_without_rounding(self):
        rates=np.geomspace(.01,1.,9);q=np.linspace(40,70,9)
        for method in ('akima','pchip'):
            value=bd_rate(rates,q,.95*rates,q,method=method)
            self.assertEqual(value['status'],'ok');self.assertAlmostEqual(value['bd_rate_percent'],-5.,places=10)

    def test_curve_rdo_keeps_all_points_and_endpoints(self):
        from experiments.native_rd_search.curve_choice import optimize
        base=[dict(bits=100*(i+1),bpp=.1*(i+1),voxel_size=float(i+1),d1_psnr=40.+i,d2_psnr=42.+i)for i in range(9)]
        pools=[[b,dict(b,bits=.96*b['bits'],bpp=.96*b['bpp'])]for b in base]
        result=optimize(base,base,pools)
        self.assertEqual(result['status'],'ok');self.assertEqual(len(result['mine']),9)
        self.assertEqual(result['mine'][0],base[0]);self.assertEqual(result['mine'][-1],base[-1])
        self.assertLess(result['BD']['d1']['akima']['bd_rate_percent'],0.)
        self.assertLess(result['BD']['d2']['pchip']['bd_rate_percent'],0.)


if __name__=='__main__':unittest.main()
