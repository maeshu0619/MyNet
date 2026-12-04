"""独立診断だけの検査。訓練・Codec・既存テストを変更しない。"""
import unittest
import numpy as np
from scipy.interpolate import PchipInterpolator,Akima1DInterpolator
from experiments.route6_diagnosis.structure import compare,null_pairs,null_adjust_coordinates
from experiments.route6_diagnosis.oracle import cubics,integrate,enumerate_oracle


class AuditTests(unittest.TestCase):
    def test_add_is_visible_via_N0(self):
        a=np.array([[0,0,0],[1,0,0]]);b=np.vstack([a,[0,1,0]])
        r=compare(a,b);self.assertTrue(r['X2_unchanged']);self.assertFalse(r['codec_representation_unchanged'])

    def test_X2_swap_cardinality_is_not_invariance(self):
        a=np.array([[0,0,0],[4,0,0]]);b=np.array([[0,0,0],[8,0,0]])
        r=compare(a,b);self.assertEqual(r['delta_N2'],0);self.assertFalse(r['X2_unchanged'])

    def test_balanced_fine_pair_is_invariant(self):
        a=np.array([[0,0,0],[1,0,0],[4,0,0]]);b=np.array([[0,1,0],[1,0,0],[4,0,0]])
        result,proof=null_pairs(a,b)
        self.assertTrue(proof['structure']['codec_representation_unchanged'])
        self.assertFalse(np.array_equal(a,result))

    def test_vector_integrals_match_scipy_per_curve(self):
        rng=np.random.RandomState(4);x=np.cumsum(rng.uniform(.05,3,(40,9)),axis=1)
        y=np.cumsum(rng.uniform(.001,.4,(40,9)),axis=1);low=x[:,0]+.05;high=x[:,-1]-.04
        for name,klass in [('akima',Akima1DInterpolator),('pchip',PchipInterpolator)]:
            values=integrate(x,cubics(x,y,name),low,high)
            reference=np.array([klass(a,b).integrate(l,h)for a,b,l,h in zip(x,y,low,high)])
            np.testing.assert_allclose(values,reference,atol=1e-11,rtol=1e-12)
            with self.assertRaises(ValueError):integrate(x,cubics(x,y,name),x[:,0]-.1,high)

    def test_context_dependent_null_adjust_removal(self):
        final=np.array([[2,0,0],[4,0,0],[5,0,0],[6,0,0]])
        plan=[dict(operation='Adjust',remove_coords=[[3,0,0]],add_coords=[[4,0,0]])]
        result,proof=null_adjust_coordinates(final,plan,undo=True)
        self.assertTrue(proof['structure']['codec_representation_unchanged'])
        self.assertTrue(any(np.array_equal(p,[3,0,0])for p in result))

    def test_exhaustive_oracle_known_constant_saving(self):
        base=[dict(bits=1000-90*i,bpp=(1000-90*i)/1000,d1_psnr=70-2*i,d2_psnr=71-2*i,voxel_size=i+1)for i in range(9)]
        better=[dict(r,bits=.95*r['bits'],bpp=.95*r['bpp'])for r in base]
        result=enumerate_oracle(base,dict(NoEdit=base,Better=better),batch=64)
        self.assertEqual(result['valid_combinations'],512)
        for method in ['pchip','akima']:
            value=result['methods'][method]['best']['joint_fixed']
            np.testing.assert_allclose(value['fixed_BD'],[-5.,-5.],atol=1e-9)
            self.assertEqual(value['choices'],['Better']*9)

    def test_exact_knot_and_no_extrapolation(self):
        from experiments.route6_diagnosis.analyze import matched
        base=[dict(bits=100*2**i,d1_psnr=50+5*i)for i in range(4)]
        for method in ['akima','pchip']:
            self.assertEqual(matched(base,base[2],'d1',method)['rate_percent'],0.)
            self.assertIsNone(matched(base,dict(bits=90,d1_psnr=49.),'d1',method)['rate_percent'])

    def test_joint_context_changes_invariance(self):
        from experiments.route6_diagnosis.audit_saved import events
        gt=np.array([[2,0,0],[3,0,0],[6,0,0]])
        plan=[dict(operation='Add',remove_coords=[],add_coords=[[5,0,0]]),
              dict(operation='Adjust',remove_coords=[[3,0,0]],add_coords=[[4,0,0]])]
        final=np.array([[2,0,0],[4,0,0],[5,0,0],[6,0,0]])
        history=events(gt,final,plan)
        self.assertTrue(history[1]['immediate_invariant'])
        alone=np.array([[2,0,0],[4,0,0],[6,0,0]])
        self.assertFalse(compare(gt,alone)['codec_representation_unchanged'])


if __name__=='__main__':unittest.main()
