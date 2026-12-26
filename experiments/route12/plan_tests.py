import unittest
import numpy as np
from .plan import Plan,Hierarchy,rows,compile_atomic
from .projected import OverlayTree,OverlayGroups
from scipy.spatial import cKDTree
from experiments.route9_rd_explore.swaps import Groups


class Tests(unittest.TestCase):
    def test_atomic_compiler_preserves_dependency_rejections(self):
        from experiments.route11.realization import compose
        x=np.array([[0,0,0],[1,1,1],[2,2,2]])
        actions=[dict(operation='Prune',remove_coords=[[1,1,1]],add_coords=[]),
                 dict(operation='Prune',remove_coords=[[1,1,1]],add_coords=[]),
                 dict(operation='Add',remove_coords=[],add_coords=[[3,3,3]]),
                 dict(operation='Adjust',remove_coords=[[3,3,3]],add_coords=[[3,3,4]]),
                 dict(operation='Add',remove_coords=[],add_coords=[[1,1,1]])]
        for families in (('Prune',),('Add','Prune','Adjust')):
            expected,_=compose(x,actions,families=families)
            np.testing.assert_array_equal(compile_atomic(x,actions,families).apply(x),expected)

    def test_projected_nearest_distances_with_many_deleted_neighbors(self):
        rng=np.random.default_rng(11)
        x=rows(rng.integers(0,24,size=(100,3)))
        y=rows(np.r_[x[-7:],[[27,27,27],[28,28,28]]])
        plan=Plan.difference(x,y)
        queries=rng.normal(12,10,size=(70,3))
        distance=OverlayTree(x,plan).query(queries)[0]
        np.testing.assert_array_equal(distance,cKDTree(y).query(queries)[0])
        y=rows(np.r_[x[3:],[[12,12,12]]])
        distance=OverlayTree(x,Plan.difference(x,y)).query(queries)[0]
        np.testing.assert_array_equal(distance,cKDTree(y).query(queries)[0])

    def test_projected_local_groups(self):
        rng=np.random.default_rng(12)
        x=rows(rng.integers(0,16,size=(200,3)))
        y=rows(np.r_[x[30:],rng.integers(12,20,size=(30,3))])
        plan=Plan.difference(x,y);h=Hierarchy(x,range(1,3))
        keys,counts=h.update(plan,2)
        view=OverlayGroups(Groups(x,4),plan,keys,counts)
        expected=Groups(y,4)
        for i in range(len(keys)):np.testing.assert_array_equal(view[i],expected[i])
        self.assertEqual(h.n0(plan),len(y))

    def test_cancellation_and_restore(self):
        x=np.array([[0,0,0],[1,1,1],[2,2,2]])
        p=Plan(x[:1],[[5,5,5]])
        q=Plan([[5,5,5]],x[:1])
        final=p.then(q,x)
        self.assertEqual(len(final.remove)+len(final.add),0)
        np.testing.assert_array_equal(final.apply(x),x)

    def test_illegal_dependency(self):
        x=np.array([[0,0,0],[1,1,1]])
        p=Plan(x[:1],[[5,5,5]])
        with self.assertRaises(ValueError):p.then(Plan(x[:1],[]),x)
        with self.assertRaises(ValueError):p.then(Plan([],[[5,5,5]]),x)

    def test_random_composition_and_all_hierarchy_counts(self):
        rng=np.random.default_rng(9)
        for _ in range(12):
            x=rows(rng.integers(0,32,size=(300,3)))
            y=rows(np.r_[x[20:],rng.integers(32,40,size=(20,3))])
            z=rows(np.r_[y[10:],x[:5]])
            p,q=Plan.difference(x,y),Plan.difference(y,z)
            fused=p.then(q,x)
            np.testing.assert_array_equal(fused.apply(x),z)
            h=Hierarchy(x)
            for level in range(8):
                keys,counts=h.update(fused,level)
                expected,mass=np.unique(z//2**level,axis=0,return_counts=True)
                np.testing.assert_array_equal(keys,expected)
                np.testing.assert_array_equal(counts,mass)


if __name__=='__main__':unittest.main()
