"""Exact occupancy transactions; these are not compression performance tests."""
import unittest
import numpy as np

from models.utils.pointcloud.packed_voxel_set import PackedVoxelSet
from models.utils.pointcloud.conditional_patch_geometry import apply_compiled


class OccupancyTests(unittest.TestCase):
    def test_boundaries_duplicates_fractions_and_set_comparisons(self):
        values=[(-2**20,0,0),(2**20-1,-1,5),(2**20,0,0),
                (2**35,-2**35,3),(.5,2,3),(1,2,3),(1.,2.,3.)]
        rows=np.asarray(values)
        expected=set(map(tuple,rows));actual=PackedVoxelSet(rows)
        self.assertEqual(set(actual),expected)
        self.assertTrue(expected<=actual)
        self.assertTrue(actual<=expected)
        self.assertFalse({(8,9,10)}<=actual)
        actual.difference_update(actual)
        self.assertEqual(len(actual),0)

    def test_random_updates_match_python_set(self):
        rng=np.random.RandomState(13)
        rows=rng.randint(-50,51,(2000,3))
        expected=set(map(tuple,rows));actual=PackedVoxelSet(rows)
        for _ in range(2000):
            row=tuple(rng.randint(-50,51,3))
            if rng.rand()<.5:expected.add(row);actual.add(row)
            else:expected.discard(row);actual.discard(row)
            self.assertEqual(row in actual,row in expected)
            self.assertEqual(len(actual),len(expected))
        self.assertEqual(set(actual),expected)

    def test_shared_budget_legality_and_compilation_are_unchanged(self):
        rows=np.asarray(list(np.ndindex(5,5,5)))
        old=set(map(tuple,rows));new=PackedVoxelSet(rows)
        limits=dict(Add=10,Prune=10,Adjust=10)
        used_old=dict.fromkeys(limits,0);used_new=used_old.copy()
        plans=[dict(Add=[],Prune=[(2,2,2)],Adjust=[]),
               dict(Add=[],Prune=[],Adjust=[((2,2,1),(2,2,2))]),
               dict(Add=[(2,2,1)],Prune=[],Adjust=[]),
               dict(Add=[(2,2,1)],Prune=[],Adjust=[]),
               dict(Add=[],Prune=[(10,10,10)],Adjust=[])]
        for plan in plans:
            self.assertEqual(apply_compiled(old,plan,limits,used_old),
                             apply_compiled(new,plan,limits,used_new))
            self.assertEqual(old,set(new));self.assertEqual(used_old,used_new)


if __name__=='__main__':unittest.main()
