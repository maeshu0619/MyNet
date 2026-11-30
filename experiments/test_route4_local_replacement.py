"""Synthetic legality checks, never reported as codec performance evidence."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np

from experiments.route4_local_replacement import Generator, PROFILES, edit
from experiments.route4_frozen_rd.common import compose
from utils.bdrate.io import _ply_module


class LocalContracts(unittest.TestCase):
    def test_proposal_legality_and_unchanged_source(self):
        base=np.array([[x,y,1] for x in range(6) for y in range(6)]+[[0,0,0],[5,5,2]])
        candidates=[edit('Add',add=[p]) for p in [[1,1,2],[2,1,2],[4,1,2],[4,4,2]]]
        candidates += [edit('Prune',[p]) for p in [[1,1,1],[2,2,1],[3,3,1],[4,4,1]]]
        candidates += [edit('Adjust',[p],[np.array(p)+[0,0,1]]) for p in [[1,2,1],[2,3,1],[3,4,1],[4,2,1]]]
        original=copy.deepcopy(candidates)
        groups={'Add.right':[2,3],'Adjust.all':[8,9,10,11],'Prune.all':[4,5,6,7]}
        with tempfile.TemporaryDirectory() as directory:
            normals=Path(directory)/'normals.ply'
            assert _ply_module().write_ply(str(normals),[base.astype(float),np.tile([0.,0.,1.],(len(base),1))],['x','y','z','nx','ny','nz'])
            class FakeStudy:
                def plan(self,*a):return {'candidates':candidates}
                def partition(self,*a):return base,self.plan(),groups
                def xyz(self,*a):return base.astype(float)
                def normals(self,*a):return normals
            generator=Generator(FakeStudy(),'synthetic',1.)
            for name in PROFILES:
                with self.subTest(profile=name):
                    spec=generator.generate(name)
                    plan=[spec['replace'].get(i,candidates[i]) for i in generator.keep]+spec['extra']
                    plan.sort(key=lambda c:['Add','Prune','Adjust'].index(c['operation']))
                    edited,audit=compose(base,plan)
                    self.assertEqual(audit['dependency_rejections'],[])
                    self.assertTrue(np.all(edited>=base.min(0)) and np.all(edited<=base.max(0)))
                    self.assertEqual(len(set(map(tuple,edited))),len(edited))
                    for c in plan:
                        if c['operation']=='Adjust':
                            d=np.array(c['add_coords'][0])-c['remove_coords'][0]
                            self.assertGreater(np.max(np.abs(d)),0)
                            self.assertLessEqual(np.max(np.abs(d)),1)
                    for p in spec['provenance']:
                        if name=='adjust_reverse':
                            np.testing.assert_equal(np.array(p['new'])-p['source'],np.array(p['source'])-p['original'])
                        if name=='adjust_orthogonal':
                            self.assertEqual(np.dot(np.array(p['new'])-p['source'],np.array(p['original'])-p['source']),0)
                        if name.startswith('prune_'):
                            self.assertNotIn(tuple(p['new']),generator.original_prunes)
            self.assertEqual(candidates,original)


if __name__=='__main__':unittest.main()
