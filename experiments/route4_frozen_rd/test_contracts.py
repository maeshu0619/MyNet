import unittest
import numpy as np
import tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import io
from experiments.route4_frozen_rd.common import grid, compose, canonical


class Contracts(unittest.TestCase):
    def test_quantization_origin_is_inverted_once(self):
        points=np.array([[0,0,0],[3,5,7],[9,8,6]])
        for v in [1,1.25,1.5,1.75,2,2.25,2.5,3,4]:
            for phase in [(0,0,0),(1,0,1),(1,1,1)]:
                q,o=grid(points,v,phase)
                np.testing.assert_array_equal(q,np.unique(np.rint((points-o)/v),axis=0))
                np.testing.assert_array_equal(np.rint(((q*v+o)-o)/v),q)

    def test_priority_prefix_and_move_atomicity(self):
        base=np.array([[0,0,0],[1,0,0],[2,0,0]])
        candidates=[dict(operation='Prune',remove_coords=[[0,0,0]],add_coords=[]),
                    dict(operation='Prune',remove_coords=[[1,0,0]],add_coords=[]),
                    dict(operation='Adjust',remove_coords=[[2,0,0]],add_coords=[[2,1,0]])]
        full,a=compose(base,candidates)
        np.testing.assert_array_equal(full,[[2,1,0]])
        self.assertEqual(a['counts'],dict(Add=0,Prune=2,Adjust=1))
        half,a=compose(base,candidates,.5)
        np.testing.assert_array_equal(half,[[1,0,0],[2,0,0]])
        zero,a=compose(base,candidates,0)
        np.testing.assert_array_equal(zero,base)

    def test_dependency_is_rejected_when_prerequisite_is_removed(self):
        base=np.array([[0,0,0]])
        candidates=[dict(operation='Prune',remove_coords=[[0,0,0]],add_coords=[]),
                    dict(operation='Add',remove_coords=[],add_coords=[[0,0,0]])]
        _,a=compose(base,candidates,families=('Add',))
        self.assertEqual(a['dependency_rejections'],[1])
        self.assertEqual(a['counts']['Add'],0)

    def test_adjust_bound_is_not_relaxed(self):
        with self.assertRaises(ValueError):
            compose([[0,0,0]],[dict(operation='Adjust',remove_coords=[[0,0,0]],add_coords=[[2,0,0]])])

    def test_normal_orientation_changes_signs_only(self):
        from experiments.route4_frozen_rd.normals import orient_signs
        points=np.array([[x,y,0] for x in range(5) for y in range(5)],dtype=float)
        normals=np.tile([0.,0.,1.],(len(points),1)).astype(np.float32);normals[::2]*=-1
        result,audit=orient_signs(points,normals,8)
        np.testing.assert_array_equal(np.abs(result),np.abs(normals))
        self.assertTrue(np.all(result==result[0]))
        self.assertTrue(audit['unchanged_planes'])

    def test_validation_selection_and_frozen_test_orchestration(self):
        # Synthetic contract fixture ONLY: no measured result or learned model.
        from experiments.route4_frozen_rd import stages as s
        class Fake:
            def __init__(self,folder):
                self.folder=folder;self.protocol=dict(comparison_checkpoint='25');self.journal=io.StringIO()
            def measure(self,gt,v,phase=(0,0,0),strength=1.,families=s.ALL,checkpoint='42',baseline=False,label='',**kw):
                loss=0 if baseline else strength*.08
                bits=100000/v**2*(1 if baseline else 1-strength*(.04 if checkpoint=='42' else .05))
                return dict(gt=gt,voxel_size=v,phase=list(phase),strength=strength,families=list(families),checkpoint=checkpoint,
                    baseline=baseline,label=label,bpp=bits/100000,bits=bits,d1_psnr=70-10*np.log10(v)-loss,
                    d2_psnr=72-10*np.log10(v)-loss,file='synthetic_fixture_not_a_measurement')
        with tempfile.TemporaryDirectory() as tmp:
            fake=Fake(Path(tmp));pilot=[]
            for gt in s.VALIDATION:
                for v in s.VOXELS:pilot.append(fake.measure(gt,v,baseline=True,label='baseline_curve'))
                for phase in s.PHASES:
                    pilot.append(fake.measure(gt,2.,phase,label='B_phase'))
                    pilot.append(fake.measure(gt,2.,phase,label='B_phase',baseline=True))
                for x in [0,.25,.5,.75,1.]:pilot.append(fake.measure(gt,2.,strength=x,label='C_strength'))
                for fam in [('Add',),('Prune',),('Adjust',),('Add','Prune'),('Add','Adjust'),('Prune','Adjust')]:
                    pilot.append(fake.measure(gt,2.,families=fam,label='C_family'))
                pilot.append(fake.measure(gt,2.,checkpoint='25',label='checkpoint_comparison'))
            with patch.object(s,'records',return_value=pilot),patch.object(s,'verify_regression'):
                s.select(fake)
            with patch.object(s,'transform_decoded',side_effect=lambda study,gt,row,kind:dict(row,postdecode=kind)):
                s.test(fake)
            import json
            results=json.loads((fake.folder/'test_outcomes.json').read_text())
            self.assertEqual(len(results),32)
            selection=json.loads((fake.folder/'selection.json').read_text())
            self.assertEqual(len(selection['methods']['A_steps']['voxels']),9)
            self.assertTrue(selection['frozen_before_test'])


if __name__=='__main__':unittest.main()
