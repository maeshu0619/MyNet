import copy,struct,tempfile,unittest
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch,Mock
from .planning_input import complete_count_metadata,Corpus
from experiments.route9_count_joint.collect import SIDE,signature

class CountMetadataTests(unittest.TestCase):
    def test_legacy_counts_and_stream_validation(self):
        points=np.array([[0,0,0],[1,0,0],[4,0,0]],dtype=np.int64)
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder);main=p/'main';side=p/'side';low=p/'low'
            main.write_bytes(b'payload');low.write_bytes(b'ordered-x2')
            side.write_bytes(SIDE.pack(b'MYSP0001',0,2,2.,0.,0.,0.,2,0)+struct.pack('<QQ',3,2))
            row=dict(voxel_size=2.,bits=8*(main.stat().st_size+side.stat().st_size),actual=dict(streams=[str(main),str(side)],low=str(low)))
            original=copy.deepcopy(row)
            with self.assertRaises(KeyError):signature(row)
            fixed=complete_count_metadata(row,points)
            self.assertEqual((fixed['n0'],fixed['n1'],fixed['n2']),(3,2,2))
            self.assertEqual(signature(fixed)['counts'],[3,2]);self.assertEqual(row,original)
            with self.assertRaises(ValueError):complete_count_metadata(dict(row,n0=4),points)
            with self.assertRaises(ValueError):complete_count_metadata(row,points[:2])
            full=dict(fixed,actual=dict(fixed['actual'],native_context='context.npz'))
            legacy=dict(row,actual=dict(row['actual']));del legacy['actual']['low']
            plan=SimpleNamespace(apply=lambda x:x)
            env=SimpleNamespace(grid=points,completed_plan=plan,root_plan=plan,encode=Mock(return_value=full))
            corpus=Corpus.__new__(Corpus);corpus.records={'x':{}}
            corpus.envs=SimpleNamespace(get=lambda record:env);corpus.native_curve=lambda name:[]
            with patch('experiments.route12.planning_input.State',return_value=SimpleNamespace()) as state:
                corpus.state_from('x',1.,247,legacy,legacy)
                supplied=state.call_args.args[3]
                self.assertIs(supplied['anchor'],full);self.assertIs(supplied['root'],full)
            self.assertEqual(env.encode.call_count,1)
            env.encode.return_value=dict(full,bits=full['bits']+8)
            with self.assertRaises(ValueError):corpus.state_from('x',1.,247,legacy,legacy)
