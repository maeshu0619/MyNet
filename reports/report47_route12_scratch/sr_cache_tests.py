import tempfile
import unittest
from pathlib import Path
import numpy as np
from .cached_sr_worker import sr_key,SRStore


class SRCacheTests(unittest.TestCase):
    def test_every_decoder_dependency_and_order_is_part_of_key(self):
        args=[np.array([[0,1,2,3],[0,4,5,6]],np.int32),np.ones((2,1),np.float32),[1,1,1],[8,4],[0,0,0],1.75,True,(5,(1,))]
        key=sr_key(*args)
        self.assertEqual(key,sr_key(*args))
        for index,value in [(0,args[0][::-1]),(1,np.zeros((2,1),np.float32)),(2,[2,2,2]),(3,[9,4]),(4,[1,0,0]),(5,2.),(6,False),(7,(5,(2,)))]:
            other=list(args);other[index]=value
            self.assertNotEqual(key,sr_key(*other))
    def test_immutable_artifact_restore_and_bounded_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            for name in ['decoded.ply','final_logits.npz']:(a/name).write_bytes(name.encode())
            store=SRStore(capacity=1);store.put('first',a,True);SRStore.restore(store.get('first'),b)
            for name in ['decoded.ply','final_logits.npz']:self.assertEqual((a/name).read_bytes(),(b/name).read_bytes())
            store.put('second',b,True);self.assertIsNone(store.get('first'));self.assertIsNotNone(store.get('second'))


if __name__=='__main__':unittest.main()
