"""Unit fixtures only: exact-charge profiles and physical stream parser."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from plan_profiles import sample_profile
from stream_audit import breakdown,unpack
from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy,NativeSOPAContext
from models.utils.pointcloud.route5_actions import prepare_support,build_context_menu,execute_plan


class DiagnosticsTests(unittest.TestCase):
    def test_profile_charge_legality_and_SR_structure(self):
        torch.set_num_threads(2);rng=np.random.RandomState(8)
        x=np.stack(np.meshgrid(*[np.arange(32)]*3,indexing='ij'),-1).reshape(-1,3)
        x=x[((x//4).sum(1)%7!=0)&(rng.rand(len(x))<.4)]
        h=build_hierarchy(torch.tensor(x),neighbors=False);support=prepare_support(h)
        q=torch.cartesian_prod(*(torch.arange(8)for _ in range(3)))
        occupied={tuple(a)for a in h.levels[2].coordinates[:,1:].tolist()}
        label=torch.tensor([tuple(a)in occupied for a in q.tolist()])
        p=torch.where(label,torch.tensor(.3),torch.tensor(.8))
        c=torch.cat((torch.zeros(len(q),1,dtype=torch.long),q),1)
        context=NativeSOPAContext(h.levels[0].coordinates,{2:(c,p,label)})
        menu=build_context_menu(h,context,support,.03,128,17)
        for budget in (32,128):
            for profile in ('favourable_mix','SR_control'):
                action=sample_profile(menu,support,budget,profile)
                edited,op=execute_plan(h.levels[0].coordinates,menu,action)
                self.assertEqual(op['realized_charge'],budget)
                self.assertEqual(op['Add'],budget//(8 if profile=='favourable_mix'else 16))
                self.assertEqual(len(torch.unique(edited,dim=0)),len(edited))
                if profile=='SR_control':
                    self.assertEqual(set(map(tuple,torch.div(edited,4,rounding_mode='floor').tolist())),occupied)

    def test_physical_parser_closes_exactly(self):
        def pack(blocks):return np.array([len(blocks)]+[len(b)for b in blocks],dtype='<u4').tobytes()+b''.join(blocks)
        with tempfile.TemporaryDirectory()as folder:
            root=Path(folder);level=pack([b'unit']*8)
            seed=np.array([[0,0,0],[1,2,3]],dtype='<i2').tobytes()
            main=root/'main.bin';main.write_bytes(pack([level,seed]));side=root/'side.bin';side.write_bytes(b'unit_test')
            ctx=root/'context.npz';np.savez(ctx,sopa_stages=json.dumps([dict(level=0,integer_cdf_nll_bits=20.)]))
            result=breakdown(dict(streams=[str(main),str(side)],native_context=str(ctx)))
            self.assertEqual(result['physical_bits'],8*(main.stat().st_size+side.stat().st_size))
            self.assertEqual(result['levels'][0]['header_bits'],288)
            self.assertEqual(result['levels'][0]['arithmetic_bits'],256)
            self.assertEqual(result['total_integer_CDF_NLL'],20.)
            with self.assertRaises(ValueError):unpack(main.read_bytes()+b'extra')


if __name__=='__main__':unittest.main()
