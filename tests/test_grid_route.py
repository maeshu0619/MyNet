"""Route-4 coordinate/selection/serialization contracts; fixtures are not Actual measurements."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import test_BDrate
from utils.bdrate.grid_route import (quantize_original,physical_output,codec_grid,
    checkpoint_stem,without_switches,network_output)
from utils.bdrate.io import write_geometry,read_vertices


class GridRouteTests(unittest.TestCase):
    def test_quantization_and_fractional_physical_roundtrip(self):
        raw=np.array([[1,2,3],[1,2,3],[3,4,5],[10,8,7]])
        for v in [1.,1.25,1.5,2.,3.,4.]:
            q=quantize_original(raw,v)
            np.testing.assert_array_equal(q,np.unique(np.rint(raw/v),axis=0))
            np.testing.assert_array_equal(codec_grid(physical_output(q,v),v),q)
        # Native int32 truncation of physical 3.75 would destroy grid q=3.
        np.testing.assert_array_equal(codec_grid([[3.75,0,0]],1.25),[[3,0,0]])
        np.testing.assert_array_equal(quantize_original([[1,3,5]],2.),[[0,2,2]])
        raw=np.array([[8,9,10],[1,2,3],[4,5,6]])
        np.testing.assert_array_equal(quantize_original(raw,1.),raw)

    def test_rejects_invalid_coordinates_and_implicit_extra_quantization(self):
        for value in [0,-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):quantize_original([[0,1,2]],value)
        for raw in [[[.3,0,0]],[[-1,0,0]],[[float('nan'),0,0]],[[2**32,0,0]]]:
            with self.assertRaises(ValueError):quantize_original(raw,1.)
        with self.assertRaises(ValueError):physical_output([[1.1,0,0]],1.25)
        with self.assertRaises(ValueError):codec_grid([[3.7,0,0]],1.25)

    def test_names_and_owned_switches(self):
        self.assertEqual(checkpoint_stem('42.pth'),'42')
        for value in ['','../42','a/b','..','a\\b']:
            with self.assertRaises(ValueError):checkpoint_stem(value)
        self.assertEqual(without_switches(['--test_route=4','--bins','1','2','--cpu','--x','3'],{'--test_route','--bins'}),['--cpu','--x','3'])

    def test_exact_route1_delegation_and_physical_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);gt=p/'gt.ply';checkpoint=p/'42.pth'
            write_geometry(gt,[[2,3,4],[3,5,7]]);checkpoint.write_bytes(b'not a model; delegate is mocked')
            config=SimpleNamespace(grid_route4=True,conditioned_network=False,sp_native_bit_depth=10,
                network_extra_args=['--test_route','4','--sparsepcgc_voxel_size','4','--cpu'])
            calls=[]
            def base(args,source,folder,path,point):
                self.assertFalse(args.grid_route4);self.assertIsNone(point)
                self.assertEqual(args.network_extra_args[-12:][0],'--sparsepcgc_scale_ae')
                self.assertIn('--cpu',args.network_extra_args)
                self.assertEqual(args.network_extra_args[args.network_extra_args.index('--test_route')+1],'1')
                self.assertEqual(args.network_extra_args[args.network_extra_args.index('--sparsepcgc_voxel_size')+1],'1')
                folder.mkdir();x,_=read_vertices(source);output=folder/'out.ply';write_geometry(output,x+[1,0,0]);calls.append(x);return output
            output=network_output(config,gt,p/'run',checkpoint,dict(voxel_size=1.25,scale_ae=0,scale_sr=2),base)
            np.testing.assert_array_equal(read_vertices(output)[0],(calls[0]+[1,0,0])*1.25)
            self.assertEqual(config.network_extra_args[1],'4')
            self.assertEqual(json.loads((p/'run/route4_provenance.json').read_text())['checkpoint_name'],'42')
            network_output(config,gt,p/'identity',checkpoint,dict(voxel_size=1.,scale_ae=0,scale_sr=2),base)
            self.assertTrue((p/'identity/quantized_gt.ply').is_symlink())
            self.assertEqual((p/'identity/quantized_gt.ply').read_bytes(),gt.read_bytes())

    def test_parser_selects_named_model_and_rejects_training(self):
        from models.utils.config.args import parse_pugan_args
        def parse(mode,extra=()):
            parser=argparse.ArgumentParser();parser.add_argument('--trainORtest',default=mode)
            with patch.object(sys,'argv',['test.py','--test_route','4','--model-name','42.pth']+list(extra)):
                return parse_pugan_args(parser,'20261129','contract')
        a=parse('test')
        self.assertEqual(a.training_route,4);self.assertFalse(a.test_route);self.assertFalse(a.simple_route)
        self.assertTrue(a.grid_route4);self.assertEqual(Path(a.ckpt).name,'42.pth')
        self.assertEqual((a.pretrained_date,a.pretrained_time),('20261104','174041'))
        self.assertFalse(a.test_force_single_plan_student)
        with self.assertRaisesRegex(ValueError,'does not train'):parse('train')
        with self.assertRaises(ValueError):parse('test',['--test_force_single_plan_student','true'])

    def test_bd_parser_keeps_fixed_ae_sr_sweep_and_explicit_model_name(self):
        with patch.object(test_BDrate,'point_clouds',['/not/executed.ply']):
            a=test_BDrate.parse_args(['--test_route','4','--model-name','42.pth','--checkpoint','/not/executed/42.pth'])
            self.assertTrue(a.grid_route4);self.assertFalse(a.conditioned_network)
            self.assertEqual(a.model_name,'42');self.assertEqual(len(a.points),6)
            self.assertEqual([p['voxel_size'] for p in a.points],[1.,1.25,1.5,2.,3.,4.])
            with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                test_BDrate.parse_args(['--test_route','4','--conditioned-network'])
        with patch.object(test_BDrate,'point_clouds',['/not/executed.ply']), \
                patch('models.utils.config.args.route4_model_name','42'), \
                patch('models.utils.config.args._pretrained_checkpoint_path',return_value='/not/executed/42.pth'):
            a=test_BDrate.parse_args(['--test_route','4'])
            self.assertEqual(a.model_name,'42')

    def test_inverse_scale_is_serialized_and_read_for_reconstruction(self):
        # Fake codec verifies the wrapper contract only, never compression quality.
        from utils.bdrate.learned_worker import sparsepcgc
        class Model:
            def eval(self):pass
        class Basic:
            model=Model();ref_point=None
            def load_data(self,path,voxel_size,posQuantscale):
                self.voxel=voxel_size;xyz=read_vertices(path)[0]
                return SimpleNamespace(C=torch.tensor(np.c_[np.zeros(len(xyz)),xyz],dtype=torch.int32))
            def encode(self,x):self.x=x;return b'contract'
            def pack_bitstream(self,data,path):Path(path).write_bytes(data)
            def unpack_bitstream(self,path):return Path(path).read_bytes()
            def decode(self,data):return self.x
        class Coder:
            basic_coder=Basic();model_AE=Model();model_SR=Model()
            def downscale(self,x,scale_AE,scale_SR):return x,None,[len(x.C)]*(scale_AE+scale_SR)
            def upscale(self,x,ae,counts):return x
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);src=p/'grid.ply';write_geometry(src,[[3,4,5],[7,8,9]])
            ck=p/'codec.pth';ck.write_bytes(b'fixture')
            encoder=SimpleNamespace(torch=torch,coder=Coder())
            settings=dict(sp_checkpoint=str(ck),sp_ae_checkpoint=str(ck),sp_sr_checkpoint=str(ck),grid_route4=True,route4_output_voxel_size=1.25)
            result=sparsepcgc(dict(folder=str(p),source=str(src),point=dict(scale_ae=0,scale_sr=2,voxel_size=1.),settings=settings),encoder=encoder)
            self.assertEqual(encoder.coder.basic_coder.voxel,1.)
            raw=(p/'geometry.side.bin').read_bytes();head=struct.unpack('<8sBId3dIQ',raw[:struct.calcsize('<8sBId3dIQ')])
            self.assertEqual(head[3],1.25)
            np.testing.assert_array_equal(read_vertices(p/'decoded.ply')[0],np.array([[3,4,5],[7,8,9]])*head[3])
            self.assertEqual(result['serialized_output_voxel_size'],1.25)


if __name__=='__main__':unittest.main()
