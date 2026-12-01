"""Decode two saved physical streams; no encoding, search or checkpoint updates."""
import argparse
import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.route5_actual import default_settings
from utils.bdrate.io import write_geometry,save_json,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(0);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    settings=default_settings();source=ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py'
    spec=importlib.util.spec_from_file_location('phase25_native_decoder',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    encoder=module.SparsePCGCEncoder(SimpleNamespace(device='cuda',mode='dense_lossy',ckptdir=Path(settings['sp_checkpoint']),
        ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
    for model in (encoder.coder.basic_coder.model,encoder.coder.model_AE,encoder.coder.model_SR):model.eval()
    records=[]
    for fi in (0,1):
        case=ROOT/('experiments/route5_phase25/expanded_context32/frame%d_high_p_X2_add'%fi)
        data=json.loads((case/'measurement.json').read_text());streams=data['Actual']['streams']
        before={s:sha256(s)for s in streams};side=Path(streams[1]).read_bytes()
        fmt='<8sBId3dIQ';n=struct.calcsize(fmt)
        magic,ae,sr,voxel,x,y,z,count,bytes_ae=struct.unpack(fmt,side[:n])
        if magic!=b'MYSP0001'or ae!=0 or sr!=2 or count!=2 or bytes_ae!=0 or voxel!=1.:raise ValueError('Unexpected saved codec condition')
        counts=np.frombuffer(side[n:n+8*count],dtype='<u8').tolist();ae_bytes=side[n+8*count:]
        if len(ae_bytes)!=bytes_ae:raise ValueError('Truncated side information')
        with torch.inference_mode():
            basic=encoder.coder.basic_coder;low=basic.decode(basic.unpack_bitstream(streams[0]))
            rec=encoder.coder.upscale(low,None,counts)
            xyz=(rec.C[:,1:].cpu().numpy()+np.array([x,y,z]))*voxel
        destination=root/('frame%d_decoded.ply'%fi);write_geometry(destination,xyz)
        if any(sha256(s)!=h for s,h in before.items()):raise RuntimeError('Saved input stream changed')
        records.append(dict(frame=fi,Original_GT=data['source'],decoded=str(destination),counts=counts,
            stream_sha256=before,physical_bits=data['MINE_bits'],new_encodes=0,new_decodes=1))
    save_json(root/'completed.json',dict(records=records,new_encodes=0,new_decodes=2,scope='diagnostic Oracle plans only'))


if __name__=='__main__':main()
