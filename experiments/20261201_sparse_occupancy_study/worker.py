"""Resident frozen codec; observation wrappers never alter native tensors."""
import contextlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    import torch
    import numpy as np
    from utils.bdrate.learned_worker import sparsepcgc
    from utils.bdrate.io import save_json
    config=json.loads(Path(sys.argv[1]).read_text());settings=config['settings']
    torch.manual_seed(0);np.random.seed(0);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with Path(config['bootstrap']).open('x') as log,contextlib.redirect_stdout(log):
        path=ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py'
        spec=importlib.util.spec_from_file_location('synthetic_native_encoder',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        encoder=module.SparsePCGCEncoder(SimpleNamespace(device=settings['codec_device'],mode='dense_lossy',
            ckptdir=Path(settings['sp_checkpoint']),ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
        for model in (encoder.coder.basic_coder.model,encoder.coder.model_AE,encoder.coder.model_SR):model.eval()
        # File import avoids colliding with native SparsePCGC's `models` package.
        spec=importlib.util.spec_from_file_location('synthetic_recorder',ROOT/'models/utils/loss/autonomous_codec_context.py')
        observation=importlib.util.module_from_spec(spec);spec.loader.exec_module(observation)
        recorder=observation.NativeOccupancyRecorder(encoder,extended=True)
        encoder._autonomous_context_recorder=recorder
    basic=encoder.coder.basic_coder;observed_encode=basic.encode
    current={}
    def encode(x,*a,**k):
        folder=current['folder'];np.save(folder/'coded_input.npy',x.C[:,1:].detach().cpu().numpy())
        recorder.begin(folder/'sopa_context.npz',dict(AE=0,SR=2,voxel_size=1.,source=current['source']))
        chunks=observed_encode(x,*a,**k)
        current['sopa_stages']=list(recorder.stages)
        current['chunk_bits']=[len(c)*8 for c in chunks]
        if len(current['chunk_bits'])!=recorder.level+1:raise RuntimeError('Native hierarchy/chunk alignment changed')
        recorder.finish()
        return chunks
    basic.encode=encode
    print(json.dumps(dict(ready=True)),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request['command']=='stop':break
        try:
            folder=Path(request['folder']);folder.mkdir(exist_ok=False)
            save_json(folder/'request.json',request)
            current.clear();current.update(folder=folder,source=request['source'])
            started=time.perf_counter()
            with (folder/'native.stdout.txt').open('x') as log,contextlib.redirect_stdout(log):
                r=sparsepcgc(dict(source=request['source'],folder=str(folder),
                    point=dict(scale_ae=0,scale_sr=2,voxel_size=1.),settings=settings),encoder=encoder)
            seconds=time.perf_counter()-started
            chunks=current['chunk_bits'];main=Path(r['streams'][0]).stat().st_size*8
            header=32*(1+len(chunks))
            if sum(chunks)+header!=main:raise RuntimeError('Main stream byte accounting mismatch')
            side=Path(r['streams'][1]).read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt)
            magic,ae,sr,voxel,rx,ry,rz,ncounts,nbytes=struct.unpack(fmt,side[:size])
            if (magic,ae,sr,voxel,rx,ry,rz,ncounts,nbytes)!=(b'MYSP0001',0,2,1.,0.,0.,0.,2,0):raise RuntimeError('Codec coordinate/settings mismatch')
            counts=np.frombuffer(side[size:size+8*ncounts],dtype='<u8').tolist()
            r.update(codec_and_observer_seconds=seconds,encode_count=1,decode_count=1,
                native_counts=counts,main_pack_header_bits=header,coded_seed_coords_bits=chunks[-1],
                hierarchy_payload_bits=chunks[:-1],sopa_stages=current['sopa_stages'],
                sopa_integer_cdf_nll_bits=sum(s['integer_cdf_nll_bits'] for s in current['sopa_stages']),
                coded_input=str(folder/'coded_input.npy'),sopa_observation=str(folder/'sopa_context.npz'),
                no_training=True)
            save_json(folder/'result.json',r)
            print(json.dumps(dict(ok=True,result=r)),flush=True)
        except Exception:print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)


if __name__=='__main__':main()
