"""新しい出力先だけでNativeの区間時間とGPU上限を測定する。"""
import argparse
import contextlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def measure(a):
    import numpy as np
    import torch
    from utils.bdrate.io import save_json
    from utils.bdrate.route5_actual import default_settings
    from utils.bdrate.learned_worker import sparsepcgc
    started=time.perf_counter();torch.set_num_threads(a.threads);torch.manual_seed(0)
    gpu=a.device in ('cuda','hybrid')
    if gpu:
        total=torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(a.memory_mib*1024**2/total)
        torch.cuda.reset_peak_memory_stats()
        if a.memory_efficient:
            import MinkowskiEngine as ME
            cm=importlib.import_module('MinkowskiEngine.MinkowskiCoordinateManager')
            cm._minkowski_algorithm=ME.MinkowskiAlgorithm.MEMORY_EFFICIENT
    spec=importlib.util.spec_from_file_location('speed_native',ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    codec_device='cpu' if a.device=='hybrid' else a.device
    settings=default_settings(codec_device)
    encoder=module.SparsePCGCEncoder(SimpleNamespace(device=codec_device,mode='dense_lossy',
        ckptdir=Path(settings['sp_checkpoint']),ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
    for model in (encoder.coder.basic_coder.model,encoder.coder.model_SR,encoder.coder.model_AE):model.eval()
    if a.device=='hybrid':encoder.coder.model_SR.to('cuda')
    if a.direct_gemm:
        from MinkowskiEngineBackend._C import ConvolutionMode
        for layer in encoder.coder.model_SR.modules():
            if hasattr(layer,'convolution_mode'):layer.convolution_mode=ConvolutionMode.DIRECT_GEMM
    if a.sr_memory:
        from experiments.route9.sr_memory import install
        install(encoder.coder.model_SR)
    timing={};calls={}
    def sync():
        if gpu:torch.cuda.synchronize()
    def instrument(obj,name,label):
        fn=getattr(obj,name)
        def wrapped(*args,**kwargs):
            sync();t=time.perf_counter();value=fn(*args,**kwargs);sync()
            timing[label]=timing.get(label,0)+time.perf_counter()-t;calls[label]=calls.get(label,0)+1
            return value
        setattr(obj,name,wrapped)
    for obj,name,label in [(encoder.coder,'downscale','downscale'),(encoder.coder.basic_coder,'encode','SOPA_encode'),
            (encoder.coder.basic_coder,'decode','SOPA_decode'),(encoder.coder,'upscale','SR')]:instrument(obj,name,label)
    captures=[];low=[];original=encoder.coder.basic_coder.decode
    def observed(*args,**kwargs):
        value=original(*args,**kwargs);low.append(value.C.cpu().numpy());return value
    encoder.coder.basic_coder.decode=observed
    # GPU SparseTensorを観測用listへ保持して古い座標managerまで延命しない。
    def capture(m,i,o):
        captures.append(dict(coordinates=o.C.cpu().numpy(),logits=o.F.cpu().numpy(),
            row_indices=o._batchwise_row_indices[0].cpu().numpy()))
    hook=encoder.coder.model_SR.upsampler.classifier.register_forward_hook(capture)
    a.output.mkdir(parents=True,exist_ok=False)
    if not a.compact:(a.output/'codec').mkdir()
    initialized=time.perf_counter()
    with (a.output/'native.stdout.txt').open('w') as log,contextlib.redirect_stdout(log),torch.inference_mode():
        if a.compact:
            hook.remove();encoder.coder.basic_coder.decode=original
            from experiments.route9.native_compact import encode
            raw=encode(encoder,a.input,a.output/'codec',a.voxel_size,True,
                sr_device='cuda' if a.device=='hybrid' else a.device,fused=a.fused)
        else:
            raw=sparsepcgc(dict(source=str(a.input),folder=str(a.output/'codec'),
                settings=dict(settings,grid_route4=True,route4_output_voxel_size=a.voxel_size),
                point=dict(scale_ae=0,scale_sr=2,voxel_size=1.)),encoder=encoder)
    sync();finished=time.perf_counter();hook.remove()
    if not a.compact:
        if len(captures)!=2 or len(low)!=1:raise RuntimeError('SR/Native順序観測回数が不正')
        np.save(a.output/'ordered_X2.npy',low[0]);np.savez(a.output/'final_logits.npz',**captures[-1])
    result=dict(raw=raw,device=a.device,threads=a.threads,initialization_seconds=initialized-started,
        codec_seconds=finished-initialized,profile_save_seconds=time.perf_counter()-finished,timing=timing,calls=calls,
        memory_efficient=a.memory_efficient,peak_GPU_MiB=torch.cuda.max_memory_allocated()/1024**2 if gpu else 0.)
    save_json(a.output/'profile.json',result);print(json.dumps({k:v for k,v in result.items() if k!='raw'}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--voxel-size',type=float,required=True);p.add_argument('--device',choices=['cpu','cuda','hybrid'],default='cpu')
    p.add_argument('--threads',type=int,default=2);p.add_argument('--memory-mib',type=int,default=1024)
    p.add_argument('--memory-efficient',action='store_true')
    p.add_argument('--compact',action='store_true')
    p.add_argument('--fused',action='store_true');p.add_argument('--direct-gemm',action='store_true')
    p.add_argument('--sr-memory',action='store_true')
    measure(p.parse_args())
