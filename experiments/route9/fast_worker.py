"""CPU SOPA＋GPU SRを常駐させる。旧workerとNativeソースは変更しない。"""
import argparse
import fcntl
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.route8.recovery import ResumableWorker,pending_folder
from experiments.native_rd_search.worker import Worker


class FastWorker(Worker):
    def __init__(self,folder,backend='auto',threads=2,memory_mib=None):
        self.gpu_lock=None
        if backend!='cpu':
            # 同じRoute9の検証worker同士でGPU容量を奪い合わない。他ユーザーのprocessは操作しない。
            lock=Path('/data/maejima/log/independent_experiments/route9_gpu_worker.lock')
            self.gpu_lock=lock.open('a');started=time.perf_counter();notice=0
            while True:
                try:fcntl.flock(self.gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:
                    if time.perf_counter()-started>=notice:
                        print('ROUTE9_GPU_WAIT 別のRoute9 workerの完了待ち seconds='+str(round(time.perf_counter()-started,1)),flush=True);notice+=5
                    time.sleep(.1)
        if backend=='auto':
            free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
            if free<6144:raise RuntimeError('高速経路にはGPU空き6 GiB以上が必要。CPU比較は--native-backend cpuで明示する')
            backend='hybrid'
            memory_mib=memory_mib or 4096
        memory_mib=memory_mib or (4096 if backend in ('cuda','hybrid') else 1024)
        self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=False)
        self.stderr=(self.folder/'stderr.txt').open('x');self.responses=queue.Queue()
        cmd=['/home/maejima/miniconda3/envs/sparsepcgc/bin/python','-B',str(Path(__file__).resolve()),
            '--serve','--backend',backend,'--threads',str(threads),'--memory-mib',str(memory_mib)]
        self.process=subprocess.Popen(cmd,cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0' if backend in ('cuda','hybrid') else '',
            OMP_NUM_THREADS=str(threads),MKL_NUM_THREADS=str(threads),PYTORCH_CUDA_ALLOC_CONF='max_split_size_mb:64'),
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,bufsize=1)
        def read():
            with (self.folder/'noise.txt').open('x') as log:
                for line in self.process.stdout:
                    try:
                        value=json.loads(line)
                        if 'ready' in value or 'ok' in value:self.responses.put(value);continue
                    except (ValueError,TypeError):pass
                    log.write(line);log.flush()
            self.responses.put(dict(ok=False,error='高速Native worker終了: '+str(self.folder/'stderr.txt')))
        self.reader=threading.Thread(target=read,daemon=True);self.reader.start()
        started=time.perf_counter()
        while True:
            try:reply=self.responses.get(timeout=5);break
            except queue.Empty:print('ROUTE9_NATIVE_LOADING seconds='+str(round(time.perf_counter()-started,1)),flush=True)
        if not reply.get('ready'):raise RuntimeError(reply.get('error','Native初期化失敗'))
        self.info=reply;self.contract=reply['contract']
        print('ROUTE9_NATIVE_READY '+json.dumps(reply),flush=True)

    def close(self):
        try:super().close()
        finally:
            if self.gpu_lock is not None:self.gpu_lock.close();self.gpu_lock=None

    def request(self,command,folder,**kwargs):
        pending_folder(folder);expected=dict(command=command,folder=str(folder),**kwargs)
        if (Path(folder)/'result.json').exists():
            if json.loads((Path(folder)/'request.json').read_text())!=expected:raise ValueError('request不一致')
            return json.loads((Path(folder)/'result.json').read_text())
        self.process.stdin.write(json.dumps(expected)+'\n');self.process.stdin.flush();started=time.perf_counter()
        while True:
            try:reply=self.responses.get(timeout=5);break
            except queue.Empty:print('ROUTE9_NATIVE_BUSY '+command+' seconds='+str(round(time.perf_counter()-started,1)),flush=True)
        if not reply.get('ok'):raise RuntimeError(reply.get('error'))
        return reply['result']


def serve(a):
    from collections import OrderedDict
    import hashlib
    import numpy as np
    import torch
    from utils.bdrate.route5_actual import default_settings
    from utils.bdrate.io import save_json,sha256,write_geometry
    from experiments.route9.native_compact import encode
    torch.set_num_threads(a.threads);torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    gpu=a.backend in ('cuda','hybrid')
    if gpu:
        torch.cuda.set_per_process_memory_fraction(a.memory_mib*1024**2/torch.cuda.get_device_properties(0).total_memory)
    codec_device='cuda' if a.backend=='cuda' else 'cpu'
    settings=default_settings(codec_device);weights={k:sha256(v) for k,v in settings.items() if k.endswith('checkpoint')}
    signature=dict(version='route9_cpu_fused_sopa_native_sr_direct_v1',backend=a.backend,threads=a.threads,
        weights=weights,torch=torch.__version__,tf32=False,gpu=torch.cuda.get_device_name(0) if gpu else None,
        sr_tiled=a.backend=='hybrid' and a.memory_mib<3072,
        source_sha256={p:sha256(ROOT/p) for p in (
            'experiments/route9/fused_sopa.py','experiments/route9/native_compact.py','experiments/route9/sr_memory.py','experiments/route9/sr_tiled.py')})
    contract=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    with contextlib.redirect_stdout(sys.stderr):
        spec=importlib.util.spec_from_file_location('fast_native',ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        encoder=module.SparsePCGCEncoder(SimpleNamespace(device=codec_device,mode='dense_lossy',
            ckptdir=Path(settings['sp_checkpoint']),ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
        for model in (encoder.coder.basic_coder.model,encoder.coder.model_SR,encoder.coder.model_AE):model.eval();model.requires_grad_(False)
        if gpu:
            encoder.coder.model_SR.to('cuda')
            from MinkowskiEngineBackend._C import ConvolutionMode
            for layer in encoder.coder.model_SR.modules():
                if hasattr(layer,'convolution_mode'):layer.convolution_mode=ConvolutionMode.DIRECT_GEMM
        from experiments.route9.sr_memory import verify
        changed=verify(encoder,'cuda' if gpu else 'cpu')
        if a.backend=='hybrid' and a.memory_mib<3072:
            from experiments.route9.sr_tiled import install_and_verify
            install_and_verify(encoder)
    print(json.dumps(dict(ready=True,contract=contract,signature=signature,
        SR_verification=getattr(encoder.coder.model_SR.upsampler,'_route9_tiling_verification',{'inplace_native_features_exact':True}))),flush=True)
    sopa_cache=OrderedDict()
    for line in sys.stdin:
        task=json.loads(line)
        if task.get('stop'):break
        try:
            folder=Path(task['folder']);folder.mkdir(parents=True,exist_ok=False);save_json(folder/'request.json',task)
            started=time.perf_counter()
            if gpu:torch.cuda.reset_peak_memory_stats()
            with (folder/'native.stdout.txt').open('x') as log,contextlib.redirect_stdout(log),torch.inference_mode():
                if task['command']!='encode':raise ValueError('高速workerは完成Planのencode/decodeのみ')
                result=encode(encoder,task['source'],folder/'payload',task['voxel'],True,
                    sr_device='cuda' if gpu else 'cpu',fused=True,sopa_cache=sopa_cache)
                if task.get('independent_control'):
                    from experiments.route9.native_compact import independent_decode
                    from experiments.route9.sr_memory import restore,install
                    restore(changed)
                    old_upsample=encoder.coder.model_SR.upsampler.upsample
                    if signature['sr_tiled']:
                        import types
                        from experiments.route9.sr_tiled import reference
                        encoder.coder.model_SR.upsampler.upsample=types.MethodType(reference,encoder.coder.model_SR.upsampler)
                    try:control=independent_decode(encoder,result['streams'],'cuda' if gpu else 'cpu')
                    finally:
                        changed=install(encoder.coder.model_SR)
                        encoder.coder.model_SR.upsampler.upsample=old_upsample
                    from utils.bdrate.io import read_vertices
                    decoded=read_vertices(result['decoded_path'])[0]
                    order=lambda x:x[np.lexsort(x.T[::-1])]
                    if not np.array_equal(order(decoded),order(control)):raise RuntimeError('独立Native復号との座標集合不一致')
                    result['independent_native_decode_exact']=True
            result.update(seconds=time.perf_counter()-started,native_contract=contract,backend=a.backend,
                peak_GPU_MiB=torch.cuda.max_memory_allocated()/1024**2 if gpu else 0,
                native_weight_sha256=weights)
            save_json(folder/'result.json',result);print(json.dumps(dict(ok=True,result=result)),flush=True)
        except Exception:print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--serve',action='store_true');p.add_argument('--backend',choices=['cpu','hybrid','cuda'],default='hybrid')
    p.add_argument('--threads',type=int,default=2);p.add_argument('--memory-mib',type=int,default=1024)
    serve(p.parse_args())
