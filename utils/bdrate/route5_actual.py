"""Resident Route5 native codec bridge. Reuses the existing physical-stream adapter."""
import argparse
import contextlib
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import traceback

from .io import save_json,sha256

ROOT=Path(__file__).resolve().parents[2]


def default_settings(device='cuda'):
    base=ROOT.parent/'compress/octree/SparsePCGC/ckpts'
    return dict(codec_device=device,sp_checkpoint=str(base/'dense/epoch_last.pth'),
        sp_ae_checkpoint=str(base/'dense_slne/epoch_last.pth'),sp_sr_checkpoint=str(base/'dense_1stage/epoch_last.pth'))


class Route5ActualCodec:
    def __init__(self,folder,python,settings):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        self.settings=settings;self.fingerprint={k:sha256(v)for k,v in settings.items()if k.endswith('checkpoint')}
        config=folder/'config.json';save_json(config,dict(settings=settings,bootstrap=str(folder/'bootstrap.txt')))
        self.stderr=(folder/'stderr.txt').open('x');self.noise=(folder/'protocol_noise.txt').open('x')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        self.process=subprocess.Popen([python,'-B','-m','utils.bdrate.route5_actual','--worker',str(config)],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,bufsize=1)
        self.responses=queue.Queue();self.actual_calls=0
        def read():
            for line in self.process.stdout:
                try:
                    value=json.loads(line)
                    if isinstance(value,dict)and('ready'in value or 'ok'in value):self.responses.put(value);continue
                except ValueError:pass
                self.noise.write(line);self.noise.flush()
            self.responses.put(dict(ok=False,error='Native worker exited; see stderr'))
        self.reader=threading.Thread(target=read,daemon=True);self.reader.start()
        try:
            if not self.response().get('ready'):raise RuntimeError('Native initialization failed')
        except BaseException:self.close();raise

    def response(self):
        try:return self.responses.get(timeout=900)
        except queue.Empty:raise TimeoutError('Native codec request timed out; see worker logs')

    def encode(self,source,folder,context=False,decode=True):
        self.process.stdin.write(json.dumps(dict(source=str(source),folder=str(folder),context=context,decode=decode))+'\n');self.process.stdin.flush()
        result=self.response()
        if not result.get('ok'):raise RuntimeError(result.get('error','Missing Actual result'))
        self.actual_calls+=1;return result['result']

    def close(self):
        if self.process.poll()is None:
            try:self.process.stdin.write('{"stop":true}\n');self.process.stdin.flush();self.process.wait(timeout=30)
            except (BrokenPipeError,subprocess.TimeoutExpired):self.process.terminate();self.process.wait(timeout=30)
        self.reader.join(timeout=2);self.stderr.close();self.noise.close()


def worker(config):
    import torch
    from types import SimpleNamespace
    from .learned_worker import sparsepcgc
    cfg=json.loads(Path(config).read_text());s=cfg['settings']
    torch.manual_seed(0);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with Path(cfg['bootstrap']).open('x')as log,contextlib.redirect_stdout(log):
        spec=importlib.util.spec_from_file_location('route5_native_encoder',ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        encoder=module.SparsePCGCEncoder(SimpleNamespace(device=s['codec_device'],mode='dense_lossy',
            ckptdir=Path(s['sp_checkpoint']),ckptdir_ae=Path(s['sp_ae_checkpoint']),ckptdir_sr=Path(s['sp_sr_checkpoint'])))
        spec=importlib.util.spec_from_file_location('route5_native_recorder',ROOT/'models/utils/loss/autonomous_codec_context.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        recorder=module.NativeOccupancyRecorder(encoder,extended=True)
        encoder._autonomous_context_recorder=recorder
    original=encoder.coder.basic_coder.encode;current={}
    def observed(*args,**kwargs):
        if current['context']:
            recorder.begin(Path(current['folder'])/'native.npz',dict(AE=0,SR=2,voxel_size=1.,scale=4,source=current['source']))
        result=original(*args,**kwargs)
        if current['context']:recorder.finish()
        return result
    encoder.coder.basic_coder.encode=observed
    print(json.dumps(dict(ready=True)),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('stop'):break
        try:
            current.clear();current.update(request);folder=Path(request['folder']);folder.mkdir(exist_ok=False)
            with (folder/'native.stdout.txt').open('x')as log,contextlib.redirect_stdout(log):
                if s['codec_device']=='cuda':torch.cuda.reset_peak_memory_stats()
                result=sparsepcgc(dict(source=request['source'],folder=str(folder),point=dict(scale_ae=0,scale_sr=2,voxel_size=1.),settings=s),encoder,decode=request.get('decode',True))
            result.update(bits=sum(Path(f).stat().st_size*8 for f in result['streams']),
                decoded_path=str(folder/'decoded.ply')if request.get('decode',True)else None,
                decoded=request.get('decode',True),CUDA_peak_torch_allocated_MiB=torch.cuda.max_memory_allocated()/1024**2 if s['codec_device']=='cuda'else None,
                native_context=str(folder/'native.npz')if request['context']else None)
            if result['bits']!=result['sopa_main_bits']+result['slne_side_bits']+result['wrapper_bits']:raise ValueError('Physical bit accounting mismatch')
            save_json(folder/'result.json',result)
            print(json.dumps(dict(ok=True,result=result)),flush=True)
        except Exception:print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',required=True);worker(p.parse_args().worker)
