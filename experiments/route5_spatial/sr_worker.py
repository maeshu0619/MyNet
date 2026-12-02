"""実験専用SR直接復元。Nativeの重み/演算/codecソースは変更しない。"""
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
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings
from utils.bdrate.io import save_json,sha256


class SRDiagnosticCodec(Route5ActualCodec):
    def __init__(self,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False);self.settings=default_settings()
        self.fingerprint={k:sha256(v)for k,v in self.settings.items()if k.endswith('checkpoint')}
        save_json(folder/'config.json',dict(settings=self.settings,bootstrap=str(folder/'bootstrap.txt')))
        self.stderr=(folder/'stderr.txt').open('x');self.noise=(folder/'noise.txt').open('x');self.actual_calls=0
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        self.process=subprocess.Popen(['/home/maejima/miniconda3/envs/sparsepcgc/bin/python','-B',str(Path(__file__).resolve()),
            '--worker',str(folder/'config.json')],cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,bufsize=1)
        self.responses=queue.Queue()
        def read():
            for line in self.process.stdout:
                try:
                    value=json.loads(line)
                    if isinstance(value,dict)and('ready'in value or'ok'in value):self.responses.put(value);continue
                except ValueError:pass
                self.noise.write(line);self.noise.flush()
            self.responses.put(dict(ok=False,error='実験worker終了。stderr参照'))
        self.reader=threading.Thread(target=read,daemon=True);self.reader.start()
        if not self.response().get('ready'):raise RuntimeError('SR worker初期化失敗')
    def request(self,command,folder,**values):
        self.process.stdin.write(json.dumps(dict(command=command,folder=str(folder),**values))+'\n');self.process.stdin.flush()
        value=self.response()
        if not value.get('ok'):raise RuntimeError(value.get('error'))
        if command=='encode':self.actual_calls+=1
        return value['result']


def worker(config_path):
    import numpy as np
    import torch
    from utils.bdrate.io import read_vertices,write_geometry
    from utils.bdrate.learned_worker import sparsepcgc
    from experiments.sparsepcgc_grid_phase_actual import decode_saved
    config=json.loads(Path(config_path).read_text());settings=config['settings'];torch.manual_seed(0);torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with Path(config['bootstrap']).open('x')as log,contextlib.redirect_stdout(log):
        spec=importlib.util.spec_from_file_location('spatial_native',ROOT.parent/'compress/octree/SparsePCGC/encoder_multiple.py')
        native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
        encoder=native.SparsePCGCEncoder(SimpleNamespace(device='cuda',mode='dense_lossy',ckptdir=Path(settings['sp_checkpoint']),
            ckptdir_ae=Path(settings['sp_ae_checkpoint']),ckptdir_sr=Path(settings['sp_sr_checkpoint'])))
        import MinkowskiEngine as ME
        for model in(encoder.coder.basic_coder.model,encoder.coder.model_AE,encoder.coder.model_SR):model.eval()
    print(json.dumps(dict(ready=True)),flush=True)
    for line in sys.stdin:
        task=json.loads(line)
        if task.get('stop'):break
        try:
            folder=Path(task['folder']);folder.mkdir(parents=True,exist_ok=False);save_json(folder/'request.json',task)
            torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.perf_counter()
            with(folder/'native.stdout.txt').open('x')as log,contextlib.redirect_stdout(log),torch.inference_mode():
                if task['command']=='encode':
                    result=sparsepcgc(dict(source=task['source'],folder=str(folder),settings=settings,
                        point=dict(scale_ae=0,scale_sr=2,voxel_size=1.)),encoder=encoder,decode=True)
                    result.update(decoded_path=str(folder/'decoded.ply'),decoded=True,bits=sum(Path(f).stat().st_size*8 for f in result['streams']))
                elif task['command']=='decode':
                    original=encoder.coder.basic_coder.decode
                    def observed(*args,**kwargs):
                        value=original(*args,**kwargs);np.save(folder/'native_X2_order.npy',value.C.cpu().numpy());return value
                    encoder.coder.basic_coder.decode=observed
                    try:xyz=decode_saved(encoder,Path(task['main']),Path(task['side']))
                    finally:encoder.coder.basic_coder.decode=original
                    write_geometry(folder/'decoded.ply',xyz);result=dict(decoded_path=str(folder/'decoded.ply'),low_coordinates=str(folder/'native_X2_order.npy'))
                elif task['command']=='sr':
                    if 'source'in task:
                        xyz=np.unique(read_vertices(task['source'])[0],axis=0)
                        if (xyz<0).any()or not np.array_equal(xyz,np.rint(xyz)):raise ValueError('本診断は非負整数unit gridのみ')
                        low=np.unique(xyz.astype(np.int64)//4,axis=0);counts=[len(xyz),len(np.unique(xyz.astype(np.int64)//2,axis=0))]
                        low=np.column_stack((np.zeros(len(low),np.int32),low)).astype(np.int32)
                    else:low=np.load(task['low_coordinates']).astype(np.int32);counts=task['counts']
                    np.save(folder/'input_X2_order.npy',low);save_json(folder/'counts.json',counts)
                    x=ME.SparseTensor(features=torch.ones(len(low),1),coordinates=torch.from_numpy(low),device='cuda')
                    np.save(folder/'tensor_X2_order.npy',x.C.cpu().numpy())
                    out=encoder.coder.upscale(x,None,counts)
                    xyz=out.C[:,1:].cpu().numpy()+np.asarray(task.get('origin',[0,0,0]))
                    write_geometry(folder/'decoded.ply',xyz);result=dict(decoded_path=str(folder/'decoded.ply'),counts=counts,
                        low_coordinates=str(folder/'input_X2_order.npy'),entropy_encode_calls=0,entropy_decode_calls=0,
                        tensor_low_coordinates=str(folder/'tensor_X2_order.npy'),
                        SR_calls=2,mode='既存coder.upscale/SRモデル/top-k。並び一致は別途集合照合で検証')
                else:raise ValueError('未知の実験command')
            torch.cuda.synchronize();result.update(seconds=time.perf_counter()-started,CUDA_peak_MiB=torch.cuda.max_memory_allocated()/1024**2)
            save_json(folder/'result.json',result);torch.cuda.empty_cache();print(json.dumps(dict(ok=True,result=result)),flush=True)
        except Exception:print(json.dumps(dict(ok=False,error=traceback.format_exc())),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--worker',required=True);worker(parser.parse_args().worker)
