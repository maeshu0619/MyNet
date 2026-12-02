"""新Route5だけのActual接続。解放済みCUDAキャッシュを要求間で返却する。"""
import argparse
import json
import os
from pathlib import Path
import queue
import subprocess
import threading

from .route5_actual import Route5ActualCodec,ROOT
from .io import save_json,sha256


class X2ActualCodec(Route5ActualCodec):
    def __init__(self,folder,python,settings):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=False)
        self.settings=settings;self.fingerprint={k:sha256(v)for k,v in settings.items()if k.endswith('checkpoint')}
        config=folder/'config.json';save_json(config,dict(settings=settings,bootstrap=str(folder/'bootstrap.txt')))
        self.stderr=(folder/'stderr.txt').open('x');self.noise=(folder/'protocol_noise.txt').open('x')
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
        self.process=subprocess.Popen([python,'-B','-m','utils.bdrate.route5_x2_actual','--worker',str(config)],
            cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,bufsize=1)
        self.responses=queue.Queue();self.actual_calls=0
        def read():
            for line in self.process.stdout:
                try:
                    value=json.loads(line)
                    if isinstance(value,dict)and('ready'in value or'ok'in value):self.responses.put(value);continue
                except ValueError:pass
                self.noise.write(line);self.noise.flush()
            self.responses.put(dict(ok=False,error='Native worker exited; see stderr'))
        self.reader=threading.Thread(target=read,daemon=True);self.reader.start()
        try:
            if not self.response().get('ready'):raise RuntimeError('Native initialization failed')
        except BaseException:self.close();raise


def worker(config):
    import torch
    from . import learned_worker
    from .route5_actual import worker as unchanged_worker
    original=learned_worker.sparsepcgc
    def release_unused(*args,**kwargs):
        # 生存Tensor・モデル・符号化計算は維持。PyTorchの未使用予約領域だけ返す。
        if torch.cuda.is_available():torch.cuda.empty_cache()
        result=original(*args,**kwargs)
        if torch.cuda.is_available():torch.cuda.empty_cache()
        return result
    learned_worker.sparsepcgc=release_unused
    unchanged_worker(config)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',required=True);worker(p.parse_args().worker)
