"""Memoize only the fixed SR function on its COMPLETE ordered tensor input.

SOPA/side streams are still produced by the original encoder. Native contract
describes that unchanged Codec computation; run manifests separately seal this
memoization adapter. No learned preprocessing tensor is cached here.
"""
from collections import OrderedDict
import hashlib
import inspect
import os
from pathlib import Path
import shutil
import sys
import textwrap
import time
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
if __package__ in (None,''):__package__='reports.report47_route12_scratch'
from .blas_worker import BlasWorker
from experiments.route9 import fast_worker


def sr_key(coordinates,features,stride,counts,origin,voxel,profile,model_token):
    c=np.ascontiguousarray(coordinates);f=np.ascontiguousarray(features)
    key=hashlib.sha256(repr((c.dtype.str,c.shape,f.dtype.str,f.shape,tuple(stride),
        tuple(map(int,counts)),tuple(map(float,origin)),float(voxel),bool(profile),model_token)).encode())
    key.update(c.tobytes());key.update(f.tobytes())
    return key.hexdigest()


class SRStore:
    def __init__(self,capacity=128):self.rows=OrderedDict();self.capacity=capacity
    def get(self,key):
        result=self.rows.pop(key,None)
        if result is not None:
            if not all(p.is_file() for p in result.values()):return None
            self.rows[key]=result
        return result
    def put(self,key,folder,profile):
        names=['decoded.ply']+(['final_logits.npz'] if profile else [])
        self.rows[key]={n:Path(folder)/n for n in names}
        while len(self.rows)>self.capacity:self.rows.popitem(last=False)
    @staticmethod
    def restore(files,folder):
        for name,source in files.items():
            target=Path(folder)/name
            try:os.link(str(source),str(target))
            except OSError:shutil.copyfile(source,target)


def install():
    from experiments.route9 import native_compact
    source=inspect.getsource(native_compact.encode)
    begin='    captures=[]\n';end="    side=folder/'geometry.side.bin'\n"
    if source.count(begin)!=1 or source.count(end)!=1:raise RuntimeError('SR source contract changed')
    prefix,tail=source.split(begin);block,suffix=tail.split(end)
    original=begin+block
    inserted="""    _lookup_started=clock()
    if encoder.coder.model_SR.training:raise RuntimeError('Only fixed eval SR may be memoized')
    _token=(id(encoder),tuple(p._version for p in encoder.coder.model_SR.parameters()))
    _key=_sr_key(coordinates.numpy(),features.numpy(),stride,counts,origin,voxel,profile,_token)
    _hit=_sr_store.get(_key)
    timing['SR_cache_lookup']=clock()-_lookup_started
    if _hit is None:
"""+textwrap.indent(original,'    ')+"""        _sr_store.put(_key,folder,profile)
    else:
        _restore_started=clock();_sr_store.restore(_hit,folder)
        timing['SR_cache_restore']=clock()-_restore_started
        timing['SR']=0.;timing['save']=0.
"""
    source=prefix+inserted+end+suffix
    marker="return dict(streams=[str(main),str(side)],"
    if source.count(marker)!=1:raise RuntimeError('Native result source changed')
    source=source.replace(marker,"return dict(sr_exact_cache_hit=_hit is not None,sr_forward_calls=0 if _hit is not None else len(counts),sr_cache_adapter_sha256=_sr_adapter_hash,streams=[str(main),str(side)],")
    namespace=dict(native_compact.encode.__globals__,_sr_key=sr_key,_sr_store=SRStore(),
        _sr_adapter_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    exec(compile(source,str(Path(__file__).resolve())+':encode','exec'),namespace)
    native_compact.encode=namespace['encode']


class CachedSRWorker(BlasWorker):
    def __init__(self,folder,threads=8):
        from . import blas_worker
        original=fast_worker.subprocess.Popen
        path=str(Path(blas_worker.__file__).resolve())
        def launch(command,*args,**kwargs):
            command=list(command)
            if path not in command:raise RuntimeError('Unexpected BLAS worker command')
            command[command.index(path)]=str(Path(__file__).resolve())
            return original(command,*args,**kwargs)
        with patch.object(fast_worker.subprocess,'Popen',launch):super().__init__(folder,threads)


if __name__=='__main__':
    import argparse
    from . import blas_worker
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serve',action='store_true');p.add_argument('--backend',default='cpu')
    p.add_argument('--threads',type=int,default=8);p.add_argument('--memory-mib',type=int,default=1024)
    install();blas_worker.serve(p.parse_args())
