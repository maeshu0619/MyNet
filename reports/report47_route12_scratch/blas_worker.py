"""CPU Codec configuration: parallel sparse kernels, single-thread BLAS.

The original worker/Codec files remain unchanged. BLAS configuration and this
adapter's hash are included in the native contract; caches are never relabelled.
"""
import argparse
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.route9 import fast_worker


class BlasWorker(fast_worker.FastWorker):
    def __init__(self,folder,threads=8):
        original=fast_worker.subprocess.Popen
        source=str(Path(fast_worker.__file__).resolve())
        def launch(command,*args,**kwargs):
            command=list(command)
            if source not in command:
                raise RuntimeError('Unexpected subprocess in Codec factory')
            command[command.index(source)]=str(Path(__file__).resolve())
            kwargs['env']=dict(kwargs['env'],OPENBLAS_NUM_THREADS='1',GOTO_NUM_THREADS='1')
            return original(command,*args,**kwargs)
        with patch.object(fast_worker.subprocess,'Popen',launch):
            super().__init__(folder,backend='cpu',threads=threads)


def serve(a):
    if a.backend!='cpu' or os.environ.get('OPENBLAS_NUM_THREADS')!='1':
        raise ValueError('This configuration is CPU-only, BLAS=1 before process startup')
    source=inspect.getsource(fast_worker.serve)
    marker="backend=a.backend,threads=a.threads,"
    if source.count(marker)!=1:
        raise RuntimeError('Native worker signature source changed')
    source=source.replace(marker,
        "backend=a.backend,threads=a.threads,blas_threads=1,blas_adapter_sha256=hashlib.sha256(Path(_blas_source).read_bytes()).hexdigest(),")
    namespace=dict(vars(fast_worker),_blas_source=str(Path(__file__).resolve()))
    exec(compile(source,str(Path(__file__).resolve())+':serve','exec'),namespace)
    return namespace['serve'](a)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--serve',action='store_true')
    p.add_argument('--backend',default='cpu')
    p.add_argument('--threads',type=int,default=8)
    p.add_argument('--memory-mib',type=int,default=1024)
    serve(p.parse_args())
