"""Identical fresh Network on CUDA plus original hybrid Codec; independent Run.

The observer is initialized on CPU with the original fresh seed, then moved.
Amount's CUDA RNG is explicitly keyed by the independent per-q observer stream.
No historical preprocessing weights/model/Plan are introduced.
"""
import hashlib,sys,types
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch


def main(argv=None):
    if not torch.cuda.is_available():raise RuntimeError('CUDA observer requires an allocated available GPU')
    from experiments.route12 import full_run
    from reports.report46_route12_final import entry
    from reports.report47_route12_scratch import train as fresh
    from reports.report47_route12_scratch.broad_amount import FreshAmountObserver
    from reports.report48_route12_elite import train_hybrid
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    original_factory=fresh.fresh_observer
    def factory(corpus,seed):
        network=original_factory(corpus,seed)
        network.to(torch.device('cuda:0'));network.args.cpu=False
        return network
    fresh.fresh_observer=factory
    old_receipt=fresh.receipt
    def receipt(*args):
        value=old_receipt(*args);value['observer_device']='cuda:0';value['amount_rng']='independent per-q CPU-generator state hashed into a scoped CUDA generator seed'
        return value
    fresh.receipt=receipt

    class CudaObserver(FreshAmountObserver):
        def __setattr__(self,name,value):
            if name=='refs' and isinstance(value,dict):
                # Checkpoints are intentionally loaded on CPU by the shared
                # runner. Reference tensors are plain dictionaries, so module
                # load_state_dict/to() does not move them automatically.
                def move(v):
                    if torch.is_tensor(v):return v.to(torch.device('cuda:0'))
                    if isinstance(v,dict):return {k:move(x)for k,x in v.items()}
                    if isinstance(v,(tuple,list)):return type(v)(move(x)for x in v)
                    return v
                value=move(value)
            super().__setattr__(name,value)
        def __init__(self,network):
            super().__init__(network);original=self.amount
            def amount(owner,*a,**kw):
                # The original FullObserver swaps only the CPU RNG; rand_like
                # on CUDA must not silently use an unrelated global generator.
                material=owner.rng.get_state().numpy().tobytes()+b'/cuda-amount-v1'
                seed=int.from_bytes(hashlib.sha256(material).digest()[:8],'little')%(2**63-1)
                with torch.random.fork_rng(devices=[0]):
                    torch.cuda.manual_seed(seed)
                    return original(*a,**kw)
            self.__dict__['amount']=types.MethodType(amount,self)

    original_install=fresh.install
    def install():
        original_install()
        full_run.FullObserver=CudaObserver;entry.BASE.__globals__['FullObserver']=CudaObserver
        previous=entry.manifest
        def manifest():
            value=previous();path=Path(__file__).resolve()
            value[str(path.relative_to(path.parents[2]))]=hashlib.sha256(path.read_bytes()).hexdigest();return value
        entry.manifest=manifest
    fresh.install=install
    return train_hybrid.main(argv)


if __name__=='__main__':raise SystemExit(main())
