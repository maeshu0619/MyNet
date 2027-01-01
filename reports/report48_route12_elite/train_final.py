"""Report48 final explicit entry: fresh CUDA observer, hybrid physical BD, elite replay."""
import hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    from reports.report46_route12_final import entry
    from reports.report47_route12_scratch import train as fresh
    from experiments.route12 import full_run
    import torch
    from reports.report48_route12_elite import guarded_replay,final_replay,train_hybrid,gpu_noise
    if not torch.cuda.is_available():raise RuntimeError('Allocate a CUDA GPU before this entry; CPU diagnostics use train_guarded.py')
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    guarded_replay.setup=final_replay.setup
    old_factory=fresh.fresh_observer
    def factory(corpus,seed):
        network=old_factory(corpus,seed);network.to('cuda:0');network.args.cpu=False;return network
    fresh.fresh_observer=factory
    old_receipt=fresh.receipt
    def receipt(*args):
        value=old_receipt(*args);value['observer_device']='cuda:0'
        value['amount_rng']='original independent per-q CPU generator; noise tensors transferred to CUDA'
        return value
    fresh.receipt=receipt
    original=fresh.install
    def install():
        original();full_run.FullObserver=gpu_noise.CudaObserver
        entry.BASE.__globals__['FullObserver']=gpu_noise.CudaObserver
        previous=entry.manifest
        def manifest():
            value=previous();repo=Path(__file__).resolve().parents[2]
            for name in ('train_final.py','final_replay.py','gpu_noise.py'):
                path=Path(__file__).resolve().with_name(name);value[str(path.relative_to(repo))]=hashlib.sha256(path.read_bytes()).hexdigest()
            return value
        entry.manifest=manifest
    fresh.install=install
    return train_hybrid.main(argv)


if __name__=='__main__':raise SystemExit(main())
