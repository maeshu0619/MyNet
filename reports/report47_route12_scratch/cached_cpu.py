"""Explicit CPU runtime adapter; unchanged scratch Network and BD objective."""
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    from reports.report46_route12_final import entry
    from reports.report47_route12_scratch import train,fast_cpu,blas_worker
    from reports.report47_route12_scratch.cached_sr_worker import CachedSRWorker
    blas_worker.BlasWorker=CachedSRWorker
    previous=train.install
    def install():
        previous()
        before=entry.manifest
        def manifest():
            value=before()
            for name in ('cached_cpu.py','cached_sr_worker.py'):
                p=Path(__file__).resolve().with_name(name)
                value[str(p.relative_to(p.parents[2]))]=hashlib.sha256(p.read_bytes()).hexdigest()
            return value
        entry.manifest=manifest
    train.install=install
    return fast_cpu.main(argv)


if __name__=='__main__':raise SystemExit(main())
