"""Same fresh joint BD learner; independent CPU Codec BLAS configuration.

Experimental runtime configuration. It never opens a threads2 run for resume,
and never borrows physical rows across different native contracts.
"""
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    from experiments.route12 import cpu_diagnostic
    from reports.report46_route12_final import entry
    from reports.report47_route12_scratch import train,broad_amount
    from reports.report47_route12_scratch.blas_worker import BlasWorker
    cpu_diagnostic.factory=lambda folder:BlasWorker(folder,threads=8)
    previous_install=train.install
    def install():
        previous_install()
        old_manifest=entry.manifest
        def manifest():
            result=old_manifest()
            for name in ('fast_cpu.py','blas_worker.py'):
                p=Path(__file__).resolve().with_name(name)
                result[str(p.relative_to(p.parents[2]))]=hashlib.sha256(p.read_bytes()).hexdigest()
            return result
        entry.manifest=manifest
    train.install=install
    options=list(sys.argv[1:] if argv is None else argv)
    if '--cpu-diagnostic' not in options:options.append('--cpu-diagnostic')
    return broad_amount.main(options)


if __name__=='__main__':raise SystemExit(main())
