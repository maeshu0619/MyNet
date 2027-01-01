"""Same fresh guarded BD learner, explicit original hybrid Codec backend.

CPU runs are never resumed/relabelled here. This entry bypasses only the
CPU-only runtime adapter; all Network, loss and replay code is identical.
"""
import hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    options=list(sys.argv[1:]if argv is None else argv)
    if '--cpu-diagnostic'in options:raise ValueError('Use train_guarded.py for CPU; backend cannot be changed on resume')
    from reports.report46_route12_final import entry
    from reports.report47_route12_scratch import train as fresh,cached_cpu,broad_amount
    from reports.report48_route12_elite import train_guarded
    cached_cpu.main=broad_amount.main
    original=fresh.install
    def install():
        original();previous=entry.manifest
        def manifest():
            value=previous();path=Path(__file__).resolve()
            value[str(path.relative_to(path.parents[2]))]=hashlib.sha256(path.read_bytes()).hexdigest();return value
        entry.manifest=manifest
    fresh.install=install
    return train_guarded.main(options)


if __name__=='__main__':raise SystemExit(main())
