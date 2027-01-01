"""Report48 verified-descent observer imitation; no historical teacher/weights."""
import hashlib,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main(argv=None):
    from reports.report46_route12_final import entry
    from reports.report47_route12_scratch import train as fresh
    from reports.report48_route12_elite import elite,guarded_replay,train_exact
    elite.setup=guarded_replay.setup
    original=fresh.install
    def install():
        original();previous=entry.manifest
        def manifest():
            value=previous();repo=Path(__file__).resolve().parents[2]
            for name in ('train_guarded.py','guarded_replay.py'):
                path=Path(__file__).resolve().with_name(name);value[str(path.relative_to(repo))]=hashlib.sha256(path.read_bytes()).hexdigest()
            return value
        entry.manifest=manifest
    fresh.install=install
    return train_exact.main(argv)


if __name__=='__main__':raise SystemExit(main())
