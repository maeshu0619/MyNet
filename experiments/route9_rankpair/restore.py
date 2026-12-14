"""旧64更新の正式72点を、既存Actualだけで再生・照合する。"""
import argparse
from pathlib import Path
import shutil

from experiments.route9_integrated.release import sha256
from experiments.route9_joint.common import read_json
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_retention.run import AUDIT, CACHES
from experiments.route9_selector.evaluate import evaluate
from experiments.route9.run import atomic_json

from .bank import REFERENCE, reference

OLD = AUDIT / "protected_originals/validation/d1e9e9f80f8eb9e1"


class CachedOnly:
    def __init__(self, contract):
        self.contract = contract

    def request(self, *a, **k):
        raise RuntimeError("復元条件に合う既測定Actualが不足")


def seed_cache(run, sources):
    for source in sources:
        for path in (source/"actual_cache").glob("*/*/*/*/*/row.json"):
            target = run/"actual_cache"/path.relative_to(source/"actual_cache")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path,target)


def restore(run, sources):
    f = Foundation(run)
    model = reference(run,f)
    seed_cache(run,sources)
    work = run/"validation"/sha256(REFERENCE)[:16]
    worker = CachedOnly(read_json(run/"protected/native_contract.json")["contract"])
    evaluate(run,REFERENCE,f,model,worker,Budget(run/"no_new_actual.json",0))
    groups = {}
    n = 0
    for group in ("fixed","development"):
        a,b = (p/group for p in (OLD,work))
        before, after = (read_json(x/"summary.json") for x in (a,b))
        for k in ("score","pchip","root","curves"):
            assert before[k]==after[k], (group,k)
        for old_path in sorted(a.glob("*/q_*.json")):
            x,y = read_json(old_path),read_json(b/old_path.relative_to(a))
            assert x["selection"] == y["selection"],old_path
            for k in ("bits","d1_psnr","d2_psnr","n0","n1","n2"):
                assert x["final"][k]==y["final"][k],(old_path,k)
            u,v=(s["final"]["actual"] for s in (x,y))
            assert [sha256(Path(p)) for p in (*u["streams"],u["decoded_path"])] == [
                sha256(Path(p)) for p in (*v["streams"],v["decoded_path"])
            ],old_path
            n+=1
        groups[group] = {k:after[k] for k in ("score","pchip")}
    assert n==72
    atomic_json(run/"verified.json",dict(points=n,actual=0,groups=groups,
                                       checkpoint_sha256=sha256(REFERENCE)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    a=p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True)
    with lock(a.run):
        restore(a.run,CACHES)


if __name__ == "__main__":
    main()
