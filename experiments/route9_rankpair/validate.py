"""固定・開発の各36点を同一条件で測る。性能最良モデルは書き換えない。"""
import argparse
import os
from pathlib import Path
import time

from experiments.route9_joint.common import read_json,worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget,lock
from experiments.route9_selector.evaluate import evaluate
from experiments.route9.run import atomic_json
from utils.bdrate.io import sha256

from .bank import REFERENCE,SOURCES,reference
from .fit import load
from .model import Selector
from .restore import OLD,seed_cache


def validate(a):
    f=Foundation(a.run)
    ref=reference(a.run,f)
    models,risk,p = load(a.checkpoint)
    if sha256(REFERENCE)!=p["reference"]:
        raise ValueError("基準checkpointが異なる")
    actor=models["actor"] if a.actor=="trained" else None
    scorer=models["regression" if a.mode=="regression" else "rank"]
    selector=Selector(ref,actor,scorer,a.mode,risk)
    export=a.run/"inference.json"
    manifest=dict(checkpoint=str(a.checkpoint.resolve()),checkpoint_sha256=sha256(a.checkpoint),
                  reference_sha256=sha256(REFERENCE),mode=a.mode,actor=a.actor,
                  risk=risk if a.mode=="calibrated" else None,test_used=False)
    if export.exists() and read_json(export)!=manifest:
        raise ValueError("評価の実行条件が変化")
    atomic_json(export,manifest)
    seed_cache(a.run,[*SOURCES,*a.cache_from])
    w=worker_for(a.run/f"native_{time.time_ns()}")
    try:
        result=evaluate(a.run,export,f,selector,w,Budget(a.run/"validation_actual.json",a.actual_budget))
    finally:
        w.close()
    base={g:read_json(OLD/g/"summary.json") for g in ("fixed","development")}
    trial={g:read_json(result/g/"summary.json") for g in base}
    delta={}
    for g in base:
        paths=sorted((result/g).glob("*/q_*.json"))
        assert len(paths)==36 and not trial[g]["test_used"]
        for k in ("score","pchip"):
            if trial[g][k] is None:
                continue
            for m in ("d1","d2"):
                if trial[g][k][m] is not None:
                    delta[g+"_"+k+"_"+m] = trial[g][k][m]-base[g][k][m]
    aki=[v for k,v in delta.items() if "_score_" in k]
    result=dict(
        **manifest, results={g:{k:v[k] for k in ("score","pchip","frames","actual")} for g,v in trial.items()},
        delta=delta,noninferior=len(aki)==4 and max(aki)<=0,
        performance_improvement=len(aki)==4 and max(aki)<=0 and min(aki)<0,
        role="experimental_validation",
    )
    atomic_json(a.run/"comparison.json",result)
    print(result["delta"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--mode",choices=("frozen","regression","rank","calibrated"),required=True)
    p.add_argument("--actor",choices=("legal","trained"),default="trained")
    p.add_argument("--cache-from",type=Path,action="append",default=[])
    p.add_argument("--actual-budget",type=int,default=90)
    a=p.parse_args()
    a.run.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB","6144")
    with lock(a.run):
        validate(a)


if __name__=="__main__":
    main()
