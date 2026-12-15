"""Voxel Size 2.25で、N0/N1の調整幅を半分にした対照を確認する。"""

import argparse
import os
from pathlib import Path
import time

from experiments.route9.run import atomic_json
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock

from .analyze import analyze, grid
from .collect import HOLDOUT, PREVIOUS, SOURCES, collect_case


def run(source, dest):
    if 2.25 in read_json(source / "stage1.json")["within_width_signal"]:
        raise ValueError("幅2.25の主実験で既に複数系列に効果がある")
    foundation = Foundation(dest)
    roster = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    worker = worker_for(dest / f"native_{time.time_ns()}")
    budget = Budget(dest / "actual.json", 40)
    sources = (*SOURCES, source, PREVIOUS / "count", PREVIOUS / "count_n1_recovered")
    envs = Environments(dest, worker, budget, sources)
    try:
        for frame, _ in HOLDOUT:
            width = 2.25
            relative = Path("cases") / frame / str(width)
            case = dest / relative
            case.mkdir(parents=True, exist_ok=True)
            base = read_json(source / relative / "base.json")
            env = envs.get(roster[frame])
            env.prepare_baseline()
            env.v = width
            old = base["row"]
            atomic_json(case / "base.json", base)
            collect_case(env, old, grid(old), old, {}, case, strength=0.5)
            print("HALF", frame, width, "new_actual", budget.used, flush=True)
    finally:
        envs.close()
        worker.close()
    analyze(dest, expected=len(HOLDOUT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    if a.study.resolve() == a.run.resolve():
        p.error("主実験とは異なる出力先を指定してください")
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(a.run):
        run(a.study, a.run)


if __name__ == "__main__":
    main()
