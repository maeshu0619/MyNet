"""キャッシュにある8iの凍結9点を組み立てる。新規符号化は課金前に停止する。"""

import argparse
from pathlib import Path
import time

from experiments.route9.run import atomic_json
from experiments.route9_best.release import verified_selector
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import LimitReached, lock
from experiments.route9_rd_explore.run import CACHE, anchors
from experiments.route9_selector.evaluate import Selector

from .run import OLD
from .analyze import path_cases


class CachedOnly:
    def charge(self):
        raise LimitReached("既存キャッシュに基準Planなし")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    run = args.run / "anchors_8i"
    run.mkdir(exist_ok=True)
    with lock(run):
        foundation = Foundation(run)
        model = Selector(verified_selector(), foundation)
        frames = {
            c["frame"]
            for p in path_cases(args.run)
            for c in [read_json(p / "case.json")]
            if c["entry"]["dataset"] == "8i"
        }
        worker = worker_for(run / f"native_{time.time_ns()}")
        envs = Environments(
            run, worker, CachedOnly(), CACHE + (OLD, OLD / "collapse", OLD / "holdout")
        )
        found = []
        try:
            for record in foundation.groups["train"]:
                e = record["entry"]
                if e["id"] not in frames:
                    continue
                env = envs.get(record)
                for q in e["voxels"]:
                    dest = run / e["id"] / str(q)
                    dest.mkdir(parents=True, exist_ok=True)
                    try:
                        anchors(dest, foundation, model, env, q)
                        found.append(dict(frame=e["id"], q=q, available=True))
                    except LimitReached:
                        found.append(dict(frame=e["id"], q=q, available=False))
                        print("MISS", e["id"], q, flush=True)
        finally:
            envs.close()
            worker.close()
        atomic_json(run / "cache_coverage.json", found)


if __name__ == "__main__":
    main()
