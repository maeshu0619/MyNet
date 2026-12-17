"""編集後のCDF再計算から得たX2で、直接SRとActual復号を照合する。"""

import argparse
import fcntl
from pathlib import Path
import time

import numpy as np

from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG
from experiments.route9_count_joint.collect import signature
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_joint.common import read_json
from experiments.route9_joint_prediction.formal import sr


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    rows = []
    with (LOG / "route9_gpu_worker.lock").open("a") as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        worker = SRDiagnosticCodec(a.run / f"sr_worker_{time.time_ns()}")
        try:
            for r in read_json(a.run / "rate_plan.json"):
                if not r.get("save_order"):
                    continue
                row = r["row"]
                sig = signature(row)
                xyz, timing = sr(
                    worker,
                    Path(r["save_order"]).with_suffix(""),
                    r["save_order"],
                    sig["counts"],
                    sig["origin"],
                    sig["width"],
                )
                exact = np.array_equal(xyz, decoded(row))
                rows.append(
                    dict(
                        frame=Path(r["case"]).parent.name,
                        q=sig["width"],
                        mode=r["mode"],
                        exact=exact,
                        seconds=timing["seconds"],
                        gpu_mib=timing["CUDA_peak_MiB"],
                    )
                )
        finally:
            worker.close()
    if not rows or not all(r["exact"] for r in rows):
        raise ValueError("直接SRとActual復号が不一致")
    atomic_json(a.run / "sr_verify.json", rows)


if __name__ == "__main__":
    main()
