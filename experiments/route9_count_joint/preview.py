"""ordered X2からの独立SR復元をActualの座標集合と照合する。"""

import argparse
from contextlib import nullcontext
import fcntl
from pathlib import Path
import time

import numpy as np

from experiments.native_rd_search.worker import Worker
from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG
from experiments.route9_joint.common import read_json

from .analyze import cases
from .collect import sign_key
from .features import decoded


def preview(run, backend):
    stage1 = read_json(run / "stage1.json")
    if not stage1["gate"] and not stage1["within_width_signal"]:
        raise ValueError("第1段階の条件を満たした後に検証する")
    folder = run / f"preview_{backend}"
    folder.mkdir(exist_ok=True)
    gpu_lock = (
        (LOG / "route9_gpu_worker.lock").open("a")
        if backend == "gpu"
        else nullcontext()
    )
    with gpu_lock as handle:
        if backend == "gpu":
            fcntl.flock(handle, fcntl.LOCK_EX)
            worker = SRDiagnosticCodec(folder / f"worker_{time.time_ns()}")
        else:
            worker = Worker(folder / f"worker_{time.time_ns()}")
        try:
            rows = []
            reviewed = set()
            for base, bank in cases(run):
                key = (base["series"], base["width"])
                if key in reviewed:
                    continue
                reviewed.add(key)
                # 系列・幅ごとの最初の形状。RDラベルには依存させない。
                variants = [((0, 0), base["row"])]
                for c in bank:
                    if c["valid"] and c["sign"] in ([-1, -1], [1, 1]):
                        variants.append((c["sign"], c["row"]))
                origin, width = base["signature"]["origin"], base["width"]
                for sign, actual in variants:
                    d = folder / base["frame"] / str(width) / sign_key(*sign)
                    d.parent.mkdir(parents=True, exist_ok=True)
                    expected = decoded(actual["actual"]["decoded_path"], origin, width)
                    if backend == "cpu":
                        values = worker.request(
                            "sr_grid",
                            d,
                            low=base["row"]["actual"]["low"],
                            n1=actual["n1"],
                            n0s=[actual["n0"]],
                            origin=origin,
                            voxel=width,
                        )
                        observed = decoded(
                            values["rows"][0]["decoded_path"], origin, width
                        )
                    else:
                        values = worker.request(
                            "sr",
                            d,
                            low_coordinates=base["row"]["actual"]["low"],
                            counts=[actual["n0"], actual["n1"]],
                            origin=origin,
                        )
                        observed = decoded(values["decoded_path"], origin, 1.0)
                    rows.append(
                        dict(
                            frame=base["frame"],
                            width=width,
                            sign=sign,
                            exact=bool(np.array_equal(expected, observed)),
                            observed=len(observed),
                            actual=len(expected),
                            seconds=values["seconds"],
                            peak_mib=values.get(
                                "CUDA_peak_MiB",
                                values.get("process_lifetime_peak_CPU_MiB"),
                            ),
                        )
                    )
                    atomic_json(
                        folder / "summary.json",
                        dict(
                            same=sum(r["exact"] for r in rows),
                            total=len(rows),
                            samples=rows,
                        ),
                    )
        finally:
            worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--backend", choices=("gpu", "cpu"), default="gpu")
    a = p.parse_args()
    preview(a.run, a.backend)


if __name__ == "__main__":
    main()
