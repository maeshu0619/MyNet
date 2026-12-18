"""確定長と直接SRを新規の各系列Actualと照合する。"""

import argparse
import fcntl
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.spatial import cKDTree

from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG
from experiments.route9_count_joint.collect import signature
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_joint.common import read_json
from experiments.route9_joint_prediction.formal import sr
from experiments.route9_patch_rd.rate import physical
from experiments.route9_rd_explore.run import get_grid

from .baseline import freeze


def rates(folder, tasks):
    # Native側と研究側のmodels名前空間を混用しない。
    freeze(folder / "rates_plan.json", tasks)
    output = folder / "rates.json"
    if not output.exists():
        result = subprocess.run(
            [
                "/home/maejima/miniconda3/envs/sparsepcgc/bin/python",
                "-B",
                "-m",
                "experiments.route9_allseries.native_rates",
                str(folder),
            ],
            cwd=Path(__file__).resolve().parents[2],
            check=False,
        )
        result.check_returncode()
    return read_json(output)


def candidates(run):
    roster = read_json(run / "cohort.json")["records"]
    for name in roster:
        q = 3.0
        folder = run / "actual" / name / str(q)
        files = sorted(folder.glob("matched_*.json")) or sorted(folder.glob("*.json"))
        if files:
            yield name, q, files[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    result = []
    root = a.run / "preview"
    root.mkdir(exist_ok=True)
    selected = list(candidates(a.run))
    task = {}
    for name, _, path in selected:
        folder = root / name
        folder.mkdir(exist_ok=True)
        row = read_json(path)["row"]
        task[name] = dict(grid=row["grid"], order=str(folder / "order.npy"))
    exact = rates(root, task)
    with (LOG / "route9_gpu_worker.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX)
        worker = SRDiagnosticCodec(root / f"worker_{time.time_ns()}")
        try:
            for name, q, path in selected:
                row = read_json(path)["row"]
                old = read_json(a.run / "baselines" / name / str(q) / "baseline.json")[
                    "anchor"
                ]
                meta = signature(row)
                rate = exact[name]
                bits, coarse = physical(row["actual"]["streams"][0])
                xyz, stats = sr(
                    worker,
                    root / name / "direct",
                    task[name]["order"],
                    meta["counts"],
                    meta["origin"],
                    q,
                )
                verified = (
                    rate["predicted_bits"] == row["bits"]
                    and bits == rate["levels"]
                    and coarse == rate["coarse_bits"]
                    and np.array_equal(
                        np.load(task[name]["order"]), np.load(row["actual"]["low"])
                    )
                )
                equal = np.array_equal(xyz, decoded(row))
                if not verified or not equal:
                    raise ValueError(f"確定長または直接SRとActualが違う: {name}")
                ref = get_grid(old) * q
                before = decoded(old)
                ref_tree = cKDTree(ref)
                forward = (
                    np.square(cKDTree(cloud).query(ref, workers=2)[0]).mean() / q ** 2
                    for cloud in (before, xyz)
                )
                reverse = (
                    np.square(ref_tree.query(cloud, workers=2)[0]).mean() / q ** 2
                    for cloud in (before, xyz)
                )
                r = dict(
                    series=name,
                    q=q,
                    mode=path.stem,
                    rate=rate,
                    sr_exact=equal,
                    rate_exact=verified,
                    sr_seconds=stats["seconds"],
                    gpu_mib=stats["CUDA_peak_MiB"],
                    proxy_ref_to_sr=list(forward),
                    proxy_sr_to_ref=list(reverse),
                )
                result.append(r)
                atomic_json(a.run / "preview.json", result)
                print(
                    "PREVIEW",
                    name,
                    q,
                    path.stem,
                    r["rate"]["predicted_bits"],
                    flush=True,
                )
        finally:
            worker.close()


if __name__ == "__main__":
    main()
