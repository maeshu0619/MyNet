"""同一局所Addを凍結Planと階層編集Planに適用する小対照。"""

import argparse
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows
from experiments.route9.run import atomic_json
from experiments.route9_count_joint.collect import signature
from experiments.route9_joint.common import read_json
from experiments.route9_online.run import lock
from experiments.route9_patch_rd.run import outcome
from experiments.route9_rd_explore.run import Directional, get_grid
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

from .baseline import freeze
from .measure import Experiment


WIDTH = 3.0
SERIES = ("loot", "david", "phil", "sarah")


def shared_add(points, changed, reference, centers):
    # 両Planで既存のX2に属し、両方で空いているX1に含まれる入力点を使う。
    valid = RowIndex(unique_rows(points // 4)).find(reference // 4) >= 0
    valid &= RowIndex(unique_rows(changed // 4)).find(reference // 4) >= 0
    used = RowIndex(unique_rows(np.r_[points // 2, changed // 2]))
    valid &= used.find(reference // 2) < 0
    if not valid.any():
        return None
    candidates = reference[valid]
    d = cKDTree(centers).query(candidates, workers=2)[0]
    best = int(d.argmin())
    return candidates[best : best + 1] if d[best] <= 12 else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget", type=int, default=8)
    a = p.parse_args()
    root = a.run / "count_local"
    root.mkdir(exist_ok=True)
    selected = []
    audit = []
    for name in SERIES:
        folder = a.run / "plans" / name / str(WIDTH)
        meta = read_json(folder / "plans.json")
        primary = meta["aliases"].get("matched_restore", "matched_restore")
        if primary not in meta["plans"]:
            audit.append(dict(name=name, mode=primary, status="計画内に局所移送候補なし"))
            continue
        if not (a.run / "actual" / name / str(WIDTH) / (primary + ".json")).exists():
            audit.append(dict(name=name, mode=primary, status="構造編集単独の実測なし"))
            continue
        spec = meta["plans"][primary]
        base = read_json(a.run / "baselines" / name / str(WIDTH) / "baseline.json")
        before = get_grid(base["anchor"])
        moved = np.load(spec["file"])
        destinations = spec["destinations"]
        if not destinations:
            audit.append(dict(name=name, mode=primary, status="移送先の記録なし"))
            continue
        added = shared_add(
            before, moved, get_grid(base["native"]), np.asarray(destinations) * 4 + 1.5
        )
        if added is None:
            audit.append(dict(name=name, mode=primary, status="両Planで使える近傍の空X1なし"))
            continue
        selected.append((name, primary, added, before, moved))
        audit.append(dict(name=name, mode=primary, status="合法", added=added.tolist()))
    freeze(root / "frozen.json", audit)
    if not selected:
        atomic_json(root / "results.json", audit)
        return
    with lock(root):
        trial = Experiment(a.run, a.budget, "count_local")
        try:
            for name, primary, added, before, moved in selected:
                old = trial.base(name, WIDTH)["anchor"]
                record = trial.cohort[name]
                structure = read_json(
                    a.run / "actual" / name / str(WIDTH) / (primary + ".json")
                )
                env = trial.envs.get(record)
                env.frame.base = [
                    trial.base(name, w)["native"] for w in record["entry"]["voxels"]
                ]
                env.ready, env.v = True, WIDTH
                geo = Directional(record["entry"], old)
                for mode, x, reference in (
                    ("joint_count_only", before, old),
                    ("joint_count_structure", moved, structure["row"]),
                ):
                    dest = a.run / "actual" / name / str(WIDTH) / (mode + ".json")
                    if dest.exists():
                        continue
                    start = time.perf_counter()
                    result = outcome(
                        env,
                        old,
                        record["entry"],
                        unique_rows(np.r_[x, added]),
                        geo,
                        dict(
                            name=mode,
                            family="count",
                            level=3,
                            amount=1,
                            added=added.tolist(),
                            primary=primary,
                        ),
                        0.0,
                    )
                    row = result["row"]
                    if (
                        row["n0"] != reference["n0"] + 1
                        or row["n1"] != reference["n1"] + 1
                        or row["n2"] != reference["n2"]
                    ):
                        raise ValueError("局所Countと実X0階層が不一致")
                    ra, rb = signature(reference), signature(row)
                    if ra["main"] != rb["main"] or ra["ordered_x2"] != rb["ordered_x2"]:
                        raise ValueError("局所Countが主streamを変更")
                    result["delta_from_same_structure_bits"] = (
                        row["bits"] - reference["bits"]
                    )
                    result["seconds"] = time.perf_counter() - start
                    atomic_json(dest, result)
                    print(
                        "COUNT",
                        name,
                        mode,
                        result["cost"],
                        result["axes"],
                        trial.budget.used,
                        flush=True,
                    )
        finally:
            trial.close()
        atomic_json(root / "results.json", audit)


if __name__ == "__main__":
    main()
