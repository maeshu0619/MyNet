"""同じ凍結Planを再格子化した時のScalingと配置の相互作用。"""

import argparse
from pathlib import Path
import time

import numpy as np

from experiments.route9.array_ops import unique_rows
from experiments.route9.run import atomic_json
from experiments.route9_count_joint.collect import signature
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_patch_rd.patch import Patches, apply
from experiments.route9_precision.study import compare
from experiments.route9_rd_explore.run import CACHE, get_grid

from .propose import activate, depth_counts, paired
from .run import OLD, PREV

CASES = (("phil", 3.0, 5), ("BlueBackpack", 2.25, 4))
ALPHA = 1.03


def one(folder, cases, env):
    path = folder / "arms.json"
    if path.exists():
        return
    case = read_json(folder / "case.json")
    before = case["anchor"]
    q = case["q"]
    width = q * ALPHA
    if np.any(np.asarray(signature(before)["origin"]) != 0):
        raise ValueError("非ゼロ原点は本診断の対象外")
    env.prepare_baseline()
    env.v = width

    def rescale(row):
        return unique_rows(np.rint(get_grid(row) * q / width).astype(np.int64))

    scaled = rescale(before)
    root = rescale(case["root"])
    row = env.encode(scaled)
    unscaled = read_json(cases / f'x{case["depth"]}_cover.json')["row"]
    values = {"baseline": before, "hierarchy": unscaled, "scaling": row}
    with np.load(row["actual"]["native_context"]) as f:
        p = Patches(scaled, root, f["coords"], f["probability"], np.zeros(3, dtype=int))
        moves = paired(p, case["depth"], case["cost"] // 8, 2, 247, False).get("cover")
        if moves:
            x = apply(scaled, moves)
            values["scaling_hierarchy"] = env.encode(x)
            recovery = activate(p, moves, case["depth"])
            if recovery:
                values["scaling_hierarchy_coverage"] = env.encode(
                    apply(scaled, recovery)
                )
    for tag, new in values.items():
        if tag.startswith("scaling") and signature(new)["width"] != width:
            raise ValueError("実効幅のsideに不整合")
    record = dict(
        nominal=q,
        effective=width,
        alpha=ALPHA,
        scope="凍結Planを同じ条件で再格子化する単一点診断",
        arms=values,
        axes={k: compare(env.frame.base, before, r) for k, r in values.items()},
        hierarchical_increment={
            k: compare(env.frame.base, row, r)
            for k, r in values.items()
            if k.startswith("scaling_")
        },
    )
    atomic_json(path, record)
    print(case["entry"]["sequence"], record["axes"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget", type=int, default=112)
    a = p.parse_args()
    with lock(a.run):
        local = a.run / "scaling"
        local.mkdir(exist_ok=True)
        f = Foundation(local)
        workers = worker_for(local / f"native_{time.time_ns()}")
        envs = Environments(
            local,
            workers,
            Budget(a.run / "actual.json", a.budget),
            CACHE + (a.run, PREV, OLD, OLD / "collapse"),
        )
        try:
            roster = {r["entry"]["id"]: r for r in f.groups["train"]}
            for series, q, level in CASES:
                source = next(a.run.glob(f"cases/*_{series}_*/{q}/case.json"))
                record = read_json(source)
                dest = local / series
                dest.mkdir(exist_ok=True)
                # 入力メタデータは元の実験に追加せず別保存。
                case = dest / "case.json"
                atomic_json(case, dict(record, depth=level))
                env = envs.get(roster[record["frame"]])
                one(dest, source.parent, env)
        finally:
            envs.close()
            workers.close()


if __name__ == "__main__":
    main()
