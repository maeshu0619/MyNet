"""新しい学習分割内の形状で、既定Route9と合法count候補をActual評価する。"""

import argparse
import os
from pathlib import Path
import time

from experiments.route9.run import atomic_json
from experiments.route9_best.count_trial import context
from experiments.route9_best.release import LOG, verified_selector
from experiments.route9_count_joint.collect import (
    PREVIOUS,
    SOURCES,
    collect_case,
    signature,
)
from experiments.route9_d1_geometry.measure import (
    Proxies,
    check_mpeg,
    decoded,
    sq_nearest,
)
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_selector.evaluate import Selector
from utils.bdrate.io import sha256
from utils.compress.ply_io import read_ply_xyz
import numpy as np
from scipy.spatial import cKDTree

# 元の160候補にも固定・開発Validationにも含めていない。
# Actor64については既存の訓練分割から参照する。
CASES = (
    ("8i_longdress_longdress_vox10_1156_304a9312", 3.0, 1.0),
    ("8i_loot_loot_vox10_1202_59030e80", 3.0, 0.5),
    ("8i_redandblack_redandblack_vox10_1525_292c5b51", 2.25, 0.5),
    ("8i_soldier_soldier_vox10_0638_2eb66676", 2.25, 1.0),
    ("MVUB_andrew_frame0079_3bac0c8c", 3.0, 1.0),
    ("UVG_BlueBackpack_BlueBackpack_UVG_vox9_25_0_250_0125_44d413d1", 2.25, 1.0),
)
ARCHIVE = LOG / "route9_d1_geometry_20261215"


def add_evaluation(case, entry):
    output = case / "measurements.json"
    if output.is_file():
        return
    b = read_json(case / "base.json")
    source = entry["source"]
    if sha256(source) != b["gt_sha256"]:
        raise ValueError("評価フレームのSHA-256不一致")
    xyz = np.unique(read_ply_xyz(source), axis=0)
    if len(xyz) != entry["points"]:
        raise ValueError("MPEGの入力点数との照合が必要")
    gt_tree = cKDTree(xyz)
    before = decoded(b["row"])
    bt = cKDTree(before)
    proxy = Proxies(b, before)
    base_axes = errors(xyz, gt_tree, before, bt)
    check_mpeg(b["row"], base_axes)
    measurements = []
    for fn in sorted(case.glob("[+-]*.json")):
        candidate = read_json(fn)
        if not candidate["valid"]:
            continue
        after = decoded(candidate["row"])
        at = cKDTree(after)
        mse = errors(xyz, gt_tree, after, at)
        check_mpeg(candidate["row"], mse)
        label = dict(
            d1_forward_before=base_axes[0],
            d1_reverse_before=base_axes[1],
            d1_forward_after=mse[0],
            d1_reverse_after=mse[1],
            d2_before=b["row"]["d2_mse"],
            d2_after=candidate["row"]["d2_mse"],
            base_bits=b["row"]["bits"],
            bits=candidate["row"]["bits"],
            rd=candidate["axes"],
        )
        # 特徴計算への入力は既定Planと復号座標のみ。
        t = time.perf_counter()
        x = proxy.features(candidate, after, (bt, at))
        measurements.append(
            dict(
                key=dict(
                    cohort="new_actual",
                    frame=b["frame"],
                    series=b["series"],
                    width=b["width"],
                    a=candidate["sign"][0],
                    b=candidate["sign"][1],
                    strength=b["strength"],
                ),
                targets=candidate["target"],
                features=x,
                label=label,
                seconds_features=time.perf_counter() - t,
                native_seconds=candidate["row"]["native_seconds"],
                gpu_mib=candidate["row"]["actual"].get("peak_GPU_MiB"),
                output=str(fn),
            )
        )
    atomic_json(output, measurements)


def errors(xyz, gt, after, at):
    return [
        float(sq_nearest(at, xyz)[0].mean()),
        float(sq_nearest(gt, after)[0].mean()),
    ]


def acquire(run, budget_limit):
    foundation = Foundation(run)
    model = Selector(verified_selector(), foundation)
    prior_ids = {
        read_json(p)["key"]["frame"] for p in (ARCHIVE / "pairs").glob("*.json")
    }
    train = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    reserved = {
        r["entry"]["source_sha256"]
        for k in ("fixed", "development")
        for r in foundation.groups[k]
    }
    for frame, _, _ in CASES:
        if frame in prior_ids or train[frame]["entry"]["source_sha256"] in reserved:
            raise ValueError("既存教師またはValidationとの重複")
    atomic_json(
        run / "split.json",
        dict(
            cohort="追加実測・ヘッドの訓練校正対象外",
            cases=[
                dict(
                    frame=f,
                    width=q,
                    strength=s,
                    source_sha256=train[f]["entry"]["source_sha256"],
                )
                for f, q, s in CASES
            ],
            baseline_sha256=sha256(verified_selector()),
            budget=budget_limit,
        ),
    )
    worker = worker_for(run / f"native_{time.time_ns()}")
    budget = Budget(run / "actual.json", budget_limit)
    sources = (
        *SOURCES,
        LOG / "route9_count_joint_20261215" / "study",
        PREVIOUS / "count",
    )
    envs = Environments(run, worker, budget, sources)
    try:
        for frame, width, strength in CASES:
            case = run / "cases" / frame / str(width)
            if (case / "measurements.json").is_file():
                continue
            case.mkdir(parents=True, exist_ok=True)
            env = envs.get(train[frame])
            old, points = context(foundation, model, env, width)
            entry = train[frame]["entry"]
            atomic_json(
                case / "base.json",
                dict(
                    frame=frame,
                    series=entry["sequence"],
                    width=width,
                    strength=strength,
                    gt_sha256=entry["source_sha256"],
                    row=old,
                    signature=signature(old),
                ),
            )
            collect_case(env, old, points, old, {}, case, strength=strength)
            add_evaluation(case, entry)
            print(
                "NEW_ACTUAL", frame, width, strength, "charged", budget.used, flush=True
            )
    finally:
        envs.close()
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--budget", type=int, default=120)
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(a.run):
        acquire(a.run, a.budget)


if __name__ == "__main__":
    main()
