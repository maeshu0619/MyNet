"""MVUB・UVGで凍結Route9と既存countヘッドの9点を比較する。"""

import argparse
import fcntl
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG, verified_selector
from experiments.route9_count_joint.analyze import grid
from experiments.route9_count_joint.collect import (
    SOURCES,
    collect_case,
    signature,
    validate_baseline,
)
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_joint_prediction.compare import SERIES
from experiments.route9_joint_prediction.data import BASE_DELTA, CONTEXT, LOCAL_DELTA
from experiments.route9_joint_prediction.formal import propose
from experiments.route9_joint_prediction.head import Head
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.study import execute, snapshot
from experiments.route9_selector.evaluate import SUPPORTED, Selector
from utils.bdrate.io import sha256

PREVIOUS = LOG / "route9_joint_prediction_20261215"
# 直前の単一点対照から2系列を再利用し、別系列を各データセットに1つ追加する。
COHORT = (
    ("MVUB_andrew_frame0079_3bac0c8c", 3.0),
    ("MVUB_david_frame0054_977e35f8", 3.0),
    ("UVG_BlueBackpack_BlueBackpack_UVG_vox9_25_0_250_0125_44d413d1", 2.25),
    ("UVG_ElegantDance_ElegantDance_UVG_vox9_25_0_250_0125_97a2aa13", 2.25),
)
CACHE = (
    *SOURCES,
    PREVIOUS / "new_actual",
    LOG / "route9_count_joint_20261215" / "study",
    LOG / "route9_integrated_long_20261213",
)


def setup_cohort(root, f):
    ids = {r["entry"]["id"]: r for r in f.groups["train"]}
    cohort = [(ids[frame], probe) for frame, probe in COHORT]
    frozen = read_json(PREVIOUS / "formal/frozen.json")
    if (
        frozen["mode"],
        frozen["method"],
        frozen["baseline"],
        frozen["strength"],
        frozen["widths"],
    ) != ("holes_rank", "agreement", sha256(verified_selector()), 1.0, [2.25, 3.0]):
        raise ValueError("前回試験の設定が一致しない")
    models, hashes = [], {}
    for cal in SERIES:
        path = PREVIOUS / "folds" / frozen["mode"] / "external" / cal / "head.pth"
        chk = torch.load(path, map_location="cpu")
        series = {r["series"] for r in chk["train"]}
        if (
            series != set(SERIES) - {cal}
            or chk["step"] != 12
            or chk["mode"] != frozen["mode"]
        ):
            raise ValueError("外部評価に訓練・校正系列が混入")
        model = Head(frozen["mode"], len(CONTEXT), len(BASE_DELTA) + len(LOCAL_DELTA))
        model.load_state_dict(chk["weights"], strict=True)
        models.append(model.eval().requires_grad_(False))
        hashes[cal] = sha256(path)
    manifest = dict(
        cases=[dict(entry=r["entry"], probe_q=q) for r, q in cohort],
        baseline=frozen["baseline"],
        count_policy=dict(
            mode=frozen["mode"],
            method="agreement",
            strength=frozen["strength"],
            widths=frozen["widths"],
            checkpoints=hashes,
        ),
        tag="既存Route9訓練分割からのデータセット別診断。未使用独立Testとは扱わない。",
    )
    path = root / "frozen.json"
    if path.exists() and read_json(path) != manifest:
        raise ValueError("評価条件が途中で変化した")
    atomic_json(path, manifest)
    return cohort, models


def rows_for(root, cohort):
    for record, probe in cohort:
        e = record["entry"]
        for q in e["voxels"]:
            yield record, probe, q, root / e["dataset"] / e["id"] / str(q)


def collect_anchors(root, cohort, foundation, budget):
    selector = Selector(verified_selector(), foundation)
    worker = worker_for(root / f"native_base_{time.time_ns()}")
    envs = Environments(root, worker, budget, CACHE)
    try:
        for rec, _, q, folder in rows_for(root, cohort):
            path = folder / "anchor.json"
            if path.is_file():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            env = envs.get(rec)
            _, pool, plan = foundation.setup(env, q)
            if pool is not None and q in SUPPORTED:
                plan, _ = selector.choose(pool, plan)
            old = execute(env, snapshot(env), plan)
            base = next(r for r in env.frame.base if r["voxel_size"] == q)
            path_before = (
                PREVIOUS
                / "new_actual/cases"
                / rec["entry"]["id"]
                / str(q)
                / "base.json"
            )
            if path_before.is_file():
                validate_baseline(old, read_json(path_before)["row"])
            atomic_json(path, dict(final=old, gt=base))
            print(
                "DOMAIN_ANCHOR",
                rec["entry"]["id"],
                q,
                old["bits"],
                budget.used,
                flush=True,
            )
    finally:
        envs.close()
        worker.close()


def choose_previews(root, cohort, models):
    with (LOG / "route9_gpu_worker.lock").open("a") as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        worker = SRDiagnosticCodec(root / f"native_sr_{time.time_ns()}")
        try:
            for record, _, q, folder in rows_for(root, cohort):
                previous = read_json(folder / "anchor.json")
                propose(
                    folder / "preview",
                    dict(width=q),
                    previous,
                    models,
                    worker,
                    "agreement",
                )
                if q in (2.25, 3.0):
                    r = read_json(folder / "preview" / "selection.json")
                    print(
                        "DOMAIN_PREVIEW",
                        record["entry"]["id"],
                        q,
                        r["sign"],
                        flush=True,
                    )
        finally:
            worker.close()
    decisions = {
        str(p.relative_to(root)): sha256(p)
        for p in sorted(root.glob("*/*/*/preview/selection.json"))
    }
    expected = sum(len(r["entry"]["voxels"]) for r, _ in cohort)
    if len(decisions) != expected:
        raise ValueError("9点全ての選択が必要")
    frozen = root / "selection_frozen.json"
    if frozen.is_file() and read_json(frozen) != decisions:
        raise ValueError("Actual後に選択変更を検出")
    atomic_json(frozen, decisions)


def evaluate_selected(root, cohort, budget):
    worker = worker_for(root / f"native_eval_{time.time_ns()}")
    envs = Environments(root, worker, budget, CACHE)
    try:
        for record, probe, q, folder in rows_for(root, cohort):
            dest = folder / "result.json"
            if dest.exists():
                continue
            frame = record["entry"]["id"]
            before = read_json(folder / "anchor.json")
            selection = read_json(folder / "preview/selection.json")
            old = before["final"]
            selected, actual = selection["sign"], old
            if q == probe or selected is not None:
                env = envs.get(record)
                env.prepare_baseline()
                env.v = q
                if q == probe:
                    known = PREVIOUS / "new_actual/cases" / frame / str(q)
                    singles = {}
                    if (known / "base.json").is_file():
                        b = read_json(known / "base.json")
                        validate_baseline(old, b["row"])
                        if b["strength"] == 1.0:
                            singles = {
                                tuple(x["sign"]): x
                                for x in (
                                    read_json(p) for p in known.glob("[+-]*.json")
                                )
                                if x["valid"]
                            }
                    controls = folder / "oracle_bank"
                    controls.mkdir(exist_ok=True)
                    collect_case(env, old, grid(old), old, singles, controls)
                if selected is not None:
                    actual = env.encode(np.load(folder / "preview/selected.npy"))
                    a, b = signature(old), signature(actual)
                    if any(
                        a[k] != b[k] for k in ("bits", "main", "ordered_x2", "origin")
                    ):
                        raise ValueError("count調整で主stream条件が変化")
                    from experiments.route9_d1_geometry.measure import decoded
                    from utils.compress.ply_io import read_ply_xyz

                    expected = np.unique(
                        read_ply_xyz(selection["effect"]["sr"]) * q, axis=0
                    )
                    if not np.array_equal(decoded(actual), expected):
                        raise ValueError("直接SRと実復号の不一致")
                    print(
                        "DOMAIN_ACTUAL",
                        frame,
                        q,
                        selected,
                        actual["bits"],
                        budget.used,
                        flush=True,
                    )
            atomic_json(
                dest, dict(gt=before["gt"], anchor=old, final=actual, sign=selected)
            )
    finally:
        envs.close()
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget", type=int, default=150)
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(a.run):
        foundation = Foundation(a.run)
        cohort, models = setup_cohort(a.run, foundation)
        budget = Budget(a.run / "actual.json", a.budget)
        collect_anchors(a.run, cohort, foundation, budget)
        choose_previews(a.run, cohort, models)
        evaluate_selected(a.run, cohort, budget)


if __name__ == "__main__":
    main()
