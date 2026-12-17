"""凍結した軽量採点で先に選択し、9点のAkima/PCHIPをActualで比較する。"""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route8.rd import curves
from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_domain_audit.measure import COHORT
from experiments.route9_domain_audit.summarize import strictly_valid
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_joint_prediction.formal import sr
from experiments.route9_online.evaluate import baseline_rows
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_selector.evaluate import Selector
from utils.bdrate.io import sha256, write_geometry
from experiments.route9_best.release import verified_selector

from .proxy_audit import ProxySurface
from .run import CACHE, DOMAIN, JOINT, anchors, freeze_candidates, get_grid, verify_swap

WIDTHS = (2.25, 3.0)
MODES = ("random", "coverage", "joint")
NATIVE_PYTHON = "/home/maejima/miniconda3/envs/sparsepcgc/bin/python"


def points(foundation, run):
    for group in ("fixed", "development"):
        for record in foundation.groups[group]:
            frame = record["entry"]["id"]
            for q in record["entry"]["voxels"]:
                earlier = JOINT / "formal/points" / group / frame / f"q_{q}.json"
                yield group, record, q, read_json(earlier), run / group / frame / str(q)


def external_points(foundation, run, budget):
    train = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    tasks = []
    worker = worker_for(run / f"anchors_worker_{time.time_ns()}")
    envs = Environments(run, worker, budget, CACHE + (run.parent,))
    selector = Selector(verified_selector(), foundation)
    try:
        for frame, _ in COHORT:
            record = train[frame]
            group = record["entry"]["dataset"]
            for q in record["entry"]["voxels"]:
                dest = run / group / frame / str(q)
                dest.mkdir(parents=True, exist_ok=True)
                prior = read_json(DOMAIN / group / frame / str(q) / "anchor.json")
                value = dict(reference=prior["final"], native=prior["gt"])
                if q in WIDTHS:
                    existing = run.parent / "cases" / frame / str(q) / "baseline.json"
                    info = (
                        read_json(existing)
                        if existing.is_file()
                        else anchors(dest, foundation, selector, envs.get(record), q)
                    )
                    value["root"] = info["root"]
                tasks.append((group, record, q, value, dest))
    finally:
        envs.close()
        worker.close()
    return tasks


def dry_batch(run, name, requests):
    path = run / (name + ".json")
    atomic_json(path, requests)
    if any(not Path(r["output"]).exists() for r in requests):
        subprocess.run(
            [
                NATIVE_PYTHON,
                "-B",
                "-m",
                "experiments.route9_rd_explore.context_probe",
                "--requests",
                str(path),
            ],
            check=True,
        )


def previews(run, rows):
    requests = []
    for _, _, q, prior, folder in rows:
        folder.mkdir(parents=True, exist_ok=True)
        if q in WIDTHS:
            requests.append(
                dict(
                    grid=prior["reference"]["grid"],
                    output=str(folder / "old_context.npz"),
                )
            )
    dry_batch(run, "anchor_contexts", requests)
    requests = []
    for _, _, q, prior, folder in rows:
        if q not in WIDTHS:
            continue
        bank = freeze_candidates(
            folder,
            prior["reference"],
            prior["root"],
            247,
            4,
            192,
            True,
            dry_context=folder / "old_context.npz",
        )
        for name in MODES:
            if name not in bank["candidates"]:
                continue
            grid = folder / (name + ".ply")
            if not grid.is_file():
                write_geometry(grid, np.load(bank["candidates"][name]["points"]))
            requests.append(
                dict(grid=str(grid), output=str(folder / (name + "_context.npz")))
            )
    dry_batch(run, "candidate_contexts", requests)


def sr_view(worker, folder, q, origin, name):
    path = folder / (name + "_context.npz")
    with np.load(path) as data:
        ordered = folder / (name + "_ordered.npy")
        np.save(ordered, data["ordered"])
        xyz, stats = sr(
            worker,
            folder / ("sr_" + name),
            str(ordered),
            data["counts"].tolist(),
            origin,
            q,
        )
        return (
            xyz,
            float(data["levels_nll"][0].sum()),
            dict(
                dry_context_seconds=float(data["seconds"]),
                sr_seconds=stats["seconds"],
                gpu_mib=stats["CUDA_peak_MiB"],
            ),
        )


def select(run, rows, policy):
    with (LOG / "route9_gpu_worker.lock").open("a") as gpu:
        fcntl.flock(gpu, fcntl.LOCK_EX)
        worker = SRDiagnosticCodec(run / f"sr_worker_{time.time_ns()}")
        try:
            for group, record, q, prior, folder in rows:
                dest = folder / "select.json"
                if dest.exists():
                    continue
                if q not in WIDTHS:
                    atomic_json(dest, dict(mode=None, candidates=[]))
                    continue
                bank = read_json(folder / "proposals.json")["candidates"]
                if not bank:
                    atomic_json(dest, dict(mode=None, candidates=[]))
                    continue
                origin = (np.asarray(record["entry"]["origin"]) / q).tolist()
                before, base_nll, time0 = sr_view(worker, folder, q, origin, "old")
                # 再計算したSRとRoot点群だけからD1/D2代理を作る。
                ref = ProxySurface(
                    get_grid(prior["root"]) * q + np.asarray(record["entry"]["origin"])
                )
                base = ref.errors(before).reshape(2, 2).max(axis=1)
                center, scale, coefficient, guard = map(
                    np.asarray,
                    (
                        policy["center"],
                        policy["scale"],
                        policy["coefficient"],
                        policy["offset"],
                    ),
                )
                candidates = []
                for mode in MODES:
                    after, nll, elapsed = sr_view(worker, folder, q, origin, mode)
                    new = ref.errors(after).reshape(2, 2).max(axis=1)
                    d = 10 * np.log10(np.maximum(base, 1e-12) / np.maximum(new, 1e-12))
                    n2 = len(np.load(folder / "old_ordered.npy"))
                    x = np.r_[d, (nll - base_nll) / n2]
                    forecast = np.r_[(x - center) / scale, 1.0] @ coefficient + guard
                    candidates.append(
                        dict(mode=mode, scores=forecast.tolist(), cost=elapsed)
                    )
                best = min(candidates, key=lambda r: max(r["scores"]))
                use = best["mode"] if max(best["scores"]) < 0 else None
                atomic_json(
                    dest, dict(mode=use, candidates=candidates, anchor_cost=time0)
                )
                print("CHOSEN", group, record["entry"]["sequence"], q, use, flush=True)
        finally:
            worker.close()
    atomic_json(
        run / "frozen_selection.json",
        {
            str(folder.relative_to(run)): sha256(folder / "select.json")
            for *_, folder in rows
        },
    )


def actual(run, rows, budget):
    frozen = read_json(run / "frozen_selection.json")
    worker = worker_for(run / f"native_{time.time_ns()}")
    envs = Environments(
        run, worker, budget, CACHE + (run.parent, run.parent / "collapse")
    )
    grouped = {}
    try:
        for group, record, q, prior, folder in rows:
            dest = folder / "result.json"
            assert frozen[str(folder.relative_to(run))] == sha256(
                folder / "select.json"
            )
            old = prior["reference"]
            mode = read_json(folder / "select.json")["mode"]
            if not dest.exists():
                row = old
                if mode:
                    env = envs.get(record)
                    env.v = q
                    row = env.encode(np.load(folder / (mode + ".npy")))
                    verify_swap(old, row, n_removed=4)
                    if row["quality_contract"] != old["quality_contract"]:
                        raise ValueError("基準とMPEG条件が一致しない")
                    from utils.bdrate.io import read_vertices

                    xyz = np.unique(
                        read_vertices(folder / ("sr_" + mode) / "decoded.ply")[0] * q,
                        axis=0,
                    )
                    if not np.array_equal(decoded(row), xyz):
                        raise ValueError("選択前SRとActual復号の座標が一致しない")
                    print(
                        "FORMAL_ACTUAL",
                        group,
                        record["entry"]["sequence"],
                        q,
                        row["bits"] - old["bits"],
                        row["d1_psnr"] - old["d1_psnr"],
                        row["d2_psnr"] - old["d2_psnr"],
                        budget.used,
                        flush=True,
                    )
                atomic_json(dest, dict(anchor=old, final=row, mode=mode))
            key = (group, record["entry"]["id"])
            if key not in grouped:
                grouped[key] = dict(
                    base=[] if group in ("MVUB", "UVG") else baseline_rows(record),
                    anchor=[],
                    final=[],
                    series=record["entry"]["sequence"],
                )
            if group in ("MVUB", "UVG"):
                grouped[key]["base"].append(prior["native"])
            for k in ("anchor", "final"):
                grouped[key][k].append(read_json(dest)[k])
    finally:
        envs.close()
        worker.close()
    frames = []
    for (group, frame), rows_ in grouped.items():
        frames.append(
            dict(
                group=group,
                frame=frame,
                series=rows_["series"],
                **{k: curves(rows_["base"], rows_[k]) for k in ("anchor", "final")},
            )
        )
    means = {}
    for group in sorted({f["group"] for f in frames}):
        means[group] = {}
        for method in ("anchor", "final"):
            for metric in ("d1", "d2"):
                for interpolator in ("akima", "pchip"):
                    v = [
                        f[method][metric][interpolator]
                        for f in frames
                        if f["group"] == group
                    ]
                    ok = [r["bd_rate_percent"] for r in v if strictly_valid(r)]
                    means[group][f"{method}_{metric}_{interpolator}"] = dict(
                        valid=len(ok),
                        total=len(v),
                        bd=float(np.mean(ok)) if len(ok) == len(v) else None,
                    )
    atomic_json(run / "summary.json", dict(means=means, frames=frames))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget", type=int, default=180)
    p.add_argument("--external", action="store_true")
    args = p.parse_args()
    experiment = args.run
    run = experiment / ("external" if args.external else "formal")
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        head = read_json(experiment / "collapse/rank_audit.json")
        rule = dict(
            **head["scaling"],
            coefficient=head["ridge"]["coefficient"],
            offset=head["ridge"]["offset"],
            widths=list(WIDTHS),
        )
        freeze = run / "policy.json"
        if freeze.is_file() and read_json(freeze) != rule:
            raise ValueError("正式評価の凍結条件が変化")
        atomic_json(freeze, rule)
        foundation = Foundation(run)
        budget = Budget(experiment / "actual.json", args.budget)
        rows = (
            external_points(foundation, run, budget)
            if args.external
            else list(points(foundation, run))
        )
        previews(run, rows)
        select(run, rows, rule)
        actual(run, rows, budget)


if __name__ == "__main__":
    main()
