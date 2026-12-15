"""凍結採択とActual測定を分離し、固定・開発の各4×9点を検証する。"""

import argparse
import csv
import fcntl
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.run import atomic_json
from experiments.route9_best.release import EVIDENCE, LOG, verified_selector
from experiments.route9_count_joint.analyze import grid
from experiments.route9_count_joint.collect import (
    SIGNS,
    integer_targets,
    realize,
    signature,
    verify_grid,
)
from experiments.route9_d1_geometry.measure import Proxies, decoded
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.evaluate import GROUPS, baseline_rows
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.evaluate import normalize
from utils.bdrate.io import sha256
from utils.compress.ply_io import read_ply_xyz

from .compare import DEFAULT_STEPS, SERIES, SEED, choose
from .data import archive
from .head import fit, forecast

WIDTHS = (2.25, 3.0)
STRENGTH = 1.0


def points_for(foundation):
    for group in GROUPS:
        for record in foundation.groups[group]:
            frame = record["entry"]["id"]
            for q in record["entry"]["voxels"]:
                previous = read_json(EVIDENCE / group / frame / f"q_{q}.json")
                yield group, record, q, previous


def freeze(run, mode, method, folder):
    rows = [r for r in archive() if r["key"]["cohort"] == "study"]
    folder.mkdir(parents=True, exist_ok=True)
    models = {}
    hashes = {}
    for series in SERIES:
        models[series] = []
        for cal in SERIES:
            if cal == series:
                continue
            training = [r for r in rows if r["key"]["series"] not in (series, cal)]
            # 統合側で12更新を再現し、選択に使用した診断用Checkpointの重みと照合する。
            model, status = fit(training, mode, SEED, DEFAULT_STEPS)
            known_file = run / "folds" / mode / series / cal / "head.pth"
            known = torch.load(known_file, map_location="cpu")
            for name, weight in status["weights"].items():
                if not torch.equal(weight, known["weights"][name]):
                    raise ValueError("統合ヘッドの更新12を再現できない")
            model.eval().requires_grad_(False)
            models[series].append(model)
            hashes[f"{series}/{cal}"] = sha256(known_file)
    receipt = dict(
        mode=mode,
        method=method,
        widths=WIDTHS,
        strength=STRENGTH,
        baseline=sha256(verified_selector()),
        heads=hashes,
        teacher="160件中主実験128件のみ",
    )
    receipt = dict(receipt, widths=list(WIDTHS))
    path = folder / "frozen.json"
    if path.is_file() and read_json(path) != receipt:
        raise ValueError("正式評価前に凍結した条件が変化")
    atomic_json(path, receipt)
    return models


def sr(worker, path, low, counts, origin, q):
    # Native順X2とcountのSR直接評価。MPEG・エントロピー符号化はしない。
    expected = dict(
        command="sr",
        folder=str(path),
        low_coordinates=low,
        counts=list(counts),
        origin=origin,
    )
    if (path / "result.json").is_file():
        if read_json(path / "request.json") != expected:
            raise ValueError("直接SRキャッシュの要求が一致しない")
        result = read_json(path / "result.json")
    else:
        result = worker.request(
            "sr", path, low_coordinates=low, counts=list(counts), origin=origin
        )
    xyz = np.unique(read_ply_xyz(result["decoded_path"]) * q, axis=0)
    return xyz, result


def propose(folder, p, previous, model, worker, method):
    path = folder / "selection.json"
    if path.exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    q = p["width"]
    if q not in WIDTHS:
        atomic_json(
            path, dict(sign=None, reason="outside_registered_widths", proposals=0)
        )
        return
    record = previous["final"]
    known = signature(record)
    # 予測プロセスには基準のグリッド・座標以外の指標を渡さない。
    row = dict(
        grid=record["grid"], actual={k: record["actual"][k] for k in ("low", "streams")}
    )
    origin, counts, low = known["origin"], known["counts"], row["actual"]["low"]
    base, direct_base = sr(worker, folder / "keep", low, counts, origin, q)
    if not np.array_equal(base, decoded(record)):
        # 座標順やtop-kの不一致は安全に基準へ戻し、成功扱いしない。
        atomic_json(
            path, dict(sign=None, reason="native_base_preview_mismatch", proposals=0)
        )
        return
    proxy = Proxies(
        dict(row=row, signature=dict(origin=origin, counts=counts), width=q), base
    )
    bt = cKDTree(base)
    points = grid(record)
    options, observations, details = [], [], []
    for a, b in SIGNS:
        target = integer_targets(points, a, b, STRENGTH)
        edited = realize(points, *target)
        if edited is None:
            continue
        edits = verify_grid(points, edited, *target)
        name = f"n0_{a:+d}_n1_{b:+d}"
        edge, preview = sr(worker, folder / name, low, target, origin, q)
        if len(edge) != target[0]:
            raise ValueError("直接SRのN0不一致")
        t = time.perf_counter()
        feature = proxy.features(dict(target=target), edge, (bt, cKDTree(edge)))
        details.append(
            dict(
                sign=[a, b],
                counts=target,
                edits=edits,
                preview_seconds=preview["seconds"],
                preview_mib=preview["CUDA_peak_MiB"],
                feature_seconds=time.perf_counter() - t,
            )
        )
        observations.append(dict(features=feature))
        options.append((edited, preview))
    if not options:
        atomic_json(path, dict(sign=None, reason="no_legal_edits", proposals=0))
        return
    votes = np.asarray([forecast(m, observations)["rate"] for m in model])
    choice = choose(method, votes.mean(0), votes, np.empty((0, 2)))
    effect = None
    if choice is not None:
        edited, preview = options[choice]
        np.save(folder / "selected.npy", edited)
        effect = dict(
            details[choice],
            sr=preview["decoded_path"],
            prediction=votes.mean(0)[choice].tolist(),
        )
    atomic_json(
        path,
        dict(
            sign=effect["sign"] if effect else None,
            effect=effect,
            proposals=len(details),
            options=details,
            vote=votes.tolist(),
            keep_preview_seconds=direct_base["seconds"],
            origin=origin,
            keep_preview_mib=direct_base["CUDA_peak_MiB"],
        ),
    )


def draw_previews(folder, foundation, models, method):
    with (LOG / "route9_gpu_worker.lock").open("a") as g:
        fcntl.flock(g, fcntl.LOCK_EX)
        worker = SRDiagnosticCodec(folder / f"sr_{time.time_ns()}")
        try:
            for group, record, q, previous in points_for(foundation):
                entry = record["entry"]
                path = folder / "plans" / group / entry["id"] / str(q)
                propose(
                    path,
                    dict(width=q),
                    previous,
                    models[entry["sequence"]],
                    worker,
                    method,
                )
                if q in WIDTHS:
                    r = read_json(path / "selection.json")
                    print(
                        "FORMAL_PREVIEW", group, entry["id"], q, r["sign"], flush=True
                    )
        finally:
            worker.close()


def overwrite_nothing(folder, foundation):
    # 採択記録72件を固定した後にのみ、採択したPlanを符号化する。
    paths = sorted((folder / "plans").glob("*/*/*/selection.json"))
    if len(paths) != 72:
        raise ValueError("正式評価の全72選択が揃っていない")
    receipt = {str(p.relative_to(folder)): sha256(p) for p in paths}
    freeze_path = folder / "plans_frozen.json"
    if freeze_path.is_file() and read_json(freeze_path) != receipt:
        raise ValueError("Actual後に採択記録を変更できない")
    atomic_json(freeze_path, receipt)
    budget = Budget(folder / "formal_actual.json", 32)
    choices = [read_json(p) for p in paths]
    have_edits = any(r["sign"] is not None for r in choices)
    worker = worker_for(folder / f"native_{time.time_ns()}") if have_edits else None
    envs = (
        Environments(
            folder, worker, budget, (LOG / "route9_best_20261215" / "release_replay",)
        )
        if worker
        else None
    )
    try:
        for group, record, q, prior in points_for(foundation):
            key = record["entry"]["id"]
            plan = folder / "plans" / group / key / str(q)
            selected = read_json(plan / "selection.json")
            dest = folder / "points" / group / key / f"q_{q}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.is_file():
                continue
            old = prior["final"]
            final, exact = old, None
            if selected["sign"] is not None:
                env = envs.get(record)
                env.v = q
                x = np.load(plan / "selected.npy")
                final = env.encode(x)
                before, after = signature(old), signature(final)
                for k in ("bits", "main", "ordered_x2", "side_bits", "origin"):
                    if before[k] != after[k]:
                        raise ValueError(f"count調整で固定すべきstream条件が変化: {k}")
                if final["quality_contract"] != old["quality_contract"]:
                    raise ValueError("MPEG品質評価条件が変化")
                actual_preview = np.unique(
                    read_ply_xyz(selected["effect"]["sr"]) * q, axis=0
                )
                exact = bool(np.array_equal(actual_preview, decoded(final)))
                # 選択は固定。復号品質による戻しや再選択をしない。
                print("FORMAL_ACTUAL", group, key, q, final["bits"], exact, flush=True)
            atomic_json(
                dest,
                dict(
                    q=q,
                    root=prior["root"],
                    reference=old,
                    final=final,
                    sign=selected["sign"],
                    preview_exact=exact,
                ),
            )
    finally:
        if envs:
            envs.close()
        if worker:
            worker.close()


def report(folder, foundation):
    groups = {}
    edits = []
    for group in GROUPS:
        case_results = []
        for r in foundation.groups[group]:
            frame = r["entry"]["id"]
            samples = [
                read_json(folder / "points" / group / frame / f"q_{q}.json")
                for q in r["entry"]["voxels"]
            ]
            x = baseline_rows(r)
            candidate = curves(x, [v["final"] for v in samples])
            reference = curves(x, [v["reference"] for v in samples])
            root = curves(x, [v["root"] for v in samples])
            case_results.append(
                dict(
                    frame=frame,
                    BD=dict(Network=candidate, Root_only=root),
                    reference=reference,
                )
            )
            for p in samples:
                if p["sign"] is not None:
                    edits.append(
                        dict(
                            group=group,
                            frame=frame,
                            q=p["q"],
                            sign=p["sign"],
                            bits=p["final"]["bits"],
                            preview_exact=p["preview_exact"],
                            d1_psnr_delta=p["final"]["d1_psnr"]
                            - p["reference"]["d1_psnr"],
                            d2_psnr_delta=p["final"]["d2_psnr"]
                            - p["reference"]["d2_psnr"],
                        )
                    )
        a = aggregate(case_results)
        old = read_json(EVIDENCE / group / "summary.json")
        score = vector(a)
        pchip = normalize({"curves": a})
        groups[group] = dict(
            akima=score,
            pchip=pchip,
            curves=a,
            reference_akima=old["score"],
            reference_pchip=old["pchip"],
            cases=case_results,
        )
        atomic_json(folder / f"{group}.json", groups[group])
    safe = all(
        r["akima"] is not None
        and all(r["akima"][m] <= r["reference_akima"][m] for m in ("d1", "d2"))
        for r in groups.values()
    )
    improved = any(
        r["akima"] is not None
        and any(r["akima"][m] < r["reference_akima"][m] for m in ("d1", "d2"))
        for r in groups.values()
    )
    exact = all(r["preview_exact"] for r in edits)
    result = dict(
        adoptable=safe and improved and exact,
        new_actual=Budget(folder / "formal_actual.json", 32).used,
        all_selected_previews_exact=exact,
        groups=groups,
        edits=edits,
        complete_rd_points=72,
    )
    atomic_json(folder / "summary.json", result)
    with (folder / "changed_points.csv").open("w") as out:
        if edits:
            writer = csv.DictWriter(out, fieldnames=list(edits[0]))
            writer.writeheader()
            writer.writerows(edits)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    a = p.parse_args()
    enabled = read_json(a.run / "decision.json")
    if not enabled["eligible_for_integration"]:
        raise ValueError("追加Actualの事前判定を通過していない")
    mode, method = enabled["selection"]
    if method != "agreement":
        raise ValueError("事前確定した合意方式のみを接続する")
    folder = a.run / "formal"
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    folder.mkdir(parents=True, exist_ok=True)
    with lock(folder):
        foundation = Foundation(folder)
        models = freeze(a.run, mode, method, folder)
        draw_previews(folder, foundation, models, method)
        overwrite_nothing(folder, foundation)
        report(folder, foundation)


if __name__ == "__main__":
    main()
