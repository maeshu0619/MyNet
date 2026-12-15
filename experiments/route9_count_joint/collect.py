"""Actor64のX2を固定したN0/N1比較をActualで計測する。"""

import argparse
import os
from pathlib import Path
import struct
import time

import numpy as np

from experiments.route5_spatial.sr_diagnosis import correct_counts
from experiments.route9.array_ops import unique_rows
from experiments.route9.run import atomic_json
from experiments.route9_best.count_trial import adjust_count, add_x1, context
from experiments.route9_best.release import LOG, verified_selector
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.study import compare
from experiments.route9_rankpair.bank import CASES, HOLDOUT, SOURCES
from experiments.route9_selector.evaluate import Selector
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from utils.bdrate.io import sha256

PREVIOUS = LOG / "route9_best_20261215"
Q = (2.25, 3.0)
SIGNS = tuple((a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b)
SIDE = struct.Struct("<8sBId3dIQ")


def sign_key(a, b):
    return f"{a:+d},{b:+d}"


def integer_targets(occupancy, a, b, strength=1.0):
    n0, n1 = len(occupancy), len(unique_rows(occupancy // 2))
    return (
        n0 + a * max(1, round(0.0075 * strength * n0)),
        n1 + b * max(1, round(0.004 * strength * n1)),
    )


def realize(points, target0, target1):
    """N1を決めてから、X1内の合法な実編集でN0を合わせる。"""
    n1 = len(unique_rows(points // 2))
    resized = points
    if target1 != n1:
        change = correct_counts(
            points, len(points), target1, seed=0, fit_count_budget=True
        )
        if change is not None:
            resized = change[0]
        elif target1 > n1:
            resized = add_x1(points, target1 - n1)
        else:
            return None
    if resized is None or target0 == len(resized):
        return resized
    return adjust_count(resized, target0 - len(resized))


def verify_grid(original, edited, n0, n1):
    if edited.dtype.kind not in "iu" or edited.shape != (n0, 3):
        raise ValueError("整数座標またはN0の不一致")
    if len(unique_rows(edited)) != n0 or len(unique_rows(edited // 2)) != n1:
        raise ValueError("重複座標またはN1の不一致")
    if not np.array_equal(unique_rows(original // 4), unique_rows(edited // 4)):
        raise ValueError("X2集合が変化")
    if any(
        not np.array_equal(f(original, axis=0), f(edited, axis=0))
        for f in (np.min, np.max)
    ):
        raise ValueError("原点または座標範囲が変化")
    return {
        "add": int(np.count_nonzero(RowIndex(original).find(edited) < 0)),
        "prune": int(np.count_nonzero(RowIndex(edited).find(original) < 0)),
    }


def signature(row):
    main, side = map(Path, row["actual"]["streams"])
    raw = side.read_bytes()
    header = SIDE.unpack_from(raw)
    expected = (b"MYSP0001", 0, 2)
    if header[:3] != expected or header[-2:] != (2, 0) or len(raw) != SIDE.size + 16:
        raise ValueError("AE0/SR2のside形式が不一致")
    counts = struct.unpack_from("<QQ", raw, SIDE.size)
    if counts != (row["n0"], row["n1"]) or header[3] != row["voxel_size"]:
        raise ValueError("sideとActualの条件が不一致")
    if row["bits"] != 8 * (main.stat().st_size + len(raw)):
        raise ValueError("主・補助streamの物理bitsが不一致")
    return dict(
        main=sha256(main),
        side=sha256(side),
        side_bits=8 * len(raw),
        ordered_x2=sha256(row["actual"]["low"]),
        counts=list(counts),
        origin=list(header[4:7]),
        width=header[3],
        bits=row["bits"],
    )


def archived(frame, split, q):
    d = PREVIOUS / "count" / split / frame / f"q_{q}.json"
    src = read_json(d)
    singles = {(int(s), 0): c for s, c in src["candidates"].items()}
    path = PREVIOUS / "count_n1_recovered" / split / frame / f"q_{q}.json"
    if path.exists():
        other = read_json(path)
        if other["old"]["grid"] != src["old"]["grid"]:
            raise ValueError("保存済み単独候補の基準不一致")
        singles.update({(0, int(s)): c for s, c in other["candidates"].items()})
    return src["old"], singles


def validate_baseline(old, reference):
    fields = (
        "grid",
        "bits",
        "d1_psnr",
        "d2_psnr",
        "n0",
        "n1",
        "n2",
        "native_contract",
        "quality_contract",
    )
    if any(old[field] != reference[field] for field in fields):
        raise ValueError("比較元の指標が保存値と不一致")
    if signature(old) != signature(reference):
        raise ValueError("比較元の主・補助streamが保存値と不一致")
    for key in ("decoded_path",):
        if sha256(old["actual"][key]) != sha256(reference["actual"][key]):
            raise ValueError("比較元の復号PLYが保存値と不一致")


def collect_case(env, old, points, reference, singles, path, strength=1.0):
    validate_baseline(old, reference)
    before = signature(old)
    for a, b in SIGNS:
        dest = path / (sign_key(a, b) + ".json")
        if dest.exists():
            continue
        started = time.perf_counter()
        target = integer_targets(points, a, b, strength)
        cached = singles.get((a, b), {}).get("row")
        # 過去に符号化済みの単独候補は、その計測値を比較する。
        # 過去の最終X0はPLYに保存されている場合だけ実編集数を復元する。
        edits = None
        if cached is None:
            edited = realize(points, *target)
            if edited is None:
                atomic_json(
                    dest,
                    dict(
                        sign=[a, b], target=target, valid=False, reason="unrealizable"
                    ),
                )
                continue
            edits = verify_grid(points, edited, *target)
            row = env.encode(edited)
        else:
            row = cached
        after = signature(row)
        if tuple(after["counts"]) != target:
            raise ValueError("要求されたN0/N1とsideの値が不一致")
        if after["origin"] != before["origin"] or after["width"] != before["width"]:
            raise ValueError("量子化幅または原点が変化")
        if (
            row["native_contract"] != old["native_contract"]
            or row["quality_contract"] != old["quality_contract"]
        ):
            raise ValueError("NativeまたはMPEGの条件が変化")
        if (
            after["main"] != before["main"]
            or after["ordered_x2"] != before["ordered_x2"]
        ):
            raise ValueError("X2または主streamのSHA-256が変化")
        atomic_json(
            dest,
            dict(
                sign=[a, b],
                target=target,
                valid=True,
                signature=after,
                row=row,
                source="archived" if cached is not None else "evaluated",
                edits=edits,
                axes=compare(env.frame.base, old, row),
                seconds=time.perf_counter() - started,
            ),
        )


def run(root, limit):
    foundation = Foundation(root)
    model = Selector(verified_selector(), foundation)
    worker = worker_for(root / f"native_{time.time_ns()}")
    budget = Budget(root / "actual.json", limit)
    sources = (
        *SOURCES,
        *(PREVIOUS / p for p in ("count", "count_n1", "count_n1_recovered")),
        LOG / "route9_rankpair_20261214" / "probe",
    )
    envs = Environments(root, worker, budget, sources)
    roster = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    try:
        for split, cases in (("fit", CASES), ("holdout", HOLDOUT)):
            for frame, _ in cases:
                for width in Q:
                    case = root / "cases" / frame / str(width)
                    if len(list(case.glob("*.json"))) == len(SIGNS) + 1:
                        continue
                    case.mkdir(parents=True, exist_ok=True)
                    env = envs.get(roster[frame])
                    reference, singles = archived(frame, split, width)
                    old, points = context(foundation, model, env, width)
                    atomic_json(
                        case / "base.json",
                        dict(
                            frame=frame,
                            series=frame.split("_")[1],
                            split=split,
                            width=width,
                            gt_sha256=roster[frame]["entry"]["source_sha256"],
                            row=old,
                            signature=signature(old),
                        ),
                    )
                    collect_case(env, old, points, reference, singles, case)
                    print(
                        "COUNT_JOINT",
                        split,
                        frame,
                        width,
                        "new_actual",
                        budget.used,
                        flush=True,
                    )
    finally:
        envs.close()
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--budget", type=int, default=100)
    a = p.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(a.run):
        run(a.run, a.budget)


if __name__ == "__main__":
    main()
