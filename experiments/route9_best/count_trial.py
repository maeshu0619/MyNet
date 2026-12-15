"""旧採択PlanのX2と主streamを保った復元点数調整の独立試験。"""
import argparse
from collections import Counter
import os
from pathlib import Path
import time

import numpy as np

from experiments.route9.array_ops import unique_rows
from experiments.route9.run import atomic_json
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_precision.study import compare, execute, snapshot
from experiments.route9_rankpair.bank import CASES, HOLDOUT, LOG, SOURCES
from experiments.route9_selector.evaluate import Selector
from experiments.route5_spatial.sr_diagnosis import correct_counts
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from utils.bdrate.io import sha256

from .release import verified_selector

WIDTHS = (2.25, 3.0)
FRACTION = 0.0075
CORNERS = np.asarray(list(np.ndindex(2, 2, 2)), dtype=np.int64)


def adjust_count(points, delta):
    """各X1セルと入力座標境界を維持したままN0を変える。"""
    x = unique_rows(np.asarray(points, dtype=np.int64))
    if not len(x) or not delta:
        return None
    lo, hi = x.min(0), x.max(0)
    parent, inverse, count = unique_rows(
        x // 2, return_inverse=True, return_counts=True
    )
    if delta < 0:
        safe = (count[inverse] > 1) & np.all((x != lo) & (x != hi), axis=1)
        candidates = np.flatnonzero(safe)
        first = np.unique(inverse[candidates], return_index=True)[1]
        candidates = candidates[first]
        if len(candidates) < -delta:
            return None
        chosen = candidates[np.linspace(0, len(candidates) - 1, -delta, dtype=np.int64)]
        keep = np.ones(len(x), dtype=bool)
        keep[chosen] = False
        y = x[keep]
    else:
        index = RowIndex(x)
        proposed = np.zeros((len(parent), 3), dtype=np.int64)
        found = np.zeros(len(parent), dtype=bool)
        for corner in CORNERS:
            candidate = 2 * parent + corner
            feasible = (~found) & np.all((candidate >= lo) & (candidate <= hi), axis=1)
            ids = np.flatnonzero(feasible)
            ids = ids[index.find(candidate[ids]) < 0]
            proposed[ids] = candidate[ids]
            found[ids] = True
        candidates = proposed[found]
        if len(candidates) < delta:
            return None
        chosen = candidates[np.linspace(0, len(candidates) - 1, delta, dtype=np.int64)]
        y = unique_rows(np.concatenate((x, chosen)))
    if len(y) != len(x) + delta or not np.array_equal(unique_rows(y // 2), parent):
        raise AssertionError("N0の合法編集でX1が変化")
    if not (np.array_equal(y.min(0), lo) and np.array_equal(y.max(0), hi)):
        raise AssertionError("N0の合法編集で座標境界が変化")
    return y


def stream_check(old, new, level=0):
    old_main, old_side = old["actual"]["streams"]
    main, side = new["actual"]["streams"]
    return (
        old["bits"] == new["bits"]
        and sha256(old_main) == sha256(main)
        and Path(old_side).stat().st_size == Path(side).stat().st_size
        and old["n2"] == new["n2"]
        and old[f"n{1-level}"] == new[f"n{1-level}"]
    )


def add_x1(points, delta):
    """境界内の空X1だけを使い、N0とX2を保ってN1を増やす。"""
    lo, hi = points.min(0), points.max(0)
    x1 = unique_rows(points // 2)
    x2 = unique_rows(x1 // 2)
    children = (2 * x2[:, None, :] + CORNERS).reshape(-1, 3)
    available = children[RowIndex(x1).find(children) < 0]
    position = np.maximum(2 * available, lo)
    valid = position[np.all(position <= np.minimum(2 * available + 1, hi), axis=1)]
    if len(valid) < delta:
        return None
    chosen = valid[np.linspace(0, len(valid) - 1, delta, dtype=np.int64)]
    result = adjust_count(np.concatenate((points, chosen)), -delta)
    if result is not None and not np.array_equal(unique_rows(result // 4), x2):
        raise AssertionError("N1の合法編集でX2が変化")
    return result


def context(foundation, selector, env, q):
    _, pool, start = foundation.setup(env, q)
    plan, _ = selector.choose(pool, start) if pool is not None else (start, {})
    return execute(env, snapshot(env), plan), env.points


def observe(env, orig, points, sign, level, recover=False):
    fraction = FRACTION if level == 0 else 0.004
    delta = sign * max(1, round(fraction * orig[f"n{level}"]))
    if level == 0:
        y = adjust_count(points, delta)
    elif recover and delta > 0:
        y = add_x1(points, delta)
    else:
        corrected = correct_counts(
            points, orig["n0"], orig["n1"] + delta, seed=0, fit_count_budget=True
        )
        y = corrected[0] if corrected is not None else None
    if y is None:
        return dict(usable=False, reason="illegal")
    rd = env.encode(y)
    unchanged = stream_check(orig, rd, level)
    if rd[f"n{level}"] != orig[f"n{level}"] + delta:
        raise AssertionError("目標の復元点数が一致しません")
    axes = compare(env.frame.base, orig, rd) if unchanged else None
    return dict(
        usable=axes is not None,
        physical_invariant=unchanged,
        axes=axes,
        delta_count=delta,
        row=rd,
    )


def assess(rows, policy):
    known = [r["candidates"][str(policy(r))] for r in rows]
    axes = [k["axes"] for k in known if k["usable"]]
    return dict(
        attempted=len(known),
        measured=len(axes),
        good=sum(max(x) < 0 for x in axes),
        bad=sum(max(x) > 0 for x in axes),
        mean=np.mean(axes, axis=0).tolist() if axes else None,
    )


def passes(metrics):
    return (
        metrics["measured"] == metrics["attempted"]
        and metrics["good"] >= 2
        and not metrics["bad"]
    )


def diagnose(rows, widths, level):
    fit = [r for r in rows if r["split"] == "fit"]
    hold = [r for r in rows if r["split"] == "holdout"]
    methods, frozen = {}, {}
    for q in widths:
        fq = [r for r in fit if r["q"] == q]
        hq = [r for r in hold if r["q"] == q]
        fixed = {
            str(sign): dict(
                fit=assess(fq, lambda _, s=sign: s),
                holdout=assess(hq, lambda _, s=sign: s),
            )
            for sign in (-1, 1)
        }
        median = float(np.median([r["density"] for r in fq]))
        alternate = lambda row: (1 if row["density"] < median else -1) * (1 - 2 * level)
        conditional = dict(
            median=median, fit=assess(fq, alternate), holdout=assess(hq, alternate)
        )
        viable = [(key, entry) for key, entry in fixed.items() if passes(entry["fit"])]
        if passes(conditional["fit"]):
            viable.append(("density", conditional))
        if viable:
            key, entry = min(viable, key=lambda x: max(x[1]["fit"]["mean"]))
            if passes(entry["holdout"]):
                frozen[str(q)] = dict(choice=key, median=entry.get("median"))
        methods[str(q)] = dict(fixed=fixed, density=conditional)
    return dict(approaches=methods, screened_rules=frozen)


def run_pilot(run, limit, level, previous=None):
    widths = WIDTHS if level == 0 else (3.0,)
    settings = run / "settings.json"
    config = dict(level=level, widths=list(widths))
    if previous is not None:
        config["recover"] = str(previous.resolve())
    if settings.is_file() and read_json(settings) != config:
        raise ValueError("診断の候補条件が一致しません")
    atomic_json(settings, config)
    foundation = Foundation(run)
    selector = Selector(verified_selector(), foundation)
    worker = worker_for(run / f"native_{time.time_ns()}")
    budget = Budget(run / "actual.json", limit)
    rankpair = LOG / "route9_rankpair_20261214"
    sources = (*SOURCES, rankpair / "bank", rankpair / "probe", run.parent / "count")
    if previous is not None:
        sources = (*sources, previous)
    envs = Environments(
        run, worker, budget, tuple(source for source in sources if source != run)
    )
    roster = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    rows = []
    try:
        for split, shapes in (("fit", CASES), ("holdout", HOLDOUT)):
            for frame, _ in shapes:
                for q in widths:
                    path = run / split / frame / f"q_{q}.json"
                    if not path.is_file():
                        if previous is None:
                            env = envs.get(roster[frame])
                            t = time.perf_counter()
                            old, x = context(foundation, selector, env, q)
                            candidates = {
                                str(s): observe(env, old, x, s, level) for s in (-1, 1)
                            }
                            analysis = dict(
                                split=split,
                                frame=frame,
                                q=q,
                                old=old,
                                candidates=candidates,
                                density=old["n0"] / old["n1"],
                                seconds=time.perf_counter() - t,
                            )
                        else:
                            analysis = read_json(previous / path.relative_to(run))
                            if analysis["candidates"]["1"].get("reason") == "illegal":
                                env = envs.get(roster[frame])
                                old, x = context(foundation, selector, env, q)
                                if old["grid"] != analysis["old"]["grid"]:
                                    raise ValueError("再試行の旧採択Planが一致しません")
                                analysis["candidates"]["1"] = observe(
                                    env, old, x, 1, level, recover=True
                                )
                        path.parent.mkdir(parents=True, exist_ok=True)
                        atomic_json(path, analysis)
                    rows.append(read_json(path))
                    print(
                        "COUNT",
                        split,
                        frame,
                        q,
                        {k: v.get("axes") for k, v in rows[-1]["candidates"].items()},
                        "new_actual",
                        budget.used,
                        flush=True,
                    )
        result = diagnose(rows, widths, level)
        result["new_actual"] = budget.used
        result["physical_invariants"] = dict(
            Counter(
                str(c.get("physical_invariant"))
                for r in rows
                for c in r["candidates"].values()
            )
        )
        atomic_json(run / "summary.json", result)
    finally:
        envs.close()
        worker.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--budget", type=int, default=70)
    p.add_argument("--level", type=int, choices=(0, 1), default=0)
    p.add_argument("--recover", type=Path, help="N1増加が合法化に失敗した候補だけを補完する")
    a = p.parse_args()
    if a.recover is not None and (
        a.level != 1 or a.recover.resolve() == a.run.resolve()
    ):
        p.error("--recover には別のN1診断結果を指定してください")
    a.run.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(a.run):
        run_pilot(a.run, a.budget, a.level, a.recover)


if __name__ == "__main__":
    main()
