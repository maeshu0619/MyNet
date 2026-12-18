"""Actualで移送先・配置・階層と、同額の逐次編集を比較する。"""

import argparse
from pathlib import Path
import time

import numpy as np

from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG, verified_selector
from experiments.route9_count_joint.collect import signature
from experiments.route9_integrated.run import Environments
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.foundation import Foundation
from experiments.route9_online.run import Budget, lock
from experiments.route9_patch_rd.patch import Patches, apply
from experiments.route9_patch_rd.run import OLD, outcome
from experiments.route9_rd_explore.run import CACHE, Directional, get_grid
from utils.bdrate.io import sha256

from .propose import activate, depth_counts, paired, parent_block, sequential

PREV = LOG / "route9_patch_rd_20261218"
EXTERNAL_CACHE = LOG / "route9_domain_audit_20261215"


def cases():
    return sorted(PREV.glob("cases/*/*/case.json"))


def proposal(case, stage):
    x0 = get_grid(case["anchor"])
    ref = get_grid(case["root"])
    old = case["anchor"]
    with np.load(old["actual"]["native_context"]) as f:
        coords, prob = f["coords"], f["probability"]

    def build(points):
        return Patches(
            points, ref, coords, prob, np.asarray(signature(old)["origin"], dtype=int)
        )

    patches = build(x0)
    unit = case["cost"] // 8
    start = time.perf_counter()
    if stage == "sequence":
        return (
            x0,
            sequential(patches, unit, 247, build),
            {},
            time.perf_counter() - start,
        )
    plans = {}
    descriptors = {}
    if stage == "amount":
        series = case["entry"]["sequence"]
        level = 5 if series == "phil" else 4
        pool = paired(patches, level, unit, 4, 247, False) or paired(
            patches, level, unit, 2, 247, False
        )
        if pool:
            moves = pool["cover"]
            if series == "BlueBackpack":
                moves = activate(patches, moves, level) or moves
            for n in (1, 2, 4):
                if n <= len(moves):
                    name = f"amount_{n}"
                    plans[name] = apply(x0, moves[:n])
                    descriptors[name] = [
                        dict(
                            source=m.source.tolist(),
                            target=m.target.tolist(),
                            geometry=m.coverage,
                        )
                        for m in moves[:n]
                    ]
        return x0, plans, descriptors, time.perf_counter() - start
    if stage == "activation":
        for level in (3, 4):
            group = paired(patches, level, unit, 2, 247, with_placement=level == 4)
            if not group:
                continue
            moves = activate(patches, group["cover"], level)
            if moves:
                name = f"activate{level}"
                plans[name] = apply(x0, moves)
                descriptors[name] = [
                    dict(
                        source=m.source.tolist(),
                        target=m.target.tolist(),
                        geometry=m.coverage,
                    )
                    for m in moves
                ]
        return x0, plans, descriptors, time.perf_counter() - start
    if stage == "block":
        for level in (4, 5):
            for mode, move in parent_block(patches, level, 2 * unit, 247).items():
                key = f"block{level}_{mode}"
                plans[key] = apply(x0, [move])
                descriptors[key] = [
                    dict(
                        source=(move.remove // (2 ** level))[0].tolist(),
                        destination_x2=np.unique(move.add // 4, axis=0).tolist(),
                        geometry=float(
                            np.square(
                                move.add.mean(axis=0) - move.remove.mean(axis=0)
                            ).sum()
                        ),
                    )
                ]
        # X3でも同じSourceで移送先を変え、上位階層で候補が欠ける条件を補う。
        for mode, moves in paired(patches, 3, unit, 2, 247, True).items():
            name = f"match3_{mode}"
            plans[name] = apply(x0, moves)
            descriptors[name] = [
                dict(
                    source=m.source.tolist(),
                    target=m.target.tolist(),
                    geometry=m.coverage,
                    offsets=(m.add % 4).tolist(),
                )
                for m in moves
            ]
        return x0, plans, descriptors, time.perf_counter() - start
    for level in (3, 4, 5):
        # 2か所×単価を固定。X4ではSourceを固定した3つの対照を取る。
        paired_ = paired(patches, level, unit, 2, 247, with_placement=level == 4)
        for mode, moves in paired_.items():
            if level != 4 and mode != "cover":
                continue
            name = f"x{level}_{mode}"
            plans[name] = apply(x0, moves)
            descriptors[name] = [
                dict(
                    source=m.source.tolist(),
                    target=m.target.tolist(),
                    geometry=m.coverage,
                    kind=m.kind,
                    offsets=(m.add % 4).tolist(),
                )
                for m in moves
            ]
    return x0, plans, descriptors, time.perf_counter() - start


def run(root, stage, budget):
    foundation = Foundation(root)
    train = {r["entry"]["id"]: r for r in foundation.groups["train"]}
    blue = read_json(OLD / "holdout/holdout.json")["record"]
    train[blue["entry"]["id"]] = blue
    worker = worker_for(root / f"native_{stage}_{time.time_ns()}")
    envs = Environments(
        root, worker, budget, CACHE + (PREV, OLD, OLD / "collapse", OLD / "holdout")
    )
    try:
        for path in cases():
            case = read_json(path)
            q, e = case["q"], case["entry"]
            if stage == "block" and (
                q != 3
                or e["sequence"] not in ("loot", "phil", "BlueSquat", "ElegantDance")
            ):
                continue
            if stage == "amount" and (e["sequence"], q) not in (
                ("loot", 3.0),
                ("phil", 3.0),
                ("BlueBackpack", 2.25),
            ):
                continue
            if stage == "sequence" and not (
                q == 3
                and e["sequence"] in ("loot", "phil", "ElegantDance", "BlueSquat")
            ):
                continue
            target = root / "cases" / case["frame"] / str(q)
            target.mkdir(parents=True, exist_ok=True)
            manifest = target / "case.json"
            if not manifest.exists():
                atomic_json(manifest, case)
            x0, plans, metadata, elapsed = proposal(case, stage)
            atomic_json(
                target / f"{stage}_bank.json", dict(names=list(plans), seconds=elapsed)
            )
            print(
                "BANK",
                stage,
                e["sequence"],
                q,
                list(plans),
                round(elapsed, 3),
                budget.used,
                flush=True,
            )
            if not plans:
                continue
            env = envs.get(train[case["frame"]])
            env.prepare_baseline()
            env.v = q
            geo = Directional(e, case["anchor"])
            for mode, points in plans.items():
                path = target / f"{mode}.json"
                if path.exists():
                    continue
                d = outcome(
                    env, case["anchor"], e, points, geo, metadata.get(mode, []), elapsed
                )
                d["depth"] = depth_counts(x0, points)
                d["cumulative"] = d["cost"]
                if mode in ("sequential", "repair"):
                    from experiments.route9_patch_rd.patch import check

                    difference = check(plans["prefix"], points)["x0"]
                    d["cumulative"] = (
                        2 * (case["cost"] // 8)
                        + difference["add"]
                        + difference["prune"]
                    )
                intended = case["cost"] // 2 if mode != "prefix" else case["cost"] // 4
                if mode.startswith("amount_"):
                    intended = case["cost"] // 4 * int(mode.split("_")[1])
                if d["cumulative"] != intended:
                    raise ValueError("X0編集費用が事前登録と不一致")
                if (
                    d["row"]["n0"] != case["anchor"]["n0"]
                    or d["row"]["n1"] != case["anchor"]["n1"]
                ):
                    raise ValueError("N0またはN1が変化")
                if mode.startswith("x"):
                    lv = mode[:2]
                    pre, post = d["depth"][lv]
                    if pre - post != 2:
                        raise ValueError("連鎖削減の対象階層と実際が不一致")
                atomic_json(path, d)
                print(
                    "ACTUAL",
                    e["sequence"],
                    q,
                    mode,
                    d["cost"],
                    d["row"]["bits"] - case["anchor"]["bits"],
                    d["axes"],
                    budget.used,
                    flush=True,
                )
    finally:
        envs.close()
        worker.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument(
        "--stage",
        choices=("matched", "sequence", "block", "activation", "amount"),
        default="matched",
    )
    parser.add_argument("--budget", type=int, default=92)
    a = parser.parse_args()
    a.run.mkdir(parents=True, exist_ok=True)
    with lock(a.run):
        path = a.run / "protocol.json"
        manifest = dict(
            baseline=sha256(verified_selector()),
            cases=[str(p) for p in cases()],
            seed=247,
            matched_moves=2,
            depth=[3, 4, 5],
            budget=a.budget,
        )
        if path.exists():
            original = read_json(path)
            if dict(original, budget=a.budget) != manifest:
                raise ValueError("実験設定が変更")
        if not path.exists():
            atomic_json(path, manifest)
        run(a.run, a.stage, Budget(a.run / "actual.json", a.budget))


if __name__ == "__main__":
    main()
